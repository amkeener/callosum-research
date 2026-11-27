#!/usr/bin/env bash
# chain.sh - run tier 1 stages on dl385 one at a time with the guards phase 0 taught us.
#
#   bash experiments/tier1/chain.sh --stages experiments/tier1/stages/<name>.txt \
#        [--tier 1|2|3|4] [--no-preflight] [--stale-min 90] [--print]
#
# --tier 2 (2026-10-29): runs, results, preds and status under $CALLOSUM_SCRATCH/tier2/ and logs
# chain-tier2-*; data/tier2 is regenerated and checked as well. The lock is the tier 1 one (one card).
# --tier 3 (2026-10-30): the same under $CALLOSUM_SCRATCH/tier3/; data/tier2 (B3's files) and data/tier3
# (callosum.data.tier3, needs the CoGenT JSON on dl385) are regenerated and checked against their committed manifests.
# --tier 4 (2026-10-31): the same under $CALLOSUM_SCRATCH/tier4/; data/tier4 (callosum.data.tier4, Qwen3 tokenizer) is
# regenerated and checked against its committed manifest. Tiers 1-3 behave exactly as before.
#
# Stages file, one per line (# comments, blank lines ignored):
#   train <config.yaml> <seed> [extra loop args]   train (resumes from the newest checkpoint;
#                                                  skipped if final/ exists), then eval every split
#   eval  <run-name> [extra eval args]             eval an existing run (e.g. --eval-shuffle)
#   model <path> <condition> [extra eval args]     eval a plain model (specialists, C2)
#   cmd   <shell command>                          anything else (C6 text channel, probes)
#   data  <data config.yaml>                       regenerate a second data dir (e.g. tier1_v4) and
#                                                  check it against its committed manifest; data/tier1
#                                                  (configs/data/tier1.yaml) is always regenerated first
#
# Guards: (0) chains serialise on flock $CALLOSUM_SCRATCH/tier1/chain.lock; (1) the card is claimed from the preemptible L32 run for the whole chain and released on
# exit (scripts/dl385/gpu_claim.sh); (2) pre-flight per train stage: 2 steps into <run>-preflight,
# must finish with 0 non-finite steps and, for shuffle_writer configs, a shuffle counter > 0
# (phase 0's N ran 25 min as a copy of C because its shuffle was the identity at batch 1);
# (3) abort on the first failure; (4) hang guard: a stage silent for --stale-min minutes is killed.
# Runs live in $CALLOSUM_SCRATCH/tier1/runs/<run>-s<seed>; results append to
# $CALLOSUM_SCRATCH/tier1/results.jsonl (never the dl385 checkout: sync.sh uses --delete);
# experiments/tier1/collect.py pulls them to yoga. Status file
# $CALLOSUM_SCRATCH/logs/chain-tier1-<stages>.status, read by scripts/remote/status.sh.
# Exit: 0 all ok, 1 claim failed, 2 usage, 3 pre-flight failed, 4 train failed, 5 eval failed, 10 disk guard,
#       8 non-finite steps above 1 %, 9 hung.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRATCH="${CALLOSUM_SCRATCH:-./scratch}"
stages=""; preflight=1; stale_min=90; print=0; tier=1
# unbuffered python: a slow run (the 4B at 2.7 s/step, 2026-11-02) filled its 8 KB stdout buffer so rarely that the
# stale detector saw a silent .out for 90 min and killed it at step 4040 while metrics.jsonl was live
export PYTHONUNBUFFERED=1
while [ $# -gt 0 ]; do
  case "$1" in
    --stages) stages="$2"; shift 2 ;;
    --tier) tier="$2"; shift 2 ;;
    --no-preflight) preflight=0; shift ;;
    --stale-min) stale_min="$2"; shift 2 ;;
    --print) print=1; shift ;;
    *) echo "chain: unknown arg $1" >&2; exit 2 ;;
  esac
done
[ -f "$stages" ] || { echo "chain: --stages file required (got '$stages')" >&2; exit 2; }
case "$tier" in 1|2|3|4) ;; *) echo "chain: --tier 1, 2, 3 or 4 (got '$tier')" >&2; exit 2 ;; esac
T="tier$tier"
RUNS="$SCRATCH/$T/runs"
EVAL_OUT=(--results "$SCRATCH/$T/results.jsonl" --preds-dir "$SCRATCH/$T/preds")
stem=$(basename "$stages" .txt)
STATUS="$SCRATCH/logs/chain-$T-$stem.status"
LOG="$SCRATCH/logs/chain-$T-$stem-$(date -u +%Y%m%dT%H%M%SZ).log"
cd "$ROOT" || exit 2

note() { local l; l="$(date -u +%FT%TZ) $*"; echo "$l"; [ $print = 0 ] && echo "$l" >> "$STATUS"; }

# disk_guard <name>: a full NVMe kills a run mid-checkpoint and even the status notes fail (2026-10-26, c1b);
# refuse to start a stage with less than $MIN_FREE_GB free. Exit 10.
MIN_FREE_GB=${MIN_FREE_GB:-25}
disk_guard() {
  local free_gb; free_gb=$(( $(df -Pk "$SCRATCH" | awk 'NR==2 {print $4}') / 1048576 ))
  if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    note "FAILED $1 (only ${free_gb} G free on $SCRATCH, need $MIN_FREE_GB; run scripts/dl385/nvme_cleanup.py)"; exit 10
  fi
}

# run_stage <name> <exit-code-on-failure> <cmd...>: tee output, kill after stale_min of silence
run_stage() {
  local name="$1" fail_rc="$2"; shift 2
  [ $print = 0 ] && disk_guard "$name"
  note "$name START"
  if [ $print = 1 ]; then echo "  would run: $*"; return 0; fi
  local out="$SCRATCH/logs/$T-$stem-$name.out"
  ( "$@" ) > "$out" 2>&1 < /dev/null &
  local pid=$! hung=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 30
    # liveness = this stage's output, or any chain log under $SCRATCH/logs (a `cmd` that runs a nested chain prints
    # nothing itself for hours while the nested train stages stream to their own .out files; 2026-11-01 the tier 4
    # hook was killed as HUNG mid-run for exactly that)
    local newest; newest=$(ls -t "$SCRATCH/logs" 2>/dev/null | head -1)
    local last=$(stat -c %Y "$out"); local other=$(stat -c %Y "$SCRATCH/logs/$newest" 2>/dev/null || echo 0)
    [ "$other" -gt "$last" ] && last=$other
    local age=$(( $(date +%s) - last ))
    if [ "$age" -gt $((stale_min * 60)) ]; then hung=1; kill "$pid"; sleep 5; kill -9 "$pid" 2>/dev/null; fi
  done
  wait "$pid"; local rc=$?
  tail -n 40 "$out"
  if [ $hung = 1 ]; then note "$name HUNG"; note "FAILED $name"; exit 9; fi
  if [ "$rc" = 8 ]; then note "$name NONFINITE rc=8"; note "FAILED $name"; exit 8; fi
  if [ "$rc" != 0 ]; then note "$name FAILED rc=$rc"; note "FAILED $name"; exit "$fail_rc"; fi
  note "$name OK"
}

# preflight_check <run dir> <config>: 0 non-finite; shuffle counter > 0 when the config shuffles
preflight_check() {
  python3 - "$1" "$2" <<'PY'
import json, sys, yaml
s = json.load(open(f"{sys.argv[1]}/summary.json"))
cfg = yaml.safe_load(open(sys.argv[2]))
bad = []
if s["nonfinite"]:
    bad.append(f"nonfinite={s['nonfinite']}")
if cfg.get("shuffle_writer") and not (s.get("shuffle_counter") or {}).get("replaced"):
    bad.append(f"shuffle_writer set but counter {s.get('shuffle_counter')}")
print(f"preflight: steps={s['steps_done']} peak_mem_gb={s['peak_mem_gb']} "
      f"trainable={s['trainable_params']} " + ("FAIL " + "; ".join(bad) if bad else "ok"))
sys.exit(1 if bad else 0)
PY
}

run_name() {  # <config> <seed> -> <run>-s<seed>
  python3 -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))['run']+'-s'+sys.argv[2])" "$1" "$2"
}

[ $print = 0 ] && mkdir -p "$SCRATCH/logs" "$RUNS" "$SCRATCH/tier1" "$SCRATCH/$T"
[ $print = 0 ] && exec > >(tee -a "$LOG") 2>&1
note "CHAIN START $T stages=$stem log=$LOG"
if [ $print = 0 ] && [ "${CHAIN_NESTED:-0}" = 1 ]; then
  # a chain started by a `cmd` line of a running chain: the parent holds the lock and the claim (tier 4, 2026-11-01)
  note "NESTED in chain pid $PPID (no lock, no claim)"
elif [ $print = 0 ]; then
  # one tier 1 chain on the card at a time: later chains wait here (gpu_claim only pauses L32)
  exec 9>"$SCRATCH/tier1/chain.lock"
  flock -n 9 || { note "WAITING for chain.lock"; flock 9; note "LOCK acquired"; }
  # shellcheck source=../../scripts/dl385/gpu_claim.sh
  . "$ROOT/scripts/dl385/gpu_claim.sh"
  gpu_claim || { note "FAILED claim (background run did not yield)"; exit 1; }
fi

# data/ is never synced (rsync-exclude), but .git is: regenerate (deterministic, ~5 s) and require
# the file hashes of the committed manifest (git show HEAD:<output.dir>/manifest.json).
# data_stage <stage name> <data config>; the default stage is data/tier1 (v7); a stages-file line
# `data <config.yaml>` (e.g. configs/data/tier1_v4.yaml -> data/tier1_v4) adds another dir.
data_stage() {
  local name="$1" dcfg="$2" ddir
  local gen=tier1
  case "$(basename "$dcfg")" in tier2*) gen=tier2 ;; tier3*) gen=tier3 ;; tier4*) gen=tier4 ;; esac  # 2, 4: Qwen3 tokenizer
  run_stage "$name" 2 python3 -m "callosum.data.$gen" --config "$dcfg"
  [ $print = 1 ] && return 0
  ddir=$(python3 -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))['output']['dir'])" "$dcfg") \
    || { note "FAILED $name (no output.dir in $dcfg)"; exit 2; }
  python3 - "$ddir" <<'PY' || { note "FAILED $name (sha256 differs from the committed manifest)"; exit 2; }
import json, subprocess, sys
ref = json.loads(subprocess.run(["git", "show", f"HEAD:{sys.argv[1]}/manifest.json"],
                                capture_output=True, text=True, check=True).stdout)["files"]
new = json.load(open(f"{sys.argv[1]}/manifest.json"))["files"]
raise SystemExit(0 if new == ref else 1)
PY
}
data_stage "data" configs/data/tier1.yaml
case "$tier" in 2|3) data_stage "data-tier2" configs/data/tier2.yaml ;; esac
[ "$tier" = 3 ] && data_stage "data-tier3" configs/data/tier3.yaml
[ "$tier" = 4 ] && data_stage "data-tier4" configs/data/tier4.yaml

n=0
while read -r kind a1 a2 rest; do
  case "$kind" in ''|'#'*) continue ;; esac
  n=$((n + 1))
  case "$kind" in
    train)
      cfg="$a1"; seed="$a2"; run=$(run_name "$cfg" "$seed")
      # shellcheck disable=SC2086
      # a finished run is skipped only if it finished clean: a non-finite run also leaves final/ (c3ctf s42 was
      # skipped and re-evaluated at 0.0 by step_cont2, 2026-10-28); it is moved aside and trained again
      if [ -d "$RUNS/$run/final" ] && [ "$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('nonfinite',0))" "$RUNS/$run/summary.json" 2>/dev/null || echo 1)" = "0" ]; then
        note "train-$run SKIP (final/ exists, clean)"
      else
        if [ -d "$RUNS/$run/final" ]; then
          stale="$RUNS/$run-nonfinite-$(date -u +%Y%m%dT%H%M%SZ)"
          mv "$RUNS/$run" "$stale"; note "train-$run STALE final/ with non-finite steps moved to $stale"
        fi
        if [ $preflight = 1 ]; then
          rm -f "$RUNS/$run-preflight/summary.json"
          run_stage "preflight-$run" 3 nice -n 10 python3 -m callosum.train.loop --config "$cfg" \
            --seed "$seed" --out "$RUNS/$run-preflight" --max-steps 2 $rest
          [ $print = 1 ] || run_stage "preflight-check-$run" 3 preflight_check "$RUNS/$run-preflight" "$cfg"
        fi
        run_stage "train-$run" 4 nice -n 10 python3 -m callosum.train.loop --config "$cfg" \
          --seed "$seed" --out "$RUNS/$run" --resume-from auto $rest
      fi
      run_stage "eval-$run" 5 nice -n 10 python3 -m callosum.eval.tier1_eval --run "$RUNS/$run" "${EVAL_OUT[@]}" ;;
    eval)
      # shellcheck disable=SC2086
      run_stage "eval-$a1-$n" 5 nice -n 10 python3 -m callosum.eval.tier1_eval --run "$RUNS/$a1" "${EVAL_OUT[@]}" $a2 $rest ;;
    model)
      # shellcheck disable=SC2086
      run_stage "model-$a2" 5 nice -n 10 python3 -m callosum.eval.tier1_eval --model "$a1" --condition "$a2" "${EVAL_OUT[@]}" $rest ;;
    cmd)
      run_stage "cmd-$n" 5 nice -n 10 bash -c "$a1 $a2 $rest" ;;
    data)
      data_stage "data-$(basename "$a1" .yaml)" "$a1" ;;
    *) note "FAILED unknown stage kind '$kind'"; exit 2 ;;
  esac
done < "$stages"
note "DONE"
