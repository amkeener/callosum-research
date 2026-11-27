#!/usr/bin/env bash
# chain.sh - run train + eval for several seeds on dl385 with the guards a 12-hour job needs.
#
#   bash experiments/c2c/chain.sh --recipe experiments/c2c/recipes/<r>.json --approach S \
#        --seeds 42,43 [--sharer Qwen/Qwen3-0.6B] [--datasets mmlu-redux,openbookqa,ai2-arc] \
#        [--lora] [--tag r768] [--train-args "--source-shuffle batch"] [--eval-args "..."] \
#        [--no-preflight] [--stale-min 60] [--print]
#
# Arms: S  --sharer Qwen/Qwen3-0.6B (rosetta eval of the self-fusion checkpoint)
#       N  --train-args "--source-shuffle batch" (eval has no shuffle flag: train-time control)
#       L  --lora --tag r768|r32: after training, merge_lora.py merges the adapter into
#          <ckpt>/final/merged-Qwen3-0.6B and the eval runs in receiver mode on that directory.
#
# Guards (each one would have saved the 13 GPU-h lost on 2026-10-20/21):
#   1. Pre-flight: before the first long run, a 2-step training with save_steps=1 and
#      eval_steps=1 runs the whole step/eval/save path (~12 min). The S seeds died at step 100,
#      their first save, from a NameError a pre-flight would have caught.
#   2. Abort on first failure: stage N+1 never starts after stage N failed (the old `a && b; c && d`
#      chain went on to seed 43 and lost another 6.5 h on the same bug).
#   3. Hang guard: a stage whose output has been silent for --stale-min minutes (optimizer step is
#      ~4 min, the longest eval set ~52 min) is killed and the chain fails.
#
# Status file $CALLOSUM_SCRATCH/logs/chain-<stem>.status, one line per transition
# ("<utc> <stage> START|OK|FAILED rc=N|HUNG"), last line "DONE" or "FAILED <stage>". Output is
# also tee'd to $CALLOSUM_SCRATCH/logs/chain-<stem>-<utc>.log. scripts/remote/status.sh reads both.
# Exit: 0 all stages ok, 1 a stage failed or hung, 2 usage.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH="${CALLOSUM_SCRATCH:-./scratch}"
PY="${C2C_VENV:-$SCRATCH/c2c-venv}/bin/python"

recipe=""; approach=""; sharer=""; seeds=""; datasets="mmlu-redux,openbookqa,ai2-arc"
train_args=""; eval_args=""; preflight=1; stale_min=60; print=0; lora=0; tag=""
while [ $# -gt 0 ]; do
  case "$1" in
    --recipe) recipe="$2"; shift 2 ;;
    --approach) approach="$2"; shift 2 ;;
    --sharer) sharer="$2"; shift 2 ;;
    --seeds) seeds="$2"; shift 2 ;;
    --datasets) datasets="$2"; shift 2 ;;
    --lora) lora=1; shift ;;
    --tag) tag="$2"; shift 2 ;;
    --train-args) train_args="$2"; shift 2 ;;
    --eval-args) eval_args="$2"; shift 2 ;;
    --no-preflight) preflight=0; shift ;;
    --stale-min) stale_min="$2"; shift 2 ;;
    --print) print=1; shift ;;
    *) echo "chain: unknown arg $1" >&2; exit 2 ;;
  esac
done
[ -n "$recipe" ] && [ -n "$approach" ] && [ -n "$seeds" ] || {
  echo "chain: --recipe, --approach and --seeds are required" >&2; exit 2; }
stem=$(basename "$recipe" .json)
CK="$SCRATCH/c2c/ckpt"
STATUS="$SCRATCH/logs/chain-$stem.status"
LOG="$SCRATCH/logs/chain-$stem-$(date -u +%Y%m%dT%H%M%SZ).log"
# shellcheck disable=SC2206
train_extra=($train_args); eval_extra=($eval_args)
[ -n "$sharer" ] && eval_extra+=(--sharer "$sharer")
# an explicit --tag turns off eval_released.sh's automatic "-s<seed>" suffix, so add it here:
# the eval dir must stay distinct per seed and collect_results strips a trailing -s<seed>.
IFS=, read -r -a seed_list <<<"$seeds"

note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }

# run_stage <name> <cmd...>: run in its own process group, kill it when $LOG goes stale.
run_stage() {
  local name=$1; shift
  note "$name START"
  if [ $print = 1 ]; then echo "+ $*"; return 0; fi
  setsid "$@" &
  local pid=$! rc hung=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
    local age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
    if [ "$age" -gt $((stale_min * 60)) ]; then
      echo "chain: $name silent for ${age}s (> ${stale_min} min); killing pgid $pid"
      kill -TERM -- "-$pid" 2>/dev/null; sleep 30; kill -KILL -- "-$pid" 2>/dev/null
      hung=1
    fi
  done
  wait "$pid"; rc=$?
  if [ $hung = 1 ]; then note "$name HUNG"; note "FAILED $name"; exit 1; fi
  if [ "$rc" != 0 ]; then note "$name FAILED rc=$rc"; note "FAILED $name"; exit 1; fi
  note "$name OK"
}

mkdir -p "$SCRATCH/logs"
[ $print = 0 ] && exec > >(tee -a "$LOG") 2>&1
note "CHAIN START recipe=$stem approach=$approach seeds=$seeds lora=$lora tag=${tag:-none} log=$LOG"
# a background preemptible run (preemptible.sh) yields the card for the whole chain; no-op otherwise
if [ $print = 0 ]; then
  bash "$HERE/preempt.sh" request || { note "FAILED preempt request (background run did not yield)"; exit 1; }
  trap 'bash "$HERE/preempt.sh" release' EXIT
fi

if [ $preflight = 1 ]; then
  s0=${seed_list[0]}
  pf="preflight-$stem-s$s0"
  run_stage "preflight" bash "$HERE/train.sh" --recipe "$recipe" --seed "$s0" --max-steps 2 \
    --save-steps 1 --eval-steps 1 --run "$pf" "${train_extra[@]}"
  if [ $print = 0 ]; then
    pf_log="$CK/$pf-probe2/train.log"
    for want in "Checkpoint saved at step 1" "Evaluation loss at step 1"; do
      grep -q "$want" "$pf_log" || { note "preflight FAILED missing '$want' in $pf_log"; note "FAILED preflight"; exit 1; }
    done
    case " $train_args " in *" --source-shuffle "*)
      # the hook must have replaced sharer inputs; at batch 1 mode=batch is the identity (N s42, 2026-10-22)
      grep -qE "source_shuffle: mode=[a-z]+ calls=[0-9]+ replaced=[1-9]" "$pf_log" || {
        note "preflight FAILED source_shuffle replaced=0 (see $pf_log)"; note "FAILED preflight"; exit 1; } ;;
    esac
    note "preflight OK save+eval path exercised"
  fi
fi

for s in "${seed_list[@]}"; do
  final="$CK/$stem-s$s/final"
  tag_args=(); [ -n "$tag" ] && tag_args=(--tag "$tag-s$s")
  run_stage "train-s$s" bash "$HERE/train.sh" --recipe "$recipe" --seed "$s" "${train_extra[@]}"
  if [ $lora = 1 ]; then
    run_stage "merge-s$s" "$PY" "$HERE/merge_lora.py" "$final"
    run_stage "eval-s$s" bash "$HERE/eval_released.sh" --approach "$approach" --modes receiver \
      --datasets "$datasets" --receiver "$final/merged-Qwen3-0.6B" --seed "$s" "${tag_args[@]}" "${eval_extra[@]}"
  else
    run_stage "eval-s$s" bash "$HERE/eval_released.sh" --approach "$approach" --modes rosetta \
      --datasets "$datasets" --checkpoint "$final" --seed "$s" "${tag_args[@]}" "${eval_extra[@]}"
  fi
done
note "DONE"
