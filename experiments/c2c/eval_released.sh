#!/usr/bin/env bash
# eval_released.sh - run C2C's unified_evaluator over modes x datasets with per-job
# done-markers so a relaunch resumes. Runs ON dl385 inside the C2C venv.
#
#   bash experiments/c2c/eval_released.sh --approach A [--modes m1,m2] [--datasets d1,d2]
#        [--checkpoint DIR] [--include-response] [--answer-method generate|logits]
#        [--receiver PATH] [--sharer NAME] [--source-shuffle none|prev]
#        [--limit N] [--tag T] [--seed S] [--print]
#
# Capacity controls (approach letters S self-fusion, N shuffled, E eval-shuffle, L lora,
# T self-two-stage): --sharer Qwen/Qwen3-0.6B makes two_stage self-contexting (T) or points
# rosetta at a self-fusion checkpoint (S); --receiver <merged dir> evaluates a LoRA-merged
# receiver in receiver mode (L); --source-shuffle prev feeds the sharer the previous item's
# prompt at eval (E; C2C_SOURCE_SHUFFLE=prev, auto-tag "shuf").
#
# Datasets triviaqa-cb and nq-open (closed-book free-form, appendix A2) run closedbook.py, copied into
# the clone as script/evaluation/closedbook_evaluator.py; modes receiver, sharer, rosetta only.
#
# Output per job: $CALLOSUM_SCRATCH/c2c/eval/<approach>-<mode>-<dataset>[-<tag>]/
#   config.yaml, meta.json, *_summary.json (from the evaluator), done, job.log
# Exit: 0 all jobs ok, 1 one or more jobs failed, 7 venv or clone missing.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH="${CALLOSUM_SCRATCH:-./scratch}"
C2C_DIR="${C2C_DIR:-$SCRATCH/C2C}"
VENV="${C2C_VENV:-$SCRATCH/c2c-venv}"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export C2C_MODEL_DTYPE="${C2C_MODEL_DTYPE:-float16}"
export C2C_PROJECTOR_DTYPE="${C2C_PROJECTOR_DTYPE:-float32}"

approach="A"; modes="receiver,sharer,two_stage,rosetta"; datasets="mmlu-redux,openbookqa,ai2-arc,ceval"
checkpoint=""; incl=0; answer=""; limit=""; tag=""; seed=""; receiver=""; sharer=""; shuffle="none"; print=0
while [ $# -gt 0 ]; do
  case "$1" in
    --approach) approach="$2"; shift 2 ;;
    --modes) modes="$2"; shift 2 ;;
    --datasets) datasets="$2"; shift 2 ;;
    --checkpoint) checkpoint="$2"; shift 2 ;;
    --include-response) incl=1; shift ;;
    --answer-method) answer="$2"; shift 2 ;;
    --limit) limit="$2"; shift 2 ;;
    --tag) tag="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    --receiver) receiver="$2"; shift 2 ;;
    --sharer) sharer="$2"; shift 2 ;;
    --source-shuffle) shuffle="$2"; shift 2 ;;
    --print) print=1; shift ;;
    *) echo "eval_released: unknown arg $1" >&2; exit 1 ;;
  esac
done

case "$shuffle" in none|prev) ;; *) echo "eval_released: --source-shuffle must be none|prev" >&2; exit 1 ;; esac
export C2C_SOURCE_SHUFFLE="$shuffle"
if [ $print = 0 ]; then
  [ -x "$PY" ] || { echo "eval_released: venv missing at $VENV (run setup_venv.sh)" >&2; exit 7; }
  [ -f "$C2C_DIR/script/evaluation/unified_evaluator.py" ] || { echo "eval_released: clone missing at $C2C_DIR" >&2; exit 7; }
  if [ "$shuffle" != none ]; then
    [ -f "$C2C_DIR/rosetta/utils/source_shuffle.py" ] || { echo "eval_released: controls hook not applied (run setup_venv.sh)" >&2; exit 7; }
  fi
fi

# Default checkpoint: the released 0.6b+0.5b fuser from the hub cache.
if [ -z "$checkpoint" ] && [[ ",$modes," == *",rosetta,"* ]]; then
  if [ $print = 1 ]; then
    checkpoint="<released fuser final/ from HF cache>"
  else
    checkpoint=$("$PY" - <<'PY'
from huggingface_hub import snapshot_download
import os
p = snapshot_download("nics-efc/C2C_Fuser", allow_patterns=["qwen3_0.6b+qwen2.5_0.5b_Fuser/*"], local_files_only=True)
print(os.path.join(p, "qwen3_0.6b+qwen2.5_0.5b_Fuser", "final"))
PY
    ) || { echo "eval_released: released fuser not in HF cache" >&2; exit 7; }
  fi
fi

# Auto-tag the diagnostic variants so they never collide with the primary pass.
if [ -z "$tag" ]; then
  [ $incl = 1 ] && tag="inclresp"
  [ "$shuffle" != none ] && tag="${tag:+$tag-}shuf"
  [ -n "$answer" ] && tag="${tag:+$tag-}$answer"
  [ -n "$limit" ] && tag="${tag:+$tag-}lim$limit"
  [ -n "$seed" ] && tag="${tag:+$tag-}s$seed"
fi

base_yaml="$C2C_DIR/recipe/eval_recipe/unified_eval.yaml"
root="$SCRATCH/c2c/eval"
failed=0; ran=0; skipped=0
IFS=',' read -r -a MODES <<< "$modes"
IFS=',' read -r -a DSETS <<< "$datasets"
for mode in "${MODES[@]}"; do
  for ds in "${DSETS[@]}"; do
    name="$approach-$mode-$ds${tag:+-$tag}"
    out="$root/$name"
    if [ -f "$out/done" ]; then echo "skip $name (done)"; skipped=$((skipped+1)); continue; fi
    args=(--base "$base_yaml" --mode "$mode" --dataset "$ds" --output-dir "$out" --out "$out/config.yaml"
          --meta "$out/meta.json" --approach "$approach" --tag "$tag")
    [ "$mode" = rosetta ] && args+=(--checkpoint "$checkpoint")
    [ $incl = 1 ] && args+=(--include-response)
    [ -n "$answer" ] && args+=(--answer-method "$answer")
    [ -n "$limit" ] && args+=(--limit "$limit")
    [ -n "$seed" ] && args+=(--seed "$seed")
    [ -n "$receiver" ] && args+=(--receiver "$receiver")
    [ -n "$sharer" ] && args+=(--sharer "$sharer")
    [ "$shuffle" != none ] && args+=(--source-shuffle "$shuffle")
    # closed-book free-form QA (note appendix A2) runs through the closedbook.py subclass of the evaluator
    evaluator=script/evaluation/unified_evaluator.py
    case "$ds" in triviaqa-cb|nq-open) evaluator=script/evaluation/closedbook_evaluator.py ;; esac
    echo "== $name"
    echo "+ $PY $HERE/make_eval_config.py ${args[*]}"
    echo "+ (cd $C2C_DIR && $PY $evaluator --config $out/config.yaml)"
    [ $print = 1 ] && continue
    mkdir -p "$out"
    "$PY" "$HERE/make_eval_config.py" "${args[@]}" || { echo "config FAILED: $name" >&2; failed=$((failed+1)); continue; }
    if [ "$evaluator" != script/evaluation/unified_evaluator.py ]; then
      cp "$HERE/closedbook.py" "$C2C_DIR/$evaluator" || { echo "copy FAILED: closedbook.py" >&2; failed=$((failed+1)); continue; }
    fi
    t0=$(date +%s)
    ( cd "$C2C_DIR" && nice -n 10 "$PY" "$evaluator" --config "$out/config.yaml" ) > "$out/job.log" 2>&1
    rc=$?
    t1=$(date +%s)
    "$PY" - "$out/meta.json" "$t0" "$t1" "$rc" <<'PY'
import json, sys
p, t0, t1, rc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
m = json.load(open(p)); m.update({"started": t0, "finished": t1, "elapsed_s": t1 - t0, "rc": rc}); json.dump(m, open(p, "w"), indent=2)
PY
    if [ $rc = 0 ] && ls "$out"/*_summary.json >/dev/null 2>&1; then
      touch "$out/done"; ran=$((ran+1))
      grep -h '"overall_accuracy"' "$out"/*_summary.json | head -1 | sed "s/^/  $name: /"
      echo "  elapsed $((t1-t0))s"
    else
      failed=$((failed+1)); echo "job FAILED rc=$rc: $name (see $out/job.log)" >&2; tail -20 "$out/job.log" >&2
    fi
  done
done
echo "eval_released: ran=$ran skipped=$skipped failed=$failed"
[ $failed = 0 ] || exit 1
exit 0
