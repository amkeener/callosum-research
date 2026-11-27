#!/usr/bin/env bash
# preemptible.sh - one long training run that yields the GPU to any other job and resumes after.
#
#   bash experiments/c2c/preemptible.sh --recipe experiments/c2c/recipes/<r>.json --seed 42 \
#        --approach L --lora --tag r32full [--datasets mmlu-redux,openbookqa,ai2-arc] [--sharer NAME] [--stale-min 90] [--print]
#   --sharer: passed to the rosetta eval (S self-fusion: --sharer Qwen/Qwen3-0.6B), as chain.sh does
#
#   scripts/remote/run.sh --bg dl385 'bash experiments/c2c/preemptible.sh --recipe ... '
#
# Built 2026-10-24 for L32 at full data (~72 GPU-h) so it can soak up the idle hours phase 1 leaves.
# Loop: wait while the preempt file holds a live claim or another process is on the GPU (shared box);
# then train.sh --resumable --resume-from auto; rc 75 (preempted, checkpoint saved) -> wait again;
# rc 0 -> merge (--lora) and eval, not preemptible (~1 h). A claim is made with preempt.sh request
# (chain.sh does it itself). Pre-flight is the first segment: train.sh checks the resume patch.
#
# State for preempt.sh: $SCRATCH/c2c/preemptible.state = RUNNING|PAUSED|EVAL|DONE|FAILED <pid> <utc>.
# Status lines for status.sh: $SCRATCH/logs/chain-<stem>.status, same format as chain.sh.
# Hang guard: a segment whose train.log is silent for --stale-min minutes is killed and the run FAILS.
# Exit: 0 trained + evaluated, 1 a stage failed or hung, 2 usage.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH="${CALLOSUM_SCRATCH:-./scratch}"
PY="${C2C_VENV:-$SCRATCH/c2c-venv}/bin/python"
PREEMPT="${C2C_PREEMPT_FILE_PATH:-$SCRATCH/c2c/PREEMPT}"
STATE="$SCRATCH/c2c/preemptible.state"

recipe=""; seed=42; approach=""; lora=0; tag=""; datasets="mmlu-redux,openbookqa,ai2-arc"
stale_min=90; print=0; sharer=""
while [ $# -gt 0 ]; do
  case "$1" in
    --recipe) recipe="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    --approach) approach="$2"; shift 2 ;;
    --lora) lora=1; shift ;;
    --tag) tag="$2"; shift 2 ;;
    --datasets) datasets="$2"; shift 2 ;;
    --stale-min) stale_min="$2"; shift 2 ;;
    --sharer) sharer="$2"; shift 2 ;;
    --print) print=1; shift ;;
    *) echo "preemptible: unknown arg $1" >&2; exit 2 ;;
  esac
done
[ -n "$recipe" ] && [ -n "$approach" ] || { echo "preemptible: --recipe and --approach are required" >&2; exit 2; }
stem=$(basename "$recipe" .json)
run_dir="$SCRATCH/c2c/ckpt/$stem-s$seed"
final="$run_dir/final"
STATUS="$SCRATCH/logs/chain-$stem.status"
LOG="$SCRATCH/logs/chain-$stem-$(date -u +%Y%m%dT%H%M%SZ).log"
tag_args=(); [ -n "$tag" ] && tag_args=(--tag "$tag-s$seed")
sharer_args=(); [ -n "$sharer" ] && sharer_args=(--sharer "$sharer")

note() { echo "$(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
set_state() { echo "$1 $$ $(date -u +%FT%TZ)" > "$STATE"; }

if [ $print = 1 ]; then
  echo "+ loop: bash $HERE/train.sh --recipe $recipe --seed $seed --resumable --resume-from auto  (rc 75 -> wait, rc 0 -> next)"
  [ $lora = 1 ] && echo "+ $PY $HERE/merge_lora.py $final"
  echo "+ bash $HERE/eval_released.sh --approach $approach --modes $([ $lora = 1 ] && echo receiver || echo rosetta) --datasets $datasets ${tag_args[*]} ${sharer_args[*]}"
  exit 0
fi

mkdir -p "$SCRATCH/logs" "$SCRATCH/c2c"
exec > >(tee -a "$LOG") 2>&1
trap 'case "$(awk "{print \$1}" "$STATE" 2>/dev/null)" in DONE|FAILED) ;; *) set_state FAILED ;; esac' EXIT

# live claims: prune holders that died without releasing
claimed() {
  [ -s "$PREEMPT" ] || return 1
  local live
  live=$(while read -r p; do kill -0 "$p" 2>/dev/null && echo "$p"; done < "$PREEMPT")
  if [ -z "$live" ]; then rm -f "$PREEMPT"; return 1; fi
  return 0
}
gpu_busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; }

note "CHAIN START preemptible recipe=$stem approach=$approach seed=$seed lora=$lora tag=${tag:-none} log=$LOG"
segment=0
while :; do
  if claimed || gpu_busy; then
    set_state PAUSED
    note "train-s$seed PAUSED ($(claimed && echo "claim $(tr '\n' ' ' < "$PREEMPT")" || echo "GPU in use"))"
    while claimed || gpu_busy; do sleep 120; done
    sleep 60  # let a just-finished job's launcher release cleanly before taking the card
    claimed && continue
  fi
  segment=$((segment + 1))
  set_state RUNNING
  note "train-s$seed START segment=$segment"
  setsid bash "$HERE/train.sh" --recipe "$recipe" --seed "$seed" --resumable --resume-from auto &
  pid=$! hung=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
    tl="$run_dir/train.log"
    [ -f "$tl" ] || continue
    age=$(( $(date +%s) - $(stat -c %Y "$tl") ))
    if [ "$age" -gt $((stale_min * 60)) ]; then
      echo "preemptible: train.log silent for ${age}s (> ${stale_min} min); killing pgid $pid"
      kill -TERM -- "-$pid" 2>/dev/null; sleep 30; kill -KILL -- "-$pid" 2>/dev/null
      hung=1
    fi
  done
  wait "$pid"; rc=$?
  if [ $hung = 1 ]; then note "train-s$seed HUNG"; note "FAILED train-s$seed"; set_state FAILED; exit 1; fi
  case "$rc" in
    0) note "train-s$seed OK segments=$segment"; break ;;
    75) note "train-s$seed PREEMPTED segment=$segment" ;;
    *) note "train-s$seed FAILED rc=$rc"; note "FAILED train-s$seed"; set_state FAILED; exit 1 ;;
  esac
done

set_state EVAL
stage() {
  local name=$1; shift
  note "$name START"
  "$@"; local rc=$?
  if [ "$rc" != 0 ]; then note "$name FAILED rc=$rc"; note "FAILED $name"; set_state FAILED; exit 1; fi
  note "$name OK"
}
if [ $lora = 1 ]; then
  stage "merge-s$seed" "$PY" "$HERE/merge_lora.py" "$final"
  stage "eval-s$seed" bash "$HERE/eval_released.sh" --approach "$approach" --modes receiver \
    --datasets "$datasets" --receiver "$final/merged-Qwen3-0.6B" --seed "$seed" "${tag_args[@]}"
else
  stage "eval-s$seed" bash "$HERE/eval_released.sh" --approach "$approach" --modes rosetta \
    --datasets "$datasets" --checkpoint "$final" --seed "$seed" "${tag_args[@]}" "${sharer_args[@]}"
fi
set_state DONE
note "DONE"
