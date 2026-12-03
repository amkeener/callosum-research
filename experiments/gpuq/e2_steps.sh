#!/usr/bin/env bash
# E2 diagnostics, D4's state collection (plan-adw-e2-diagnostics; pre-registration: experiments/tier2/README.md,
# "E2 diagnostics (descriptive)"). Eval only, A2 from the freeze (fp16 on the card, never bf16): teacher-forced on the
# true bridge name, the final-norm state after 0..3 name tokens and the residual entering layers 7 / 14 / 21 at step
# 0, on joint_train and joint_val_key -> $CALLOSUM_SCRATCH/tier2/entity_vector_diag/states/ (a new directory; run 2's
# cache is read only). Step 0 must match run 2's cached state on every row (exit 7 otherwise). The analysis is CPU
# work and runs after the job, outside the queue (the command is printed by --print).
#   bash experiments/gpuq/e2_steps.sh [--print]     --print: the plan and an input check, no GPU
# Submit (never --preempt):
#   gpuq submit --lane 0 --project callosum --class normal --nice 10 --est-min 15 --name e2steps \
#       --cwd ~/callosum -- bash experiments/gpuq/e2_steps.sh
# Budget 0.15 GPU-h, hard stop 0.5 (the 30 min timeout below).
# Exit: 0 ok, 1 the collector failed, 2 usage, 3 an input is missing, 7 the step-0 check failed, 124 the hard stop.
set -uo pipefail
PRINT=0
case "${1:-}" in
  "") ;;
  --print) PRINT=1 ;;
  *) echo "usage: $0 [--print]" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
O=$CALLOSUM_SCRATCH/tier2/entity_vector_diag/states
plan=$(python3 scripts/dl385/_tier2_e2_steps.py --device cuda:0 --out "$O" --print) || exit 2
if [ "$PRINT" = 1 ]; then echo "$plan"; fi
if grep -q MISSING <<<"$plan"; then echo "e2_steps: input missing: $plan" >&2; exit 3; fi
if [ "$PRINT" = 1 ]; then
  echo "then (dl385 CPU, outside the queue): CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 15 \\"
  echo "  python3 scripts/analysis/tier2_e2_diag.py steps --diag-states $O"
  exit 0
fi
timeout 30m nice -n 10 python3 scripts/dl385/_tier2_e2_steps.py --device cuda:0 --out "$O"
rc=$?
case $rc in
  0) echo "E2-STEPS DONE" ;;
  7) echo "E2-STEPS STEP-0 CHECK FAILED"; exit 7 ;;
  124) echo "E2-STEPS HARD STOP (30 min)"; exit 124 ;;
  3) exit 3 ;;
  *) exit 1 ;;
esac
