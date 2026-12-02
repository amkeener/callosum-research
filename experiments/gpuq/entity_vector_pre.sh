#!/usr/bin/env bash
# E2 (one vector per entity) precondition, pre-registered in experiments/tier2/README.md ("Entity vector (E2)"):
# A2's single-pass states on joint_train and joint_val_key (frozen A2 / B2 / C3-soft from the freeze, eval only),
# per fit seed 0 1 2 the ridge maps and the identity probe, then the precondition (probe accuracy on held-out
# people >= 0.90 on every seed) -> experiments/tier2/entity_vector/pre.json. Resumable (finished states and fits
# are kept).
#   bash experiments/gpuq/entity_vector_pre.sh [--print]     --print: the plan and an input check, no GPU
# Submit (never --preempt):
#   gpuq submit --lane 0 --project callosum --class normal --nice 10 --est-min 30 --name entvec-pre \
#       --cwd ~/callosum -- bash experiments/gpuq/entity_vector_pre.sh
# Exit: 0 the precondition holds, 1 the runner failed, 2 usage, 3 an input is missing, 4 the precondition fails
# (E2 is void: do not submit entity_vector.sh), 6 the analysis failed.
set -uo pipefail
PRINT=0
case "${1:-}" in
  "") ;;
  --print) PRINT=1 ;;
  *) echo "usage: $0 [--print]" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
O=$CALLOSUM_SCRATCH/tier2/entity_vector
plan=$(python3 scripts/dl385/_tier2_entity_vector.py --mode pre --device cuda:0 --out "$O" --print) || exit 2
if [ "$PRINT" = 1 ]; then echo "$plan"; fi
if grep -q MISSING <<<"$plan"; then echo "entity_vector_pre: input missing: $plan" >&2; exit 3; fi
if [ "$PRINT" = 1 ]; then
  echo "then: python3 scripts/analysis/tier2_entity_vector.py pre --dir $O   (exit 4 when the precondition fails)"
  exit 0
fi
nice -n 10 python3 scripts/dl385/_tier2_entity_vector.py --mode pre --device cuda:0 --out "$O" || exit 1
nice -n 10 python3 scripts/analysis/tier2_entity_vector.py pre --dir "$O"
case $? in
  0) echo "ENTITY-VECTOR-PRE HOLDS" ;;
  4) echo "ENTITY-VECTOR-PRE FAILS (E2 void)"; exit 4 ;;
  *) exit 6 ;;
esac
