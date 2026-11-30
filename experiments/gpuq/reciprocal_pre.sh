#!/usr/bin/env bash
# Reciprocal handoff (A to B to A) preconditions, pre-registered in experiments/tier4/README.md: on the 3-hop rows
# of n2_joint_val, both specialist sets (retrained = primary, original = replication), oracle routing: the
# reference arms and the integrity unit (soft-soft = c3soft, argmax-argmax = c3argmax, text-text = c6,
# oracle = c6o, none = c2, row for row), then alone-b, forward-only and return-only, then P-a, P-b, P-c
# -> experiments/tier4/reciprocal_pre.json. Resumable (finished preds are skipped).
#   bash experiments/gpuq/reciprocal_pre.sh [--print]     --print: the plan and an input check, no GPU
# Exit: 0 the preconditions hold, 1 a runner call failed, 2 usage, 3 an input is missing, 4 the primary set's
# preconditions fail (the experiment is void: do not submit reciprocal.sh), 6 the analysis failed, 7 the
# integrity unit failed (an identity arm does not reproduce its reference).
set -uo pipefail
PRINT=0
case "${1:-}" in
  "") ;;
  --print) PRINT=1 ;;
  *) echo "usage: $0 [--print]" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
O=$CALLOSUM_SCRATCH/tier4/compose_recip
for s in retrained original; do
  plan=$(python3 scripts/dl385/_tier4_reciprocal.py --set "$s" --mode pre --device cuda:0 --out "$O" --print) || exit 2
  if [ "$PRINT" = 1 ]; then echo "$plan"; fi
  if grep -q MISSING <<<"$plan"; then echo "reciprocal_pre: input missing for set=$s: $plan" >&2; exit 3; fi
done
if [ "$PRINT" = 1 ]; then
  echo "then: python3 scripts/analysis/tier4_reciprocal.py pre --dir $O   (exit 4 when the preconditions fail, 7 integrity)"
  exit 0
fi
for s in retrained original; do
  nice -n 10 python3 scripts/dl385/_tier4_reciprocal.py --set "$s" --mode pre --device cuda:0 --out "$O"
  case $? in
    0) ;;
    7) echo "RECIPROCAL-PRE INTEGRITY UNIT FAILED (set $s)" >&2; exit 7 ;;
    *) exit 1 ;;
  esac
done
nice -n 10 python3 scripts/analysis/tier4_reciprocal.py pre --dir "$O"
case $? in
  0) echo "RECIPROCAL-PRE HOLDS" ;;
  4) echo "RECIPROCAL-PRE FAILS (void)"; exit 4 ;;
  7) echo "RECIPROCAL-PRE INTEGRITY UNIT FAILED" >&2; exit 7 ;;
  *) exit 6 ;;
esac
