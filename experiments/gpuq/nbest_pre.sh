#!/usr/bin/env bash
# E1 (n-best whole candidates) precondition, pre-registered in experiments/tier4/README.md: beam candidates at the
# last handoff on the validation splits (n{N}_conf_val, n{N}_joint_val; N = 2, 4, 8; retrained specialists, oracle
# routing), then the precondition itself (the true bridge is among candidates 2..3 on >= 0.03 of the rows whose
# candidate 1 is wrong) -> experiments/tier4/nbest_pre.json. Resumable (finished preds are skipped).
#   bash experiments/gpuq/nbest_pre.sh [--print]     --print: the plan and an input check, no GPU
# Exit: 0 the precondition holds, 1 a runner call failed, 2 usage, 3 an input is missing, 4 the precondition
# fails (E1 is void: do not submit nbest.sh), 6 the analysis failed.
set -uo pipefail
PRINT=0
case "${1:-}" in
  "") ;;
  --print) PRINT=1 ;;
  *) echo "usage: $0 [--print]" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
O=$CALLOSUM_SCRATCH/tier4/compose_nbest
for n in 2 4 8; do
  plan=$(python3 scripts/dl385/_tier4_nbest.py --n "$n" --mode pre --device cuda:0 --out "$O" --print) || exit 2
  if [ "$PRINT" = 1 ]; then echo "$plan"; fi
  if grep -q MISSING <<<"$plan"; then echo "nbest_pre: input missing for n=$n: $plan" >&2; exit 3; fi
done
if [ "$PRINT" = 1 ]; then
  echo "then: python3 scripts/analysis/tier4_nbest.py pre --dir $O/preds   (exit 4 when the precondition fails)"
  exit 0
fi
for n in 2 4 8; do
  nice -n 10 python3 scripts/dl385/_tier4_nbest.py --n "$n" --mode pre --device cuda:0 --out "$O" || exit 1
done
nice -n 10 python3 scripts/analysis/tier4_nbest.py pre --dir "$O/preds"
case $? in
  0) echo "NBEST-PRE HOLDS" ;;
  4) echo "NBEST-PRE FAILS (E1 void)"; exit 4 ;;
  *) exit 6 ;;
esac
