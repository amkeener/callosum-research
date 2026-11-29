#!/usr/bin/env bash
# E1 (n-best whole candidates), pre-registered in experiments/tier4/README.md. Needs nbest_pre.sh to have passed.
# Retrained specialists, the selected T per N. First oracle routing at N = 2, 4, 8 (the hypotheses: c6 / c3argmax /
# c3soft, nbest-k1, nbest-{marginal,embed,text}-k{2,3} on confab, joint_test2, joint_test3, and the
# shuffled-alternatives controls, seeds 0 1 2, on confab), then the trained routers on confab (descriptive), then
# the analysis -> experiments/tier4/nbest.json. Resumable: finished preds are skipped, so a resubmit continues.
#   bash experiments/gpuq/nbest.sh [--print]     --print: the plan and an input check, no GPU
# NBEST_MAX_MIN (default 300): no new unit starts after that many minutes (E1's hard stop is 6 GPU-h with the
# precondition job).
# Exit: 0 ok, 1 a runner call failed, 2 usage, 3 an input is missing, 4 the precondition file is missing or
# failed (nothing ran), 5 the time budget was reached (resubmit to resume), 6 the analysis failed.
set -uo pipefail
PRINT=0
case "${1:-}" in
  "") ;;
  --print) PRINT=1 ;;
  *) echo "usage: $0 [--print]" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
O=$CALLOSUM_SCRATCH/tier4/compose_nbest
MAX_MIN=${NBEST_MAX_MIN:-300}
routers() { case "$1" in 8) echo "router-n8-tier4-s42 router-n8-tier4-s43 router-n8-tier4-s44" ;; *) echo "router-n$1-tier4-s42" ;; esac; }
# stage 1 = oracle (every file), stage 2 = trained routers (confab)
args() { if [ "$1" = 1 ]; then echo "--routers oracle"; else echo "--routers $(routers "$2") --files n$2_confab"; fi; }

for stage in 1 2; do
  for n in 2 4 8; do
    # shellcheck disable=SC2046
    plan=$(python3 scripts/dl385/_tier4_nbest.py --n "$n" $(args $stage $n) --device cuda:0 --out "$O" --print) || exit 2
    if [ "$PRINT" = 1 ]; then echo "$plan"; fi
    if grep -q MISSING <<<"$plan"; then echo "nbest: input missing for n=$n: $plan" >&2; exit 3; fi
  done
done
if [ "$PRINT" = 1 ]; then
  echo "first: python3 scripts/analysis/tier4_nbest.py check-pre   (exit 4 unless the precondition passed)"
  echo "then:  python3 scripts/analysis/tier4_nbest.py main --dir $O/preds   (time budget $MAX_MIN min)"
  exit 0
fi
python3 scripts/analysis/tier4_nbest.py check-pre || { echo "nbest: the precondition has not passed" >&2; exit 4; }

for stage in 1 2; do
  for n in 2 4 8; do
    left=$(( MAX_MIN - SECONDS / 60 ))
    if [ "$left" -le 0 ]; then rc=5; break 2; fi
    # shellcheck disable=SC2046
    nice -n 10 python3 scripts/dl385/_tier4_nbest.py --n "$n" $(args $stage $n) --device cuda:0 --out "$O" \
      --max-min "$left"
    rc=$?
    if [ "$rc" = 5 ]; then break 2; fi
    if [ "$rc" != 0 ]; then exit 1; fi
  done
done
if [ "${rc:-0}" = 5 ]; then
  echo "nbest: time budget of $MAX_MIN min reached; resubmit to resume" >&2
  nice -n 10 python3 scripts/analysis/tier4_nbest.py main --dir "$O/preds" || true   # what is complete so far
  exit 5
fi
nice -n 10 python3 scripts/analysis/tier4_nbest.py main --dir "$O/preds" || exit 6
echo "NBEST DONE"
