#!/usr/bin/env bash
# Reciprocal handoff (A to B to A), pre-registered in experiments/tier4/README.md. Needs reciprocal_pre.sh to have
# passed. n2_joint_test3 (624 three-hop chains), oracle routing, both specialist sets (retrained = primary at
# T = 1.5, original = replication at T = 2): the reference arms and the integrity unit against the frozen
# predictions first, then every arm (alone-b, forward-only, return-only, soft-text, text-soft, shuffle-1 /
# shuffle-2 / shuffle-both at seeds 0 1 2), then the analysis -> experiments/tier4/reciprocal.json. Resumable:
# finished preds are skipped, so a resubmit continues.
#   bash experiments/gpuq/reciprocal.sh [--print]     --print: the plan and an input check, no GPU
# RECIP_MAX_MIN (default 90): no new unit starts after that many minutes (the plan's hard stop is 2 GPU-h with the
# precondition job).
# Exit: 0 ok, 1 a runner call failed, 2 usage, 3 an input is missing, 4 the precondition file is missing or
# failed (nothing ran), 5 the time budget was reached (resubmit to resume), 6 the analysis failed, 7 the integrity
# unit failed (an identity arm does not reproduce the frozen predictions; no other arm ran for that set).
set -uo pipefail
PRINT=0
case "${1:-}" in
  "") ;;
  --print) PRINT=1 ;;
  *) echo "usage: $0 [--print]" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
O=$CALLOSUM_SCRATCH/tier4/compose_recip
MAX_MIN=${RECIP_MAX_MIN:-90}
for s in retrained original; do
  plan=$(python3 scripts/dl385/_tier4_reciprocal.py --set "$s" --mode main --device cuda:0 --out "$O" --print) || exit 2
  if [ "$PRINT" = 1 ]; then echo "$plan"; fi
  if grep -q MISSING <<<"$plan"; then echo "reciprocal: input missing for set=$s: $plan" >&2; exit 3; fi
done
if [ "$PRINT" = 1 ]; then
  echo "first: python3 scripts/analysis/tier4_reciprocal.py check-pre   (exit 4 unless the preconditions passed)"
  echo "then:  python3 scripts/analysis/tier4_reciprocal.py main --dir $O   (time budget $MAX_MIN min)"
  exit 0
fi
python3 scripts/analysis/tier4_reciprocal.py check-pre || { echo "reciprocal: the preconditions have not passed" >&2; exit 4; }

rc=0
for s in retrained original; do
  left=$(( MAX_MIN - SECONDS / 60 ))
  if [ "$left" -le 0 ]; then rc=5; break; fi
  nice -n 10 python3 scripts/dl385/_tier4_reciprocal.py --set "$s" --mode main --device cuda:0 --out "$O" \
    --max-min "$left"
  rc=$?
  case $rc in
    0) ;;
    5) break ;;
    7) echo "RECIPROCAL INTEGRITY UNIT FAILED (set $s)" >&2; exit 7 ;;
    *) exit 1 ;;
  esac
done
if [ "$rc" = 5 ]; then
  echo "reciprocal: time budget of $MAX_MIN min reached; resubmit to resume" >&2
  exit 5
fi
nice -n 10 python3 scripts/analysis/tier4_reciprocal.py main --dir "$O"
case $? in
  0) echo "RECIPROCAL DONE" ;;
  7) echo "RECIPROCAL INTEGRITY UNIT FAILED" >&2; exit 7 ;;
  *) exit 6 ;;
esac
