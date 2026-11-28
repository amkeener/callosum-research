#!/usr/bin/env bash
# 7B scale check, plan step 13: the replication pair P2 (Qwen2.5-7B-Instruct in both roles), one data seed.
#   0. opens only if P1's cal passed (preds/p1/gates.json, void = false).
#   1. P2's own cal -> its own (T*, K*) and gates (scale7b_cal.sh p2; its exit codes pass through).
#   2. test, data seed 0 (3,000 rows; a 16-row preflight first), the same arms as P1's test without the sweep.
#   3. CPU: curves for P2, then the reading again with P2 beside P1 when P1's three seeds are in
#      (P2 cannot upgrade a reading; an opposite sign off zero downgrades it to "unchanged").
#   scale7b_p2.sh [--print]
# Two lanes (recommended): writer on cuda:0, reader on cuda:1. One lane works at about twice the wall time.
# SCALE7B_P2_TEST_LIMIT=2000 is the cut order's second step.
# Exit: 0 ok, 3 input missing, 4 P1's or P2's cal was void, 5 prompts not frozen, 7 a stage failed, 9 T* at the
# top of P2's grid.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
DRY=""; [ "${1:-}" = "--print" ] && DRY=1
PAIR=configs/scale7b/p2.yaml; S=$CALLOSUM_SCRATCH/scale7b; D=scripts/dl385; O=$S/preds/p2; O1=$S/preds/p1
stage() { echo "+ $*"; nice -n 10 "$@" ${DRY:+--print}; }
cpu() { echo "+ $*"; [ -n "$DRY" ] || nice -n 10 "$@"; }
if [ -z "$DRY" ]; then
  python3 -c "import json,sys; sys.exit(4 if json.load(open('$O1/gates.json'))['void'] else 0)" \
    || { echo "p2: P1's cal is missing or void" >&2; exit 4; }
fi
bash experiments/gpuq/scale7b_cal.sh p2 ${DRY:+--print} || exit $?
R=cuda:0   # two visible cards (or SCALE7B_LANES=2, which also shapes --print): the reader takes cuda:1
if [ "${SCALE7B_LANES:-}" = 2 ]; then R=cuda:1
elif [ -z "$DRY" ] && [ -z "${SCALE7B_LANES:-}" ] && [ "$(python3 -c 'import torch; print(torch.cuda.device_count())')" -ge 2 ]; then R=cuda:1; fi
LIM=""; PO=$O
if [ -n "${SCALE7B_P2_TEST_LIMIT:-}" ]; then LIM="--limit $SCALE7B_P2_TEST_LIMIT"; PO=$S/limit$SCALE7B_P2_TEST_LIMIT/preds/p2; fi

code() { c=$1; case $c in 0) ;; 3|5) exit "$c" ;; *) exit 7 ;; esac; }
stage python3 $D/_scale7b_run.py stage --pair $PAIR --split test --seeds 0 --limit 16 --tk-from $O/select.json \
  --writer-device cuda:0 --reader-device cuda:0; code $?
# shellcheck disable=SC2086
stage python3 $D/_scale7b_run.py stage --pair $PAIR --split test --seeds 0 --tk-from $O/select.json $LIM \
  --writer-device cuda:0 --reader-device $R; code $?

cpu python3 $D/_scale7b_risk_coverage.py curves --dir $PO/test-s0-p10 --select $O/select.json --gates $O/gates.json \
  --json $PO/curves-test-s0.json || exit 3
if [ -n "$DRY" ] || [ -f "$O1/curves-test-s2.json" ]; then
  cpu python3 $D/_scale7b_risk_coverage.py decide --p1 $O1/curves-test-s0.json $O1/curves-test-s1.json \
    $O1/curves-test-s2.json --p2 $PO/curves-test-s0.json --gates $O1/gates.json --json $O1/reading.json || exit 3
fi
echo "SCALE7B P2 DONE"
