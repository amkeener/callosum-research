#!/usr/bin/env bash
# 7B scale check, plan steps 10 and 11 for one pair (default p1): the calibration split, then the preconditions.
#   1. cal (1,000 rows, data seed 0; a 16-row preflight first): the writer's passes (plain, wu, closed), then the
#      reader with every arm and the full T x K grid for soft and shuffled-soft.
#   2. CPU: select-t (T*, K* by the AURC of soft gated on the reader's margin; the accuracy-chosen point beside
#      it), then P-a .. P-f, the text bar and the closed-book landmarks -> select.json, gates.json.
#   scale7b_cal.sh [p1|p2] [--print]
# One lane: writer then reader on cuda:0. Two lanes: writer on cuda:0, reader on cuda:1 (it follows the writer).
# SCALE7B_T="4 6" adds grid temperatures on cal (eval only) when T* came out at the top of the grid.
# Refuses to run until the prompts are frozen (`_scale7b_run.py freeze`, plan step 9).
# Exit: 0 ok (test may be queued), 3 input missing, 4 VOID: a precondition P-a .. P-e failed, test stays closed,
# 5 prompts not frozen, 7 a stage failed, 9 T* is at the top of the grid: extend it on cal before test.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
DRY=""; NAME=p1
for x in "$@"; do case "$x" in --print) DRY=1 ;; p1|p2) NAME=$x ;; *) echo "usage: scale7b_cal.sh [p1|p2] [--print]" >&2; exit 2 ;; esac; done
PAIR=configs/scale7b/$NAME.yaml; S=$CALLOSUM_SCRATCH/scale7b; D=scripts/dl385; O=$S/preds/$NAME
stage() { echo "+ $*"; nice -n 10 "$@" ${DRY:+--print}; }
cpu() { echo "+ $*"; [ -n "$DRY" ] || nice -n 10 "$@"; }
R=cuda:0   # two visible cards (or SCALE7B_LANES=2, which also shapes --print): the reader takes cuda:1
if [ "${SCALE7B_LANES:-}" = 2 ]; then R=cuda:1
elif [ -z "$DRY" ] && [ -z "${SCALE7B_LANES:-}" ] && [ "$(python3 -c 'import torch; print(torch.cuda.device_count())')" -ge 2 ]; then R=cuda:1; fi
# shellcheck disable=SC2086
T=${SCALE7B_T:+--T $SCALE7B_T}

code() { c=$1; case $c in 0) ;; 3|5) exit "$c" ;; *) exit 7 ;; esac; }
stage python3 $D/_scale7b_run.py stage --pair $PAIR --split cal --limit 16 --writer-device cuda:0 --reader-device cuda:0; code $?
# shellcheck disable=SC2086
stage python3 $D/_scale7b_run.py stage --pair $PAIR --split cal --writer-device cuda:0 --reader-device $R $T; code $?

cpu python3 $D/_scale7b_risk_coverage.py select-t --dir $O/cal-s0-p10 --out $O/select.json || exit 3
cpu python3 $D/_scale7b_risk_coverage.py gates --dir $O/cal-s0-p10 --writer $S/writer/$NAME/cal-s0-p10 \
  --select $O/select.json --out $O/gates.json || exit $?
if [ -z "$DRY" ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('$O/select.json'))['at_grid_top'] else 1)"; then
  echo "T* is at the top of the T grid: rerun with SCALE7B_T set to higher temperatures before test" >&2; exit 9
fi
echo "SCALE7B CAL $NAME DONE"
