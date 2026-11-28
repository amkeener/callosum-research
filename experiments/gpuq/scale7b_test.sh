#!/usr/bin/env bash
# 7B scale check, plan steps 12 and 14 for the primary pair: the test split on data seeds 0, 1, 2.
#   0. opens only if cal passed: preds/p1/gates.json exists with void = false, and T* is not at the grid's top.
#   1. test (3,000 rows per seed; a 16-row preflight first): writer passes, then the reader with shuftext,
#      shufsoft, text, textwu, argmax, soft at (T*, K*) and at the accuracy-chosen point, c6o, c2, c1ctx, cb,
#      and the exploratory T sweep at K* (never used for selection).
#   2. CPU, per seed: the 2x2 under both scorings with clustered paired intervals (the shuffled arms are printed
#      first), then the reading under the pre-registered rule -> curves-test-s<seed>.json, reading-p1.json.
#   scale7b_test.sh [--print]
# Two lanes (recommended): writer on cuda:0, reader on cuda:1, the reader following seed by seed. One lane works
# (writer then reader per seed on cuda:0) at about twice the wall time. A killed job resumes per batch.
# Cut order (only if the measured budget needs it): SCALE7B_NO_SWEEP=1 drops the exploratory sweep;
# SCALE7B_TEST_LIMIT=2000 runs the first 2,000 rows of each seed (results under $S/limit2000/).
# Exit: 0 ok, 3 input missing, 4 cal was void (or gates.json is missing): test stays closed, 5 prompts not
# frozen, 7 a stage failed, 9 T* at the top of the grid.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
DRY=""; [ "${1:-}" = "--print" ] && DRY=1
PAIR=configs/scale7b/p1.yaml; S=$CALLOSUM_SCRATCH/scale7b; D=scripts/dl385; O=$S/preds/p1
stage() { echo "+ $*"; nice -n 10 "$@" ${DRY:+--print}; }
cpu() { echo "+ $*"; [ -n "$DRY" ] || nice -n 10 "$@"; }
if [ -z "$DRY" ]; then
  python3 - "$O" <<'PY' || exit $?
import json, sys
from pathlib import Path
o = Path(sys.argv[1])
if not (o / "gates.json").is_file() or not (o / "select.json").is_file():
    print("test: no gates.json / select.json: run scale7b_cal.sh first", file=sys.stderr); sys.exit(4)
if json.loads((o / "gates.json").read_text())["void"]:
    print("test: cal was void; test stays closed", file=sys.stderr); sys.exit(4)
if json.loads((o / "select.json").read_text())["at_grid_top"]:
    print("test: T* is at the top of the grid; extend it on cal first", file=sys.stderr); sys.exit(9)
PY
fi
R=cuda:0   # two visible cards (or SCALE7B_LANES=2, which also shapes --print): the reader takes cuda:1
if [ "${SCALE7B_LANES:-}" = 2 ]; then R=cuda:1
elif [ -z "$DRY" ] && [ -z "${SCALE7B_LANES:-}" ] && [ "$(python3 -c 'import torch; print(torch.cuda.device_count())')" -ge 2 ]; then R=cuda:1; fi
SWEEP=--sweep; [ -n "${SCALE7B_NO_SWEEP:-}" ] && SWEEP=""
LIM=""; PO=$O
if [ -n "${SCALE7B_TEST_LIMIT:-}" ]; then LIM="--limit $SCALE7B_TEST_LIMIT"; PO=$S/limit$SCALE7B_TEST_LIMIT/preds/p1; fi

code() { c=$1; case $c in 0) ;; 3|5) exit "$c" ;; *) exit 7 ;; esac; }
stage python3 $D/_scale7b_run.py stage --pair $PAIR --split test --seeds 0 --limit 16 --tk-from $O/select.json \
  --writer-device cuda:0 --reader-device cuda:0; code $?
# shellcheck disable=SC2086
stage python3 $D/_scale7b_run.py stage --pair $PAIR --split test --seeds 0 1 2 --tk-from $O/select.json $SWEEP $LIM \
  --writer-device cuda:0 --reader-device $R; code $?

for s in 0 1 2; do
  cpu python3 $D/_scale7b_risk_coverage.py curves --dir $PO/test-s$s-p10 --select $O/select.json --gates $O/gates.json \
    --json $PO/curves-test-s$s.json || exit 3
done
cpu python3 $D/_scale7b_risk_coverage.py decide --p1 $PO/curves-test-s0.json $PO/curves-test-s1.json \
  $PO/curves-test-s2.json --gates $O/gates.json --json $PO/reading-p1.json || exit 3
echo "SCALE7B TEST P1 DONE"
