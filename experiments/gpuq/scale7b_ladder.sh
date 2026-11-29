#!/usr/bin/env bash
# Reader-size ladder on the 7B scale check's data (exploratory; experiments/scale7b/README.md "Reader-size ladder").
# One pair per call: tokenizer check, cal (1,000 rows, the full T x K grid), select-t and the P-gates (reported,
# never closing test here), test on data seeds 0, 1, 2 at (T*, K*), then the 2x2 per seed and the reading.
#   scale7b_ladder.sh r06|r17|r4|s06 [--print]
# r06 / r17 / r4 use P1's writer: its records are reused through a link writer/<name> -> writer/p1 (the writer's
# pass does not depend on the reader). One lane: writer then reader on cuda:0.
# Exit: 0 ok, 2 usage, 3 input missing, 5 prompts not frozen, 6 tokenizers differ, 7 a stage failed.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
DRY=""; NAME=""
for x in "$@"; do case "$x" in --print) DRY=1 ;; r06|r17|r4|s06) NAME=$x ;; *) echo "usage: scale7b_ladder.sh r06|r17|r4|s06 [--print]" >&2; exit 2 ;; esac; done
[ -n "$NAME" ] || { echo "usage: scale7b_ladder.sh r06|r17|r4|s06 [--print]" >&2; exit 2; }
PAIR=configs/scale7b/$NAME.yaml; S=$CALLOSUM_SCRATCH/scale7b; D=scripts/dl385; O=$S/preds/$NAME
stage() { echo "+ $*"; nice -n 10 "$@" ${DRY:+--print}; }
cpu() { echo "+ $*"; [ -n "$DRY" ] || nice -n 10 "$@"; }
code() { c=$1; case $c in 0) ;; 3|5) exit "$c" ;; *) exit 7 ;; esac; }
if [ "$NAME" != s06 ] && [ -z "$DRY" ] && [ ! -e "$S/writer/$NAME" ]; then
  [ -f "$S/writer/p1/test-s2-p10.done.json" ] || { echo "ladder: P1's writer records are missing" >&2; exit 3; }
  ln -s p1 "$S/writer/$NAME"
fi
cpu python3 $D/_scale7b_run.py tokcheck --pair $PAIR --json $S/probe/tokcheck-$NAME.json >/dev/null || exit 6
stage python3 $D/_scale7b_run.py stage --pair $PAIR --split cal --limit 16 --writer-device cuda:0 --reader-device cuda:0; code $?
stage python3 $D/_scale7b_run.py stage --pair $PAIR --split cal --writer-device cuda:0 --reader-device cuda:0; code $?
cpu python3 $D/_scale7b_risk_coverage.py select-t --dir $O/cal-s0-p10 --out $O/select.json || exit 3
cpu python3 $D/_scale7b_risk_coverage.py gates --dir $O/cal-s0-p10 --writer $S/writer/$NAME/cal-s0-p10 \
  --select $O/select.json --out $O/gates.json || echo "ladder: a P-gate failed on cal (reported; test still runs)"
[ -n "$DRY" ] || [ -f "$O/gates.json" ] || exit 3
stage python3 $D/_scale7b_run.py stage --pair $PAIR --split test --seeds 0 1 2 --tk-from $O/select.json \
  --writer-device cuda:0 --reader-device cuda:0; code $?
for s in 0 1 2; do
  cpu python3 $D/_scale7b_risk_coverage.py curves --dir $O/test-s$s-p10 --select $O/select.json --gates $O/gates.json \
    --json $O/curves-test-s$s.json || exit 3
done
cpu python3 $D/_scale7b_risk_coverage.py decide --p1 $O/curves-test-s0.json $O/curves-test-s1.json \
  $O/curves-test-s2.json --gates $O/gates.json --json $O/reading-$NAME.json || true
echo "SCALE7B LADDER $NAME DONE"
