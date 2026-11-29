#!/usr/bin/env bash
# Two-way inhibition, plan step 7: every arm on the test splits with the frozen selection, the three derangement
# seeds, the text bar, Part P, then the analysis and the reading. Eval only, fp16.
#   1. Part R: R0, R-hide, R1, R2, R3, R3-signed, R-shuf (seeds 0 1 2), R-pick, R-hard, R-oracle, R3-emb on
#      joint_fresh_key, dis_fresh_matched, dis_fresh_mismatched, confab_fresh
#   2. text (C6 = c6s, with B2's margin) on the same splits
#   3. Part P (only when Q-d held and its gates were selected): P0, P-self, P2, P-wta, P-shuf (seeds 0 1 2),
#      P-oracle, each alone on a_id_test, b_id_test, confab_test
#   4. CPU: J, the person-clustered paired intervals, HI-1 .. HI-5, HP-1, HP-2 and the reading ->
#      experiments/tier2/inhibition/summary.json
#   inhibit_test.sh [--print]
# INHIBIT_SKIP_MISMATCHED=1 drops dis_fresh_mismatched (the plan's last cut); INHIBIT_ARMS="..." restricts the
# Part R arms (the plan's second cut: leave out R3-signed).
# One lane, cuda:0; the queue sets CUDA_VISIBLE_DEVICES. About 60 min.
# Exit: 0 ok (the reading is printed and in summary.json), 2 usage, 3 input missing, 4 PART R VOID per qgates.json
# (the test stays closed), 5 select.json missing or not committed, 7 a stage failed, 8 the pre-registration is not
# committed.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
DRY=""
for x in "$@"; do case "$x" in --print) DRY=1 ;; *) echo "usage: inhibit_test.sh [--print]" >&2; exit 2 ;; esac; done
O=$CALLOSUM_SCRATCH/tier2/inhibition; E=experiments/tier2/inhibition; README=experiments/tier2/README.md
SELECT=$E/select.json
I="python3 scripts/dl385/_tier2_inhibit.py --device cuda:0 --out $O --select $SELECT"
stage() { echo "+ $*"; nice -n 10 "$@" ${DRY:+--print}; }
cpu() { echo "+ $*"; [ -n "$DRY" ] || OMP_NUM_THREADS=4 nice -n 15 "$@"; }
code() { case $1 in 0) ;; 3) exit 3 ;; 5) exit 5 ;; *) exit 7 ;; esac; }
gate() { python3 -c "import json,sys; q=json.load(open('$O/qgates.json')); s=json.load(open('$SELECT')); sys.exit(0 if $1 else 1)"; }

if grep -q "^## Two-way inhibition: pre-registration" $README && git diff --quiet HEAD -- $README; then
  echo "pre-registration: committed"
else
  echo "pre-registration: NOT committed ($README)" >&2; [ -n "$DRY" ] || exit 8
fi
PEER=1
if [ -z "$DRY" ]; then
  [ -f "$O/qgates.json" ] || { echo "missing $O/qgates.json: run inhibit_landmarks.sh first" >&2; exit 3; }
  if ! git ls-files --error-unmatch $SELECT >/dev/null 2>&1 || ! git diff --quiet HEAD -- $SELECT; then
    echo "$SELECT is missing or not committed: the selection is frozen by a commit before the test" >&2; exit 5
  fi
  gate "q['exit'] in (0, 5)" || { echo "PART R VOID per qgates.json: the test stays closed" >&2; exit 4; }
  gate "q.get('Q-d', {}).get('ok') and s.get('peer')" || { PEER=""; echo "Part P is void or unselected: not run"; }
fi
FILES="joint_fresh_key dis_fresh_matched dis_fresh_mismatched confab_fresh"
[ -n "${INHIBIT_SKIP_MISMATCHED:-}" ] && FILES="joint_fresh_key dis_fresh_matched confab_fresh"
# shellcheck disable=SC2086
stage $I --stage arms --files $FILES ${INHIBIT_ARMS:+--arms $INHIBIT_ARMS}; code $?
# shellcheck disable=SC2086
stage $I --stage text --files $FILES; code $?
if [ -n "$PEER" ]; then
  # shellcheck disable=SC2086
  stage $I --stage peer-arms --files a_id_test b_id_test confab_test; code $?
fi
cpu python3 scripts/analysis/tier2_inhibition.py report --dir "$O" --qgates "$O/qgates.json" --select $SELECT \
  --out $E/summary.json || exit 3
echo "INHIBIT TEST DONE${DRY:+ (dry run)}: $E/summary.json"
