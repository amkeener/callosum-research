#!/usr/bin/env bash
# Two-way inhibition, plan step 6: T, (k, tau) per gate and lam on the selection split (joint_val_key + the first
# 1,000 rows of dis_train), then the Part P gates on its selection split; frozen in
# experiments/tier2/inhibition/select.json. Eval only, fp16. The selection rules are fixed in
# scripts/dl385/_tier2_inhibit.py and the pre-registration; nothing here reads a test row.
#   inhibit_select.sh [--print]
# Refuses to run unless inhibit_landmarks.sh left qgates.json with Part R open. Part P is selected only when Q-d
# held. COMMIT experiments/tier2/inhibition/select.json (and qgates.json) before queueing inhibit_test.sh: the
# test job refuses an uncommitted selection.
# One lane, cuda:0; the queue sets CUDA_VISIBLE_DEVICES. About 30 min.
# Exit: 0 ok, 2 usage, 3 input missing (qgates.json included), 4 PART R VOID per qgates.json (nothing is selected),
# 7 a stage failed, 8 the pre-registration is not committed.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
DRY=""
for x in "$@"; do case "$x" in --print) DRY=1 ;; *) echo "usage: inhibit_select.sh [--print]" >&2; exit 2 ;; esac; done
O=$CALLOSUM_SCRATCH/tier2/inhibition; E=experiments/tier2/inhibition; README=experiments/tier2/README.md
SELECT=$E/select.json
I="python3 scripts/dl385/_tier2_inhibit.py --device cuda:0 --out $O --select $SELECT"
stage() { echo "+ $*"; nice -n 10 "$@" ${DRY:+--print}; }
code() { case $1 in 0) ;; 3) exit 3 ;; *) exit 7 ;; esac; }
gate() { python3 -c "import json,sys; q=json.load(open('$O/qgates.json')); sys.exit(0 if $1 else 1)"; }

if grep -q "^## Two-way inhibition: pre-registration" $README && git diff --quiet HEAD -- $README; then
  echo "pre-registration: committed"
else
  echo "pre-registration: NOT committed ($README)" >&2; [ -n "$DRY" ] || exit 8
fi
PEER=1
if [ -z "$DRY" ]; then
  [ -f "$O/qgates.json" ] || { echo "missing $O/qgates.json: run inhibit_landmarks.sh first" >&2; exit 3; }
  gate "q['exit'] in (0, 5)" || { echo "PART R VOID or landmarks not reproduced (qgates exit != 0, 5): nothing selected" >&2; exit 4; }
  gate "q.get('Q-d', {}).get('ok')" || { PEER=""; echo "Q-d failed: Part P is void, its gates are not selected"; }
fi
mkdir -p $E
# shellcheck disable=SC2086
stage $I --stage select --files joint_val_key dis_train:1000; code $?
if [ -n "$PEER" ]; then
  # shellcheck disable=SC2086
  stage $I --stage peer-select --files a_id_test_fresh:1000 joint_val_key@literal; code $?
fi
echo "INHIBIT SELECT DONE${DRY:+ (dry run)}: commit $SELECT and $E/qgates.json before queueing inhibit_test.sh"
