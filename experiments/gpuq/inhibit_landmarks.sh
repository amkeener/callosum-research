#!/usr/bin/env bash
# Two-way inhibition, plan step 5 (plan-adw-two-way-inhibition; pre-registration: experiments/tier2/README.md
# "Two-way inhibition"). The landmarks on the selection split and the preconditions; eval only, fp16, A2 / B2 from
# the freeze.
#   1. R0 (= the frozen C3-soft, T 0.5) and R-hide on joint_val_key + the first 1,000 rows of dis_train
#   2. R0 alone (write pass only) on joint_fresh_key / dis_fresh_matched / dis_fresh_mismatched: the integration
#      check against the frozen C3-soft landmarks 0.944 / 0.621 / 0.662 (within 0.01)
#   3. text (C6 = c6s) and each part alone on the selection split
#   4. each part alone on the Part P selection split (the confidences c_i, for Q-d)
#   5. CPU: Q-a .. Q-e and the landmark check -> $CALLOSUM_SCRATCH/tier2/inhibition/qgates.json and
#      experiments/tier2/inhibition/qgates.json
#   inhibit_landmarks.sh [--print]
# One lane, cuda:0 (the queue sets CUDA_VISIBLE_DEVICES; this script never does). About 20 min.
# Exit: 0 every gate holds (inhibit_select.sh may be queued), 2 usage, 3 input missing, 4 PART R VOID: Q-a, Q-b,
# Q-c or Q-e failed, the test stays closed, 5 only Q-d failed: Part P is void, Part R may proceed, 6 R0 does not
# reproduce the frozen C3-soft landmarks, 7 a stage failed, 8 the pre-registration is not committed.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
DRY=""
for x in "$@"; do case "$x" in --print) DRY=1 ;; *) echo "usage: inhibit_landmarks.sh [--print]" >&2; exit 2 ;; esac; done
O=$CALLOSUM_SCRATCH/tier2/inhibition; E=experiments/tier2/inhibition; README=experiments/tier2/README.md
I="python3 scripts/dl385/_tier2_inhibit.py --device cuda:0 --out $O"
stage() { echo "+ $*"; nice -n 10 "$@" ${DRY:+--print}; }
cpu() { echo "+ $*"; [ -n "$DRY" ] || OMP_NUM_THREADS=4 nice -n 15 "$@"; }
code() { case $1 in 0) ;; 3) exit 3 ;; *) exit 7 ;; esac; }

if grep -q "^## Two-way inhibition: pre-registration" $README && git diff --quiet HEAD -- $README; then
  echo "pre-registration: committed"
else
  echo "pre-registration: NOT committed ($README)" >&2; [ -n "$DRY" ] || exit 8
fi
SEL="joint_val_key dis_train:1000"
# shellcheck disable=SC2086
stage $I --stage signals --files $SEL --T 0.5; code $?
# shellcheck disable=SC2086
stage $I --stage signals --write-only --files joint_fresh_key dis_fresh_matched dis_fresh_mismatched --T 0.5; code $?
# shellcheck disable=SC2086
stage $I --stage text --files $SEL; code $?
# shellcheck disable=SC2086
stage $I --stage alone --files $SEL; code $?
# shellcheck disable=SC2086
stage $I --stage alone --files a_id_test_fresh:1000 joint_val_key@literal; code $?

cpu python3 scripts/analysis/tier2_inhibition.py qgates --dir "$O" --T 0.5 --out "$O/qgates.json"
RC=$?
[ -n "$DRY" ] && { echo "INHIBIT LANDMARKS (dry run)"; exit 0; }
mkdir -p $E && cp "$O/qgates.json" $E/qgates.json 2>/dev/null
case $RC in
  0) echo "INHIBIT LANDMARKS DONE: every gate holds" ;;
  4|5|6) echo "INHIBIT LANDMARKS: exit $RC (see the lines above)" >&2 ;;
  *) RC=3 ;;
esac
exit $RC
