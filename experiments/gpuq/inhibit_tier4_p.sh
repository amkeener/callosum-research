#!/usr/bin/env bash
# Two-way inhibition, plan step 8: the tier 4 replication of Part P at N = 2 (domains 0 and 1 as the two peers),
# on both specialist sets: orig (spec-d{0,1}-tier4-s0) and u (the retrained spec-d{0,1}u-tier4-s0), read from the
# freeze. Tier 4 has no distractor rows, so Part R is not replicated. Eval only, fp16.
# Per set: each part alone and the gates (one k, tau per gate) on the selection split d0_inline_test +
# d1_inline_test (held-out inline context, 1,000 rows each), then P0, P-self, P2, P-wta, P-shuf (seeds 0 1 2),
# P-oracle and each alone on d0_id_test + d1_id_test (1,000 each), then the CPU analysis (Q-d on the selection
# split, HP-1, HP-2, the reading) -> experiments/tier2/inhibition/tier4_p_<set>.json. The selection is written to
# experiments/tier2/inhibition/select_tier4.json by this same job (rule fixed in the pre-registration; unlike tier
# 2's it is not committed between selection and test).
#   inhibit_tier4_p.sh [orig|u ...] [--print]          (default: orig u)
# One lane, cuda:0; the queue sets CUDA_VISIBLE_DEVICES. About 30 min (first in the plan's cut order).
# Exit: 0 ok, 2 usage, 3 input missing, 7 a stage failed, 8 the pre-registration is not committed.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
DRY=""; SETS=""
for x in "$@"; do case "$x" in --print) DRY=1 ;; orig|u) SETS="$SETS $x" ;; *) echo "usage: inhibit_tier4_p.sh [orig|u ...] [--print]" >&2; exit 2 ;; esac; done
SETS=${SETS:-orig u}
FREEZE=/path/to/host-disk/backups/callosum/freeze-2026-11-03/tier4/runs
E=experiments/tier2/inhibition; README=experiments/tier2/README.md
stage() { echo "+ $*"; nice -n 10 "$@" ${DRY:+--print}; }
cpu() { echo "+ $*"; [ -n "$DRY" ] || OMP_NUM_THREADS=4 nice -n 15 "$@"; }
code() { case $1 in 0) ;; 3) exit 3 ;; *) exit 7 ;; esac; }

if grep -q "^## Two-way inhibition: pre-registration" $README && git diff --quiet HEAD -- $README; then
  echo "pre-registration: committed"
else
  echo "pre-registration: NOT committed ($README)" >&2; [ -n "$DRY" ] || exit 8
fi
mkdir -p $E
SEL="d0_inline_test d1_inline_test"; TEST="d0_id_test d1_id_test"
for S in $SETS; do
  case $S in orig) SFX=""; DATA=data/tier4 ;; u) SFX=u; DATA=data/tier4_u ;; esac
  O=$CALLOSUM_SCRATCH/tier2/inhibition/tier4-$S
  I="python3 scripts/dl385/_tier2_inhibit.py --device cuda:0 --out $O --data $DATA --select $E/select_tier4.json --peer-key peer_$S"
  I="$I --a $FREEZE/spec-d0$SFX-tier4-s0/final --b $FREEZE/spec-d1$SFX-tier4-s0/final"
  # shellcheck disable=SC2086
  stage $I --stage peer-select --files $SEL; code $?
  # shellcheck disable=SC2086
  stage $I --stage peer-arms --files $TEST; code $?
  # shellcheck disable=SC2086
  cpu python3 scripts/analysis/tier2_inhibition.py peer --dir "$O" --pool $TEST --sel $SEL \
    --out $E/tier4_p_$S.json || exit 3
done
echo "INHIBIT TIER4 P DONE${DRY:+ (dry run)}: $E/tier4_p_{orig,u}.json"
