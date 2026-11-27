#!/usr/bin/env bash
# Tier 3 stage 1 with the tier 4 4B probe between its halves (Ender 2026-10-31: the probe runs under the GPU lock,
# between tier 3 jobs). Each half is its own chain; the probe takes the same flock. The probe runs only if the
# separate tier 4 checkout holds it when the first half ends; otherwise it is skipped and logged.
#   bash experiments/tier3/run_stage1.sh        (from the dl385 checkout, env.sh sourced)
set -uo pipefail
cd "$(dirname "$0")/../.."
T4="${T4_CHECKOUT:-$HOME/callosum-t4}"
PROBE="$T4/scripts/dl385/_tier4_probe_4b.py"
LOG="$CALLOSUM_SCRATCH/logs/tier4-probe-4b.out"

bash experiments/tier1/chain.sh --tier 3 --stages experiments/tier3/stages/stage1.txt || exit 1
if [ -f "$PROBE" ]; then
  echo "$(date -u +%FT%TZ) probe START" >> "$LOG"
  ( cd "$T4" && flock "$CALLOSUM_SCRATCH/tier1/chain.lock" nice -n 10 python3 "$PROBE" \
      --json "$CALLOSUM_SCRATCH/tier4/probe_4b.json" ) >> "$LOG" 2>&1
  echo "$(date -u +%FT%TZ) probe rc=$?" >> "$LOG"
else
  echo "$(date -u +%FT%TZ) probe SKIPPED (no $PROBE)" >> "$LOG"
fi
bash experiments/tier1/chain.sh --tier 3 --stages experiments/tier3/stages/stage1b2.txt || exit 2
