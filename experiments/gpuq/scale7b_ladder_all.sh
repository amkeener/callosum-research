#!/usr/bin/env bash
# The whole reader-size ladder as one queue job: each rung runs even if another fails; exits 1 if any failed.
#   scale7b_ladder_all.sh [--wait-pid PID]   (--wait-pid: first wait for a process that still holds this card)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [ "${1:-}" = "--wait-pid" ]; then while kill -0 "$2" 2>/dev/null; do sleep 30; done; fi
bad=0
for n in r06 r17 r4 s06; do
  bash experiments/gpuq/scale7b_ladder.sh "$n" || { echo "LADDER FAILED $n (exit $?)"; bad=1; }
done
exit $bad
