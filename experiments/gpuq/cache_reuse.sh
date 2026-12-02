#!/usr/bin/env bash
# E3 (cache reuse between same-base specialists, speed only), pre-registered in experiments/tier4/README.md
# ("Cache reuse (E3)"). Eval only, one lane. N = 8 retrained specialists + the base Qwen3-0.6B; a WikiText-103
# passage of L = 200 / 800 / 2000 tokens before each question; arms own, writer-all, writer-lower, base-all,
# base-lower, shuffled (+ the two descriptive *-lower-splice arms); 800 one-hop rows (100 per domain) and 800 joint
# rows; passage and shuffle seeds 0 1 2; the reader's prefill timing at batch 1 and 8 after seed 0. Then the
# analysis -> experiments/tier4/cache_reuse.json. Resumable: finished units are skipped, so a resubmit continues.
#   bash experiments/gpuq/cache_reuse.sh [--print]     --print: the plan and an input check, no GPU
#   Submit: gpuq submit --lane 0 --project callosum --class normal --nice 10 --est-min 120 --name cachereuse \
#     --cwd ~/callosum -- bash experiments/gpuq/cache_reuse.sh
# CACHE_REUSE_MAX_MIN (default 220): no new unit starts after that many minutes (E3's hard stop is 4 GPU-h).
# Exit: 0 ok, 1 the runner failed, 2 usage, 3 an input is missing, 5 the time budget was reached (resubmit to
# resume), 6 the analysis failed, 8 the pre-registration is not committed.
set -uo pipefail
PRINT=0
case "${1:-}" in
  "") ;;
  --print) PRINT=1 ;;
  *) echo "usage: $0 [--print]" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
O=$CALLOSUM_SCRATCH/tier4/cache_reuse
MAX_MIN=${CACHE_REUSE_MAX_MIN:-220}
README=experiments/tier4/README.md

if grep -q "^## Cache reuse (E3): pre-registration" $README && git diff --quiet HEAD -- $README; then
  echo "pre-registration: committed"
else
  echo "pre-registration: NOT committed ($README)" >&2
  [ "$PRINT" = 1 ] || exit 8
fi
plan=$(python3 scripts/dl385/_tier4_cache_reuse.py --device cuda:0 --out "$O" --print) || exit 2
if [ "$PRINT" = 1 ]; then echo "$plan"; fi
if grep -q MISSING <<<"$plan"; then echo "cache_reuse: input missing: $(head -n1 <<<"$plan")" >&2; exit 3; fi
if [ "$PRINT" = 1 ]; then
  echo "then: python3 scripts/analysis/tier4_cache_reuse.py --dir $O/preds   (time budget $MAX_MIN min)"
  exit 0
fi

nice -n 10 python3 scripts/dl385/_tier4_cache_reuse.py --device cuda:0 --out "$O" --max-min "$MAX_MIN"
rc=$?
case $rc in
  0) ;;
  5) echo "cache_reuse: time budget of $MAX_MIN min reached; resubmit to resume" >&2
     nice -n 10 python3 scripts/analysis/tier4_cache_reuse.py --dir "$O/preds" || true   # what is complete so far
     exit 5 ;;
  3) exit 3 ;;
  *) exit 1 ;;
esac
nice -n 10 python3 scripts/analysis/tier4_cache_reuse.py --dir "$O/preds" || exit 6
echo "CACHE-REUSE DONE"
