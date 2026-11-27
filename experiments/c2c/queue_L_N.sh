#!/usr/bin/env bash
# queue_L_N.sh - run the remaining capacity-control arms, one chain.sh after another.
#
# History: 2026-10-21 queued L768 x2 -> N x1 -> L32 x2 after the S chain (Andrew's order: L is the
# row a reviewer asks for first; N confirmatory, one seed). L768 landed 2026-10-22. N s42 was then
# found to be a repeat of C (`--source-shuffle batch` is the identity at micro-batch 1; the
# pre-flight counter showed replaced=0) and was stopped after 25 min. Remaining: L32 x2, then N x1
# with `--source-shuffle prev` (previous micro-step's prompt to the sharer).
#
#   scripts/remote/run.sh --bg dl385 'bash experiments/c2c/queue_L_N.sh'
#
# Waits for any running chain.sh first. A failed arm stops the queue; status.sh sees the arm's
# FAILED line. Exit: 0 all arms done, 1 an arm failed.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R="$HERE/recipes"

echo "queue: waiting for any running chain to exit $(date -u +%FT%TZ)"
while pgrep -f 'chai[n].sh --recipe' >/dev/null; do sleep 120; done
echo "queue: card free $(date -u +%FT%TZ)"

bash "$HERE/chain.sh" --recipe "$R/L_lora_r32_0.6_fp16_10pct.json" --approach L --lora --tag r32 --seeds 42,43 || exit 1
bash "$HERE/chain.sh" --recipe "$R/N_shuffled_0.6+0.5_fp16_10pct.json" --approach N --seeds 42 \
  --train-args "--source-shuffle prev" || exit 1
echo "queue: all arms done $(date -u +%FT%TZ)"
