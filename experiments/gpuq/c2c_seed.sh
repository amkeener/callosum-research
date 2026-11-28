#!/usr/bin/env bash
# One extra seed of a C2C capacity control with its evals:  c2c_seed.sh N|C|L768 <seed> [--no-preflight]
# Exit: chain.sh's (0 ok, 1 a stage failed or hung, 2 usage).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
arm="${1:-}"; seed="${2:-}"; shift 2 2>/dev/null || { echo "usage: c2c_seed.sh N|C|L768 <seed>" >&2; exit 2; }
R=experiments/c2c/recipes
case "$arm" in
  N) exec nice -n 10 bash experiments/c2c/chain.sh --recipe "$R/N_shuffled_0.6+0.5_fp16_10pct.json" --approach N \
       --seeds "$seed" --train-args "--source-shuffle prev" "$@" ;;
  C) exec nice -n 10 bash experiments/c2c/chain.sh --recipe "$R/C2C_0.6+0.5_fp16_10pct.json" --approach C --seeds "$seed" "$@" ;;
  L768) exec nice -n 10 bash experiments/c2c/chain.sh --recipe "$R/L_lora_r768_0.6_fp16_10pct.json" --approach L --lora \
       --tag r768 --seeds "$seed" "$@" ;;
  *) echo "usage: c2c_seed.sh N|C|L768 <seed>" >&2; exit 2 ;;
esac
