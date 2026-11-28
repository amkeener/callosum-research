#!/usr/bin/env bash
# Entropy-against-identity diagnostic on the soft handoff (retrained specialists, oracle routing, the selected T
# per N): c6 / c3argmax / c3soft again (a reproduction check against the freeze), then c3soft with the tail
# permuted (entropy kept, the alternatives' identity destroyed) and flattened (only the top-1 mass kept).
# Exit: 0 ok, 1 a compose call failed.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
F=${CALLOSUM_FREEZE:-/path/to/host-disk/backups/callosum/freeze-2026-11-03}/tier4; O=$CALLOSUM_SCRATCH/tier4/compose_diag
SP="$F/runs/spec-d{k}u-tier4-s0/final"
for n in 2 4 8; do
  files="n${n}_confab n${n}_joint_test2"
  # shellcheck disable=SC2086
  nice -n 10 python3 scripts/dl385/_tier4_compose.py --n $n --arm c6 c3argmax c3soft --T-from "$F/compose_u/T_n$n.json" \
    --files $files --specs "$SP" --out "$O" --json "$O/mix_n$n.json" || exit 1
  for m in tailperm tailflat; do
    # shellcheck disable=SC2086
    nice -n 10 python3 scripts/dl385/_tier4_compose.py --n $n --arm c3soft --soft-mode $m \
      --T-from "$F/compose_u/T_n$n.json" --files $files --specs "$SP" --out "$O" --json "$O/${m}_n$n.json" || exit 1
  done
done
echo "ENTROPY-DIAG DONE"
