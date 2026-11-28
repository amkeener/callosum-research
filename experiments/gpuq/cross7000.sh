#!/usr/bin/env bash
# N = 8 constant-epoch seed 44 again, stopped at the recall-bar crossing step (7,000) on the full 11,500-step
# schedule, so the crossing checkpoint exists (the original kept only the final one). Resumes from the run's
# newest checkpoint. Then the standard eval and the generalist calibration of last/ (= step 7,000).
# Exit: 0 ok, 4 train, 5 eval, 6 calibration.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
S=$CALLOSUM_SCRATCH; F=${CALLOSUM_FREEZE:-/path/to/host-disk/backups/callosum/freeze-2026-11-03}
R=$S/tier4/runs/c1cot17e-n8-tier4-s44-cross7000
mkdir -p "$S/tier4/compose_cross"; ln -sfn "$F/tier4/compose/preds" "$S/tier4/compose_cross/preds"
if [ ! -f "$R/summary.json" ]; then
  nice -n 10 python3 -m callosum.train.loop --config configs/tier4/c1cot17e-n8.yaml --seed 44 --out "$R" \
    --resume-from auto --epochs 5.9 --stop-step 7000 || exit 4
fi
nice -n 10 python3 -m callosum.eval.tier1_eval --run "$R" --subdir last \
  --results "$S/tier4/results_cross7000.jsonl" --preds-dir "$S/tier4/preds_cross7000" || exit 5
nice -n 10 python3 scripts/dl385/_tier4_c1_calib.py "$R" --n 8 --sub last --T-from "$F/tier4/compose/T_n8.json" \
  --dir "$S/tier4/compose_cross" --json "$S/tier4/compose_cross/c1calib_e_n8_s44_step7000.json" || exit 6
echo "CROSS7000 DONE"
