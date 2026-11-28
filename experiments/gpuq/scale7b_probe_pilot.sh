#!/usr/bin/env bash
# 7B scale check, plan steps 7 and 8 in one job (one lane; a second visible card is not used):
#   1. probe each model in its role on cuda:0: fp16 against the fp32 CPU reference (argmax agreement >= 0.99, no
#      inf / NaN), peak memory at batch 4 / 8 / 16 with P = 10 and 20, prompt tokens/s. P2's reader (the 7B in the
#      reader role) is probed too.
#   2. pilot on the 200 pilot rows (a 16-row preflight first): writer, then reader with every arm and the T x K
#      grid. Prompts need not be frozen here; nothing in this job is scored for the claim.
#   3. CPU: select-t and the P-gates on pilot (a report, never a decision), then the budget projected from the
#      pilot's measured seconds per row.
#   scale7b_probe_pilot.sh [--print]      --print: show every command and each stage's plan; needs no GPU
# Needs: the data (python3 -m callosum.data.musique_split) and the fp32 references (experiments/scale7b/cpu_ref.sh).
# Exit: 0 ok, 3 input missing, 6 an fp16 check failed (do not go on: see the plan's fp32 fallback), 7 a pilot
# stage failed, 8 the projected total is over 24 GPU-h (apply the cut order before queueing the next job).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
DRY=""; [ "${1:-}" = "--print" ] && DRY=1
P1=configs/scale7b/p1.yaml; P2=configs/scale7b/p2.yaml; S=$CALLOSUM_SCRATCH/scale7b; D=scripts/dl385
stage() { echo "+ $*"; nice -n 10 "$@" ${DRY:+--print}; }
cpu() { echo "+ $*"; [ -n "$DRY" ] || nice -n 10 "$@"; }

stage python3 $D/_scale7b_probe.py check --pair $P1 --role writer --device cuda:0 || exit $?
stage python3 $D/_scale7b_probe.py check --pair $P1 --role reader --device cuda:0 || exit $?
stage python3 $D/_scale7b_probe.py check --pair $P2 --role reader --device cuda:0 || exit $?

stage python3 $D/_scale7b_run.py stage --pair $P1 --split pilot --limit 16 --writer-device cuda:0 --reader-device cuda:0 || exit 7
stage python3 $D/_scale7b_run.py stage --pair $P1 --split pilot --writer-device cuda:0 --reader-device cuda:0 || exit 7

PD=$S/preds/p1/pilot-s0-p10
cpu python3 $D/_scale7b_risk_coverage.py select-t --dir $PD --out $S/preds/p1/pilot-select.json
cpu python3 $D/_scale7b_risk_coverage.py gates --dir $PD --writer $S/writer/p1/pilot-s0-p10 \
  --select $S/preds/p1/pilot-select.json --out $S/preds/p1/pilot-gates.json
cpu python3 $D/_scale7b_run.py budget --pair $P1 --spent 1.0 --limit-h 24 || exit $?
echo "SCALE7B PROBE+PILOT DONE"
