#!/usr/bin/env bash
# E2 (one vector per entity), pre-registered in experiments/tier2/README.md ("Entity vector (E2)"). Needs
# entity_vector_pre.sh to have passed. Frozen A2 / B2 / C3-soft (T 0.5) from the freeze, eval only, fp16; the maps
# are fitted in fp32. States on joint_fresh_key, confab_fresh, joint_val_key; the MLP per fit seed 0 1 2; the
# landmarks (argmax 0.953 and C3-soft 0.944 on joint_fresh_key, within 0.01) before any other arm; then argmax,
# text, text-1step, c3soft, vec-ridge, vec-ridge-snap, vec-mlp and the shuffled-state controls per seed; the writer
# timing at batch 128; then the analysis -> experiments/tier2/entity_vector/summary.json. Resumable: finished preds
# are kept, so a resubmit continues.
#   bash experiments/gpuq/entity_vector.sh [--print]     --print: the plan and an input check, no GPU
# Submit after the precondition job (never --preempt):
#   gpuq submit --lane 0 --project callosum --class normal --nice 10 --after <pre job id> --est-min 120 \
#       --name entvec --cwd ~/callosum -- bash experiments/gpuq/entity_vector.sh
# ENTVEC_MAX_MIN (default 180): no new unit starts after that many minutes (E2's hard stop is 7 GPU-h with E2b).
# Exit: 0 ok, 1 the runner failed, 2 usage, 3 an input is missing, 4 the precondition file is missing or failed
# (nothing ran), 5 the time budget was reached (resubmit to resume), 6 the landmarks were not reproduced (stop and
# report), 7 the analysis failed.
set -uo pipefail
PRINT=0
case "${1:-}" in
  "") ;;
  --print) PRINT=1 ;;
  *) echo "usage: $0 [--print]" >&2; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
O=$CALLOSUM_SCRATCH/tier2/entity_vector
MAX_MIN=${ENTVEC_MAX_MIN:-180}
plan=$(python3 scripts/dl385/_tier2_entity_vector.py --mode main --device cuda:0 --out "$O" --print) || exit 2
if [ "$PRINT" = 1 ]; then echo "$plan"; fi
if grep -q MISSING <<<"$plan"; then echo "entity_vector: input missing: $plan" >&2; exit 3; fi
if [ "$PRINT" = 1 ]; then
  echo "first: python3 scripts/analysis/tier2_entity_vector.py check-pre   (exit 4 unless the precondition passed)"
  echo "then:  the runner (time budget $MAX_MIN min), python3 scripts/analysis/tier2_entity_vector.py main --dir $O"
  exit 0
fi
python3 scripts/analysis/tier2_entity_vector.py check-pre || { echo "entity_vector: the precondition has not passed" >&2; exit 4; }
nice -n 10 python3 scripts/dl385/_tier2_entity_vector.py --mode main --device cuda:0 --out "$O" --max-min "$MAX_MIN"
rc=$?
case $rc in
  0) ;;
  5) echo "entity_vector: time budget of $MAX_MIN min reached; resubmit to resume" >&2
     nice -n 10 python3 scripts/analysis/tier2_entity_vector.py main --dir "$O" || true   # what is complete so far
     exit 5 ;;
  6) echo "entity_vector: the landmarks were not reproduced ($O/landmarks.json); stop and report" >&2; exit 6 ;;
  *) exit 1 ;;
esac
nice -n 10 python3 scripts/analysis/tier2_entity_vector.py main --dir "$O" || exit 7
echo "ENTITY-VECTOR DONE"
