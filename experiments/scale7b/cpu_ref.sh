#!/usr/bin/env bash
# 7B scale check, plan step 6 (CPU only, no card): the fp32 reference logits the GPU probe compares fp16 against,
# for each model in each role it plays (40 pilot rows each), and the full tokenizer check.
#   cpu_ref.sh [--print]
# About 31-33 GB of RAM per model, one model at a time, under nice -n 15, 4 threads (SCALE7B_CPU_THREADS).
# SCALE7B_QUIET="HH:MM-HH:MM" (UTC): the run sleeps between batches inside that window (shared host).
# Exit: 0 ok, 3 input missing, 6 tokenizers differ.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." && . scripts/remote/env.sh
export CUDA_VISIBLE_DEVICES=""
T=${SCALE7B_CPU_THREADS:-4}; export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T SCALE7B_CPU_THREADS=$T
DRY=""; [ "${1:-}" = "--print" ] && DRY=1
D=scripts/dl385; S=$CALLOSUM_SCRATCH/scale7b
echo "+ tokcheck p1"; [ -n "$DRY" ] || nice -n 15 python3 $D/_scale7b_run.py tokcheck --pair configs/scale7b/p1.yaml \
  --json $S/probe/tokcheck-p1.json >/dev/null || exit $?
for spec in "p1 writer" "p1 reader" "p2 reader"; do
  # shellcheck disable=SC2086
  set -- $spec
  echo "+ probe ref $1 $2"
  nice -n 15 python3 $D/_scale7b_probe.py ref --pair configs/scale7b/$1.yaml --role $2 --device cpu ${DRY:+--print} || exit $?
done
echo "SCALE7B CPU REF DONE"
