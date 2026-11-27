#!/usr/bin/env bash
# train.sh - run C2C's SFT_train.py (fp16-patched) single-process on dl385.
#
#   bash experiments/c2c/train.sh --recipe experiments/c2c/recipes/<r>.json --seed S
#        [--max-steps N] [--per-device-batch B] [--grad-accum G] [--run NAME]
#        [--save-steps N] [--eval-steps N] [--source-shuffle none|batch] [--cpu-adam]
#        [--resumable [--resume-from DIR|auto]] [--print]
#
# --save-steps / --eval-steps override the recipe's output.save_steps / eval_steps (a copy of
# the recipe with the override is written to <run>/recipe.json and trained from). chain.sh uses
# them for the pre-flight: a 2-step run with both set to 1 exercises the save and eval paths
# before the 12-hour run does (2026-10-21: two S seeds died at their first save, step 100).
#
# --cpu-adam keeps the projector's AdamW state and update on the CPU (C2C_CPU_ADAM=1, patch_perf.py);
# frees ~3.8 GB of GPU memory, same update bit for bit.
#
# --resumable (C2C_RESUMABLE=1, patch_resume.py) trains in a seeded, skippable sample order and
# honours the preempt file $CALLOSUM_SCRATCH/c2c/PREEMPT (C2C_PREEMPT_FILE): when it exists the
# trainer saves a checkpoint at the end of the current optimizer step and exits 75. --resume-from
# continues from a checkpoint dir, or `auto` = the newest complete checkpoint-* in the run dir
# (none = fresh start). A resumed run appends to train.log. preemptible.sh drives the loop.
#
# --source-shuffle is the shuffled-sharer control (N; C2C_SOURCE_SHUFFLE, hook from
# patch_controls.py): `batch` rolls the sharer's input within the micro-batch (needs a
# micro-batch > 1 and is refused otherwise: at batch 1 it is the identity, which is how N s42
# became a repeat of C on 2026-10-22); `prev` feeds the sharer the previous micro-step's prompt,
# length-fitted, and is the control at batch 1. The hook prints `source_shuffle: ... replaced=N`
# at exit; chain.sh's pre-flight requires replaced > 0. Baseline (LoRA) recipes with
# model.baseline_model train the receiver alone through the same loop.
#
# Output: $CALLOSUM_SCRATCH/c2c/ckpt/<run>/ (run defaults to <recipe-stem>-s<seed>);
# training log at <run>/train.log. The patched trainer prints C2C_FP16_STATS at the end
# and exits 8 if >1% of micro-steps had a non-finite loss or the loss scale fell below 1.
# Exit: 0 ok, 1 failed, 7 venv/clone/patch missing, 8 fp16 overflow threshold exceeded, 75 preempted.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SCRATCH="${CALLOSUM_SCRATCH:-./scratch}"
C2C_DIR="${C2C_DIR:-$SCRATCH/C2C}"
VENV="${C2C_VENV:-$SCRATCH/c2c-venv}"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export C2C_MODEL_DTYPE="${C2C_MODEL_DTYPE:-float16}"
export C2C_PROJECTOR_DTYPE="${C2C_PROJECTOR_DTYPE:-float32}"
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

recipe=""; seed=42; max_steps=""; pdb=""; accum=""; run=""; shuffle="none"; cpu_adam=0; print=0
save_steps=""; eval_steps=""; resumable=0; resume_from=""
while [ $# -gt 0 ]; do
  case "$1" in
    --recipe) recipe="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    --max-steps) max_steps="$2"; shift 2 ;;
    --per-device-batch) pdb="$2"; shift 2 ;;
    --grad-accum) accum="$2"; shift 2 ;;
    --run) run="$2"; shift 2 ;;
    --save-steps) save_steps="$2"; shift 2 ;;
    --eval-steps) eval_steps="$2"; shift 2 ;;
    --source-shuffle) shuffle="$2"; shift 2 ;;
    --cpu-adam) cpu_adam=1; shift ;;
    --resumable) resumable=1; shift ;;
    --resume-from) resume_from="$2"; shift 2 ;;
    --print) print=1; shift ;;
    *) echo "train: unknown arg $1" >&2; exit 1 ;;
  esac
done
[ -n "$recipe" ] || { echo "train: --recipe required" >&2; exit 1; }
case "$recipe" in /*) ;; *) recipe="$ROOT/$recipe" ;; esac
stem=$(basename "$recipe" .json)
[ -n "$run" ] || run="$stem-s$seed"
[ -n "$max_steps" ] && run="$run-probe$max_steps"
out="$SCRATCH/c2c/ckpt/$run"
case "$shuffle" in none|batch|prev) ;; *) echo "train: --source-shuffle must be none|batch|prev" >&2; exit 1 ;; esac
if [ "$shuffle" = batch ]; then
  eff_pdb="$pdb"
  [ -z "$eff_pdb" ] && [ -f "$recipe" ] && eff_pdb=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['training'].get('per_device_train_batch_size',1))" "$recipe")
  if [ "${eff_pdb:-1}" -le 1 ]; then
    echo "train: --source-shuffle batch is the identity at per-device batch ${eff_pdb:-1}; use --source-shuffle prev" >&2; exit 1
  fi
fi
export C2C_SOURCE_SHUFFLE="$shuffle"
export C2C_CPU_ADAM="$cpu_adam"
if [ -n "$resume_from" ] && [ $resumable = 0 ]; then
  echo "train: --resume-from needs --resumable (the sample order must be reproducible)" >&2; exit 1
fi
export C2C_RESUMABLE="$resumable"
export C2C_PREEMPT_FILE=""
[ $resumable = 1 ] && export C2C_PREEMPT_FILE="${C2C_PREEMPT_FILE_PATH:-$SCRATCH/c2c/PREEMPT}"
if [ "$resume_from" = auto ]; then
  resume_from=$(ls -d "$out"/checkpoint-* 2>/dev/null | while read -r d; do
    [ -f "$d/training_state.pt" ] && echo "${d##*-} $d"; done | sort -n | tail -1 | cut -d' ' -f2)
fi

if [ $print = 0 ]; then
  [ -x "$PY" ] || { echo "train: venv missing at $VENV" >&2; exit 7; }
  [ -f "$C2C_DIR/script/train/SFT_train.py" ] || { echo "train: clone missing at $C2C_DIR" >&2; exit 7; }
  [ -f "$C2C_DIR/rosetta/utils/dtype.py" ] || { echo "train: fp16 patch not applied (run setup_venv.sh)" >&2; exit 7; }
  if [ "$shuffle" != none ]; then
    [ -f "$C2C_DIR/rosetta/utils/source_shuffle.py" ] || { echo "train: controls hook not applied (run setup_venv.sh)" >&2; exit 7; }
  fi
  if [ $resumable = 1 ]; then
    [ -f "$C2C_DIR/rosetta/utils/resume.py" ] || { echo "train: resume patch not applied (run setup_venv.sh)" >&2; exit 7; }
  fi
  [ -f "$recipe" ] || { echo "train: recipe not found: $recipe" >&2; exit 1; }
fi

args=(script/train/SFT_train.py --config "$recipe" --seed "$seed" --wandb_mode disabled --output_dir "$out")
[ -n "$max_steps" ] && args+=(--max_steps "$max_steps")
[ -n "$pdb" ] && args+=(--per_device_batch "$pdb")
[ -n "$accum" ] && args+=(--grad_accum "$accum")
[ -n "$resume_from" ] && args+=(--resume_from "$resume_from")

echo "train: run=$run out=$out dtype=$C2C_MODEL_DTYPE/$C2C_PROJECTOR_DTYPE source_shuffle=$shuffle cpu_adam=$cpu_adam alloc_conf=$PYTORCH_CUDA_ALLOC_CONF save_steps=${save_steps:-recipe} eval_steps=${eval_steps:-recipe} resumable=$resumable resume_from=${resume_from:-none}"
echo "+ (cd $C2C_DIR && $PY ${args[*]})"
[ $print = 1 ] && exit 0
mkdir -p "$out"
if [ -n "$save_steps$eval_steps" ]; then
  python3 - "$recipe" "$out/recipe.json" "$save_steps" "$eval_steps" <<'PY'
import json, sys
src, dst, save, ev = sys.argv[1:]
r = json.load(open(src))
if save: r["output"]["save_steps"] = int(save)
if ev: r["output"]["eval_steps"] = int(ev)
json.dump(r, open(dst, "w"), indent=2)
PY
  args[2]="$out/recipe.json"  # --config value
else
  cp "$recipe" "$out/recipe.json"
fi
t0=$(date +%s)
tee_args=(); [ -n "$resume_from" ] && tee_args=(-a)
( cd "$C2C_DIR" && nice -n 10 "$PY" "${args[@]}" ) 2>&1 | tee "${tee_args[@]}" "$out/train.log"
rc=${PIPESTATUS[0]}
t1=$(date +%s)
echo "train: rc=$rc elapsed=$((t1-t0))s gpu_hours=$(awk "BEGIN{printf \"%.3f\", ($t1-$t0)/3600}")" | tee -a "$out/train.log"
grep -h "C2C_FP16_STATS\|peak_mem_gb\|source_shuffle:\|trainable param" "$out/train.log" | tail -5
case "$rc" in
  0) echo "train: OK $out/final"; exit 0 ;;
  8) echo "train: FP16 OVERFLOW threshold exceeded" >&2; exit 8 ;;
  75) echo "train: PREEMPTED (checkpoint saved; resume with --resumable --resume-from auto)"; exit 75 ;;
  *) echo "train: FAILED rc=$rc (see $out/train.log)" >&2; exit 1 ;;
esac
