#!/usr/bin/env bash
# setup_venv.sh - clone C2C at a pinned commit, apply the Callosum fp16 patch, build its
# own venv (torch 2.6.0 cu124 / transformers 4.52.4), and pre-download models + datasets.
# Runs ON dl385 (launch: scripts/remote/run.sh --timeout 5400 dl385 'bash experiments/c2c/setup_venv.sh').
# Idempotent: re-running checks out the pinned commit, re-applies the patch if missing,
# upgrades pins, and skips downloads already in HF_HOME.
#
#   --print           dry run: show what would run, change nothing
#   --skip-downloads  build the venv only
# Exit: 0 ok, 1 a step failed, 6 import/CUDA check failed.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

C2C_REPO="https://github.com/thu-nics/C2C"
C2C_COMMIT="bdb932aa63637959074a9a6fd59992a4d0d9ad22"   # 2026-10-09 "[minor] update README"
SCRATCH="${CALLOSUM_SCRATCH:-./scratch}"
C2C_DIR="${C2C_DIR:-$SCRATCH/C2C}"
VENV="${C2C_VENV:-$SCRATCH/c2c-venv}"
TORCH_SPEC="torch==2.6.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu124"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
PATCH="$HERE/fp16.patch"

print=0; downloads=1
for a in "$@"; do
  case "$a" in
    --print) print=1 ;;
    --skip-downloads) downloads=0 ;;
    *) echo "setup_venv: unknown arg $a" >&2; exit 1 ;;
  esac
done

run() { echo "+ $*"; [ $print = 1 ] && return 0; "$@" || { echo "setup_venv: FAILED: $*" >&2; exit 1; }; }

echo "setup_venv: host=$(hostname) c2c=$C2C_DIR venv=$VENV HF_HOME=$HF_HOME commit=$C2C_COMMIT"
run mkdir -p "$SCRATCH"

# 1. clone + pin
if [ ! -d "$C2C_DIR/.git" ]; then
  run git clone "$C2C_REPO" "$C2C_DIR"
fi
run git -C "$C2C_DIR" fetch --quiet origin
if [ $print = 0 ]; then
  if [ -n "$(git -C "$C2C_DIR" status --porcelain)" ]; then
    echo "setup_venv: clone has local changes (patch applied earlier?); keeping them"
  else
    run git -C "$C2C_DIR" checkout --quiet "$C2C_COMMIT"
  fi
fi

# 2. fp16 patch (idempotent: marker file rosetta/utils/dtype.py)
if [ -f "$C2C_DIR/rosetta/utils/dtype.py" ]; then
  echo "setup_venv: fp16 patch already applied"
else
  run git -C "$C2C_DIR" apply --check "$PATCH"
  run git -C "$C2C_DIR" apply "$PATCH"
fi

# 2b. capacity-controls hook (idempotent: marker rosetta/utils/source_shuffle.py + import in wrapper.py)
run cp "$HERE/source_shuffle.py" "$C2C_DIR/rosetta/utils/source_shuffle.py"
run python3 "$HERE/patch_controls.py" "$C2C_DIR"

# 2b'. closed-book free-form adapter (appendix A2): a subclass of the evaluator in its own file, no edit upstream
run cp "$HERE/closedbook.py" "$C2C_DIR/script/evaluation/closedbook_evaluator.py"

# 2c. perf patch (idempotent: marker "Callosum perf patch"): no host syncs per micro-step
run python3 "$HERE/patch_perf.py" "$C2C_DIR"

# 2d. resume patch (idempotent: marker "Callosum resume patch"): --resume_from, C2C_RESUMABLE, preempt file
run python3 "$HERE/patch_resume.py" "$C2C_DIR"

# 3. venv + pins
[ -x "$VENV/bin/python" ] || run python3 -m venv "$VENV"
PIP="$VENV/bin/pip"
run nice -n 10 "$PIP" install --quiet --upgrade pip wheel setuptools
run nice -n 10 "$PIP" install --quiet "$TORCH_SPEC" --index-url "$TORCH_INDEX"
run nice -n 10 "$PIP" install --quiet -e "$C2C_DIR[training,evaluation]"
run nice -n 10 "$PIP" install --quiet pyyaml "huggingface_hub[hf_transfer]"

# 4. downloads (hub cache under HF_HOME)
if [ $downloads = 1 ]; then
  run nice -n 10 "$VENV/bin/python" "$HERE/download_assets.py"
fi

# 5. import + CUDA check
[ $print = 1 ] && exit 0
"$VENV/bin/python" - <<'PY' || { echo "setup_venv: import/CUDA check FAILED" >&2; exit 6; }
import torch, transformers, rosetta  # noqa: F401
from rosetta.utils.dtype import model_dtype, projector_dtype
assert torch.cuda.is_available(), "CUDA not available"
print(f"torch {torch.__version__} transformers {transformers.__version__} cuda ok "
      f"model_dtype={model_dtype()} projector_dtype={projector_dtype()} "
      f"capability={torch.cuda.get_device_capability()}")
PY
echo "setup_venv: OK"
