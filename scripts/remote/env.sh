# env.sh - per-host project environment. SOURCED (never executed) by run.sh on the
# remote, and usable by hand: `. scripts/remote/env.sh`.
# Portable to bash 3.2 and zsh. Idempotent.
#
# Sets: CALLOSUM_ROOT, CALLOSUM_HOST, CALLOSUM_SCRATCH, HF_HOME, PATH (venv, cuda),
# PYTHONPATH (repo root), and the usual torch/HF hygiene variables.

_cal_root="$(cd "$(dirname "${BASH_SOURCE:-$0}")/../.." 2>/dev/null && pwd)"
export CALLOSUM_ROOT="${_cal_root:-$PWD}"
export CALLOSUM_HOST="${CALLOSUM_HOST:-$(hostname -s 2>/dev/null || hostname)}"

case "$CALLOSUM_HOST" in
  dl385)
    export CALLOSUM_SCRATCH="${CALLOSUM_SCRATCH:-./scratch}"
    export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
    for d in /usr/local/cuda/bin /usr/local/cuda-13.2/bin; do
      [ -d "$d" ] && case ":$PATH:" in *":$d:"*) ;; *) export PATH="$d:$PATH" ;; esac
    done
    ;;
  *)
    export CALLOSUM_SCRATCH="${CALLOSUM_SCRATCH:-$CALLOSUM_ROOT/scratch}"
    export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
    ;;
esac
mkdir -p "$CALLOSUM_SCRATCH" "$HF_HOME" 2>/dev/null

if [ -f "$CALLOSUM_ROOT/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  . "$CALLOSUM_ROOT/.venv/bin/activate"
fi

case ":${PYTHONPATH:-}:" in *":$CALLOSUM_ROOT:"*) ;; *) export PYTHONPATH="$CALLOSUM_ROOT${PYTHONPATH:+:$PYTHONPATH}" ;; esac

export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
unset _cal_root
