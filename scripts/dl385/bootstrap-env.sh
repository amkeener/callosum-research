#!/usr/bin/env bash
# bootstrap-env.sh - create the Callosum Python environment on the GPU host.
# Runs ON dl385 (launch from yoga: scripts/remote/run.sh dl385 scripts/dl385/bootstrap-env.sh).
# Idempotent: re-running upgrades to the pinned versions and re-runs the smoke test.
#
# Why these pins: the RTX 6000 is Turing (sm_75). PyTorch's cu128 wheels still ship
# sm_75 kernels and the 595 driver runs any CUDA 12.x/13.x user-mode library, so
# torch 2.9.1+cu128 is the newest known-good combination. Do not move to a cuXXX
# index without checking sm_75 is still in its arch list.
#
#   --print   dry run: show what would run, change nothing
# Exit: 0 ok (smoke test passed), 1 a step failed, 5 smoke test failed.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="$ROOT/.venv"
TORCH_SPEC="${TORCH_SPEC:-torch==2.9.1}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
print=0; [ "${1:-}" = "--print" ] && print=1

run() { if [ $print = 1 ]; then echo "+ $*"; else echo "+ $*"; "$@" || { echo "bootstrap: FAILED: $*" >&2; exit 1; }; fi; }

echo "bootstrap-env: host=$(hostname) root=$ROOT venv=$VENV"
[ -x "$VENV/bin/python" ] || run python3 -m venv "$VENV"
PIP="$VENV/bin/pip"
run nice -n 10 "$PIP" install --quiet --upgrade pip wheel setuptools
run nice -n 10 "$PIP" install --quiet "$TORCH_SPEC" --index-url "$TORCH_INDEX"
run nice -n 10 "$PIP" install --quiet -r "$ROOT/requirements.txt"
run nice -n 10 "$PIP" install --quiet -r "$ROOT/requirements-dev.txt"

[ $print = 1 ] && exit 0
# shellcheck disable=SC1091
. "$ROOT/scripts/remote/env.sh"
"$VENV/bin/python" "$ROOT/scripts/dl385/smoke_fp16.py" || { echo "bootstrap: smoke test FAILED" >&2; exit 5; }
echo "bootstrap-env: OK"
