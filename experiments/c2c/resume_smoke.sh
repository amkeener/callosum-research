#!/usr/bin/env bash
# resume_smoke.sh - GPU check of the resume patch: 3 uninterrupted steps vs preempt at step 1 + resume.
#
#   scripts/remote/run.sh --bg dl385 'bash experiments/c2c/resume_smoke.sh'
#
# Uses the 10 % L32 recipe (~135 s/step, ~25 min in all). Passes when the preempted segment exits 75
# with checkpoint-1, the resumed segment logs `[resume] ... step=1`, reaches step 3 and exits 0, and
# the two final adapters agree (max |diff| printed; fp16 kernels are not bit-deterministic, so the
# bar is closeness, not equality). Exit: 0 pass, 1 fail.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH="${CALLOSUM_SCRATCH:-./scratch}"
PY="${C2C_VENV:-$SCRATCH/c2c-venv}/bin/python"
R="$HERE/recipes/L_lora_r32_0.6_fp16_10pct.json"
CK="$SCRATCH/c2c/ckpt"
export C2C_PREEMPT_FILE_PATH="$SCRATCH/c2c/PREEMPT-smoke"
fail() { echo "resume_smoke: FAIL $*"; exit 1; }

bash "$HERE/train.sh" --recipe "$R" --seed 42 --resumable --max-steps 3 --run smoke-ref || fail "reference run"
touch "$C2C_PREEMPT_FILE_PATH"
bash "$HERE/train.sh" --recipe "$R" --seed 42 --resumable --max-steps 3 --run smoke-res; rc=$?
[ "$rc" = 75 ] || fail "segment 1 rc=$rc, want 75"
[ -f "$CK/smoke-res-probe3/checkpoint-1/training_state.pt" ] || fail "no checkpoint-1"
rm -f "$C2C_PREEMPT_FILE_PATH"
bash "$HERE/train.sh" --recipe "$R" --seed 42 --resumable --resume-from auto --max-steps 3 --run smoke-res || fail "segment 2"
grep -q "\[resume\] from .*checkpoint-1: step=1 " "$CK/smoke-res-probe3/train.log" || fail "no [resume] line"
for run in smoke-ref smoke-res; do
  echo "$run: $(tr '\r' '\n' < "$CK/$run-probe3/train.log" | grep -a -o '[0-9]/192 [^,]*, loss=[0-9.]*' | sort -u | tr '\n' ' ')"
done
"$PY" - "$CK/smoke-ref-probe3/final/adapter_model.safetensors" "$CK/smoke-res-probe3/final/adapter_model.safetensors" <<'PY' || fail "adapters differ"
import sys
from safetensors.torch import load_file
a, b = load_file(sys.argv[1]), load_file(sys.argv[2])
assert a.keys() == b.keys()
d = max((a[k].float() - b[k].float()).abs().max().item() for k in a)
s = max(a[k].float().abs().max().item() for k in a)
print(f"resume_smoke: adapter max|diff|={d:.3e} max|w|={s:.3e}")
sys.exit(0 if d <= 1e-2 * s else 1)
PY
echo "resume_smoke: PASS"
