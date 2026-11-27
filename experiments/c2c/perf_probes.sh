#!/usr/bin/env bash
# perf_probes.sh - benchmark the throughput patches between S s42 and S s43 (one-off, dl385).
#
# Waits for the queued S s43 training to start, stops it before step 1 (nothing lost), runs
# three 3-step probes, then relaunches S s43 train + eval with s42's settings so the pair stays
# comparable. Decision on changing the tooling is taken afterwards from the probe timings.
#
#   bash experiments/c2c/perf_probes.sh            # on dl385 via run.sh --bg
#
# Exit: 0 relaunch started, 1 relaunch failed to start.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=experiments/c2c/recipes/S_self_0.6+0.6_fp16_10pct.json
CK=./scratch/c2c/ckpt/S_self_0.6+0.6_fp16_10pct
D=mmlu-redux,openbookqa,ai2-arc
SH=Qwen/Qwen3-0.6B
PAT='SFT_train.py --config .*S_self.* --seed 43'

echo "perf_probes: waiting for S s43 to start $(date -u +%FT%TZ)"
until pid=$(pgrep -f "$PAT" | head -1) && [ -n "$pid" ]; do sleep 60; done
echo "perf_probes: S s43 pid=$pid started; stopping it before step 1 $(date -u +%FT%TZ)"
kill "$pid"
sleep 20
pgrep -f "$PAT" >/dev/null && { kill -9 "$pid" 2>/dev/null; sleep 5; }
# let the old chain's train.sh/eval chain unwind (train rc!=0 skips its eval)
until ! pgrep -f 'eval_released.sh --approach S' >/dev/null && ! pgrep -f 'SFT_train.py' >/dev/null; do sleep 10; done
echo "perf_probes: card free $(date -u +%FT%TZ)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader

probe() { # name, extra args...
  local name=$1; shift
  echo "== probe $name $(date -u +%FT%TZ)"
  bash "$HERE/train.sh" --recipe "$R" --seed 43 --max-steps 3 --run "perfprobe-$name" "$@" 2>&1 \
    | tr '\r' '\n' | grep -E 's/it\]|\[fp16\]|\[perf\]|C2C_FP16|OutOfMemory|train: (rc|OK|FAIL)' | tail -8
}
probe cpuadam-b1 --cpu-adam
probe cpuadam-b2 --cpu-adam --per-device-batch 2 --grad-accum 128
probe cpuadam-b4 --cpu-adam --per-device-batch 4 --grad-accum 64

echo "perf_probes: relaunching S s43 at s42 settings $(date -u +%FT%TZ)"
bash "$HERE/train.sh" --recipe "$R" --seed 43 && \
  bash "$HERE/eval_released.sh" --approach S --modes rosetta --datasets "$D" --checkpoint "$CK-s43/final" --sharer "$SH" --seed 43
