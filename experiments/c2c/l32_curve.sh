#!/usr/bin/env bash
# l32_curve.sh - learning curve for L32-full: as each checkpoint-<step> appears, merge it and run
# the receiver-mode eval (one tier 1 chain per step, so it queues on chain.lock and pauses L32).
#
#   scripts/remote/run.sh --bg dl385 'bash experiments/c2c/l32_curve.sh 500 1000 1500'
#
# Runs on dl385 for days, independent of any yoga session. Log: $SCRATCH/logs/l32_curve.log.
# Gives up on a step if L32's driver reaches DONE/FAILED without that checkpoint.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRATCH="${CALLOSUM_SCRATCH:-./scratch}"
CK="$SCRATCH/c2c/ckpt/L_lora_r32_0.6_fp16_full-s42"
STATE="$SCRATCH/c2c/preemptible.state"
log() { echo "$(date -u +%FT%TZ) $*" >> "$SCRATCH/logs/l32_curve.log"; }
cd "$ROOT" || exit 2
for step in "$@"; do
  log "waiting for checkpoint-$step"
  until [ -f "$CK/checkpoint-$step/adapter_model.safetensors" ] && [ -f "$CK/checkpoint-$step/training_state.pt" ]; do
    case "$(awk '{print $1}' "$STATE" 2>/dev/null)" in DONE|FAILED) log "driver finished without checkpoint-$step"; exit 1 ;; esac
    sleep 300
  done
  sleep 120  # let the save finish
  log "checkpoint-$step present; launching eval chain"
  L32_STEP=$step bash experiments/tier1/chain.sh --no-preflight --stages experiments/tier1/stages/l32_checkpoint.txt
  log "step $step chain rc=$?"
done
log "done"
