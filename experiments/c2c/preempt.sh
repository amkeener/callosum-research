#!/usr/bin/env bash
# preempt.sh - claim the GPU from a background preemptible run (preemptible.sh), then give it back.
#
#   bash experiments/c2c/preempt.sh request [--timeout-min 120]   # blocks until the card is free
#   bash experiments/c2c/preempt.sh release
#   bash experiments/c2c/preempt.sh status
#   bash experiments/c2c/preempt.sh hold      # park the run (PAUSED) until `unhold`: a detached sleeper holds the claim
#   bash experiments/c2c/preempt.sh unhold
#
# The preempt file ($CALLOSUM_SCRATCH/c2c/PREEMPT) lists the pids holding a claim, one per line.
# While it is non-empty the preemptible trainer saves at the end of its current optimizer step and
# exits 75, and preemptible.sh waits. request adds the caller's parent pid (the launching script)
# and waits until the driver reports PAUSED, DONE or FAILED; release removes that pid and deletes
# the file once no live holder is left. A holder that died without releasing is pruned by the
# driver. chain.sh calls request at start and release on exit, so every chain yields automatically.
# The driver's eval stage (~1 h) is not preemptible; request waits through it.
#
# Exit: 0 ok (card free, or no preemptible run active), 1 timed out waiting, 2 usage.
set -uo pipefail
SCRATCH="${CALLOSUM_SCRATCH:-./scratch}"
PREEMPT="${C2C_PREEMPT_FILE_PATH:-$SCRATCH/c2c/PREEMPT}"
STATE="$SCRATCH/c2c/preemptible.state"
HOLD="$SCRATCH/c2c/preempt.hold"   # pid of the detached sleeper from `hold`
holder="${PREEMPT_HOLDER:-$PPID}"
cmd="${1:-}"; shift || true
timeout_min=120
while [ $# -gt 0 ]; do
  case "$1" in
    --timeout-min) timeout_min="$2"; shift 2 ;;
    *) echo "preempt: unknown arg $1" >&2; exit 2 ;;
  esac
done

# an empty state file (a set_state that hit ENOSPC, 2026-10-26) reads as NONE, not as "wait forever"
state() { local s; s=$([ -f "$STATE" ] && awk '{print $1}' "$STATE"); echo "${s:-NONE}"; }

case "$cmd" in
  request)
    case "$(state)" in NONE|DONE|FAILED) echo "preempt: no preemptible run active"; exit 0 ;; esac
    mkdir -p "$(dirname "$PREEMPT")"
    grep -qx "$holder" "$PREEMPT" 2>/dev/null || echo "$holder" >> "$PREEMPT"
    echo "preempt: claim by pid $holder; waiting for the background run to yield ($(state))"
    deadline=$(( $(date +%s) + timeout_min * 60 ))
    while :; do
      case "$(state)" in PAUSED|DONE|FAILED|NONE) break ;; esac
      [ "$(date +%s)" -gt "$deadline" ] && { echo "preempt: still $(state) after ${timeout_min} min" >&2; exit 1; }
      sleep 15
    done
    echo "preempt: card free ($(state)) $(date -u +%FT%TZ)" ;;
  release)
    if [ -f "$PREEMPT" ]; then
      grep -vx "$holder" "$PREEMPT" > "$PREEMPT.tmp" || true
      live=$(while read -r p; do kill -0 "$p" 2>/dev/null && echo "$p"; done < "$PREEMPT.tmp")
      if [ -z "$live" ]; then rm -f "$PREEMPT" "$PREEMPT.tmp"; echo "preempt: released; background run may resume"
      else echo "$live" > "$PREEMPT"; rm -f "$PREEMPT.tmp"; echo "preempt: released pid $holder; still held by $(echo $live)"; fi
    else
      echo "preempt: no claim held"
    fi ;;
  status)
    echo "preemptible: $(cat "$STATE" 2>/dev/null || echo NONE)"
    if [ -f "$PREEMPT" ]; then echo "claims: $(tr '\n' ' ' < "$PREEMPT")"; else echo "claims: none"; fi
    [ -f "$HOLD" ] && echo "hold: pid $(cat "$HOLD") ($(kill -0 "$(cat "$HOLD")" 2>/dev/null && echo live || echo dead))" ;;
  hold)
    # 2026-10-26 (Andrew): L32-full parked until phase 1 is complete. Chains still request/release
    # around this claim; the run resumes only after `unhold`.
    if [ -f "$HOLD" ] && kill -0 "$(cat "$HOLD")" 2>/dev/null; then echo "preempt: already held by pid $(cat "$HOLD")"; exit 0; fi
    mkdir -p "$(dirname "$PREEMPT")"
    setsid nohup sleep 2147483647 >/dev/null 2>&1 < /dev/null &
    hpid=$!
    echo "$hpid" > "$HOLD"
    PREEMPT_HOLDER="$hpid" bash "$0" request --timeout-min "$timeout_min"
    echo "preempt: held by sleeper pid $hpid; release with: preempt.sh unhold" ;;
  unhold)
    if [ ! -f "$HOLD" ]; then echo "preempt: no hold"; exit 0; fi
    hpid=$(cat "$HOLD")
    kill "$hpid" 2>/dev/null
    rm -f "$HOLD"
    PREEMPT_HOLDER="$hpid" bash "$0" release ;;
  *) echo "usage: preempt.sh request [--timeout-min N] | release | status | hold | unhold" >&2; exit 2 ;;
esac
