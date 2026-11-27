#!/usr/bin/env bash
# freeform_run.sh - note appendix A2: the four closed-book arms (receiver, sharer, A rosetta, E rosetta
# with the previous item's sharer prompt) on triviaqa-cb and nq-open, one eval_released.sh process per
# arm, all four sharing the card (batch-1 generation is launch-bound; each process holds ~2 GB).
# Runs ON dl385. The caller holds the GPU claim (preempt.sh hold / unhold) around it.
#
#   bash experiments/c2c/freeform_run.sh [--limit N] [--print]
#
# Logs: $CALLOSUM_SCRATCH/c2c/logs/freeform-<arm>[-limN].log; jobs resume through eval_released.sh
# done-markers. Exit: 0 all arms ok, 1 an arm failed.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRATCH="${CALLOSUM_SCRATCH:-./scratch}"
DS="triviaqa-cb,nq-open"
limit=""; print=0
while [ $# -gt 0 ]; do
  case "$1" in
    --limit) limit="$2"; shift 2 ;;
    --print) print=1; shift ;;
    *) echo "freeform_run: unknown arg $1" >&2; exit 1 ;;
  esac
done
extra=(); sfx=""
[ -n "$limit" ] && { extra=(--limit "$limit"); sfx="-lim$limit"; }
[ $print = 1 ] || mkdir -p "$SCRATCH/c2c/logs"
declare -A ARM=(
  [receiver]="--approach A --modes receiver"
  [sharer]="--approach A --modes sharer"
  [A]="--approach A --modes rosetta"
  [E]="--approach E --modes rosetta --source-shuffle prev"
)
pids=()
t0=$(date +%s)
for arm in receiver sharer A E; do
  # shellcheck disable=SC2086
  cmd=(bash "$HERE/eval_released.sh" ${ARM[$arm]} --datasets "$DS" "${extra[@]}")
  log="$SCRATCH/c2c/logs/freeform-$arm$sfx.log"
  echo "+ ${cmd[*]} > $log"
  [ $print = 1 ] && continue
  "${cmd[@]}" > "$log" 2>&1 &
  pids+=($!)
done
[ $print = 1 ] && exit 0
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "freeform_run: rc=$rc wall $(( $(date +%s) - t0 ))s $(date -u +%FT%TZ)"
exit $rc
