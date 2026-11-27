#!/usr/bin/env bash
# run.sh - sync the repo to a host, then run one command there inside the project
# environment, streaming output and keeping a log.
#
#   scripts/remote/run.sh [--no-sync] [--timeout <s>] [--bg] <host> <command...>
#
#   --no-sync    skip the rsync (the remote already has what it needs)
#   --timeout    seconds before the ssh call is killed (default 3600)
#   --bg         start the command detached on the remote under nohup and return at
#                once; its output goes to <scratch>/logs/<UTC>.log on the remote, and
#                the path is printed. Use for training runs. The job runs under setsid
#                so sshd does not wait on it (without it the launch call hung until
#                its 60 s timeout even though the job had started).
#
# The command runs as: cd <repo> && . scripts/remote/env.sh && nice -n <N> bash -c '<command>'
# The local log is logs/remote/<host>-<UTC>.log (gitignored).
# Exit: the remote command's status; 2 usage; 3 unreachable; 124 timeout.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$HERE/lib.sh"

sync=1; t=3600; bg=0
while [ $# -gt 0 ]; do
  case "$1" in
    --no-sync) sync=0; shift ;;
    --timeout) t="${2:-}"; shift 2 ;;
    --bg) bg=1; shift ;;
    --) shift; break ;;
    -*) echo "run.sh: unknown flag $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
host="${1:-}"; shift || true
[ -n "$host" ] && [ $# -gt 0 ] || { echo "usage: run.sh [--no-sync] [--timeout s] [--bg] <host> <command...>" >&2; exit 2; }
rh_resolve "$host" || exit 2

if [ "$sync" = 1 ]; then
  "$HERE/sync.sh" "$host" || exit $?
fi

cmd="$*"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$RH_ROOT/logs/remote"
local_log="$RH_ROOT/logs/remote/$host-$stamp.log"

# Quote the user command once for the remote shell.
q=$(printf '%q' "$cmd")
if [ "$bg" = 1 ]; then
  remote_log="${RH_SCRATCH:-\$HOME}/logs/$stamp.log"
  remote="mkdir -p '${RH_SCRATCH:-\$HOME}/logs' && cd '$RH_REPO' && . scripts/remote/env.sh && nohup setsid nice -n $RH_NICE bash -c $q > '$remote_log' 2>&1 < /dev/null & echo \$! ; echo '$remote_log'"
  out=$(rh_ssh 60 "$remote") || { rc=$?; echo "run.sh: launch failed rc=$rc" >&2; exit $rc; }
  pid=$(printf '%s\n' "$out" | sed -n 1p); rlog=$(printf '%s\n' "$out" | sed -n 2p)
  echo "started on $host pid=$pid log=$rlog" | tee "$local_log"
  echo "tail it:  scripts/remote/run.sh --no-sync $host 'tail -f $rlog'"
  exit 0
fi

remote="cd '$RH_REPO' && . scripts/remote/env.sh && nice -n $RH_NICE bash -c $q"
{
  echo "# $stamp $host ($RH_USER@$RH_IP) nice=$RH_NICE"
  echo "# $cmd"
} > "$local_log"
rh_ssh "$t" "$remote" 2>&1 | tee -a "$local_log"
rc=${PIPESTATUS[0]}
echo "# rc=$rc" >> "$local_log"
[ "$rc" = 124 ] && echo "run.sh: timed out after ${t}s (log $local_log)" >&2
exit "$rc"
