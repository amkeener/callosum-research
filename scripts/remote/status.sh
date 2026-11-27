#!/usr/bin/env bash
# status.sh - is the long-running work on the GPU host healthy? One ssh, one screen.
#
#   scripts/remote/status.sh [host]       default: $CALLOSUM_GPU_HOST or dl385
#
# Prints GPU util/memory, live training/eval/chain processes, the newest chain status
# (experiments/c2c/chain.sh), the newest train.log's last progress line and its age, and any
# train.log touched in the last 24 h that holds a failure signature (probe and *crashed* dirs
# are skipped: an OOM in a 3-step probe is a result, not an incident).
# Exit: 0 healthy, 1 newest chain FAILED/HUNG or a failing train.log found, 3 unreachable,
#       5 GPU idle while the newest chain is still open (work expected but nothing running);
#       not raised while preempt.sh hold parks the preemptible run on purpose.
# Meant for a periodic check (session cron on yoga, PushNotification on rc != 0) and /prime.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$HERE/lib.sh"
host="${1:-${CALLOSUM_GPU_HOST:-dl385}}"
rh_resolve "$host" || exit 2

rh_ssh 40 "
set +e
S='${RH_SCRATCH}'
echo \"== $host \$(date -u +%FT%TZ) ==\"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
util=\$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
procs=\$(pgrep -af 'SFT_trai[n].py|eval_relea[s]ed|chai[n].sh|lm_eva[l]|callosum.trai[n]|callosum.eva[l]' | grep -v pgrep | cut -c1-150)
if [ -n \"\$procs\" ]; then echo 'procs:'; echo \"\$procs\"; else echo 'procs: none'; fi
st=\$(ls -t \$S/logs/chain-*.status 2>/dev/null | head -1)
rc=0
if [ -n \"\$st\" ]; then
  echo \"chain: \$(basename \$st)\"; tail -3 \"\$st\" | sed 's/^/  /'
  last=\$(tail -1 \"\$st\")
  case \"\$last\" in *FAILED*|*HUNG*) rc=1 ;; *DONE*) ;; *) [ \"\${util:-0}\" -lt 5 ] && [ -z \"\$procs\" ] && rc=5 ;; esac
  # a deliberate park (preempt.sh hold) keeps the preemptible run PAUSED on purpose: not an incident
  if [ \$rc = 5 ] && [ -f \$S/c2c/preempt.hold ] && kill -0 \"\$(cat \$S/c2c/preempt.hold)\" 2>/dev/null; then
    echo \"hold: preemptible run parked by preempt.sh hold (pid \$(cat \$S/c2c/preempt.hold)); idle is intended\"; rc=0
  fi
else
  echo 'chain: no status file'
fi
tl=\$(ls -t \$S/c2c/ckpt/*/train.log 2>/dev/null | head -1)
if [ -n \"\$tl\" ]; then
  age=\$(( \$(date +%s) - \$(stat -c %Y \"\$tl\") ))
  echo \"newest train.log: \$tl (\$((age/60)) min old)\"
  tail -c 2000 \"\$tl\" | tr '\r' '\n' | grep -a 's/it' | tail -1 | cut -c1-120 | sed 's/^/  /'
fi
bad=\$(find \$S/c2c/ckpt -maxdepth 2 -name train.log -mmin -1440 -not -path '*crashed*' -not -path '*probe*' 2>/dev/null | xargs -r grep -l 'Traceback\|OutOfMemoryError\|train: FAILED\|FP16 OVERFLOW' 2>/dev/null)
if [ -n \"\$bad\" ]; then echo 'FAILURES (last 24 h):'; echo \"\$bad\" | sed 's/^/  /'; [ \$rc = 0 ] && rc=1; fi
echo \"status: rc=\$rc\"
exit \$rc
"; rc=$?
[ "$rc" = 255 ] && { echo "status.sh: $host unreachable" >&2; exit 3; }
exit "$rc"
