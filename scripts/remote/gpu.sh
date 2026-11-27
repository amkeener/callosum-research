#!/usr/bin/env bash
# gpu.sh - one-screen health check of the GPU host before launching work.
#
#   scripts/remote/gpu.sh [host]        default: $CALLOSUM_GPU_HOST or dl385
#
# Prints: GPU name/VRAM used/free/util/temp, running GPU processes, load, free RAM,
# free space on scratch and HF cache, and whether the project venv has torch.
# Exit: 0 ok, 3 unreachable, 4 nvidia-smi failed (driver down or no GPU).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$HERE/lib.sh"
host="${1:-${CALLOSUM_GPU_HOST:-dl385}}"
rh_resolve "$host" || exit 2

rh_ssh 40 "
set +e
echo '== $host =='
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader || { echo 'nvidia-smi FAILED'; exit 4; }
procs=\$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
if [ -n \"\$procs\" ]; then echo 'gpu procs:'; echo \"\$procs\"; else echo 'gpu procs: none'; fi
echo \"load: \$(cut -d' ' -f1-3 /proc/loadavg)   free ram: \$(free -g | awk '/Mem:/{print \$7\"G\"}')\"
df -h '${RH_SCRATCH}' '${RH_HF_HOME}' 2>/dev/null | awk 'NR>1{print \"disk \" \$6 \": \" \$4 \" free\"}'
if [ -x '${RH_VENV}/bin/python' ]; then
  '${RH_VENV}/bin/python' -c 'import torch;print(\"torch\",torch.__version__,\"cuda\",torch.version.cuda,\"available\",torch.cuda.is_available())' 2>/dev/null || echo 'venv: torch import FAILED'
else
  echo 'venv: not bootstrapped (scripts/dl385/bootstrap-env.sh)'
fi
" ; rc=$?
[ "$rc" = 255 ] && { echo "gpu.sh: $host unreachable" >&2; exit 3; }
exit "$rc"
