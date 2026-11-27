#!/usr/bin/env bash
# sync.sh - push this checkout to a remote host's repo path with rsync.
#
#   scripts/remote/sync.sh <host> [--dry-run]
#
# What it does: rsync -az --delete from the repo root to <host>:<repo>/, excluding
# the paths in scripts/remote/rsync-exclude. .git IS synced so `git log -1` on the
# remote names the head that was run. Creates the remote directory if missing.
# Exit: 0 synced, 1 rsync failed, 2 usage/unknown host, 3 host unreachable.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$HERE/lib.sh"

host="${1:-}"; shift || true
dry=""
for a in "$@"; do case "$a" in --dry-run|-n) dry="--dry-run" ;; *) echo "sync.sh: unknown arg $a" >&2; exit 2 ;; esac; done
[ -n "$host" ] || { echo "usage: sync.sh <host> [--dry-run]" >&2; exit 2; }
rh_resolve "$host" || exit 2

rh_ssh 20 "mkdir -p '$RH_REPO'" >/dev/null 2>&1 || { echo "sync.sh: $host ($RH_IP) unreachable" >&2; exit 3; }

rsync -az --delete ${dry:+$dry -v} \
  --exclude-from="$HERE/rsync-exclude" \
  -e "ssh -o BatchMode=yes -o ConnectTimeout=10" \
  "$RH_ROOT/" "$RH_USER@$RH_IP:$RH_REPO/" || { echo "sync.sh: rsync failed" >&2; exit 1; }

local_head=$(git -C "$RH_ROOT" rev-parse --short HEAD 2>/dev/null || echo "no-git")
echo "synced $RH_ROOT -> $host:$RH_REPO (head $local_head)${dry:+ [dry run]}"
