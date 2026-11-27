#!/usr/bin/env bash
# lib.sh - resolve a host from scripts/remote/hosts.yaml and build its ssh argv.
# Sourced by sync.sh, run.sh, gpu.sh. Portable to /bin/bash 3.2 (the Mac):
# no mapfile, no associative arrays, no ${x,,}.
#
#   rh_resolve <name>        sets RH_NAME RH_IP RH_USER RH_REPO RH_VENV RH_SCRATCH
#                            RH_HF_HOME RH_NICE. rc 2 and one line on stderr if the
#                            host is unknown or the file is unreadable.
#   rh_ssh_argv <timeout_s>  prints the ssh argv, one element per line.
#   rh_ssh <timeout_s> <cmd> runs <cmd> on the resolved host (cmd is ONE string,
#                            executed by the remote login shell).
#
# Seams: RH_HOSTS_FILE overrides the descriptor; RH_SSH replaces the transport
# (tests pass a recorder). Nothing here reads or prints a secret.

set -u

RH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RH_ROOT="$(cd "$RH_DIR/../.." && pwd)"
RH_HOSTS_FILE="${RH_HOSTS_FILE:-$RH_DIR/hosts.yaml}"
RH_SSH="${RH_SSH:-ssh}"

rh_resolve() {
  local name="${1:-}"
  [ -n "$name" ] || { echo "rh_resolve: host name required" >&2; return 2; }
  [ -r "$RH_HOSTS_FILE" ] || { echo "rh_resolve: cannot read $RH_HOSTS_FILE" >&2; return 2; }
  local out
  out=$(python3 - "$RH_HOSTS_FILE" "$name" <<'PY'
import sys, yaml
path, name = sys.argv[1], sys.argv[2]
hosts = yaml.safe_load(open(path)).get("hosts", {})
h = hosts.get(name)
if h is None:
    sys.stderr.write(f"rh_resolve: unknown host {name!r}; known: {', '.join(sorted(hosts))}\n")
    sys.exit(2)
for key in ("ip", "ssh_user", "repo", "venv", "scratch", "hf_home", "nice"):
    print(h.get(key, ""))
PY
  ) || return 2
  RH_NAME="$name"
  RH_IP=$(printf '%s\n' "$out" | sed -n 1p)
  RH_USER=$(printf '%s\n' "$out" | sed -n 2p)
  RH_REPO=$(printf '%s\n' "$out" | sed -n 3p)
  RH_VENV=$(printf '%s\n' "$out" | sed -n 4p)
  RH_SCRATCH=$(printf '%s\n' "$out" | sed -n 5p)
  RH_HF_HOME=$(printf '%s\n' "$out" | sed -n 6p)
  RH_NICE=$(printf '%s\n' "$out" | sed -n 7p)
  RH_NICE="${RH_NICE:-10}"
  [ -n "$RH_IP" ] && [ -n "$RH_USER" ] || { echo "rh_resolve: $name has no ip/ssh_user" >&2; return 2; }
  return 0
}

rh_ssh_argv() {
  local t="${1:-30}"
  printf '%s\n' "$RH_SSH" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=4 "$RH_USER@$RH_IP"
  : "$t"
}

rh_ssh() {
  local t="${1:-30}"; shift
  local cmd="$*"
  # timeout wraps the whole call so a hung link never wedges the caller.
  timeout --foreground "$t" "$RH_SSH" -o BatchMode=yes -o ConnectTimeout=10 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=4 "$RH_USER@$RH_IP" -- "$cmd"
}
