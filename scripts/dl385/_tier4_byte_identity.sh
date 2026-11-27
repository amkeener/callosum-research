#!/usr/bin/env bash
# _tier4_byte_identity.sh - tier 4 plan step 5: tiers 1, 1_v4, 2 and 3 still regenerate byte-identically.
#
#   bash scripts/dl385/_tier4_byte_identity.sh [--out DIR] [--tiers "tier1 tier1_v4 tier2 tier3"]
#                                               [--clevr-root DIR] [--print]
#
# Regenerates each tier with its own generator CLI and committed config into a scratch dir (default
# $CALLOSUM_SCRATCH/tier4/byte_identity/<UTC time>), never into data/, then compares the sha256 of every file listed
# in data/<tier>/manifest.json with the regenerated <name>.jsonl. Generators and configs are only read.
#   tier1     python -m callosum.data.tier1 --config configs/data/tier1.yaml
#   tier1_v4  python -m callosum.data.tier1 --config configs/data/tier1_v4.yaml   (same generator, its own config)
#   tier2     python -m callosum.data.tier2 --config configs/data/tier2.yaml      (Qwen3-0.6B tokenizer; the confirm
#             set and B3 files are part of that config, so every one of the 40 manifest files is regenerated)
#   tier3     python -m callosum.data.tier3 --config configs/data/tier3.yaml --tier2 <regenerated tier2>
#             It reads the CLEVR-CoGenT scene and question JSON under generator.clevr_root (or --clevr-root) and
#             B3's tier 2 files; no image or cached feature is read (images are only used at feature-cache time),
#             so all 21 of its files (all jsonl) are regenerated and compared in full. A missing CLEVR root is exit 3.
# Run from the repo root of the checkout under test, with the project env sourced (venv, HF_HOME).
# Exit: 0 every file identical, 1 any diff (each one printed), 3 missing input (manifest, config, CLEVR root,
# tokenizer) or a generator that failed.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 3
PY="${PYTHON:-python3}"
OUT=""
TIERS="tier1 tier1_v4 tier2 tier3"
CLEVR=""
PRINT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --tiers) TIERS="$2"; shift 2 ;;
    --clevr-root) CLEVR="$2"; shift 2 ;;
    --print) PRINT=1; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "byte_identity: unknown argument $1" >&2; exit 3 ;;
  esac
done
OUT="${OUT:-${CALLOSUM_SCRATCH:-./scratch}/tier4/byte_identity/$(date -u +%Y%m%dT%H%M%SZ)}"
case "$OUT" in /path/to/local-judges*) echo "byte_identity: refusing to write under /path/to/local-judges" >&2; exit 3 ;; esac
case " $TIERS " in *" tier3 "*) case " $TIERS " in *" tier2 "*) ;; *)
  echo "byte_identity: tier3 is built from the regenerated tier2; add tier2 to --tiers" >&2; exit 3 ;; esac ;; esac

config_of() {
  case "$1" in
    tier1) echo configs/data/tier1.yaml ;;
    tier1_v4) echo configs/data/tier1_v4.yaml ;;
    tier2) echo configs/data/tier2.yaml ;;
    tier3) echo configs/data/tier3.yaml ;;
    *) return 1 ;;
  esac
}

gen_cmd() {  # the generator command for tier $1 writing into $2
  local t="$1" out="$2" cfg
  cfg="$(config_of "$t")" || return 1
  case "$t" in
    tier1|tier1_v4) echo "$PY -m callosum.data.tier1 --config $cfg --out $out" ;;
    tier2) echo "$PY -m callosum.data.tier2 --config $cfg --out $out" ;;
    tier3) echo "$PY -m callosum.data.tier3 --config $cfg --tier2 $OUT/tier2 --out $out${CLEVR:+ --clevr-root $CLEVR}" ;;
  esac
}

missing=()
for t in $TIERS; do
  cfg="$(config_of "$t")" || { echo "byte_identity: unknown tier $t" >&2; exit 3; }
  [ -f "$cfg" ] || missing+=("$cfg")
  [ -f "data/$t/manifest.json" ] || missing+=("data/$t/manifest.json")
done
case " $TIERS " in *" tier3 "*)
  root="${CLEVR:-$("$PY" -c 'import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))["generator"]["clevr_root"])' configs/data/tier3.yaml 2>/dev/null)}"
  [ -n "$root" ] && [ -d "$root/scenes" ] && [ -d "$root/questions" ] || missing+=("CLEVR root ${root:-?} (scenes/, questions/)")
  ;;
esac

if [ "$PRINT" = 1 ]; then
  echo "byte_identity: out=$OUT tiers=[$TIERS]"
  for t in $TIERS; do
    echo "  $(gen_cmd "$t" "$OUT/$t")"
    echo "  compare data/$t/manifest.json files -> $OUT/$t/<name>.jsonl"
  done
  [ ${#missing[@]} -eq 0 ] || echo "  MISSING: ${missing[*]}"
  exit 0
fi
if [ ${#missing[@]} -gt 0 ]; then
  echo "byte_identity: missing ${missing[*]}" >&2
  exit 3
fi

mkdir -p "$OUT" || exit 3
for t in $TIERS; do
  cmd="$(gen_cmd "$t" "$OUT/$t")"
  echo "== $t: $cmd"
  # shellcheck disable=SC2086
  nice -n 19 $cmd > "$OUT/$t.log" 2>&1
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "byte_identity: $t generator failed (exit $rc); log $OUT/$t.log" >&2
    tail -5 "$OUT/$t.log" >&2
    exit 3
  fi
done

status=0
for t in $TIERS; do
  "$PY" - "data/$t/manifest.json" "$OUT/$t" "$t" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest, out, tier = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), sys.argv[3]
bad = 0
for name, entry in manifest["files"].items():
    p = out / f"{name}.jsonl"
    if not p.is_file():
        print(f"DIFF {tier}/{name}: not regenerated")
        bad += 1
        continue
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != entry["sha256"]:
        print(f"DIFF {tier}/{name}: sha256 {got[:12]} != manifest {entry['sha256'][:12]}")
        bad += 1
print(f"{tier}: {len(manifest['files']) - bad}/{len(manifest['files'])} files identical")
sys.exit(1 if bad else 0)
PY
  [ $? -eq 0 ] || status=1
done
if [ "$status" = 0 ]; then
  echo "byte_identity: every file identical ($TIERS) -> $OUT"
else
  echo "byte_identity: DIFFERENCES found (see DIFF lines); scratch $OUT" >&2
fi
exit "$status"
