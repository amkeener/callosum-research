"""Idempotent text patcher: add the shuffled-sharer hook to C2C's rosetta/model/wrapper.py.

  python patch_controls.py <clone_dir> [--check] [--print]

Inserts (1) an import of rosetta.utils.source_shuffle and (2) one call just before the sharer
prefill in RosettaModel.forward, after the per-model / backward-compatibility input selection.
With C2C_SOURCE_SHUFFLE unset the hook returns its inputs unchanged, so approach A/C behaviour
is byte-identical. Exit: 0 applied (or already applied), 3 not applied (--check), 5 anchor not
found, 1 other error. Python 3.10, stdlib only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

MARKER = "from rosetta.utils.source_shuffle import maybe_shuffle_source as _maybe_shuffle_source"
ANCHOR = "model = self.model_list[source_model_idx]"
IMPORT_AFTER = "from rosetta.model.projector import"
HOOK_LINES = (
    "# Callosum controls hook: shuffled-sharer control (no-op unless C2C_SOURCE_SHUFFLE is set)",
    "source_prefill_input_ids, source_prefill_attention_mask = _maybe_shuffle_source(",
    "    source_prefill_input_ids, source_prefill_attention_mask,",
    "    getattr(self.model_list[source_model_idx].config, 'pad_token_id', None))",
)


def is_applied(text: str) -> bool:
    return MARKER in text


def patch_text(text: str) -> Optional[str]:
    """Return the patched text, the same text if already applied, or None if the anchor is missing."""
    if is_applied(text):
        return text
    lines = text.splitlines(keepends=True)
    anchor_idx = [i for i, line in enumerate(lines) if line.strip() == ANCHOR]
    if len(anchor_idx) != 1:
        return None
    i = anchor_idx[0]
    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    hook = [indent + h + "\n" for h in HOOK_LINES]
    lines[i:i] = hook
    imp_idx = [j for j, line in enumerate(lines) if line.startswith(IMPORT_AFTER)]
    if not imp_idx:
        # fall back to the last top-level import before the first class/def
        for j, line in enumerate(lines):
            if line.startswith(("class ", "def ")):
                break
            if line.startswith(("import ", "from ")):
                imp_idx = [j]
    if not imp_idx:
        return None
    lines.insert(imp_idx[-1] + 1, MARKER + "\n")
    return "".join(lines)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clone", help="C2C clone directory (or a wrapper.py path)")
    ap.add_argument("--check", action="store_true", help="report only: 0 applied, 3 not applied")
    ap.add_argument("--print", action="store_true", help="show what would change, write nothing")
    a = ap.parse_args(argv)
    p = Path(a.clone)
    target = p if p.name == "wrapper.py" else p / "rosetta" / "model" / "wrapper.py"
    if not target.exists():
        print(f"patch_controls: {target} not found", file=sys.stderr)
        return 1
    text = target.read_text()
    if a.check:
        print(f"patch_controls: {'applied' if is_applied(text) else 'not applied'} ({target})")
        return 0 if is_applied(text) else 3
    if is_applied(text):
        print(f"patch_controls: already applied ({target})")
        return 0
    new = patch_text(text)
    if new is None:
        print(f"patch_controls: anchor {ANCHOR!r} or import anchor not found exactly once in {target}", file=sys.stderr)
        return 5
    if a.print:
        print(f"patch_controls: would insert {len(HOOK_LINES)} hook lines before {ANCHOR!r} and the import after {IMPORT_AFTER!r}")
        return 0
    target.write_text(new)
    print(f"patch_controls: applied ({target})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
