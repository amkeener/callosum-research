"""The public export: HTML comments leave the drafts, and the figure inputs it promises are in the repo."""
import importlib.util
import sys

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look the module up while it is being executed
    spec.loader.exec_module(mod)
    return mod


if not (ROOT / "scripts/release/build_public.py").is_file():  # the export tool is not part of the public copy
    pytest.skip("release tooling not present", allow_module_level=True)
bp = _load("scripts/release/build_public.py", "build_public")


def test_comment_on_its_own_line_takes_the_line():
    assert bp.strip_comments("a\n<!-- src -->\nb\n") == "a\nb\n"


def test_trailing_and_multiline_comment_keeps_the_text_and_the_break():
    assert bp.strip_comments("carrier. <!-- assumed from a\nscan; read A.8 -->\n\n## Refs\n") == "carrier.\n\n## Refs\n"


def test_inline_comment_leaves_one_space():
    assert bp.strip_comments("a <!-- x --> b\n") == "a b\n"


def test_text_without_comments_is_unchanged():
    t = "| a | b |\n|---|---|\n| 1 < 2 | -> |\n"
    assert bp.strip_comments(t) == t


def test_published_paths_cover_what_the_paper_names():
    assert "scripts/analysis" in bp.ALLOW and "freeze" in bp.ALLOW
    paper = (ROOT / "writeup/04-main-paper.md").read_text(encoding="utf-8")
    body = bp.strip_comments(paper[:paper.index(bp.STRIP_FROM["writeup/04-main-paper.md"])])
    assert "research/" not in body          # research notes are not published
    for name in ("tier2/diag/ladder_ood.json", "tier2/rescore_2x2.json", "tier4/s_of_n.json", "tier4/b_of_n8.json"):
        assert f"freeze/{name}" in body and (ROOT / "freeze" / name).is_file()
