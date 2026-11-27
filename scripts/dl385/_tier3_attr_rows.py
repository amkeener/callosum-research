#!/usr/bin/env python3
"""_tier3_attr_rows.py - the C8 bar's test set (Ender 2026-10-30): zero-hop single-attribute CLEVR questions on held-out scenes.

    python3 scripts/dl385/_tier3_attr_rows.py [--data data/tier3] [--questions CLEVR_valA_questions.json]
        [--min-rows 1000] [--print]

Held-out scenes = the valA images of the tier 3 test files (no overlay, so their pass-1 features are cached), minus
every image any *_val or *_train file uses. Every CLEVR valA question on those images whose program is scene ->
filter_* / unique -> query_colour|size|material|shape (`_tier3_c8_gate.is_attr_query`) becomes a row of
`vqa_attr_test.jsonl` in the vqa row format (row_type vqa, owner image). Deterministic (sorted by image, question
index). Exit: 0 written, 1 fewer than --min-rows, 3 inputs missing.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

QUESTIONS = "./scratch/clevr/CLEVR_CoGenT_v1.0/questions/CLEVR_valA_questions.json"


def _gate():
    spec = importlib.util.spec_from_file_location("gate", Path(__file__).with_name("_tier3_c8_gate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def build(data: Path, questions: list[dict]) -> list[dict]:
    is_attr = _gate().is_attr_query
    test_imgs: dict[int, str] = {}
    used_elsewhere: set[int] = set()
    for p in sorted(data.glob("*.jsonl")):
        if p.stem == "vqa_attr_test":
            continue
        for r in _rows(p):
            if r.get("image_split") != "valA" or r.get("image_index") is None:
                continue
            if p.stem.endswith("_test") and not r.get("overlay"):
                test_imgs[r["image_index"]] = r["image"]
            elif not p.stem.endswith("_test"):
                used_elsewhere.add(r["image_index"])
    held = {i: im for i, im in test_imgs.items() if i not in used_elsewhere}
    qs = sorted((q for q in questions if q["image_index"] in held and is_attr(q["program"])),
                key=lambda q: (q["image_index"], q["question_index"]))
    return [{"id": f"t3-vqa_attr_test-{n:06d}", "split": "vqa_attr_test", "row_type": "vqa", "owner": "image",
             "question": q["question"], "answer": q["answer"], "image": held[q["image_index"]], "image_split": "valA",
             "image_index": q["image_index"], "overlay": None, "inline": False,
             "question_family_index": q["question_family_index"], "question_index": q["question_index"],
             "keys": [held[q["image_index"]]]} for n, q in enumerate(qs)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/tier3")
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--min-rows", type=int, default=1000)
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    data, qp = Path(a.data), Path(a.questions)
    if not data.is_dir() or not qp.is_file():
        print("attr-rows: data dir or questions JSON missing", file=sys.stderr)
        return 3
    rows = build(data, json.loads(qp.read_text())["questions"])
    imgs = {r["image_index"] for r in rows}
    print(json.dumps({"rows": len(rows), "images": len(imgs), "min_rows": a.min_rows}))
    if len(rows) < a.min_rows:
        return 1
    if not a.print:
        (data / "vqa_attr_test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
