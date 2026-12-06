#!/usr/bin/env python3
"""Unrounded tier 2 point contrasts (soft/reader minus text/writer, and the random-order AURC reference) from the
exported per-item rows. Point values only; the intervals are those of freeze/tier2/rescore_2x2.json.

    CUDA_VISIBLE_DEVICES= nice -n 15 python3 scripts/analysis/revision_2026_12_05/tier2_unrounded.py
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("verify_per_item", ROOT / "scripts/analysis/verify_per_item.py")
v = importlib.util.module_from_spec(spec)
sys.modules["verify_per_item"] = v
spec.loader.exec_module(v)
D = ROOT / "experiments/per_item"
for f in ("confab_fresh", "joint_fresh_key"):
    data = v.tier2_data(v.read(D, f"tier2/{f}.jsonl.gz"))
    ids = data["ids"]
    for t in (0.5, 1.5):
        cv = v.t2.curves_at(data, ids, data["soft"][t])
        a = {k: v.rc.aurc(*c) for k, c in cv.items()}
        acc = {k: sum(c[1]) / len(c[1]) for k, c in cv.items()}
        print(f, "T", t, "n", len(ids),
              {k: round(a[k], 6) for k in ("text/writer", "text/reader", "soft/writer", "soft/reader")},
              "soft/reader - text/writer", round(a["soft/reader"] - a["text/writer"], 6),
              "soft/writer - text/writer", round(a["soft/writer"] - a["text/writer"], 6),
              "soft/reader - text/reader", round(a["soft/reader"] - a["text/reader"], 6),
              "acc text", round(acc["text/writer"], 6), "acc soft", round(acc["soft/reader"], 6),
              "random-order expected AURC (text) = 1 - acc =", round(1 - acc["text/writer"], 6))
