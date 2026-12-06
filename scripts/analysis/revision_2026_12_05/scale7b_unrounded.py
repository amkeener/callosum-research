#!/usr/bin/env python3
"""Unrounded 7B (P1) point contrasts under both registered scorings, three data seeds, from the exported per-item
rows (the code path of verify_per_item.verify_scale7b_seed). Point values only.

    CUDA_VISIBLE_DEVICES= nice -n 15 python3 scripts/analysis/revision_2026_12_05/scale7b_unrounded.py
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
PAIRS = [("soft/final_margin", "textwu/logp_sum"), ("soft/final_margin", "text/final_margin"),
         ("soft/logp_sum", "text/logp_sum"), ("text/final_margin", "text/logp_sum"),
         ("soft/final_margin", "soft/logp_sum")]
for scoring in v.s7.SCORINGS:
    tot = 0.0
    for seed in (0, 1, 2):
        arms = {a: r for (_, a), r in v.chain_recs(v.read(D, f"scale7b/p1/test-s{seed}.jsonl.gz")).items()}
        ids = sorted(set.intersection(*(set(arms[a]) for a in ("text", "textwu", "soft"))))
        cv = {}
        for a in ("text", "textwu", "soft"):
            cv |= v.curves_for(v.s7.rescore(arms[a], scoring), ids, a)
        out = {f"{a} - {b}": round(v.rc.aurc(*cv[a]) - v.rc.aurc(*cv[b]), 6) for a, b in PAIRS}
        tot += out["soft/final_margin - textwu/logp_sum"]
        print(scoring, "seed", seed, "n", len(ids), out)
    print(scoring, "mean D", round(tot / 3, 6))
