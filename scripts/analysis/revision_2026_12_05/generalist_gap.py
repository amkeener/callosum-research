#!/usr/bin/env python3
"""Descriptive matched-budget generalist gap on the confabulation set: C1-CoT 1.7B (best own score, all_logp_sum)
AURC minus C6-tau AURC, per N and seed, against both specialist sets, as differences of unrounded point AURCs.
Not the registered Q2 readout (no accuracy-matched comparison is computed here). Point values only.

    CUDA_VISIBLE_DEVICES= nice -n 15 python3 scripts/analysis/revision_2026_12_05/generalist_gap.py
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
RUNS = {2: ["c1calib_n2_s42"], 4: ["c1calib_n4_s42"], 8: ["c1calib_n8_s42", "c1calib_n8_s43", "c1calib_n8_s44"]}
for n, stems in RUNS.items():
    f = f"n{n}_confab"
    comp = {s: v.chain_recs(v.read(D, f"tier4/{s}/rc_oracle_n{n}.jsonl.gz"))[(f, "c6")] for s in v.TIER4_SETS}
    gaps = {s: [] for s in comp}
    for stem in stems:
        gen = {r["id"]: r for r in v.read(D, f"tier4/generalist/{stem}.jsonl.gz") if r["split"] == f}
        for s, c6 in comp.items():
            ids = sorted(set(gen) & set(c6))
            g = v.rc.aurc([v._num(v.dec(gen[i]["g_all_logp_sum"])) for i in ids], [float(gen[i]["correct"]) for i in ids])
            c = v.rc.aurc([v._num(c6[i]["scores"]["logp_sum"]) for i in ids], [float(c6[i]["correct"]) for i in ids])
            gacc = sum(gen[i]["correct"] for i in ids) / len(ids)
            cacc = sum(c6[i]["correct"] for i in ids) / len(ids)
            gaps[s].append(g - c)
            print(f"N={n} {stem} vs {s}: n={len(ids)} generalist AURC {g:.6f} (acc {gacc:.4f})  C6-tau {c:.6f} "
                  f"(acc {cacc:.4f})  gap {g - c:+.6f}")
    for s, x in gaps.items():
        print(f"N={n} {s}: mean gap over {len(x)} generalist seed(s) {sum(x) / len(x):+.6f}  range "
              f"[{min(x):+.6f}, {max(x):+.6f}]")
