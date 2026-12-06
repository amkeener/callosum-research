#!/usr/bin/env python3
"""Post hoc (exploratory) fixed-gate channel contrasts at tier 4, from the exported per-item rows alone.

Reproduces independent audit 2's fixed-reader-margin channel contrast (soft minus text, both arms gated on the
final reader's margin) on the confabulation set, oracle routing, N = 2 / 4 / 8, and prints the four fixed-gate
cells (text/writer, text/reader, soft/writer, soft/reader), the combined rank gate, and the other paired contrasts
of the 2x2, for both specialist sets.

Bootstrap: the production one (`scripts/dl385/_tier2_risk_coverage.boot`): subject-clustered, random.Random(0),
1,000 draws, the same draws on both sides of a paired difference. As a self-check the script first reproduces the
committed interval of `c3soft/final_margin - c6/logp_sum` in `freeze/tier4/compose{,_u}/rc_oracle_n{N}.json`.

CPU only, no torch:
    CUDA_VISIBLE_DEVICES= nice -n 15 python3 scripts/analysis/revision_2026_12_05/fixed_margin_contrasts.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("verify_per_item", ROOT / "scripts/analysis/verify_per_item.py")
v = importlib.util.module_from_spec(spec)
sys.modules["verify_per_item"] = v
spec.loader.exec_module(v)

PER_ITEM = ROOT / "experiments/per_item"
CELLS = {"text/writer": "c6/logp_sum", "text/reader": "c6/final_margin",
         "soft/writer": "c3soft/logp_sum", "soft/reader": "c3soft/final_margin",
         "text/combo_rank": "c6/combo_rank", "soft/combo_rank": "c3soft/combo_rank"}
PAIRS = [("soft/reader", "text/reader"),   # channel, reader margin held fixed (audit 2's contrast)
         ("soft/writer", "text/writer"),   # channel, writer confidence held fixed
         ("text/reader", "text/writer"),   # gate, text channel held fixed
         ("soft/reader", "soft/writer"),   # gate, soft channel held fixed
         ("soft/reader", "text/writer"),   # the registered Q8 contrast (both change)
         ("soft/combo_rank", "soft/reader"),
         ("text/combo_rank", "text/writer"),
         ("text/combo_rank", "soft/reader")]
N_BOOT = 1000


def main() -> int:
    out: dict = {"bootstrap": "subject-clustered, random.Random(0), 1000 draws, paired (production rc.boot)",
                 "status": "post hoc / exploratory; contrast soft/reader - text/reader attributed to independent audit 2",
                 "sets": {}}
    ok = True
    for spec_set, sub in v.TIER4_SETS.items():
        for n in v.TIER4_NS:
            stem = f"rc_oracle_n{n}"
            want = json.loads((ROOT / "freeze/tier4" / sub / f"{stem}.json").read_text())[f"n{n}_confab"]
            recs = v.chain_recs(v.read(PER_ITEM, f"tier4/{spec_set}/{stem}.jsonl.gz"))
            for split in (f"n{n}_confab", f"n{n}_joint_test2", f"n{n}_joint_test3"):
                by = {a: recs[(split, a)] for a in ("c6", "c3soft")}
                ids = sorted(set(by["c6"]) & set(by["c3soft"]))
                keys = [by["c6"][i]["keys"] for i in ids]
                cv: dict = {}
                for a in by:
                    cv |= v.curves_for(by[a], ids, a)
                cells = {name: cv[k] for name, k in CELLS.items()}
                point = {name: v.rc.aurc(*c) for name, c in cells.items()}
                # the production bootstrap with its final 4-dp rounding switched off, so that a value is rounded once;
                # `ci` is the production (4-dp) form used for the self-check, `ci_raw` the unrounded percentiles
                v.rc.round = lambda x, nd=None: x
                try:
                    ci_raw = v.rc.boot(cells, keys, PAIRS, N_BOOT)
                finally:
                    del v.rc.round
                ci = {k: [round(x, 4) for x in iv] for k, iv in ci_raw.items()}
                res = {"n_items": len(ids), "T_soft": by["c3soft"][ids[0]]["T"],
                       "accuracy": {a: sum(by[a][i]["correct"] for i in ids) / len(ids) for a in by},
                       "cells": {name: {"aurc": point[name], "ci95": ci[name], "ci95_unrounded": ci_raw[name]}
                                 for name in CELLS},
                       "paired": {f"{a} - {b}": {"diff": point[a] - point[b], "ci95": ci[f"{a} - {b}"],
                                                 "ci95_unrounded": ci_raw[f"{a} - {b}"]} for a, b in PAIRS}}
                if split.endswith("_confab"):
                    got = ci["soft/reader - text/writer"]
                    committed = want["aurc_ci"]["c3soft/final_margin - c6/logp_sum"]
                    res["self_check"] = {"committed": committed, "recomputed": got, "equal": got == committed}
                    ok &= got == committed
                out["sets"].setdefault(spec_set, {}).setdefault(f"N={n}", {})[split] = res
                print(f"\n{spec_set} N={n} {split} (n={len(ids)}, T={res['T_soft']}, "
                      f"acc text {res['accuracy']['c6']:.4f} soft {res['accuracy']['c3soft']:.4f})")
                for name in CELLS:
                    print(f"  {name:16s} AURC {point[name]:.6f}  [{ci_raw[name][0]:.6f}, {ci_raw[name][1]:.6f}]")
                for a, b in PAIRS:
                    k = f"{a} - {b}"
                    print(f"  {k:30s} {point[a] - point[b]:+.6f}  [{ci_raw[k][0]:+.6f}, {ci_raw[k][1]:+.6f}]")
                if "self_check" in res:
                    print(f"  self-check vs committed Q8 interval: {res['self_check']}")
    (ROOT / "experiments/revision_2026_12_05" / "fixed_margin_contrasts.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\nself-check all equal:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
