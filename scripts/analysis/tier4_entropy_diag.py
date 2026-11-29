#!/usr/bin/env python3
"""Entropy-against-identity diagnostic on the tier 4 soft handoff: paired AURC of C3-soft with its tail permuted
(entropy kept, the alternatives' identity destroyed) and flattened (only the top-1 token and mass kept) against the
unmodified mixture, on the same rows with subject-clustered bootstrap draws (95 %). Reads the preds written by
`experiments/gpuq/entropy_diag.sh`.

    python3 scripts/analysis/tier4_entropy_diag.py [--dir DIR] [--n-boot 1000] [--json experiments/tier4/entropy_diag.json]

Exit: 0 ok, 3 preds missing.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T_SEL = {2: 1.5, 4: 1.5, 8: 2.0}  # the selected T per N (freeze compose_u/T_n{N}.json)
MODES = {"mix": "", "tailperm": ".tailperm", "tailflat": ".tailflat"}
SCORES = ("final_margin", "final_logp")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/dl385" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    scratch = os.environ.get("CALLOSUM_SCRATCH", "./scratch")
    ap.add_argument("--dir", default=os.path.join(scratch, "tier4", "compose_diag", "preds"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--json", default=str(ROOT / "experiments/tier4/entropy_diag.json"))
    a = ap.parse_args(argv)
    rc, t4 = _load("_tier2_risk_coverage"), _load("_tier4_risk_coverage")
    d, report = Path(a.dir), {}
    for n, temp in T_SEL.items():
        for split in ("confab", "joint_test2"):
            f = f"n{n}_{split}"
            paths = {m: d / f"c3soft-t{temp:g}-oracle{s}-n{n}-{f}.jsonl" for m, s in MODES.items()}
            paths["c6"] = d / f"c6-oracle-n{n}-{f}.jsonl"
            miss = [str(p) for p in paths.values() if not p.is_file()]
            if miss:
                print(f"missing {miss}", file=sys.stderr)
                return 3
            recs = {m: {r["id"]: r for r in t4._jsonl(p)} for m, p in paths.items()}
            ids = sorted(set.intersection(*(set(r) for r in recs.values())))
            keys = [recs["mix"][i]["keys"] for i in ids]
            cv: dict = {}
            for m in recs:
                cv |= t4.curves_for(recs[m], ids, m)
            names = [f"{m}/{s}" for m in MODES for s in SCORES] + ["c6/logp_sum"]
            pairs = [(f"{m}/{s}", f"mix/{s}") for m in ("tailperm", "tailflat") for s in SCORES]
            pairs += [(f"{m}/final_margin", "c6/logp_sum") for m in MODES]
            ci = rc.boot({k: cv[k] for k in names}, keys, pairs, a.n_boot)
            rep = {"n": len(ids), "T": temp,
                   "accuracy": {m: round(sum(recs[m][i]["correct"] for i in ids) / len(ids), 4) for m in recs},
                   "pred_changed_vs_mix": {m: round(sum(recs[m][i]["pred"] != recs["mix"][i]["pred"] for i in ids)
                                                    / len(ids), 4) for m in ("tailperm", "tailflat")},
                   "aurc": {k: round(rc.aurc(*cv[k]), 4) for k in names}, "aurc_ci": ci}
            report[f] = rep
            print(f"== {f} n={rep['n']} T={temp:g} acc {rep['accuracy']} changed {rep['pred_changed_vs_mix']}")
            for k in names:
                print(f"  {k:24s} AURC {rep['aurc'][k]:.4f} {ci.get(k, '')}")
            for x, y in pairs:
                print(f"  {x} - {y}: {ci[f'{x} - {y}']}")
    Path(a.json).write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
