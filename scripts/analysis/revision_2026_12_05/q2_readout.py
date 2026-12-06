#!/usr/bin/env python3
"""Tier 4 prediction (Q2): growth rule and the "matched accuracy" reading rule, from the stored per-item rows.

REGISTERED READOUT, COMPUTED 2026-12-05 FROM STORED ROWS (after the outcome of every other tier 4 analysis was
known). Nothing here changes the historical (Q2) verdict in experiments/tier4/README.md.

    CUDA_VISIBLE_DEVICES= nice -n 15 .venv/bin/python scripts/analysis/revision_2026_12_05/q2_readout.py
        [--dir experiments/per_item] [--n-boot 1000] [--json experiments/revision_2026_12_05/q2_readout.json]

Inputs: experiments/per_item/tier4/generalist/c1calib*_n{N}_s{seed}.jsonl.gz (generalist rows) and
experiments/per_item/tier4/{original,retrained}/rc_oracle_n{N}.jsonl.gz (arm c6; gated on w_logp_sum = C6-tau),
split n{N}_confab, rows paired by id. CPU only; numpy is used for the curves only.

Bootstrap: as `_tier2_risk_coverage.boot` (used by `_tier4_risk_coverage.py` and `_tier4_c1_calib.py`):
random.Random(0), 1,000 draws, subjects (clusters) resampled with replacement, an item's weight = the product of its
clusters' draw counts, the same draws for both arms, percentile 95 % interval r[int(.025 n)], r[int(.975 n) - 1].

Part A, the registered growth rule: gap(N) = AURC(generalist, its best score by AURC) - AURC(C6-tau); holds when
mean over the three N = 8 seeds of gap(8) > gap(2) + half-width of gap(2)'s interval AND gap(8)'s interval is off
zero (above) on all three seeds.

Part B, the registered reading rule ("the gap also at matched accuracy (selective accuracy at the coverage where
the two arms' accuracies cross)"). The text does not fix the computation; each reading is computed and named:
  B1  same-coverage crossing: the coverage c* at which the two selective-accuracy curves meet (each arm gated on
      its own score), and the common selective accuracy there. Grid: coverage 0.050 to 1.000 step 0.001, each
      curve read by the scripts' `at_cov` rule. c* = the largest grid coverage below 1 at which the arm that is
      behind at full coverage is level or ahead. `n_sign_changes` counts sign changes of the difference on the grid.
  B1b partial AURC gap over coverage [0, c*] (generalist - C6-tau), unnormalised.
  B2  abstention-matched accuracy: the largest coverage at which the arm with the lower full-coverage accuracy
      has selective accuracy >= the other arm's full-coverage accuracy.
B1b and B2 are not in the registered text; they are listed to show that the text underdetermines a "gap".
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from callosum.eval.bootstrap import _all_keys, _weights  # noqa: E402  (torch-free)

LABEL = ("registered readout, computed 2026-12-05 from stored rows (after the outcome of every other tier 4 "
         "analysis was known)")
SEGMENTS, STATS = ("hop1", "hop2", "final", "all"), ("pmax_min", "logp_sum", "margin_min")
GEN_NAMES = [f"{s}_{t}" for s in SEGMENTS for t in STATS]
GRID = np.round(np.arange(0.05, 1.0 + 1e-9, 0.001), 3)
SERIES = {  # file prefix -> what the generalist is
    "c1calib": "matched budget S(N), joint_val selection (the generalist that existed at registration)",
    "c1calib_r": "matched budget S(N), recall-first selection (rerun 2026-11-03)",
    "c1calib_e": "constant-epoch series (PI revision 2026-11-01)",
}
RUNS = {"c1calib": {2: [42], 4: [42], 8: [42, 43, 44]}, "c1calib_r": {2: [42], 4: [42], 8: [42, 43, 44]},
        "c1calib_e": {2: [42], 4: [42, 43, 44], 8: [42, 43, 44]}}


def num(v) -> float:
    x = float("nan") if v is None else float(v)
    return float("-inf") if x != x else x


def read(p: Path) -> list[dict]:
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


class Curve:
    """Rows by descending score (stable: ties keep id order, as `sorted(key=-score)` does in the scripts)."""

    def __init__(self, score: list[float], correct: list[float]):
        self.order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
        self.c = np.asarray(correct, dtype=float)[self.order]

    def cov_acc(self, w: np.ndarray | None = None):
        w = np.ones(len(self.c)) if w is None else w[self.order]
        keep = w > 0
        w, c = w[keep], self.c[keep]
        cw = np.cumsum(w)
        return cw / cw[-1], np.cumsum(w * c) / cw, w / cw[-1]

    def stats(self, w: np.ndarray | None = None):
        cov, acc, dw = self.cov_acc(w)
        idx = np.minimum(np.searchsorted(cov, GRID - 1e-9, side="left"), len(cov) - 1)  # at_cov
        return {"aurc": float(np.sum(dw * (1 - acc))), "grid": acc[idx], "cov": cov, "acc": acc, "dw": dw,
                "full": float(acc[-1])}


def readings(g: dict, t: dict) -> dict:
    """g = generalist curve stats, t = C6-tau curve stats (same rows, same weights)."""
    d = g["grid"] - t["grid"]
    s1 = np.sign(d[-1])
    sg = np.sign(d[d != 0])
    out = {"gap_aurc": g["aurc"] - t["aurc"], "n_sign_changes": int(np.sum(sg[1:] != sg[:-1])),
           "b1_cstar": float("nan"), "b1_acc": float("nan"), "b1b_partial_gap": float("nan"),
           "b2_cov": float("nan")}
    if s1 != 0:
        hit = np.nonzero(d[:-1] * s1 <= 0)[0]
        if len(hit):
            k = hit[-1]
            c = float(GRID[k])
            out["b1_cstar"], out["b1_acc"] = c, float((g["grid"][k] + t["grid"][k]) / 2)
            out["b1b_partial_gap"] = float(sum(np.sum((x["dw"] * (1 - x["acc"]))[x["cov"] <= c + 1e-9]) * sgn
                                               for x, sgn in ((g, 1), (t, -1))))
    lo, hi = (g, t) if g["full"] < t["full"] else (t, g)
    ok = np.nonzero(lo["grid"] >= hi["full"])[0]
    if len(ok):
        out["b2_cov"] = float(GRID[ok[-1]])
    return out


def pct(r: list[float]) -> list[float] | None:
    r = sorted(x for x in r if x == x)
    return [r[int(0.025 * len(r))], r[int(0.975 * len(r)) - 1]] if r else None


def cell(gen_rows: list[dict], c6_rows: dict[str, dict], n: int, n_boot: int) -> dict:
    split = f"n{n}_confab"
    mine = {r["id"]: r for r in gen_rows if r["split"] == split}
    ids = sorted(set(mine) & set(c6_rows))
    keys = [mine[i]["cluster"] for i in ids]
    c1 = [float(mine[i]["correct"]) for i in ids]
    gen = {nm: Curve([num(mine[i][f"g_{nm}"]) for i in ids], c1) for nm in GEN_NAMES}
    best = min(GEN_NAMES, key=lambda nm: round(gen[nm].stats()["aurc"], 12))
    tau = Curve([num(c6_rows[i]["w_logp_sum"]) for i in ids], [float(c6_rows[i]["correct"]) for i in ids])
    g0, t0 = gen[best].stats(), tau.stats()
    point = readings(g0, t0)
    items = [{"keys": k} for k in keys]
    rng, allk = random.Random(0), _all_keys(items)
    reps: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        w = np.asarray(_weights(items, rng, allk))
        if not w.sum():
            continue
        for k, v in readings(gen[best].stats(w), tau.stats(w)).items():
            reps[k].append(v)
    nrep = len(reps["gap_aurc"])
    out = {"n_rows": len(ids), "n_subjects": len(allk), "best_generalist_score": best,
           "generalist_accuracy": g0["full"], "c6_accuracy": t0["full"], "generalist_aurc": g0["aurc"],
           "c6tau_aurc": t0["aurc"], "n_boot": nrep}
    for k, v in point.items():
        out[k] = {"point": None if v != v else v, "ci95": pct(reps[k]),
                  "draws_defined": sum(1 for x in reps[k] if x == x)}
    out["sel_acc_at"] = {f"{c:.1f}": {"generalist": float(g0["grid"][i]), "c6tau": float(t0["grid"][i])}
                         for c in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0) for i in [int(np.argmin(np.abs(GRID - c)))]}
    return out


def growth(cells: dict) -> dict:
    """The registered growth rule for one (series, specialist set); cells[N][seed]."""
    if 2 not in cells or len(cells.get(8, {})) < 3:
        return {"estimable": False, "why": "needs an N = 2 run and three N = 8 seeds"}
    c2 = next(iter(cells[2].values()))["gap_aurc"]
    half = (c2["ci95"][1] - c2["ci95"][0]) / 2
    g8 = {s: c["gap_aurc"] for s, c in cells[8].items()}
    mean8 = sum(v["point"] for v in g8.values()) / len(g8)
    off = {s: v["ci95"][0] > 0 for s, v in g8.items()}
    return {"estimable": True, "gap_n2": c2["point"], "gap_n2_ci95": c2["ci95"], "gap_n2_half_width": half,
            "gap_n8_by_seed": {s: v["point"] for s, v in g8.items()}, "gap_n8_ci95_by_seed": {s: v["ci95"] for s, v in g8.items()},
            "gap_n8_mean": mean8, "threshold_gap_n2_plus_half_width": c2["point"] + half,
            "margin_n8_mean_minus_threshold": mean8 - (c2["point"] + half),
            "condition_growth": mean8 > c2["point"] + half, "n8_ci_above_zero_by_seed": off,
            "condition_all_three_off_zero": all(off.values()),
            "arithmetic_conditions_met": bool(mean8 > c2["point"] + half and all(off.values())),
            "n8_ci_includes_zero_by_seed": {s: v["ci95"][0] <= 0 <= v["ci95"][1] for s, v in g8.items()},
            "null_rule_fires_literal": sum(1 for v in g8.values() if v["ci95"][0] <= 0 <= v["ci95"][1]) >= 2,
            "note": "arithmetic of the rule only; a registered verdict exists only for the generalist and "
                    "specialist set the registration governed, and the historical verdict is unchanged"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "experiments/per_item"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--json", default=str(ROOT / "experiments/revision_2026_12_05" / "q2_readout.json"))
    a = ap.parse_args(argv)
    d = Path(a.dir)
    rep = {"label": LABEL, "status": "post hoc computation of a registered reading rule; no verdict attached",
           "bootstrap": {"rng": "random.Random(0)", "n_boot": a.n_boot, "unit": "subject (cluster)", "paired": True},
           "grid": "coverage 0.050..1.000 step 0.001", "series": SERIES, "cells": {}, "growth_rule": {}}
    c6 = {(st, n): {r["id"]: r for r in read(d / f"tier4/{st}/rc_oracle_n{n}.jsonl.gz")
                    if r["arm"] == "c6" and r["split"] == f"n{n}_confab"}
          for st in ("original", "retrained") for n in (2, 4, 8)}
    for series, by_n in RUNS.items():
        for n, seeds in by_n.items():
            for s in seeds:
                rows = read(d / f"tier4/generalist/{series}_n{n}_s{s}.jsonl.gz")
                for st in ("original", "retrained"):
                    r = cell(rows, c6[(st, n)], n, a.n_boot)
                    rep["cells"].setdefault(series, {}).setdefault(st, {}).setdefault(str(n), {})[str(s)] = r
                    b1 = r["b1_cstar"]
                    print(f"{series:10s} {st:9s} N={n} s{s} acc {r['generalist_accuracy']:.3f}/{r['c6_accuracy']:.3f} "
                          f"gap {r['gap_aurc']['point']:+.4f} {[round(x, 4) for x in r['gap_aurc']['ci95']]} "
                          f"c* {b1['point']} {b1['ci95']} defined {b1['draws_defined']}/{r['n_boot']} "
                          f"acc@c* {r['b1_acc']['point']} signchg {r['n_sign_changes']['point']} "
                          f"B2 {r['b2_cov']['point']} {r['b2_cov']['ci95']}", flush=True)
    for series, by_set in rep["cells"].items():
        for st, by_n in by_set.items():
            g = growth({int(n): v for n, v in by_n.items()})
            rep["growth_rule"].setdefault(series, {})[st] = g
            print("growth", series, st, json.dumps(g))
    Path(a.json).write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
