#!/usr/bin/env python3
"""Tier 2 risk-coverage (Andrew 2026-10-29): is soft better than confidence-gated text (C6-tau)?

    python3 scripts/dl385/_tier2_risk_coverage.py [--scratch ./scratch/tier2]
        [--files confab_fresh joint_fresh_key] [--soft c3soft-t0.5] [--argmax c3argmax] [--json PATH]

Each curve = an answer per row plus a score that decides which rows are answered (the rest abstain), swept from
answering the most confident row to answering all. Correct = the answer matches (on confab_fresh's unknown-people
rows, only "unknown" is correct, so a name there is a confabulation). Curves:
  soft/B-margin     C3-soft's answers, abstain when B2's first-token margin is low
  argmax/B-margin   C3-argmax's answers, abstain when B2's margin is low
  C6-tau/<score>    C3-argmax's answers (= text, F1), abstain when A2's own confidence in the name is low
                    (`_tier2_a_conf.py`; every score is reported and the best by AURC is named: the most
                    favourable C6-tau, so the comparison is conservative for soft)
  soft/A-conf       C3-soft's answers gated by the same A2 score (does soft add anything once A's confidence is used)
  combined/<answers> abstain when EITHER A2's confidence or B2's margin is low (Andrew 2026-10-29): score = the
                    smaller of the two percentile ranks (no fitting); "argmax" = text answers, the best text-only
                    gate; "soft" = C3-soft's answers with B2's margin under soft
  oracle            correct rows first (the floor any score could reach)
AURC = area under risk (1 - selective accuracy) over coverage, lower is better; selective accuracy at fixed
coverages; person-clustered bootstrap (95 %) for AURC and paired differences (same person draws).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from callosum.eval.bootstrap import _all_keys, _weights  # noqa: E402

A_SCORES = ("pmax_min", "pmax_mean", "logp_sum", "margin_min", "neg_ent")
COVERAGES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def curve(score: list[float], correct: list[float], w: list[float] | None = None) -> tuple[list, list]:
    """(coverage, selective accuracy) after each row, rows by descending score; w = bootstrap weights."""
    w = w or [1.0] * len(score)
    order = sorted(range(len(score)), key=lambda i: -score[i])
    tot, cw, cc, cov, acc = sum(w), 0.0, 0.0, [], []
    for i in order:
        if w[i] == 0:
            continue
        cw += w[i]
        cc += w[i] * correct[i]
        cov.append(cw / tot)
        acc.append(cc / cw)
    return cov, acc


def aurc(score, correct, w=None) -> float:
    cov, acc = curve(score, correct, w)
    prev, area = 0.0, 0.0
    for c, a in zip(cov, acc):
        area += (c - prev) * (1 - a)
        prev = c
    return area


def at_cov(score, correct, c: float) -> float:
    cov, acc = curve(score, correct)
    for cv, a in zip(cov, acc):
        if cv >= c - 1e-9:
            return a
    return acc[-1]


def ranks(xs: list[float]) -> list[float]:
    """Percentile rank in [0, 1] (ties share the mean rank)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 / max(1, len(xs) - 1)
        i = j + 1
    return r


def boot(curves: dict, keys: list[list[str]], pairs: list[tuple[str, str]], n_boot: int = 1000) -> dict:
    items = [{"keys": k} for k in keys]
    rng, allk = random.Random(0), _all_keys(items)
    reps = {n: [] for n in curves} | {f"{a} - {b}": [] for a, b in pairs}
    for _ in range(n_boot):
        w = _weights(items, rng, allk)
        if not sum(w):
            continue
        v = {n: aurc(s, c, w) for n, (s, c) in curves.items()}
        for n in curves:
            reps[n].append(v[n])
        for a, b in pairs:
            reps[f"{a} - {b}"].append(v[a] - v[b])
    out = {}
    for n, r in reps.items():
        r.sort()
        out[n] = [round(r[int(0.025 * len(r))], 4), round(r[int(0.975 * len(r)) - 1], 4)]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", default="./scratch/tier2")
    ap.add_argument("--files", nargs="*", default=["confab_fresh", "joint_fresh_key"])
    ap.add_argument("--soft", default="c3soft-t0.5")
    ap.add_argument("--argmax", default="c3argmax")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    s = Path(a.scratch)
    report = {}
    for f in a.files:
        soft = {i["id"]: i for i in _jsonl(s / "confab_items" / f"{a.soft}-s0-{f}.jsonl")}
        arg = {i["id"]: i for i in _jsonl(s / "confab_items" / f"{a.argmax}-s0-{f}.jsonl")}
        ac = {i["id"]: i for i in _jsonl(s / "a_conf" / f"{a.argmax}-aconf-{f}.jsonl")}
        keys = {r["id"]: r["keys"] for r in _jsonl(s / "preds" / f"{a.argmax}-k1-s0-{f}.jsonl")}
        ids = [i for i in arg if i in soft and i in ac and i in keys]
        cs = [float(soft[i]["correct"]) for i in ids]
        ca = [float(arg[i]["correct"]) for i in ids]
        curves = {"soft/B-margin": ([soft[i]["margin"] for i in ids], cs),
                  "argmax/B-margin": ([arg[i]["margin"] for i in ids], ca)}
        for sc in A_SCORES:
            curves[f"C6-tau/{sc}"] = ([ac[i][sc] for i in ids], ca)
        best = min(A_SCORES, key=lambda sc: aurc(*curves[f"C6-tau/{sc}"]))
        curves["soft/A-conf"] = ([ac[i][best] for i in ids], cs)
        ra = ranks([ac[i][best] for i in ids])
        curves["combined/argmax"] = ([min(x, y) for x, y in zip(ra, ranks([arg[i]["margin"] for i in ids]))], ca)
        curves["combined/soft"] = ([min(x, y) for x, y in zip(ra, ranks([soft[i]["margin"] for i in ids]))], cs)
        curves["oracle-soft"] = (cs, cs)
        rep = {"n": len(ids), "best_c6tau_score": best, "curves": {}}
        for n, (sc, c) in curves.items():
            cov, acc = curve(sc, c)
            step = max(1, len(cov) // 100)
            rep["curves"][n] = {"aurc": round(aurc(sc, c), 4),
                                "sel_acc": {str(cv): round(at_cov(sc, c, cv), 4) for cv in COVERAGES},
                                "points": [[round(x, 4), round(y, 4)] for x, y in zip(cov[::step], acc[::step])]}
        main_curves = {n: curves[n] for n in ("soft/B-margin", "argmax/B-margin", f"C6-tau/{best}",
                                               "soft/A-conf", "combined/argmax", "combined/soft")}
        pairs = [("soft/B-margin", f"C6-tau/{best}"), ("soft/B-margin", "argmax/B-margin"),
                 ("soft/A-conf", f"C6-tau/{best}"), ("combined/argmax", f"C6-tau/{best}"),
                 ("combined/soft", "combined/argmax")]
        rep["aurc_ci"] = boot(main_curves, [keys[i] for i in ids], pairs, a.n_boot)
        report[f] = rep
        print(f"== {f} (n={len(ids)}; best C6-tau score {best})")
        for n, v in rep["curves"].items():
            print(f"  {n:22s} AURC {v['aurc']:.4f} {rep['aurc_ci'].get(n, '')}  sel_acc {v['sel_acc']}")
        for a_, b_ in pairs:
            print(f"  {a_} - {b_}: {rep['aurc_ci'][f'{a_} - {b_}']}")
    if a.json:
        Path(a.json).write_text(json.dumps(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
