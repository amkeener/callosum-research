#!/usr/bin/env python3
"""Tier 4 risk-coverage and AURC (plan-adw-phase4-tier4 step 11), reusing `_tier2_risk_coverage.py`'s curve, AURC,
selective accuracy and subject-clustered bootstrap. Reads the preds of `_tier4_compose.py`.

    # C3-soft's T on n{N}_conf_val, by AURC (lower is better); writes {"T": x, ...} for --T-from
    python3 scripts/dl385/_tier4_risk_coverage.py select-t --n N [--router oracle] [--file n{N}_conf_val]
        [--T 0.5 0.7 1 1.5 2] [--score final_margin] [--dir DIR] --out-t PATH

    # curves per arm and score, the best score per arm, and paired AURC differences
    python3 scripts/dl385/_tier4_risk_coverage.py curves --n N [--router oracle] --files F [F ...]
        [--arms c6 c3soft] [--T-from PATH | --T x] [--shuffle] [--n-boot 1000] [--dir DIR] [--json PATH]

Each curve = one arm's answers plus one score deciding which rows are answered (the rest abstain), swept from the
most confident row to all. Correct = the answer matches ("unknown" on an unknown chain, so a name there is a
confabulation). Scores per row: the writer's confidence summed over handoffs (pmax_min, pmax_mean, logp_sum,
margin_min, neg_ent; `callosum.eval.chain`) and the final reader's first-token margin / answer log-prob
(final_margin, final_logp). Named curves: C6-tau = c6's answers gated on logp_sum (pre-registered; every score is
reported and the best by AURC named, the favourable C6-tau), C3-soft/<score> likewise (final_margin = tier 2's
soft/B-margin), oracle (correct rows first). Pairs: C6-tau (logp_sum) against every other arm's best and its
final_margin curve, on the same rows (matched by id), with the same subject draws in the bootstrap (95 %).
T selection: per T, C3-soft's AURC under --score on the conf_val preds; the lowest wins (ties: the smaller T).
Exit: 0 ok, 2 usage, 3 preds missing.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from callosum.eval.chain import SCORES, preds_tag  # noqa: E402

COMBOS = ("combo_logp", "combo_rank")  # Ender 2026-11-02 (2): combined gates, writer confidence x final reader
ALL_SCORES = (*SCORES, "final_margin", "final_logp", *COMBOS)
PRIMARY = "logp_sum"
SOFT = "final_margin"


def _rc():
    spec = importlib.util.spec_from_file_location("rc2", Path(__file__).with_name("_tier2_risk_coverage.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def _num(x) -> float:
    x = float(x)
    return float("-inf") if x != x else x  # NaN (no answer token) ranks last


def _ranks(xs: list[float]) -> list[float]:
    """Percentile rank in [0, 1] (ties share the mean rank); -inf sorts first."""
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


def combos(scores: list[dict]) -> list[dict]:
    """The combined gates per row (Ender 2026-11-02): combo_logp = the writer's handoff log-prob (logp_sum) plus the
    final reader's answer log-prob (final_logp) = the log-prob of the whole chain's path; combo_rank = the mean of the
    percentile ranks of logp_sum and final_margin within the file (no fitting). Rows with -inf on either stay -inf."""
    lp = [_num(s.get("logp_sum", float("nan"))) for s in scores]
    fl = [_num(s.get("final_logp", float("nan"))) for s in scores]
    fm = [_num(s.get("final_margin", float("nan"))) for s in scores]
    r1, r2 = _ranks(lp), _ranks(fm)
    out = []
    for i, s in enumerate(scores):
        bad = any(x == float("-inf") for x in (lp[i], fl[i], fm[i]))
        out.append({**s, "combo_logp": float("-inf") if bad else lp[i] + fl[i],
                    "combo_rank": float("-inf") if bad else (r1[i] + r2[i]) / 2})
    return out


def curves_for(recs: dict[str, dict], ids: list[str], name: str) -> dict[str, tuple[list, list]]:
    c = [float(recs[i]["correct"]) for i in ids]
    sc = dict(zip(ids, combos([recs[i]["scores"] for i in ids])))
    out = {f"{name}/{s}": ([_num(sc[i].get(s, float("nan"))) for i in ids], c) for s in ALL_SCORES}
    out[f"{name}/oracle"] = (c, c)
    return out


def table(rc, curves: dict) -> dict:
    rep = {}
    for n, (sc, c) in curves.items():
        cov, acc = rc.curve(sc, c)
        step = max(1, len(cov) // 100)
        rep[n] = {"aurc": round(rc.aurc(sc, c), 4),
                  "sel_acc": {str(cv): round(rc.at_cov(sc, c, cv), 4) for cv in rc.COVERAGES},
                  "points": [[round(x, 4), round(y, 4)] for x, y in zip(cov[::step], acc[::step])]}
    return rep


def select_t(a, rc) -> int:
    d = Path(a.dir)
    paths = {t: d / f"{preds_tag('c3soft', a.n, a.router, t)}-{a.file}.jsonl" for t in a.T}
    miss = [str(p) for p in paths.values() if not p.is_file()]
    if miss:
        print(f"select-t: missing {miss}", file=sys.stderr)
        return 3
    aurcs, best_by = {}, {}
    for t, p in paths.items():
        recs = {r["id"]: r for r in _jsonl(p)}
        ids = sorted(recs)
        cv = curves_for(recs, ids, "c3soft")
        per = {s: rc.aurc(*cv[f"c3soft/{s}"]) for s in ALL_SCORES}
        aurcs[t] = round(per[a.score], 4)
        best_by[t] = {s: round(v, 4) for s, v in per.items()}
        print(f"T={t:g} AURC({a.score})={per[a.score]:.4f} acc={sum(r['correct'] for r in recs.values()) / len(recs):.4f}"
              f" all={best_by[t]}", flush=True)
    best = min(sorted(aurcs), key=lambda t: aurcs[t])
    res = {"T": best, "score": a.score, "file": a.file, "n": a.n, "router": a.router, "aurc": aurcs,
           "aurc_all_scores": best_by}
    Path(a.out_t).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_t).write_text(json.dumps(res, indent=1) + "\n")
    print(f"select-t: T = {best:g} ({a.score} AURC {aurcs[best]:.4f}) -> {a.out_t}")
    return 0


def curves(a, rc) -> int:
    d = Path(a.dir)
    temp = float(json.loads(Path(a.T_from).read_text())["T"]) if a.T_from else a.T
    report = {}
    for f in a.files:
        paths = {arm: d / f"{preds_tag(arm, a.n, a.router, temp if arm == 'c3soft' else None, a.shuffle)}-{f}.jsonl"
                 for arm in a.arms}
        miss = [str(p) for p in paths.values() if not p.is_file()]
        if miss:
            print(f"curves: missing {miss}", file=sys.stderr)
            return 3
        recs = {arm: {r["id"]: r for r in _jsonl(p)} for arm, p in paths.items()}
        ids = sorted(set.intersection(*(set(r) for r in recs.values())))
        keys = [recs[a.arms[0]][i]["keys"] for i in ids]
        cv: dict = {}
        for arm in a.arms:
            cv |= curves_for(recs[arm], ids, arm)
        best = {arm: min(ALL_SCORES, key=lambda s: rc.aurc(*cv[f"{arm}/{s}"])) for arm in a.arms}
        main = {f"{arm}/{s}" for arm in a.arms for s in (PRIMARY, best[arm], "final_margin", *COMBOS)}
        pairs = []
        if "c6" in a.arms:
            ref = f"c6/{PRIMARY}"
            pairs = [(f"{arm}/{s}", ref) for arm in a.arms if arm != "c6"
                     for s in dict.fromkeys((best[arm], "final_margin", PRIMARY, *COMBOS))]
            if best["c6"] != PRIMARY:
                pairs.append((f"c6/{best['c6']}", ref))
            pairs += [(f"c6/{s}", ref) for s in ("final_margin", *COMBOS)]  # the 2x2's text column and its combos
            if "c3soft" in a.arms:
                pairs += [(f"c3soft/{s}", f"c3soft/{SOFT}") for s in COMBOS]
        rep = {"n": len(ids), "T": temp if "c3soft" in a.arms else None, "best_score": best,
               "accuracy": {arm: round(sum(recs[arm][i]["correct"] for i in ids) / max(1, len(ids)), 4)
                            for arm in a.arms},
               "curves": table(rc, cv)}
        rep["aurc_ci"] = rc.boot({n: cv[n] for n in sorted(main)}, keys, pairs, a.n_boot)
        report[f] = rep
        print(f"== {f} (n={len(ids)}; best score {best}; accuracy {rep['accuracy']})")
        for n in sorted(main):
            v = rep["curves"][n]
            print(f"  {n:24s} AURC {v['aurc']:.4f} {rep['aurc_ci'].get(n, '')}  sel_acc {v['sel_acc']}")
        for x, y in pairs:
            print(f"  {x} - {y}: {rep['aurc_ci'][f'{x} - {y}']}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(report) + "\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("select-t", "curves"):
        p = sub.add_parser(name)
        p.add_argument("--n", type=int, required=True)
        p.add_argument("--router", default="oracle", help="oracle, or the router run's name (its preds tag)")
        p.add_argument("--dir", default=os.path.join(_scratch(), "tier4", "compose", "preds"))
        if name == "select-t":
            p.add_argument("--file", default=None)
            p.add_argument("--T", nargs="+", type=float, default=[0.5, 0.7, 1.0, 1.5, 2.0])
            p.add_argument("--score", default="final_margin", choices=ALL_SCORES)
            p.add_argument("--out-t", required=True)
        else:
            p.add_argument("--files", nargs="+", required=True)
            p.add_argument("--arms", nargs="+", default=["c6", "c3soft"])
            p.add_argument("--T", type=float, default=1.0)
            p.add_argument("--T-from", default=None)
            p.add_argument("--shuffle", action="store_true")
            p.add_argument("--n-boot", type=int, default=1000)
            p.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    a.router = Path(a.router).name
    rc = _rc()
    if a.cmd == "select-t":
        a.file = a.file or f"n{a.n}_conf_val"
        return select_t(a, rc)
    return curves(a, rc)


if __name__ == "__main__":
    sys.exit(main())
