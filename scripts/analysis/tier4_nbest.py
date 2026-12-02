#!/usr/bin/env python3
"""N-best whole candidates on tier 4 (plan-adw-channel-options E1): the precondition and hypotheses H-N1..H-N4 as
pre-registered in `experiments/tier4/README.md`, from the preds of `scripts/dl385/_tier4_nbest.py`. CPU only.

    python3 scripts/analysis/tier4_nbest.py pre  [--dir DIR] [--json experiments/tier4/nbest_pre.json]
    python3 scripts/analysis/tier4_nbest.py check-pre [--json experiments/tier4/nbest_pre.json]
    python3 scripts/analysis/tier4_nbest.py main [--dir DIR] [--pre-json experiments/tier4/nbest_pre.json]
        [--n-boot 1000] [--json experiments/tier4/nbest.json]

Precondition (validation splits n{N}_conf_val + n{N}_joint_val, oracle routing, pooled over N = 2, 4, 8, k = 3):
among the rows that have a true bridge at the last handoff and whose candidate 1 is not it, the true bridge is
among candidates 2..k on at least 0.03. Otherwise E1 is void.

Hypotheses (oracle routing, primary k = 3; k = 2 and the trained routers are reported next to it). AURC on the
confabulation set n{N}_confab, lower is better; every difference is paired on the same rows with subject-clustered
bootstrap draws (1,000, 95 %, the same draws on both sides):
  H-N1  nbest-marginal gated on the mixture's margin (final_margin) against C3-soft at the selected T gated on the
        reader's margin: the interval of the difference is below zero at N = 8; and against C6-tau (c6 gated on
        the writer's logp_sum): the difference is below zero at every N (the intervals are reported; `strict` says
        whether each is off zero).
  H-N2  known chains (unknown_hop null) of n{N}_confab, n{N}_joint_test2 and n{N}_joint_test3, pooled over N: of
        the rows where candidate 1 is not the true bridge and the true bridge is among candidates 2..k,
        nbest-marginal answers at least 1/3 correctly. No such row: not testable.
  H-N3  nbest-marginal's AURC minus the mean AURC of its three shuffled-alternatives controls (seeds 0, 1, 2):
        the interval is below zero at N = 8.
  H-N4  |AURC(nbest-embed) - AURC(nbest-marginal)| <= 0.01 at every N, each gated on its own final_margin.
Prediction (plan): H-N1 and H-N3 hold at N = 8, H-N2 holds weakly, H-N4 fails.

Exit: 0 ok, 2 usage, 3 preds or the precondition file missing, 4 the precondition failed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from callosum.eval.bootstrap import _all_keys, _weights  # noqa: E402

NS = (2, 4, 8)
KS = (2, 3)
K_PRIMARY = 3
N_HEADLINE = 8
T_SEL = {2: 1.5, 4: 1.5, 8: 2.0}   # the selected T per N (freeze compose_u/T_n{N}.json)
SEEDS = (0, 1, 2)
PRE_MIN = 0.03
RECOVER_MIN = 1 / 3
EMBED_TOL = 0.01
PRE_FILES = ("conf_val", "joint_val")
KNOWN_FILES = ("confab", "joint_test2", "joint_test3")
PREDICTION = {"H-N1": True, "H-N2": True, "H-N3": True, "H-N4": False}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _num(x) -> float:
    x = float(x)
    return float("-inf") if math.isnan(x) else x   # NaN ranks last (as _tier4_risk_coverage)


# ---------------------------------------------------------------- AURC with paired clustered intervals


def aurc_sorted(order: Sequence[int], correct: Sequence[float], w: Sequence[float] | None = None) -> float:
    """`_tier2_risk_coverage.aurc` with the descending-score order precomputed (the same value; tests)."""
    tot = float(len(order)) if w is None else sum(w)
    cw = cc = prev = area = 0.0
    for i in order:
        wi = 1.0 if w is None else w[i]
        if wi == 0:
            continue
        cw += wi
        cc += wi * correct[i]
        cov = cw / tot
        area += (cov - prev) * (1 - cc / cw)
        prev = cov
    return area


def boot(curves: dict[str, tuple[list, list]], keys: list[list[str]], combos: dict[str, list[tuple[float, str]]],
         n_boot: int = 1000, seed: int = 0) -> dict:
    """curves: name -> (scores, correct) on the same rows; combos: label -> [(coefficient, curve name)], a linear
    combination of AURCs (a paired difference is [(1, a), (-1, b)]). Rows are resampled by subject cluster, the
    same draw for every curve. -> {"aurc": {name: point}, "ci": {name: [lo, hi]}, "diff": {label: {"point",
    "ci"}}} (percentile 95 %, `_tier2_risk_coverage.boot`'s convention)."""
    order = {n: sorted(range(len(s)), key=lambda i, s=s: -s[i]) for n, (s, _) in curves.items()}
    point = {n: aurc_sorted(order[n], c) for n, (_, c) in curves.items()}
    items = [{"keys": k} for k in keys]
    rng, allk = random.Random(seed), _all_keys(items)
    reps: dict[str, list[float]] = {n: [] for n in curves} | {lab: [] for lab in combos}
    for _ in range(n_boot):
        w = _weights(items, rng, allk)
        if not sum(w):
            continue
        v = {n: aurc_sorted(order[n], c, w) for n, (_, c) in curves.items()}
        for n in curves:
            reps[n].append(v[n])
        for lab, terms in combos.items():
            reps[lab].append(sum(a * v[n] for a, n in terms))

    def ci(r: list[float]) -> list[float]:
        r = sorted(r)
        return [round(r[int(0.025 * len(r))], 6), round(r[int(0.975 * len(r)) - 1], 6)] if r else [0.0, 0.0]

    return {"aurc": {n: round(v, 6) for n, v in point.items()}, "ci": {n: ci(reps[n]) for n in curves},
            "diff": {lab: {"point": round(sum(a * point[n] for a, n in terms), 6), "ci": ci(reps[lab])}
                     for lab, terms in combos.items()}}


def rate_ci(flags: Sequence[float], keys: list[list[str]], n_boot: int = 1000, seed: int = 0) -> list[float] | None:
    """Clustered percentile interval of a mean of 0/1 flags."""
    if not flags:
        return None
    items = [{"keys": k} for k in keys]
    rng, allk, reps = random.Random(seed), _all_keys(items), []
    for _ in range(n_boot):
        w = _weights(items, rng, allk)
        if sum(w):
            reps.append(sum(a * b for a, b in zip(w, flags)) / sum(w))
    reps.sort()
    return [round(reps[int(0.025 * len(reps))], 4), round(reps[int(0.975 * len(reps)) - 1], 4)]


# ---------------------------------------------------------------- decision logic (pure; unit-tested)


def precondition(recs_by_n: dict[int, Sequence[dict]], k: int = K_PRIMARY) -> dict:
    """recs_by_n[n] = the nbest-k1 validation records (their `nbest.cands` hold every candidate)."""
    per, tot = {}, {"rows": 0, "wrong": 0, "hit": 0, "wrong_prior_ok": 0, "hit_prior_ok": 0}
    for n, recs in sorted(recs_by_n.items()):
        c = dict.fromkeys(tot, 0)
        for r in recs:
            nbr = r.get("nbest")
            if not nbr or not nbr.get("gold"):
                continue   # no true bridge at the last handoff, or the chain stopped before it
            c["rows"] += 1
            rank = nbr.get("gold_rank")
            if rank == 0:
                continue
            hit = rank is not None and 1 <= rank < k
            prior = all(x is not False for x in (r.get("name_ok") or [])[:-1])
            c["wrong"] += 1
            c["hit"] += hit
            c["wrong_prior_ok"] += prior
            c["hit_prior_ok"] += hit and prior
        per[str(n)] = {**c, "rate": round(c["hit"] / c["wrong"], 4) if c["wrong"] else None}
        for key in tot:
            tot[key] += c[key]
    rate = tot["hit"] / tot["wrong"] if tot["wrong"] else None
    return {"k": k, "threshold": PRE_MIN, "per_n": per, **tot,
            "rate": None if rate is None else round(rate, 4),
            "rate_prior_handoffs_right": round(tot["hit_prior_ok"] / tot["wrong_prior_ok"], 4)
            if tot["wrong_prior_ok"] else None,
            "ok": rate is not None and rate >= PRE_MIN}


def eligible(rec: dict, k: int) -> bool:
    """H-N2's rows: a known chain whose candidate 1 is not the true bridge while a candidate 2..k is."""
    nbr = rec.get("nbest")
    if rec.get("unknown_hop") or not nbr or nbr.get("gold_rank") is None:
        return False
    return 1 <= nbr["gold_rank"] < k


def recovery(marginal: Sequence[dict], k: int, others: dict[str, dict[str, dict]] | None = None) -> dict:
    """marginal = nbest-marginal-k<k> records. -> the eligible rows, how many it answers correctly, and the other
    arms' accuracy on the same rows."""
    rows = [r for r in marginal if eligible(r, k)]
    n, got = len(rows), sum(r["correct"] for r in rows)
    out = {"eligible": n, "recovered": got, "rate": got / n if n else None,
           "ids": [r["id"] for r in rows], "flags": [r["correct"] for r in rows], "keys": [r["keys"] for r in rows]}
    for name, by in (others or {}).items():
        hit = [by[r["id"]]["correct"] for r in rows if r["id"] in by]
        out[f"acc_{name}"] = round(sum(hit) / len(hit), 4) if hit else None
    return out


def pool_recovery(per_n: dict[int, dict], n_boot: int = 1000) -> dict:
    flags = [f for _, r in sorted(per_n.items()) for f in r["flags"]]
    keys = [[f"n{n}:{x}" for x in ks] for n, r in sorted(per_n.items()) for ks in r["keys"]]
    n, got = len(flags), sum(flags)
    return {"eligible": n, "recovered": got, "rate": got / n if n else None, "ci": rate_ci(flags, keys, n_boot),
            "per_n": {str(m): {"eligible": r["eligible"], "recovered": r["recovered"],
                               "rate": None if r["rate"] is None else round(r["rate"], 4),
                               **{x: v for x, v in r.items() if x.startswith("acc_")}}
                      for m, r in sorted(per_n.items())}}


def verdicts(stats: dict[int, dict], recov: dict, ns: Sequence[int] = NS, headline: int = N_HEADLINE) -> dict:
    """stats[n]["diff"][label] = {"point", "ci": [lo, hi]} for labels "marginal - c3soft", "marginal - c6tau",
    "marginal - shuffled", "embed - marginal" (AURC on the confabulation set); recov = pool_recovery's output."""
    def d(n: int, label: str) -> dict:
        return stats[n]["diff"][label]

    a = d(headline, "marginal - c3soft")["ci"][1] < 0
    b = all(d(n, "marginal - c6tau")["point"] < 0 for n in ns)
    b_strict = all(d(n, "marginal - c6tau")["ci"][1] < 0 for n in ns)
    h2 = None if not recov.get("eligible") else recov["rate"] >= RECOVER_MIN
    h3 = d(headline, "marginal - shuffled")["ci"][1] < 0
    h4 = all(abs(d(n, "embed - marginal")["point"]) <= EMBED_TOL for n in ns)
    out = {
        "H-N1": {"holds": a and b, "below_c3soft_at_headline_n": a, "below_c6tau_every_n": b,
                 "below_c6tau_every_n_strict": b_strict,
                 "per_n": {str(n): {"vs_c3soft": d(n, "marginal - c3soft"), "vs_c6tau": d(n, "marginal - c6tau")}
                           for n in ns}},
        "H-N2": {"holds": h2, "threshold": round(RECOVER_MIN, 4), "eligible": recov.get("eligible", 0),
                 "recovered": recov.get("recovered", 0),
                 "rate": None if recov.get("rate") is None else round(recov["rate"], 4), "ci": recov.get("ci")},
        "H-N3": {"holds": h3, "per_n": {str(n): d(n, "marginal - shuffled") for n in ns},
                 "holds_per_n": {str(n): d(n, "marginal - shuffled")["ci"][1] < 0 for n in ns}},
        "H-N4": {"holds": h4, "tolerance": EMBED_TOL, "per_n": {str(n): d(n, "embed - marginal") for n in ns}},
    }
    out["prediction"] = dict(PREDICTION)
    out["as_predicted"] = {h: out[h]["holds"] == p for h, p in PREDICTION.items()}
    return out


# ---------------------------------------------------------------- reading preds


def _curve(recs: dict[str, dict], ids: list[str], score: str) -> tuple[list[float], list[float]]:
    return ([_num(recs[i]["scores"].get(score, float("nan"))) for i in ids], [float(recs[i]["correct"]) for i in ids])


def _acc(recs: dict[str, dict], ids: list[str]) -> float:
    return round(sum(recs[i]["correct"] for i in ids) / max(1, len(ids)), 4)


def confab_stats(d: Path, n: int, router: str, k: int, n_boot: int, shuffled: bool) -> dict | None:
    """AURC table and paired differences on n{N}_confab for one router and k; None when a preds file is missing
    (the missing paths are printed)."""
    f = f"n{n}_confab"
    stems = {"marginal": f"nbest-marginal-k{k}", "embed": f"nbest-embed-k{k}", "text": f"nbest-text-k{k}",
             "k1": "nbest-k1", "c3argmax": "c3argmax", "c3soft": f"c3soft-t{T_SEL[n]:g}", "c6": "c6"}
    if shuffled:
        stems |= {f"{m}-shuf{s}": f"nbest-{m}-k{k}-shufalt{s}" for m in ("marginal", "embed", "text") for s in SEEDS}
    paths = {a: d / f"{s}-{router}-n{n}-{f}.jsonl" for a, s in stems.items()}
    miss = [str(p) for p in paths.values() if not p.is_file()]
    if miss:
        print(f"missing {miss}", file=sys.stderr)
        return None
    recs = {a: {r["id"]: r for r in _jsonl(p)} for a, p in paths.items()}
    ids = sorted(set.intersection(*(set(r) for r in recs.values())))
    keys = [recs["marginal"][i]["keys"] for i in ids]
    gate = {a: "final_margin" for a in recs} | {"c6": "logp_sum"}
    curves = {("c6tau" if a == "c6" else a): _curve(recs[a], ids, gate[a]) for a in recs}
    curves["marginal/writer_logp_sum"] = _curve(recs["marginal"], ids, "logp_sum")   # descriptive gates
    curves["marginal/nbest_w1"] = _curve(recs["marginal"], ids, "nbest_w1")
    combos: dict[str, list[tuple[float, str]]] = {
        "marginal - c3soft": [(1, "marginal"), (-1, "c3soft")], "marginal - c6tau": [(1, "marginal"), (-1, "c6tau")],
        "embed - marginal": [(1, "embed"), (-1, "marginal")], "text - marginal": [(1, "text"), (-1, "marginal")],
        "marginal - k1": [(1, "marginal"), (-1, "k1")], "embed - c3soft": [(1, "embed"), (-1, "c3soft")],
        "text - c6tau": [(1, "text"), (-1, "c6tau")]}
    if shuffled:
        for m in ("marginal", "embed", "text"):
            combos[f"{m} - shuffled"] = [(1, m)] + [(-1 / len(SEEDS), f"{m}-shuf{s}") for s in SEEDS]
            for s in SEEDS:
                combos[f"{m} - shuffled s{s}"] = [(1, m), (-1, f"{m}-shuf{s}")]
    out = boot(curves, keys, combos, n_boot)
    out |= {"n": len(ids), "T": T_SEL[n], "accuracy": {a: _acc(r, ids) for a, r in recs.items()},
            "k1_equals_c3argmax": {
                "pred": round(sum(recs["k1"][i]["pred"] == recs["c3argmax"][i]["pred"] for i in ids) / len(ids), 4),
                "final_margin": round(sum(recs["k1"][i]["scores"]["final_margin"]
                                          == recs["c3argmax"][i]["scores"]["final_margin"] for i in ids) / len(ids), 4)},
            "n_candidates": {str(j): sum(len((recs["k1"][i].get("nbest") or {}).get("cands", [])) == j for i in ids)
                             for j in range(max(KS) + 1)}}
    if shuffled:
        sh = [recs[f"marginal-shuf{s}"][i]["nbest"] for s in SEEDS for i in ids]
        sh = [x for x in sh if x]
        own = {i: recs["marginal"][i]["nbest"] for i in ids}
        same = [recs[f"marginal-shuf{s}"][i]["nbest"]["used"] == own[i]["used"] for s in SEEDS for i in ids
                if recs[f"marginal-shuf{s}"][i]["nbest"] and recs[f"marginal-shuf{s}"][i]["nbest"]["shuffled"]]
        out["shuffled_frac"] = round(sum(bool(x["shuffled"]) for x in sh) / max(1, len(sh)), 4)
        out["shuffled_same_alternatives_frac"] = round(sum(same) / max(1, len(same)), 4)
    return out


def known_recovery(d: Path, n: int, router: str, k: int) -> dict | None:
    rows: list[dict] = []
    others: dict[str, dict[str, dict]] = {"c3argmax": {}, "c3soft": {}, "embed": {}, "text": {}}
    stems = {"c3argmax": "c3argmax", "c3soft": f"c3soft-t{T_SEL[n]:g}", "embed": f"nbest-embed-k{k}",
             "text": f"nbest-text-k{k}"}
    for suffix in KNOWN_FILES:
        f = f"n{n}_{suffix}"
        p = d / f"nbest-marginal-k{k}-{router}-n{n}-{f}.jsonl"
        if not p.is_file():
            print(f"missing {p}", file=sys.stderr)
            return None
        rows += [{**r, "id": f"{f}:{r['id']}"} for r in _jsonl(p)]
        for a, s in stems.items():
            q = d / f"{s}-{router}-n{n}-{f}.jsonl"
            if q.is_file():
                others[a] |= {f"{f}:{r['id']}": r for r in _jsonl(q)}
    return recovery(rows, k, others)


def routers_in(d: Path, n: int) -> list[str]:
    tail = f"-n{n}-n{n}_confab.jsonl"
    return sorted(p.name[len("nbest-k1-"):-len(tail)] for p in d.glob(f"nbest-k1-*{tail}")
                  if not p.name.startswith("nbest-k1-oracle-"))


# ---------------------------------------------------------------- commands


def cmd_pre(a) -> int:
    d, recs_by = Path(a.dir), {}
    for n in NS:
        recs_by[n] = []
        for suffix in PRE_FILES:
            p = d / f"nbest-k1-oracle-n{n}-n{n}_{suffix}.jsonl"
            if not p.is_file():
                print(f"missing {p}", file=sys.stderr)
                return 3
            recs_by[n] += _jsonl(p)
    rep = {str(k): precondition(recs_by, k) for k in KS}
    rep = {"primary_k": K_PRIMARY, "ok": rep[str(K_PRIMARY)]["ok"], "files": list(PRE_FILES), "by_k": rep}
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(rep, indent=1) + "\n")
    p = rep["by_k"][str(K_PRIMARY)]
    print(f"precondition (k = {K_PRIMARY}): the true bridge is among candidates 2..k on {p['hit']} of {p['wrong']} "
          f"rows where candidate 1 is wrong = {p['rate']} (needs >= {PRE_MIN}); per N {p['per_n']}")
    print("PRECONDITION " + ("HOLDS" if rep["ok"] else "FAILS: E1 is void"))
    return 0 if rep["ok"] else 4


def cmd_check(a) -> int:
    p = Path(a.json)
    if not p.is_file():
        print(f"missing {p}: run the precondition job first", file=sys.stderr)
        return 3
    ok = bool(json.loads(p.read_text()).get("ok"))
    print(f"precondition {'holds' if ok else 'failed'} ({p})")
    return 0 if ok else 4


def cmd_main(a) -> int:
    d = Path(a.dir)
    pre = json.loads(Path(a.pre_json).read_text()) if Path(a.pre_json).is_file() else None
    report: dict = {"precondition": pre, "void": not (pre and pre.get("ok")), "primary_k": K_PRIMARY,
                    "n_boot": a.n_boot, "T": {str(n): t for n, t in T_SEL.items()}, "oracle": {}, "routers": {},
                    "recovery": {}, "verdicts": {}}
    for k in KS:
        stats, rec = {}, {}
        for n in NS:
            s = confab_stats(d, n, "oracle", k, a.n_boot, shuffled=True)
            r = known_recovery(d, n, "oracle", k)
            if s is None or r is None:
                return 3
            stats[n], rec[n] = s, r
            print(f"== n{n}_confab oracle k={k} n={s['n']} acc {s['accuracy']}")
            for name in ("marginal", "embed", "text", "k1", "c3soft", "c6tau"):
                print(f"  {name:10s} AURC {s['aurc'][name]:.4f} {s['ci'][name]}")
            for lab in ("marginal - c3soft", "marginal - c6tau", "marginal - shuffled", "embed - marginal"):
                print(f"  {lab}: {s['diff'][lab]}")
        pooled = pool_recovery(rec, a.n_boot)
        report["oracle"][str(k)] = {str(n): s for n, s in stats.items()}
        report["recovery"][str(k)] = pooled
        report["verdicts"][str(k)] = v = verdicts(stats, pooled)
        print(f"k={k}: recovery {pooled['recovered']}/{pooled['eligible']} rate {pooled['rate']} ci {pooled['ci']}")
        print(f"k={k}: " + ", ".join(f"{h} {'holds' if v[h]['holds'] else 'not testable' if v[h]['holds'] is None else 'fails'}"
                                     for h in PREDICTION))
        for n in NS:   # trained routers: descriptive (no shuffled controls there)
            for rt in routers_in(d, n):
                s = confab_stats(d, n, rt, k, a.n_boot, shuffled=False)
                if s is not None:
                    report["routers"].setdefault(str(k), {}).setdefault(str(n), {})[rt] = s
        for n, by in report["routers"].get(str(k), {}).items():
            for lab in ("marginal - c3soft", "marginal - c6tau", "embed - marginal"):
                pts = [s["diff"][lab]["point"] for s in by.values()]
                print(f"  routers n{n} k={k} {lab}: mean {sum(pts) / len(pts):.4f} range [{min(pts):.4f}, "
                      f"{max(pts):.4f}] over {sorted(by)}")
    report["headline"] = report["verdicts"][str(K_PRIMARY)]
    if report["void"]:
        print("NOTE: the precondition file is missing or failed: E1 is void, the verdicts are descriptive only")
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(report, indent=1) + "\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    scratch = os.environ.get("CALLOSUM_SCRATCH", "./scratch")
    default_dir = os.path.join(scratch, "tier4", "compose_nbest", "preds")
    pre_json = str(ROOT / "experiments/tier4/nbest_pre.json")
    p = sub.add_parser("pre")
    p.add_argument("--dir", default=default_dir)
    p.add_argument("--json", default=pre_json)
    p = sub.add_parser("check-pre")
    p.add_argument("--json", default=pre_json)
    p = sub.add_parser("main")
    p.add_argument("--dir", default=default_dir)
    p.add_argument("--pre-json", default=pre_json)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--json", default=str(ROOT / "experiments/tier4/nbest.json"))
    a = ap.parse_args(argv)
    return {"pre": cmd_pre, "check-pre": cmd_check, "main": cmd_main}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
