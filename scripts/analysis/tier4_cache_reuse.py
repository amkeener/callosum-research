#!/usr/bin/env python3
"""Cache reuse between same-base specialists on tier 4 (plan-adw-channel-options E3): the precondition and
hypotheses H-K1..H-K3 as pre-registered in `experiments/tier4/README.md` ("Cache reuse (E3)"), from the preds of
`scripts/dl385/_tier4_cache_reuse.py`. CPU only.

    python3 scripts/analysis/tier4_cache_reuse.py [--dir DIR] [--n-boot 1000] [--json experiments/tier4/cache_reuse.json]

Accuracy: per question type (onehop, joint), per L and arm, the accuracy at each passage seed (mean and range over
the seeds) and the cost against own, cost = acc(own) - acc(arm), on the same rows: each row's correctness averaged
over the seeds, a paired subject-clustered bootstrap (1,000 draws, 95 %, the same draws on both sides;
`callosum.eval.bootstrap.diff_ci`).
Precondition P-K (per type and L): own's seed-mean accuracy >= 0.80 x the no-context accuracy; where it fails, the
accuracy hypotheses at that type and L are void (reported, not read).
  H-K1  writer-lower or base-lower costs at most 0.02 at L = 800 on both types. Per arm and type: holds if the
        interval's upper end <= 0.02, fails if its lower end > 0.02, else inconclusive; an arm holds if both types
        hold, fails if either fails; H-K1 holds if either arm holds, fails if both fail.
  H-K2  per lower arm, at reader batch 1 (timing rows, passage seed 0): the median per-row saving 1 - t(arm) /
        t(full) is >= 0.30 at L = 800 and larger at L = 2,000 than at 800. H-K2 holds if it holds for a lower arm;
        `with_h_k1` says whether one arm holds both.
  H-K3  writer-all and base-all each cost more than 0.05 at L = 800 on both types: per arm and type holds if the
        lower end > 0.05, fails if the upper end <= 0.05, else inconclusive; H-K3 holds if all four hold, fails if
        any fails.
  H-K4  (owner, 2026-12-02) the confidence-gated arm: per row the reuse arm's answer when its first-token
        margin is >= tau, else own's. tau per arm and L from the calibration rows (cal-*, disjoint from the test
        rows): the smallest of the arm's calibration margins (or +inf) at which the gated accuracy is >= own's
        - 0.02 on each type. Saving at batch 1 = 1 - (T(arm) + (1 - coverage) x T(full)) / T(full), T = median
        per-row seconds, coverage on the test rows. H-K4 holds if, for some arm of writer-lower, base-lower,
        writer-all, base-all, the saving at L = 800 is >= 0.30 and the test cost against own is <= 0.02 (point)
        on both types.
  The shuffled comparison drops rows left without a donor (shuffled_from null) and reports their count.
Prediction (plan): H-K3 holds; H-K1 holds for base-lower; H-K2 holds only at 2,000 (the 800 clause fails, the
saving at 2,000 is >= 0.30).
Timing is reported as median and IQR of per-row seconds and savings, per L, batch size and arm.

Exit: 0 ok, 2 usage, 3 preds missing.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from callosum.eval.bootstrap import diff_ci  # noqa: E402

KINDS = ("onehop", "joint")
L_HEAD = 800
L_LONG = 2000
PRE_RATIO = 0.80
K1_MAX = 0.02
K2_MIN = 0.30
K3_MIN = 0.05
GATE_TOL = 0.02
GATED = ("writer-lower", "base-lower", "writer-all", "base-all")
K4_MIN = 0.30
LOWER = ("writer-lower", "base-lower")
FULL = ("writer-all", "base-all")
PREDICTION = {"H-K1": "holds (base-lower)", "H-K2": "holds only at 2000", "H-K3": "holds",
              "H-K4": "none (owner addition, 2026-12-02)"}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# ---------------------------------------------------------------- pure pieces (unit-tested)


def unshuffled_ids(recs_by_seed: dict[int, list[dict]]) -> set[str]:
    """Rows left without a donor at some seed (shuffled_from null): excluded from the shuffled comparison."""
    return {r["id"] for rs in recs_by_seed.values() for r in rs if r.get("shuffled_from") is None}


def seed_mean(recs_by_seed: dict[int, list[dict]], arm: str, exclude: frozenset | set = frozenset(),
              correct_fn=None) -> list[dict]:
    """Per row (matched by id over the seeds, minus `exclude`): {"id", "keys", "correct" = mean over seeds};
    correct_fn(record) overrides the arm's correctness (the gated arm)."""
    seeds = sorted(recs_by_seed)
    by = [{r["id"]: r for r in recs_by_seed[s]} for s in seeds]
    ids = [r["id"] for r in recs_by_seed[seeds[0]] if all(r["id"] in b for b in by) and r["id"] not in exclude]
    fn = correct_fn or (lambda r: r["arms"][arm]["correct"])
    return [{"id": i, "keys": by[0][i]["keys"], "correct": sum(fn(b[i]) for b in by) / len(by)} for i in ids]


def cost(recs_by_seed: dict[int, list[dict]], arm: str, n_boot: int = 1000, seed: int = 0,
         correct_fn=None) -> dict:
    """acc(own) - acc(arm): point and paired clustered 95 % interval. The shuffled arm drops unshuffled rows."""
    ex = unshuffled_ids(recs_by_seed) if arm == "shuffled" else set()
    d = diff_ci(seed_mean(recs_by_seed, "own", ex), seed_mean(recs_by_seed, arm, ex, correct_fn), n_boot=n_boot,
                alpha=0.05, seed=seed)
    out = {"point": round(d["mean"], 4), "ci": [round(d["lo"], 4), round(d["hi"], 4)], "n": d["n_items"],
           "clusters": d["n_keys"]}
    if arm == "shuffled":
        out["excluded_unshuffled"] = len(ex)
    return out


# ---------------------------------------------------------------- the confidence-gated arm (owner, 2026-12-02)


def gated_correct(rec: dict, arm: str, tau: float) -> int:
    """The reuse arm's answer when its first-token margin is >= tau, else the own arm's answer."""
    a = rec["arms"][arm]
    return a["correct"] if a["margin"] >= tau else rec["arms"]["own"]["correct"]


def coverage(recs: Sequence[dict], arm: str, tau: float) -> float:
    return sum(r["arms"][arm]["margin"] >= tau for r in recs) / len(recs) if recs else 0.0


def pick_tau(cal: dict[str, list[dict]], arm: str, tol: float = GATE_TOL) -> dict:
    """The calibration rule: candidates = the arm's distinct first-token margins on the calibration rows (both
    types) and +inf (always own); the smallest candidate (the most reuse) at which the gated accuracy is at least
    own's accuracy - tol on EACH question type's calibration rows."""
    kinds = [k for k in KINDS if cal.get(k)]
    if not kinds:
        return {"tau": None}
    cands = sorted({r["arms"][arm]["margin"] for k in kinds for r in cal[k]}) + [float("inf")]
    own = {k: sum(r["arms"]["own"]["correct"] for r in cal[k]) / len(cal[k]) for k in kinds}
    n = sum(len(cal[k]) for k in kinds)
    for t in cands:
        acc = {k: sum(gated_correct(r, arm, t) for r in cal[k]) / len(cal[k]) for k in kinds}
        if all(acc[k] >= own[k] - tol for k in kinds):
            return {"tau": t,
                    "cal_coverage": round(sum(coverage(cal[k], arm, t) * len(cal[k]) for k in kinds) / n, 4),
                    "cal_acc": {k: round(v, 4) for k, v in acc.items()},
                    "cal_own": {k: round(v, 4) for k, v in own.items()}, "cal_rows": {k: len(cal[k]) for k in kinds}}
    raise AssertionError("tau = inf always qualifies")


def gated_saving(t_arm: float, t_full: float, cov: float) -> float:
    """Every row pays the reuse prefill; a fallback row (1 - coverage of them) also pays own's full prefill."""
    return 1.0 - (t_arm + (1.0 - cov) * t_full) / t_full


def at_most(c: dict, bound: float) -> str:
    """'cost <= bound': holds when the upper end is within it, fails when the lower end is beyond it."""
    return "holds" if c["ci"][1] <= bound else "fails" if c["ci"][0] > bound else "inconclusive"


def more_than(c: dict, bound: float) -> str:
    return "holds" if c["ci"][0] > bound else "fails" if c["ci"][1] <= bound else "inconclusive"


def combine_all(states: Sequence[str]) -> str:
    """Every part must hold."""
    if any(s == "fails" for s in states):
        return "fails"
    if states and all(s == "holds" for s in states):
        return "holds"
    for none in ("void", "untestable"):
        if states and all(s == none for s in states):
            return none
    return "inconclusive"


def combine_any(states: Sequence[str]) -> str:
    """One part holding is enough."""
    if any(s == "holds" for s in states):
        return "holds"
    if states and all(s == "fails" for s in states):
        return "fails"
    for none in ("void", "untestable"):
        if states and all(s == none for s in states):
            return none
    return "inconclusive"


def quartiles(xs: Sequence[float]) -> dict:
    xs = sorted(xs)
    if not xs:
        return {"n": 0}
    if len(xs) == 1:
        return {"n": 1, "median": xs[0], "q1": xs[0], "q3": xs[0]}
    q1, med, q3 = statistics.quantiles(xs, n=4, method="inclusive")
    return {"n": len(xs), "median": round(med, 6), "q1": round(q1, 6), "q3": round(q3, 6)}


def timing_summary(recs: list[dict]) -> dict:
    """Per batch size and arm: median and IQR of per-row seconds (batch seconds / rows) and savings."""
    out: dict = {}
    for b in sorted({r["batch_size"] for r in recs}):
        rs = [r for r in recs if r["batch_size"] == b]
        arms = list(rs[0]["seconds"])
        out[f"batch{b}"] = {
            "seconds_per_row": {a: quartiles([r["seconds"][a] / r["batch"] for r in rs]) for a in arms},
            "saving": {a: quartiles([r["saving"][a] for r in rs]) for a in arms if a != "full"}}
    return out


def h_k2(timing: dict[int, dict], arm: str, batch: str = "batch1") -> dict:
    """The H-K2 reading for one lower arm from timing summaries by L."""
    def med(L):
        try:
            return timing[L][batch]["saving"][arm]["median"]
        except KeyError:
            return None
    m800, m2000 = med(L_HEAD), med(L_LONG)
    if m800 is None or m2000 is None:
        return {"state": "untestable", "saving_800": m800, "saving_2000": m2000}
    ok = m800 >= K2_MIN and m2000 > m800
    return {"state": "holds" if ok else "fails", "saving_800": m800, "saving_2000": m2000,
            "only_at_2000": m800 < K2_MIN and m2000 >= K2_MIN}


# ---------------------------------------------------------------- reading the preds


def load(d: Path) -> tuple[dict, dict, dict, dict]:
    """-> (cache[kind][L][seed] = records, nocontext[kind] = records, timing[L] = records,
    cal[L][kind] = calibration records)."""
    cache: dict = {}
    noctx: dict = {}
    timing: dict = {}
    cal: dict = {}
    for p in sorted(d.glob("*.jsonl")):
        parts = p.stem.split("-")
        if parts[0] == "cal":
            cal.setdefault(int(parts[2][1:]), {})[parts[1]] = _jsonl(p)
        elif parts[0] == "nocontext":
            noctx[parts[1]] = _jsonl(p)
        elif parts[0] == "cache":
            kind, L, s = parts[1], int(parts[2][1:]), int(parts[3][1:])
            cache.setdefault(kind, {}).setdefault(L, {})[s] = _jsonl(p)
        elif parts[0] == "timing":
            timing[int(parts[1][1:])] = _jsonl(p)
    return cache, noctx, timing, cal


def analyse(d: Path, n_boot: int = 1000) -> dict:
    cache, noctx, timing_recs, cal = load(d)
    rep: dict = {"dir": str(d), "n_boot": n_boot, "accuracy": {}, "cost": {}, "precondition": {}, "verdicts": {},
                 "prediction": PREDICTION}
    for kind in KINDS:
        nc = noctx.get(kind)
        acc_nc = sum(r["arms"]["nocontext"]["correct"] for r in nc) / len(nc) if nc else None
        rep["accuracy"].setdefault(kind, {})["nocontext"] = None if acc_nc is None else round(acc_nc, 4)
        for L, by_seed in sorted(cache.get(kind, {}).items()):
            arms = list(next(iter(by_seed.values()))[0]["arms"])
            per = {a: {s: sum(r["arms"][a]["correct"] for r in rs) / len(rs) for s, rs in sorted(by_seed.items())}
                   for a in arms}
            rep["accuracy"][kind][L] = {a: {"mean": round(statistics.mean(v.values()), 4),
                                            "range": [round(min(v.values()), 4), round(max(v.values()), 4)],
                                            "per_seed": {s: round(x, 4) for s, x in v.items()}}
                                        for a, v in per.items()}
            rep["cost"].setdefault(kind, {})[L] = {a: cost(by_seed, a, n_boot) for a in arms if a != "own"}
            own = rep["accuracy"][kind][L]["own"]["mean"]
            rep["precondition"].setdefault(kind, {})[L] = {
                "own": own, "nocontext": acc_nc, "ratio_min": PRE_RATIO,
                "holds": None if acc_nc is None else own >= PRE_RATIO * acc_nc,
                "seeds": sorted(by_seed), "joint_writer_acc": _writer_acc(by_seed) if kind == "joint" else None,
                "unshuffled_rows": sum(1 for rs in by_seed.values() for r in rs if r.get("shuffled_from") is None)}
    rep["timing"] = {L: timing_summary(rs) for L, rs in sorted(timing_recs.items())}
    rep["gated"] = gated(cache, cal, rep, n_boot)
    rep["verdicts"] = verdicts(rep)
    return rep


def gated(cache: dict, cal: dict, rep: dict, n_boot: int) -> dict:
    """Per L and reuse arm: tau from the calibration rows, then on the test rows the coverage, accuracy, cost
    against own (paired clustered interval) and the batch-1 prefill saving with fallbacks charged."""
    out: dict = {}
    for L, cal_l in sorted(cal.items()):
        for arm in GATED:
            if not any(cal_l.get(k) for k in KINDS) or any(arm not in cal_l[k][0]["arms"] for k in KINDS
                                                          if cal_l.get(k)):
                continue
            pt = pick_tau(cal_l, arm)
            tau = pt["tau"]
            g = {"tau": "inf" if tau == float("inf") else tau, **{k: v for k, v in pt.items() if k != "tau"},
                 "test": {}}
            covs, ns = [], []
            for kind in KINDS:
                by_seed = cache.get(kind, {}).get(L)
                if not by_seed or arm not in by_seed[min(by_seed)][0]["arms"]:
                    continue
                recs = [r for rs in by_seed.values() for r in rs]
                cv = coverage(recs, arm, tau)
                covs.append(cv)
                ns.append(len(recs))
                acc = sum(gated_correct(r, arm, tau) for r in recs) / len(recs)
                c = cost(by_seed, arm, n_boot, correct_fn=lambda r, a=arm, t=tau: gated_correct(r, a, t))
                g["test"][kind] = {"coverage": round(cv, 4), "accuracy": round(acc, 4), "cost": c}
            if not ns:
                continue
            cov = sum(c * n for c, n in zip(covs, ns)) / sum(ns)
            g["coverage"] = round(cov, 4)
            try:
                med = rep["timing"][L]["batch1"]["seconds_per_row"]
                g["saving_batch1"] = round(gated_saving(med[arm]["median"], med["full"]["median"], cov), 4)
            except KeyError:
                g["saving_batch1"] = None
            out.setdefault(L, {})[arm] = g
    return out


def _writer_acc(by_seed: dict[int, list[dict]]) -> float:
    xs = [r["name_ok"] for rs in by_seed.values() for r in rs if r.get("name_ok") is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def _state(rep: dict, kind: str, arm: str, L: int, fn, bound: float) -> dict:
    c = rep["cost"].get(kind, {}).get(L, {}).get(arm)
    pre = rep["precondition"].get(kind, {}).get(L, {}).get("holds")
    if c is None:
        return {"state": "untestable"}
    if pre is False:
        return {"state": "void", **c}
    return {"state": fn(c, bound), **c}


def verdicts(rep: dict, L: int = L_HEAD) -> dict:
    k1 = {arm: {kind: _state(rep, kind, arm, L, at_most, K1_MAX) for kind in KINDS} for arm in LOWER}
    k1_arm = {arm: combine_all([v["state"] for v in k1[arm].values()]) for arm in LOWER}
    k3 = {arm: {kind: _state(rep, kind, arm, L, more_than, K3_MIN) for kind in KINDS} for arm in FULL}
    k3_all = combine_all([v["state"] for arm in FULL for v in k3[arm].values()])
    k2 = {arm: h_k2(rep["timing"], arm) for arm in LOWER}
    k2_any = combine_any([v["state"] for v in k2.values()])
    k4 = {arm: h_k4(rep, arm, L) for arm in GATED}
    return {
        "H-K4": {"state": combine_any([v["state"] for v in k4.values()]), "per_arm": k4, "L": L},
        "H-K1": {"state": combine_any(list(k1_arm.values())), "per_arm": k1_arm, "detail": k1, "L": L},
        "H-K2": {"state": k2_any, "per_arm": k2,
                 "with_h_k1": [a for a in LOWER if k1_arm[a] == "holds" and k2[a]["state"] == "holds"]},
        "H-K3": {"state": k3_all, "detail": k3, "L": L},
        "every_L": {str(x): {"H-K1": {a: {kind: _state(rep, kind, a, x, at_most, K1_MAX)["state"] for kind in KINDS}
                                      for a in LOWER},
                             "H-K3": {a: {kind: _state(rep, kind, a, x, more_than, K3_MIN)["state"] for kind in KINDS}
                                      for a in FULL}}
                    for x in sorted({x for kind in rep["cost"] for x in rep["cost"][kind]})},
    }


def h_k4(rep: dict, arm: str, L: int = L_HEAD) -> dict:
    """The gated arm at its calibrated tau: saving (batch 1, fallbacks charged) >= 0.30 at L and the test cost
    against own <= 0.02 on both question types (point estimates; intervals reported); void where P-K fails."""
    g = rep.get("gated", {}).get(L, {}).get(arm)
    if not g or g.get("saving_batch1") is None or set(g["test"]) != set(KINDS):
        return {"state": "untestable"}
    if any(rep["precondition"].get(k, {}).get(L, {}).get("holds") is False for k in KINDS):
        return {"state": "void"}
    ok = g["saving_batch1"] >= K4_MIN and all(g["test"][k]["cost"]["point"] <= GATE_TOL for k in KINDS)
    return {"state": "holds" if ok else "fails", "saving": g["saving_batch1"], "coverage": g["coverage"],
            "cost": {k: g["test"][k]["cost"]["point"] for k in KINDS}}


def main(argv=None) -> int:
    import os
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    scratch = os.environ.get("CALLOSUM_SCRATCH", "./scratch")
    ap.add_argument("--dir", default=os.path.join(scratch, "tier4", "cache_reuse", "preds"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--json", default=str(ROOT / "experiments" / "tier4" / "cache_reuse.json"))
    a = ap.parse_args(argv)
    d = Path(a.dir)
    if not d.is_dir() or not any(d.glob("cache-*.jsonl")):
        print(f"cache_reuse: no preds under {d}", file=sys.stderr)
        return 3
    rep = analyse(d, a.n_boot)
    Path(a.json).write_text(json.dumps(rep, indent=1) + "\n")
    v = rep["verdicts"]
    for h in ("H-K1", "H-K2", "H-K3", "H-K4"):
        print(f"{h}: {v[h]['state']}  (predicted: {PREDICTION[h]})")
    for kind in KINDS:
        for L, c in rep["cost"].get(kind, {}).items():
            print(f"  {kind:7s} L={L:5d} " + "  ".join(f"{arm} {x['point']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
                                                    for arm, x in c.items()))
    print(f"-> {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
