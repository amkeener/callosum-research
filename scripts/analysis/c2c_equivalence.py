#!/usr/bin/env python3
"""Equivalence / non-inferiority of the C2C capacity controls against the 10 % fuser (arm C).

    python3 scripts/analysis/c2c_equivalence.py [--eval-root $CALLOSUM_SCRATCH/c2c/eval]
        [--out experiments/c2c/equivalence.json] [--md PATH] [--boot 10000] [--seed 20261128]
        [--margin 2.0]

Reads the per-item `*_cot.csv` files the C2C evaluator wrote (one per arm x seed x dataset; they
live on scratch, not in git) and compares each control (S, N, L768, L32) with C on MMLU-Redux,
ARC-C and OpenBookQA, and on the three pooled by item. Runs are discovered by directory name
(`C-rosetta-<ds>-s<seed>` ...), so new seeds are picked up by rerunning the same command. Only
seeds complete on all three datasets are used; incomplete ones are listed in the output.

How seeds are combined. Per item, an arm's score is the mean over its seeds of 0/1 correctness.
d_i = control_i - C_i on the items both arms share (joined on subject, question_id, question
text); the estimate is mean(d_i) in points, which is the difference of the seed-mean accuracies.

Three intervals per comparison, at 90 % and 95 %:
  item    percentile bootstrap over items (paired, stratified by dataset when pooled). It treats
          the trained checkpoints as fixed: "do these checkpoints differ on new items?".
  seed    t interval on per-seed accuracies, items fixed. Two variants: `welch` (each arm's own
          seed variance; undefined when an arm has one seed) and `pooled` (one seed SD per
          dataset pooled over all five arms, df = sum(n_seeds - 1); an ASSUMPTION of equal
          seed variance across arms that lets a one-seed arm be assessed).
  total   estimate +- t * sqrt(se_item^2 + se_seed^2), with the seed variant's df. This is
          the interval for "would the recipe differ, new seeds and new items". Summing the two
          variances counts the seed-by-item interaction twice, so it is slightly conservative.

Verdicts by CI inclusion against a margin m (points). Equivalence (TOST at alpha): the
(1 - 2 alpha) interval lies inside (-m, +m). Non-inferiority of the control at alpha: the lower
bound of the (1 - 2 alpha) interval is above -m. So the 90 % interval gives alpha = 0.05 and
the 95 % interval alpha = 0.025.

Margins reported (all from quantities in the repo or computed here from the same files):
  prereg       2.0 points, the matching rule in collect_results.py (CONTROL_TOL)
  half_gain    50 % of C's gain over the receiver on that dataset (effect retention)
  quarter_gain 25 % of the same gain
  c_seed_range max - min of C's per-seed accuracy on that dataset
  two_item_se  2 x the paired item-level SE of this comparison: a resolution floor, not a
               margin (a margin below it cannot be met even when the true difference is zero)

Exit: 0 ok, 2 bad args, 3 input missing (no complete seed of C or of the receiver).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ("mmlu-redux", "ai2-arc", "openbookqa")
POOLED = "pooled"
REFERENCE = "C"
# arm -> directory pattern; {ds} is the dataset, the seed is the trailing integer
ARMS = {
    "C": "C-rosetta-{ds}-s",
    "S": "S-rosetta-{ds}-s",
    "N": "N-rosetta-{ds}-s",
    "L768": "L-receiver-{ds}-r768-s",
    "L32": "L-receiver-{ds}-r32-s",
}
RECEIVER = "A-receiver-{ds}"
PREREG_MARGIN = 2.0
LEVELS = (0.90, 0.95)
Key = tuple  # (subject, question_id, question[:200])


# ---------------------------------------------------------------- Student t without scipy

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)),
                   -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-14:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_quantile(p: float, df: float) -> float:
    """Upper quantile of Student's t (p in (0.5, 1)), by bisection on the CDF."""
    if not 0.5 < p < 1.0 or df <= 0:
        raise ValueError(f"t_quantile needs 0.5 < p < 1 and df > 0, got {p}, {df}")
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- loading

@dataclass
class Arm:
    name: str
    seeds: list[int] = field(default_factory=list)
    # dataset -> seed -> {item key: 0/1}
    runs: dict[str, dict[int, dict[Key, int]]] = field(default_factory=dict)
    incomplete: dict[int, list[str]] = field(default_factory=dict)  # seed -> missing datasets


def load_csv(path: Path) -> dict[Key, int]:
    csv.field_size_limit(1 << 26)
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    # question_id restarts per subject on mmlu-redux: key on subject + id + question text
    return {(r["subject"], r["question_id"], r["question"].strip()[:200]):
            int(r["is_correct"].strip().lower() in ("true", "1")) for r in rows}


def _run_csv(run_dir: Path) -> Path | None:
    files = sorted(run_dir.glob("*_cot.csv"))
    return files[-1] if files else None


def discover(eval_root: Path, arm: str) -> Arm:
    """Every seed of `arm` under eval_root; a seed is used only if all DATASETS have a CSV."""
    found: dict[int, dict[str, Path]] = {}
    for ds in DATASETS:
        prefix = ARMS[arm].format(ds=ds)
        for d in sorted(eval_root.glob(prefix + "*")):
            m = re.fullmatch(re.escape(prefix) + r"(\d+)", d.name)
            f = _run_csv(d) if m else None
            if m and f is not None:
                found.setdefault(int(m.group(1)), {})[ds] = f
    out = Arm(arm)
    for seed in sorted(found):
        missing = [ds for ds in DATASETS if ds not in found[seed]]
        if missing:
            out.incomplete[seed] = missing
            continue
        out.seeds.append(seed)
        for ds in DATASETS:
            out.runs.setdefault(ds, {})[seed] = load_csv(found[seed][ds])
    return out


def load_receiver(eval_root: Path) -> dict[str, dict[Key, int]] | None:
    out = {}
    for ds in DATASETS:
        f = _run_csv(eval_root / RECEIVER.format(ds=ds))
        if f is None:
            return None
        out[ds] = load_csv(f)
    return out


# ---------------------------------------------------------------- statistics

def item_matrix(arm: Arm, ds: str, keys: list[Key]) -> np.ndarray:
    """(n_seeds, n_items) 0/1 matrix on the given items."""
    return np.array([[arm.runs[ds][s][k] for k in keys] for s in arm.seeds], dtype=np.float64)


def shared_keys(runs: list[dict[Key, int]]) -> list[Key]:
    common = set(runs[0])
    for r in runs[1:]:
        common &= set(r)
    return sorted(common)


def boot_sums(d: np.ndarray, n_boot: int, rng: np.random.Generator, chunk: int = 500) -> np.ndarray:
    """Bootstrap distribution of sum(d) under resampling items with replacement."""
    out = np.empty(n_boot)
    n = d.size
    for i in range(0, n_boot, chunk):
        b = min(chunk, n_boot - i)
        out[i:i + b] = d[rng.integers(0, n, size=(b, n))].sum(axis=1)
    return out


def interval(lo: float, hi: float) -> list[float]:
    return [round(lo, 3), round(hi, 3)]


def verdict(ci: list[float] | None, margin: float) -> dict[str, bool | None]:
    """CI-inclusion verdicts: equivalence (both bounds inside +-m), non-inferiority (lower)."""
    if ci is None or margin is None or math.isnan(margin):
        return {"equivalent": None, "non_inferior": None}
    return {"equivalent": bool(ci[0] > -margin and ci[1] < margin),
            "non_inferior": bool(ci[0] > -margin)}


def seed_se(acc_x: np.ndarray, acc_c: np.ndarray, pooled_sd: float | None,
            pooled_df: int) -> dict[str, dict | None]:
    """SE (points) and df of the difference of seed means, Welch and pooled-SD variants."""
    nx, nc = acc_x.size, acc_c.size
    out: dict[str, dict | None] = {"welch": None, "pooled": None}
    if nx > 1 and nc > 1:
        vx, vc = acc_x.var(ddof=1) / nx, acc_c.var(ddof=1) / nc
        se2 = vx + vc
        if se2 > 0:
            df = se2 ** 2 / (vx ** 2 / (nx - 1) + vc ** 2 / (nc - 1))
            out["welch"] = {"se": math.sqrt(se2), "df": df}
    if pooled_sd is not None and pooled_df > 0:
        out["pooled"] = {"se": pooled_sd * math.sqrt(1 / nx + 1 / nc), "df": float(pooled_df)}
    return out


def pooled_seed_sd(per_seed: dict[str, np.ndarray]) -> tuple[float | None, int]:
    """One seed SD pooled over arms (points): sqrt(sum SS / sum(n - 1)). Assumes equal variance."""
    ss = sum(float(((a - a.mean()) ** 2).sum()) for a in per_seed.values())
    df = sum(a.size - 1 for a in per_seed.values())
    return (math.sqrt(ss / df), df) if df > 0 else (None, 0)


def compare(d_by_ds: dict[str, np.ndarray], boots: dict[str, np.ndarray], scope: list[str],
            acc_x: np.ndarray, acc_c: np.ndarray, pooled_sd: float | None, pooled_df: int,
            margins: dict[str, float]) -> dict:
    """One control-vs-C comparison on `scope` (one dataset, or all three pooled by item)."""
    d = np.concatenate([d_by_ds[ds] for ds in scope])
    n = d.size
    est = 100 * d.mean()
    # paired analytic SE; pooled scope is stratified, so sum the per-dataset variances
    se_item = 100 * math.sqrt(sum(d_by_ds[ds].var(ddof=1) * d_by_ds[ds].size for ds in scope)) / n
    boot = 100 * sum(boots[ds] for ds in scope) / n
    res: dict = {"n_items": int(n), "diff": round(est, 3), "se_item": round(se_item, 3),
                 "seeds_control": int(acc_x.size), "seeds_C": int(acc_c.size),
                 "control_seed_acc": [round(float(a), 2) for a in acc_x],
                 "C_seed_acc": [round(float(a), 2) for a in acc_c], "intervals": {}}
    ses = seed_se(acc_x, acc_c, pooled_sd, pooled_df)
    res["se_seed"] = {k: (None if v is None else {"se": round(v["se"], 3), "df": round(v["df"], 2)})
                      for k, v in ses.items()}
    margins = dict(margins, two_item_se=2 * se_item)
    res["margins"] = {k: round(v, 3) for k, v in margins.items()}
    for level in LEVELS:
        a = (1 - level) / 2
        cis: dict[str, list[float] | None] = {
            "item": interval(*np.quantile(boot, [a, 1 - a]))}
        for variant, s in ses.items():
            if s is None:
                cis[f"seed_{variant}"] = cis[f"total_{variant}"] = None
                continue
            t = t_quantile(1 - a, s["df"])
            cis[f"seed_{variant}"] = interval(est - t * s["se"], est + t * s["se"])
            tot = math.hypot(s["se"], se_item)
            cis[f"total_{variant}"] = interval(est - t * tot, est + t * tot)
        res["intervals"][f"{int(level * 100)}"] = {
            kind: {"ci": ci, "verdicts": {m: verdict(ci, mv) for m, mv in margins.items()}}
            for kind, ci in cis.items()}
    return res


def analyse(eval_root: Path, n_boot: int = 10000, seed: int = 20261128,
            prereg: float = PREREG_MARGIN) -> dict:
    arms = {a: discover(eval_root, a) for a in ARMS}
    receiver = load_receiver(eval_root)
    if receiver is None or not arms[REFERENCE].seeds:
        raise FileNotFoundError(f"no receiver or no complete seed of {REFERENCE} under {eval_root}")
    present = [a for a in ARMS if arms[a].seeds]
    rng = np.random.default_rng(seed)
    out: dict = {"eval_root": str(eval_root), "n_boot": n_boot, "rng_seed": seed,
                 "prereg_margin": prereg, "reference": REFERENCE,
                 "inventory": {a: {"seeds_used": arms[a].seeds,
                                   "incomplete": {str(k): v for k, v in arms[a].incomplete.items()}}
                               for a in ARMS},
                 "arms": {}, "comparisons": {}}

    # items shared by every run of every arm and the receiver, per dataset
    keys = {ds: shared_keys([receiver[ds]] + [arms[a].runs[ds][s] for a in present
                                               for s in arms[a].seeds]) for ds in DATASETS}
    out["n_items"] = {ds: len(keys[ds]) for ds in DATASETS}
    out["n_items_dropped"] = {
        ds: max(len(r) for r in [receiver[ds]] + [arms[a].runs[ds][s] for a in present
                                                  for s in arms[a].seeds]) - len(keys[ds])
        for ds in DATASETS}
    mats = {a: {ds: item_matrix(arms[a], ds, keys[ds]) for ds in DATASETS} for a in present}
    rec = {ds: np.array([receiver[ds][k] for k in keys[ds]], dtype=np.float64) for ds in DATASETS}
    scopes = {ds: [ds] for ds in DATASETS}
    scopes[POOLED] = list(DATASETS)

    def seed_acc(a: str, scope: list[str]) -> np.ndarray:
        return 100 * np.concatenate([mats[a][ds] for ds in scope], axis=1).mean(axis=1)

    per_seed = {sc: {a: seed_acc(a, scope) for a in present} for sc, scope in scopes.items()}
    rec_acc = {sc: 100 * float(np.concatenate([rec[ds] for ds in scope]).mean())
               for sc, scope in scopes.items()}
    margins: dict[str, dict[str, float]] = {}
    for sc in scopes:
        c = per_seed[sc][REFERENCE]
        gain = float(c.mean()) - rec_acc[sc]
        sd, df = pooled_seed_sd(per_seed[sc])
        margins[sc] = {"prereg": prereg, "half_gain": 0.5 * gain, "quarter_gain": 0.25 * gain,
                       "c_seed_range": float(c.max() - c.min()) if c.size > 1 else float("nan")}
        out["arms"][sc] = {
            "receiver_acc": round(rec_acc[sc], 2), "C_gain_over_receiver": round(gain, 3),
            "pooled_seed_sd": None if sd is None else round(sd, 3), "pooled_seed_df": df,
            "per_seed_acc": {a: [round(float(x), 2) for x in per_seed[sc][a]] for a in present},
            "seed_mean": {a: round(float(per_seed[sc][a].mean()), 2) for a in present},
            "seed_range": {a: round(float(np.ptp(per_seed[sc][a])), 2) for a in present}}

    for a in present:
        if a == REFERENCE:
            continue
        d = {ds: mats[a][ds].mean(axis=0) - mats[REFERENCE][ds].mean(axis=0) for ds in DATASETS}
        boots = {ds: boot_sums(d[ds], n_boot, rng) for ds in DATASETS}
        out["comparisons"][a] = {}
        for sc, scope in scopes.items():
            sd, df = pooled_seed_sd(per_seed[sc])
            out["comparisons"][a][sc] = compare(d, boots, scope, per_seed[sc][a],
                                                per_seed[sc][REFERENCE], sd, df, margins[sc])
    return out


# ---------------------------------------------------------------- report

def _fmt_ci(ci: list[float] | None) -> str:
    return "n/a" if ci is None else f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def _fmt_v(v: dict[str, bool | None]) -> str:
    if v["equivalent"] is None:
        return "n/a"
    return "EQ" if v["equivalent"] else ("NI" if v["non_inferior"] else "no")


def markdown(res: dict) -> str:
    """Tables: intervals per comparison, then verdicts per margin (EQ / NI / no / n/a)."""
    lines = ["| control (seeds) vs C (seeds) | dataset | n | diff | item SE | 90% item | 95% item "
             "| 90% total, pooled seed SD | 95% total, pooled seed SD | 90% total, Welch |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for a, by in res["comparisons"].items():
        for sc, r in by.items():
            i90, i95 = r["intervals"]["90"], r["intervals"]["95"]
            lines.append(
                f"| {a} ({r['seeds_control']}) vs C ({r['seeds_C']}) | {sc} | {r['n_items']} "
                f"| {r['diff']:+.2f} | {r['se_item']:.2f} | {_fmt_ci(i90['item']['ci'])} "
                f"| {_fmt_ci(i95['item']['ci'])} | {_fmt_ci(i90['total_pooled']['ci'])} "
                f"| {_fmt_ci(i95['total_pooled']['ci'])} | {_fmt_ci(i90['total_welch']['ci'])} |")
    names = ("prereg", "half_gain", "quarter_gain", "c_seed_range", "two_item_se")
    for kind, title in (("item", "item-level interval (checkpoints fixed)"),
                        ("total_pooled", "total interval, pooled seed SD (assumption)"),
                        ("total_welch", "total interval, Welch (arm-specific seed variance)")):
        lines += ["", f"Verdicts, {title}; each cell is margin in points: verdict from the 90% "
                  "interval / from the 95% interval. EQ = equivalent (TOST), NI = control "
                  "non-inferior only, no = neither, n/a = not assessable.", "",
                  "| control | dataset | " + " | ".join(names) + " |",
                  "|---|---|" + "---|" * len(names)]
        for a, by in res["comparisons"].items():
            for sc, r in by.items():
                cells = []
                for m in names:
                    v90 = r["intervals"]["90"][kind]["verdicts"][m]
                    v95 = r["intervals"]["95"][kind]["verdicts"][m]
                    mv = r["margins"][m]
                    cells.append(f"{mv:.2f}: {_fmt_v(v90)} / {_fmt_v(v95)}"
                                 if not math.isnan(mv) else "n/a")
                lines.append(f"| {a} | {sc} | " + " | ".join(cells) + " |")
    lines += ["", "| dataset | receiver | C gain | pooled seed SD (df) | per-seed accuracy |",
              "|---|---|---|---|---|"]
    for sc, r in res["arms"].items():
        accs = "; ".join(f"{a} {' / '.join(f'{x:.2f}' for x in v)}"
                         for a, v in r["per_seed_acc"].items())
        lines.append(f"| {sc} | {r['receiver_acc']:.2f} | {r['C_gain_over_receiver']:+.2f} "
                     f"| {r['pooled_seed_sd']} ({r['pooled_seed_df']}) | {accs} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    scratch = os.environ.get("CALLOSUM_SCRATCH", "./scratch")
    ap.add_argument("--eval-root", type=Path, default=Path(scratch) / "c2c" / "eval")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/c2c/equivalence.json")
    ap.add_argument("--md", type=Path, default=None, help="also write the markdown tables here")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--margin", type=float, default=PREREG_MARGIN,
                    help="the absolute margin reported as `prereg` (points)")
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    if args.boot < 100 or args.margin <= 0:
        print("--boot must be >= 100 and --margin > 0", file=sys.stderr)
        return 2
    try:
        res = analyse(args.eval_root, args.boot, args.seed, args.margin)
    except FileNotFoundError as e:
        print(f"input missing: {e}", file=sys.stderr)
        return 3
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    md = markdown(res)
    if args.md:
        args.md.write_text(md)
    print(md)
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
