#!/usr/bin/env python3
"""Recompute the paper's AURC numbers, paired differences and clustered bootstrap intervals from the per-example
files under `experiments/per_item/` ALONE, and compare them with the committed summaries. No dataset, checkpoint
or GPU is needed; torch is not imported.

    python3 scripts/analysis/verify_per_item.py [--dir experiments/per_item] [--only tier2 tier4 generalist
        entropy_diag scale7b] [--boot none|headline|all] [--n-boot 1000] [--jobs 1] [--json PATH]

What is compared, per experiment (committed summary in brackets):
  tier2         the 2x2 and the combined gates at every T, the cross-fit T*, selective accuracy
                [freeze/tier2/rescore_2x2.json]
  tier4         per specialist set, N and router: every arm x score AURC, selective accuracy, the curve points,
                accuracy, the best score per arm [freeze/tier4/compose*/rc_*.json]
  generalist    the generalist's curves and accuracy against the composed arms [freeze/tier4/compose/c1calib*.json]
  entropy_diag  the permuted / flattened tail against the unmodified mixture and C6-tau
                [experiments/tier4/entropy_diag.json]
  scale7b       the 2x2, the text bar, D, G_text, G_soft under both scorings, three data seeds
                [experiments/scale7b/results/p1/curves-test-s{0,1,2}.json]

Bootstrap (--boot): `none` skips it; `headline` (default) recomputes the intervals the paper quotes; `all`
recomputes every interval in the summaries (tens of CPU-minutes on one core; use --jobs). The draws are those of
the original scripts: `_tier2_risk_coverage.boot`, random.Random(0), 1000 draws, clusters resampled with
replacement, the same draws on both sides of a paired difference.

Reuse: AURC, the curve, selective accuracy, ranks and the bootstrap are imported from
`scripts/dl385/_tier2_risk_coverage.py`; the tier 2 cross-fit and 2x2 from `_tier2_rescore_2x2.py`; the 7B
re-scoring from `_scale7b_risk_coverage.py`. `_tier4_risk_coverage.py` imports torch (through
`callosum.eval.chain`), so its three small functions (`_num`, `combos`, `curves_for`) are copied below;
`tests/test_per_item_export.py` ties the copies to the originals.

Tolerance: the summaries store four decimals, so a recomputed value is rounded to four decimals and must then
equal the committed one within 1e-6. Exit: 0 all equal, 1 a mismatch, 3 a file is missing or its hash is wrong.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ("tier2", "tier4", "generalist", "entropy_diag", "scale7b")
TOL = 1e-6
SCORES = ("pmax_min", "pmax_mean", "logp_sum", "margin_min", "neg_ent")  # callosum.eval.chain.SCORES
COMBOS = ("combo_logp", "combo_rank")
ALL_SCORES = (*SCORES, "final_margin", "final_logp", *COMBOS)
TIER4_SETS = {"original": "compose", "retrained": "compose_u"}
GEN_NAMES = [f"{sg}_{st}" for sg in ("hop1", "hop2", "final", "all") for st in ("pmax_min", "logp_sum", "margin_min")]
DIAG_MODES = {"mix": "c3soft", "tailperm": "c3soft.tailperm", "tailflat": "c3soft.tailflat"}


def _load(name: str):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/dl385" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load("_tier2_risk_coverage")
t2 = _load("_tier2_rescore_2x2")
s7 = _load("_scale7b_risk_coverage")


# ------------------------------------------------------------------ copies of _tier4_risk_coverage.py (torch-free)
def _num(x) -> float:
    x = float(x)
    return float("-inf") if x != x else x  # NaN (no answer token) ranks last


def combos(scores: list[dict]) -> list[dict]:
    """combo_logp = logp_sum + final_logp; combo_rank = the mean percentile rank of logp_sum and final_margin."""
    lp = [_num(s.get("logp_sum", float("nan"))) for s in scores]
    fl = [_num(s.get("final_logp", float("nan"))) for s in scores]
    fm = [_num(s.get("final_margin", float("nan"))) for s in scores]
    r1, r2 = rc.ranks(lp), rc.ranks(fm)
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


# ------------------------------------------------------------------ reading the exported files
def dec(v) -> float:
    """A score as exported -> float: null = NaN (no score), "inf" / "-inf" = the infinities."""
    return float("nan") if v is None else float(v)


def read(d: Path, rel: str) -> list[dict]:
    with gzip.open(d / rel, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def chain_recs(rows: list[dict]) -> dict[tuple[str, str], dict[str, dict]]:
    """(split, arm) -> id -> a record shaped like the compose / reader preds the original scripts read."""
    out: dict = {}
    for r in rows:
        sc = {s: dec(r[f"w_{s}"]) for s in SCORES}
        sc |= {"final_margin": dec(r["r_margin"]), "final_logp": dec(r["r_logp"])}
        out.setdefault((r["split"], r["arm"]), {})[r["id"]] = {**r, "keys": r["cluster"], "scores": sc}
    return out


# ------------------------------------------------------------------ comparison
class Check:
    def __init__(self, name: str):
        self.name, self.n, self.max_dev, self.bad = name, 0, 0.0, []

    def cmp(self, label: str, got, want) -> None:
        if isinstance(want, dict) and isinstance(got, dict):
            if set(got) != set(want):
                self.n += 1
                self.bad.append(f"{label}: keys {sorted(set(got) ^ set(want))}")
                return
            for k in want:
                self.cmp(f"{label}.{k}", got[k], want[k])
        elif isinstance(want, (list, tuple)) and isinstance(got, (list, tuple)):
            if len(got) != len(want):
                self.n += 1
                self.bad.append(f"{label}: length {len(got)} != {len(want)}")
                return
            for k, (g, w) in enumerate(zip(got, want)):
                self.cmp(f"{label}[{k}]", g, w)
        elif isinstance(want, (int, float)) and not isinstance(want, bool) and isinstance(got, (int, float)):
            self.n += 1
            dev = abs(float(got) - float(want)) if got == got and want == want else (0.0 if got != got and want != want
                                                                                     else float("inf"))
            self.max_dev = max(self.max_dev, dev)
            if dev > TOL:
                self.bad.append(f"{label}: {got} != {want}")
        else:
            self.n += 1
            if got != want:
                self.bad.append(f"{label}: {got!r} != {want!r}")

    def result(self) -> dict:
        return {"name": self.name, "values": self.n, "max_abs_dev": self.max_dev, "mismatches": self.bad}


def table(cv: dict) -> dict:
    """`_tier4_risk_coverage.table`: AURC, selective accuracy and about 100 curve points per curve."""
    rep = {}
    for n, (sc, c) in cv.items():
        cov, acc = rc.curve(sc, c)
        step = max(1, len(cov) // 100)
        rep[n] = {"aurc": round(rc.aurc(sc, c), 4),
                  "sel_acc": {str(x): round(rc.at_cov(sc, c, x), 4) for x in rc.COVERAGES},
                  "points": [[round(x, 4), round(y, 4)] for x, y in zip(cov[::step], acc[::step])]}
    return rep


def boot_check(chk: Check, label: str, cv: dict, keys: list, committed: dict, mode: str, headline, n_boot: int) -> None:
    """Recompute the committed intervals (all, or those named in `headline`) with the original draws. The draws
    depend on the cluster keys only, so a subset of the curves reproduces the same intervals."""
    want = {k: v for k, v in committed.items() if mode == "all" or (mode == "headline" and k in headline)}
    if not want:
        return
    pairs = [tuple(k.split(" - ")) for k in want if " - " in k]
    names = sorted({k for k in want if " - " not in k} | {x for p in pairs for x in p})
    got = rc.boot({n: cv[n] for n in names}, keys, pairs, n_boot)
    for k in want:
        chk.cmp(f"{label}.ci[{k}]", got[k], want[k])


# ------------------------------------------------------------------ tier 2
def tier2_data(rows: list[dict]) -> dict:
    """The dict `_tier2_rescore_2x2.load` builds, from the exported rows (already in id order)."""
    d: dict = {"arg": {}, "ac": {}, "keys": {}, "soft": {}}
    for r in rows:
        rec = {"margin": dec(r["r_margin"]), "correct": r["correct"], "p_top1": dec(r["r_p_top1"])}
        if r["arm"] == "text":
            d["arg"][r["id"]] = rec
            d["ac"][r["id"]] = {"logp_sum": dec(r["w_logp_sum"])}
            d["keys"][r["id"]] = r["cluster"]
        else:
            t = int(r["T"]) if float(r["T"]).is_integer() else r["T"]
            d["soft"].setdefault(t, {})[r["id"]] = rec
    ok = lambda r: r["margin"] == r["margin"]  # noqa: E731
    d["ids"] = [i for i in d["arg"] if ok(d["arg"][i]) and all(i in sr and ok(sr[i]) for sr in d["soft"].values())]
    return d


def verify_tier2(d: Path, mode: str, n_boot: int) -> list[dict]:
    want = json.loads((ROOT / "freeze/tier2/rescore_2x2.json").read_text())
    calib = tier2_data(read(d, f"tier2/{t2.CALIB}.jsonl.gz"))
    chk = Check("tier2")
    for f, w in want.items():
        data = calib if f == t2.CALIB else tier2_data(read(d, f"tier2/{f}.jsonl.gz"))
        ids = data["ids"]
        if f == t2.CALIB:
            star, ts = t2.cross_fit(data, ids)
            t_star = {"method": "2-fold cross-fit by person", "folds": ts}
        else:
            t = t2.choose_t(calib, calib["ids"], set(data["soft"]) & set(calib["soft"]))
            star, t_star = data["soft"][t], {"method": f"lowest soft/reader AURC on {t2.CALIB}", "t": t}
        chk.cmp(f"{f}.n", len(ids), w["n"])
        chk.cmp(f"{f}.temps", sorted(data["soft"]), w["temps"])
        chk.cmp(f"{f}.t_star", t_star, w["t_star"])
        chk.cmp(f"{f}.sweep", {f"{t:g}": t2.summarise(t2.curves_at(data, ids, data["soft"][t]))
                               for t in sorted(data["soft"])}, w["sweep"])
        arms = {"T*": star} | {f"{t:g}": data["soft"][t] for t in t2.FIXED if t in data["soft"]}
        keys = [data["keys"][i] for i in ids]
        chk.cmp(f"{f}.arms", sorted(arms), sorted(w["arms"]))
        for name, soft in arms.items():
            cv = t2.curves_at(data, ids, soft)
            chk.cmp(f"{f}.arms.{name}.curves", t2.summarise(cv), w["arms"][name]["curves"])
            chk.cmp(f"{f}.arms.{name}.pairs", [list(p) for p in t2.pairs_for(cv)], w["arms"][name]["pairs"])
            head = {"text/writer", "text/reader", "soft/writer", "soft/reader",
                    "soft/reader - text/writer"} if name in ("T*", "0.5") else set()
            boot_check(chk, f"{f}.arms.{name}", cv, keys, w["arms"][name]["aurc_ci"], mode, head, n_boot)
    return [chk.result()]


# ------------------------------------------------------------------ tier 4 composed arms
def verify_tier4_file(d: Path, spec_set: str, stem: str, mode: str, n_boot: int) -> dict:
    want = json.loads((ROOT / "freeze/tier4" / TIER4_SETS[spec_set] / f"{stem}.json").read_text())
    recs = chain_recs(read(d, f"tier4/{spec_set}/{stem}.jsonl.gz"))
    chk = Check(f"tier4 {spec_set}")
    for f, w in want.items():
        arms = list(w["accuracy"])
        by = {a: recs.get((f, a), {}) for a in arms}
        ids = sorted(set.intersection(*(set(r) for r in by.values())))
        keys = [by[arms[0]][i]["keys"] for i in ids]
        cv: dict = {}
        for a in arms:
            cv |= curves_for(by[a], ids, a)
        lab = f"{spec_set}/{stem}.{f}"
        chk.cmp(f"{lab}.n", len(ids), w["n"])
        chk.cmp(f"{lab}.T", by["c3soft"][ids[0]]["T"] if "c3soft" in by and ids else None, w["T"])
        # the scores a summary swept are those it lists (the combined gates were added after the original set's
        # trained-router summaries were written)
        swept = {a: [s for s in ALL_SCORES if f"{a}/{s}" in w["curves"]] for a in arms}
        chk.cmp(f"{lab}.best_score", {a: min(swept[a], key=lambda s: rc.aurc(*cv[f"{a}/{s}"])) for a in arms},
                w["best_score"])
        chk.cmp(f"{lab}.accuracy", {a: round(sum(by[a][i]["correct"] for i in ids) / max(1, len(ids)), 4)
                                    for a in arms}, w["accuracy"])
        chk.cmp(f"{lab}.curves", table({k: v for k, v in cv.items() if k in w["curves"]}), w["curves"])
        head = {"c3soft/final_margin", "c6/logp_sum", "c3soft/final_margin - c6/logp_sum"} if f.endswith("_confab") else set()
        boot_check(chk, lab, cv, keys, w["aurc_ci"], mode, head, n_boot)
    return chk.result()


# ------------------------------------------------------------------ tier 4 generalists
def verify_generalist_file(d: Path, stem: str, mode: str, n_boot: int) -> dict:
    want = json.loads((ROOT / "freeze/tier4/compose" / f"{stem}.json").read_text())
    gen: dict = {}
    for r in read(d, f"tier4/generalist/{stem}.jsonl.gz"):
        gen.setdefault(r["split"], {})[r["id"]] = r
    comp = chain_recs(read(d, f"tier4/original/rc_oracle_n{want['n']}.jsonl.gz"))
    chk = Check("generalist")
    for f, w in want["files"].items():
        mine = gen.get(f, {})
        recs = {a: comp.get((f, a), {}) for a in ("c6", "c3argmax", "c3soft")}
        ids = sorted(set(mine) & set.intersection(*(set(r) for r in recs.values())))
        keys = [mine[i]["cluster"] for i in ids]
        c1 = [float(mine[i]["correct"]) for i in ids]
        cv: dict = {f"C1-CoT/{nm}": ([_num(dec(mine[i][f"g_{nm}"])) for i in ids], c1) for nm in GEN_NAMES}
        cv["C1-CoT/oracle"] = (c1, c1)
        best1 = min(GEN_NAMES, key=lambda nm: rc.aurc(*cv[f"C1-CoT/{nm}"]))
        acc, best = {}, {}
        for a, rr in recs.items():
            c = [float(rr[i]["correct"]) for i in ids]
            acc[a] = round(sum(c) / max(1, len(c)), 4)
            for s in (*SCORES, "final_margin", "final_logp"):
                cv[f"{a}/{s}"] = ([_num(rr[i]["scores"][s]) for i in ids], c)
            best[a] = min((*SCORES, "final_margin", "final_logp"), key=lambda s: rc.aurc(*cv[f"{a}/{s}"]))
        lab = f"{stem}.{f}"
        chk.cmp(f"{lab}.n", len(mine), w["n"])
        chk.cmp(f"{lab}.T", recs["c3soft"][ids[0]]["T"], want["T"])
        chk.cmp(f"{lab}.generalist_accuracy", round(sum(r["correct"] for r in mine.values()) / max(1, len(mine)), 4),
                w["generalist_accuracy"])
        chk.cmp(f"{lab}.best_generalist_score", best1, w["best_generalist_score"])
        chk.cmp(f"{lab}.composed.accuracy", acc, w["composed"]["accuracy"])
        chk.cmp(f"{lab}.composed.best_score", best, w["composed"]["best_score"])
        chk.cmp(f"{lab}.curves", {n: {k: v for k, v in t.items() if k != "points"} for n, t in table(cv).items()},
                w["curves"])
        head = {f"C1-CoT/{best1} - c6/logp_sum", f"C1-CoT/{best1} - c3soft/final_margin",
                f"C1-CoT/{best1}"} if f.endswith("_confab") else set()
        boot_check(chk, lab, cv, keys, w["aurc_ci"], mode, head, n_boot)
    return chk.result()


# ------------------------------------------------------------------ tier 4 entropy against identity
def verify_entropy_diag(d: Path, mode: str, n_boot: int) -> list[dict]:
    want = json.loads((ROOT / "experiments/tier4/entropy_diag.json").read_text())
    chk = Check("entropy_diag")
    cache: dict[int, dict] = {}
    for f, w in want.items():
        n = int(re.match(r"n(\d+)_", f).group(1))
        if n not in cache:
            cache[n] = chain_recs(read(d, f"tier4/retrained/rc_oracle_n{n}.jsonl.gz"))
            cache[n] |= chain_recs(read(d, f"tier4/entropy_diag/n{n}.jsonl.gz"))
        recs = {m: cache[n].get((f, a), {}) for m, a in DIAG_MODES.items()} | {"c6": cache[n].get((f, "c6"), {})}
        ids = sorted(set.intersection(*(set(r) for r in recs.values())))
        keys = [recs["mix"][i]["keys"] for i in ids]
        cv: dict = {}
        for m in recs:
            cv |= curves_for(recs[m], ids, m)
        chk.cmp(f"{f}.n", len(ids), w["n"])
        chk.cmp(f"{f}.T", {recs[m][ids[0]]["T"] for m in DIAG_MODES} == {w["T"]}, True)
        chk.cmp(f"{f}.accuracy", {m: round(sum(recs[m][i]["correct"] for i in ids) / len(ids), 4) for m in recs},
                w["accuracy"])
        chk.cmp(f"{f}.pred_changed_vs_mix",
                {m: round(sum(recs[m][i]["pred"] != recs["mix"][i]["pred"] for i in ids) / len(ids), 4)
                 for m in ("tailperm", "tailflat")}, w["pred_changed_vs_mix"])
        chk.cmp(f"{f}.aurc", {k: round(rc.aurc(*cv[k]), 4) for k in w["aurc"]}, w["aurc"])
        boot_check(chk, f, cv, keys, w["aurc_ci"], mode, set(w["aurc_ci"]), n_boot)
    return [chk.result()]


# ------------------------------------------------------------------ 7B scale check
def verify_scale7b_seed(d: Path, seed: int, mode: str, n_boot: int) -> dict:
    res = ROOT / "experiments/scale7b/results/p1"
    want = json.loads((res / f"curves-test-s{seed}.json").read_text())
    bar = json.loads((res / "gates.json").read_text())["text_bar"]
    arms = {a: recs for (_, a), recs in chain_recs(read(d, f"scale7b/p1/test-s{seed}.jsonl.gz")).items()}
    ids = sorted(set.intersection(*(set(arms[a]) for a in ("text", "textwu", "soft"))))
    keys = [arms["text"][i]["keys"] for i in ids]
    one = arms["soft"][ids[0]]
    chk = Check("scale7b")
    lab = f"s{seed}"
    chk.cmp(f"{lab}.head", {"n": len(ids), "T": one["T"], "K": one["K"], "text_bar": bar},
            {k: want[k] for k in ("n", "T", "K", "text_bar")})
    names = {"text": "text", "textwu": "textwu", "soft": s7.soft_name("soft", one["T"], one["K"])}
    if "softacc" in arms:
        acc1 = arms["softacc"][ids[0]]
        names["softacc"] = s7.soft_name("soft", acc1["T"], acc1["K"])
        chk.cmp(f"{lab}.acc_point", [acc1["T"], acc1["K"]], [want["T_acc"], want["K_acc"]])
    for a, orig in names.items():
        recs = arms[a]
        chk.cmp(f"{lab}.arms.{orig}", {
            "accuracy": s7.acc(recs), "accuracy_gold": s7.acc(recs, field="correct_gold"),
            "known": s7.acc(recs, withheld=False), "withheld": s7.acc(recs, withheld=True),
            "withheld_gold": s7.acc(recs, field="correct_gold", withheld=True),
            "unknown_rate_known": s7.acc(recs, field="unknown", withheld=False),
            "unknown_rate_withheld": s7.acc(recs, field="unknown", withheld=True),
            "confab_rate": round(1 - s7.acc(recs, withheld=True), 4)}, want["arms"][orig])
    for scoring in s7.SCORINGS:
        w = want[scoring]
        cv: dict = {}
        for a in names:
            cv |= curves_for(s7.rescore(arms[a], scoring), ids, a)
        tab = table(cv)
        chk.cmp(f"{lab}.{scoring}.cells", {c: {"curve": v["curve"], "aurc": tab[v["curve"]]["aurc"],
                                               "sel_acc": tab[v["curve"]]["sel_acc"]} for c, v in w["cells"].items()},
                {c: {k: x for k, x in v.items() if k != "ci"} for c, v in w["cells"].items()})
        diff = {k: round(rc.aurc(*cv[k.split(" - ")[0]]) - rc.aurc(*cv[k.split(" - ")[1]]), 4) for k in w["diffs"]}
        chk.cmp(f"{lab}.{scoring}.diffs", diff, {k: v["diff"] for k, v in w["diffs"].items()})
        barc = f"{bar}/{s7.WRITER}"
        named = {"D": f"soft/{s7.READER} - {barc}", "G_text": f"text/{s7.READER} - text/{s7.WRITER}",
                 "G_soft": f"soft/{s7.READER} - soft/{s7.WRITER}"}
        chk.cmp(f"{lab}.{scoring}.DG", {k: diff[v] for k, v in named.items()}, {k: w[k]["diff"] for k in named})
        committed = {v["curve"]: v["ci"] for v in w["cells"].values()} | {k: v["ci"] for k, v in w["diffs"].items()}
        boot_check(chk, f"{lab}.{scoring}", cv, keys, committed, mode, set(named.values()), n_boot)
    return chk.result()


# ------------------------------------------------------------------ driver
def manifest_check(d: Path) -> list[str]:
    m = d / "MANIFEST.json"
    if not m.is_file():
        return [f"missing {m.name}"]
    bad = []
    for rel, info in json.loads(m.read_text())["files"].items():
        p = d / rel
        if not p.is_file():
            bad.append(f"missing {rel}")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != info["sha256"]:
            bad.append(f"sha256 differs from MANIFEST.json: {rel}")
    return bad


def tasks(d: Path, only: list[str], mode: str, n_boot: int) -> list[tuple]:
    out: list[tuple] = []
    if "tier2" in only:
        out.append((verify_tier2, (d, mode, n_boot)))
    if "tier4" in only:
        for spec_set, sub in TIER4_SETS.items():
            for p in sorted((ROOT / "freeze/tier4" / sub).glob("rc_*.json")):
                out.append((verify_tier4_file, (d, spec_set, p.stem, mode, n_boot)))
    if "generalist" in only:
        for p in sorted((ROOT / "freeze/tier4/compose").glob("c1calib*.json")):
            out.append((verify_generalist_file, (d, p.stem, mode, n_boot)))
    if "entropy_diag" in only:
        out.append((verify_entropy_diag, (d, mode, n_boot)))
    if "scale7b" in only:
        out += [(verify_scale7b_seed, (d, s, mode, n_boot)) for s in (0, 1, 2)]
    return out


def _run(task: tuple) -> list[dict]:
    fn, args = task
    r = fn(*args)
    return r if isinstance(r, list) else [r]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default=str(ROOT / "experiments/per_item"))
    ap.add_argument("--only", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    ap.add_argument("--boot", choices=("none", "headline", "all"), default="headline")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--json", default=None, help="write the per-experiment result here")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    missing = manifest_check(d)
    if missing:
        print("verify_per_item: " + "; ".join(missing[:10]), file=sys.stderr)
        return 3
    todo = tasks(d, a.only, a.boot, a.n_boot)
    try:
        if a.jobs > 1:
            with ProcessPoolExecutor(max_workers=a.jobs) as ex:
                parts = list(ex.map(_run, todo))
        else:
            parts = [_run(t) for t in todo]
    except FileNotFoundError as e:
        print(f"verify_per_item: missing {Path(e.filename).name}", file=sys.stderr)
        return 3
    merged: dict[str, dict] = {}
    for r in (x for p in parts for x in p):
        m = merged.setdefault(r["name"], {"name": r["name"], "values": 0, "max_abs_dev": 0.0, "mismatches": []})
        m["values"] += r["values"]
        m["max_abs_dev"] = max(m["max_abs_dev"], r["max_abs_dev"])
        m["mismatches"] += r["mismatches"]
    bad = 0
    print(f"bootstrap: {a.boot}" + (f" ({a.n_boot} draws)" if a.boot != "none" else ""))
    for m in merged.values():
        bad += len(m["mismatches"])
        print(f"{m['name']:20s} {m['values']:7d} values  max abs deviation {m['max_abs_dev']:.1e}  "
              f"{'OK' if not m['mismatches'] else str(len(m['mismatches'])) + ' MISMATCHES'}")
        for line in m["mismatches"][:20]:
            print(f"    {line}")
    if a.json:
        Path(a.json).write_text(json.dumps({"boot": a.boot, "n_boot": a.n_boot, "results": list(merged.values())},
                                           indent=1) + "\n")
    print("verify_per_item: " + ("all values match the committed summaries" if not bad else f"{bad} mismatches"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
