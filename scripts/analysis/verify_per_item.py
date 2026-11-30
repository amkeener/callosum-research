#!/usr/bin/env python3
"""Recompute the paper's AURC numbers, paired differences and clustered bootstrap intervals from the per-example
files under `experiments/per_item/` ALONE, and compare them with the committed summaries. No dataset, checkpoint
or GPU is needed; torch is not imported.

    python3 scripts/analysis/verify_per_item.py [--dir experiments/per_item] [--only tier2 tier4 generalist
        entropy_diag scale7b tier4_tsel scale7b_cal scale7b_ladder inhibition nbest] [--boot none|headline|all]
        [--n-boot 1000] [--jobs 1] [--json PATH]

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
  tier4_tsel    C3-soft's AURC on n{N}_conf_val at every T, both specialist sets, and the T it selects
                [the `T` of freeze/tier4/compose*/rc_oracle_n{N}.json; the per-T table is tier4/tsel.json in --dir,
                copied from the freeze's T_n{N}.json, which the repo does not carry]
  scale7b_cal   per pair (p1, p2 and the ladder's four): (T*, K*) and the whole grid, the preconditions P-a .. P-f,
                the text bar [experiments/scale7b/results/<pair>/select.json, gates.json]
  scale7b_ladder  as scale7b, for r06, r17, r4, s06 [experiments/scale7b/results/<pair>/curves-test-s{0,1,2}.json]
  inhibition    Part R (accuracies, J, the named differences, AURC, HI-1 .. HI-5, the reading), Part P at tier 2
                and tier 4, the Q-gates and the T sweep of the selection
                [experiments/tier2/inhibition/{summary,qgates,select,tier4_p_orig,tier4_p_u}.json]
  nbest         oracle routing, k = 2 and 3: every AURC and paired difference, the recovery rate, H-N1 .. H-N4,
                the precondition [experiments/tier4/nbest.json, nbest_pre.json]

Bootstrap (--boot): `none` skips it; `headline` (default) recomputes the intervals the paper quotes; `all`
recomputes every interval in the summaries (tens of CPU-minutes on one core; use --jobs). The draws are those of
the original scripts: `_tier2_risk_coverage.boot`, random.Random(0), 1000 draws, clusters resampled with
replacement, the same draws on both sides of a paired difference.

Reuse: AURC, the curve, selective accuracy, ranks and the bootstrap are imported from
`scripts/dl385/_tier2_risk_coverage.py`; the tier 2 cross-fit and 2x2 from `_tier2_rescore_2x2.py`; the 7B
re-scoring from `_scale7b_risk_coverage.py`. `_tier4_risk_coverage.py` imports torch (through
`callosum.eval.chain`), so its three small functions (`_num`, `combos`, `curves_for`) are copied below;
`tests/test_per_item_export.py` ties the copies to the originals. `scripts/analysis/tier4_nbest.py` is torch-free
and is run as it is, on the exported rows written back in the shape it reads. `scripts/analysis/tier2_inhibition.py`
does its accuracy bootstrap in torch; the section "two-way inhibition" below is a pure-Python copy of it (the
replicates are ratios of integer-weighted sums, so the two agree to the last bit), tied to the original by the tests.
With --boot none the intervals of these two are skipped and with them the hypotheses and readings.

Tolerance: the summaries store four decimals, so a recomputed value is rounded to four decimals and must then
equal the committed one within 1e-6. Exit: 0 all equal, 1 a mismatch, 3 a file is missing or its hash is wrong.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import random
import re
import sys
import tempfile
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ("tier2", "tier4", "generalist", "entropy_diag", "scale7b", "tier4_tsel", "scale7b_cal",
               "scale7b_ladder", "inhibition", "nbest")
TIER4_NS = (2, 4, 8)
SCALE7B_LADDER = ("r06", "r17", "r4", "s06")
SCALE7B_CAL = ("p1", "p2", *SCALE7B_LADDER)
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


def _load_analysis(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/analysis" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load("_tier2_risk_coverage")
t2 = _load("_tier2_rescore_2x2")
s7 = _load("_scale7b_risk_coverage")
nb = _load_analysis("tier4_nbest")
from callosum.eval.scoring import normalize_text  # noqa: E402  (torch-free; ROOT is on sys.path after _load)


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
def verify_scale7b_seed(d: Path, seed: int, mode: str, n_boot: int, pair: str = "p1") -> dict:
    res = ROOT / "experiments/scale7b/results" / pair
    want = json.loads((res / f"curves-test-s{seed}.json").read_text())
    bar = json.loads((res / "gates.json").read_text())["text_bar"]
    arms = {a: recs for (_, a), recs in chain_recs(read(d, f"scale7b/{pair}/test-s{seed}.jsonl.gz")).items()}
    ids = sorted(set.intersection(*(set(arms[a]) for a in ("text", "textwu", "soft"))))
    keys = [arms["text"][i]["keys"] for i in ids]
    one = arms["soft"][ids[0]]
    chk = Check("scale7b" if pair == "p1" else "scale7b ladder")
    lab = f"s{seed}" if pair == "p1" else f"{pair}.s{seed}"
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


# ------------------------------------------------------------------ tier 4: how T was chosen
def verify_tier4_tsel(d: Path, mode: str, n_boot: int) -> list[dict]:
    """`_tier4_risk_coverage.select_t`: per T, C3-soft's AURC on n{N}_conf_val; the lowest final_margin AURC
    (rounded to four places) wins, ties to the smaller T. The eval-only T = 3, 4 never select."""
    tab = json.loads((d / "tier4/tsel.json").read_text())
    chk = Check("tier4 T selection")
    for spec_set, sub in TIER4_SETS.items():
        for n in TIER4_NS:
            split, by_t = f"n{n}_conf_val", {}
            for r in read(d, f"tier4/{spec_set}/tsel_n{n}.jsonl.gz"):
                by_t.setdefault(float(r["T"]), []).append(r)
            per = {}
            for t, rows in sorted(by_t.items()):
                recs = chain_recs(rows)[(split, "c3soft")]
                ids = sorted(recs)
                cv = curves_for(recs, ids, "c3soft")
                per[t] = {s: round(rc.aurc(*cv[f"c3soft/{s}"]), 4) for s in ALL_SCORES}
            lab = f"{spec_set}.n{n}"
            for name in (spec_set, f"{spec_set}_t34"):
                w = tab.get(name, {}).get(str(n))
                if w is None:
                    continue
                grid = sorted(float(t) for t in w["aurc"])
                aurcs = {t: per[t][w["score"]] for t in grid if t in per}
                chk.cmp(f"{lab}.{name}.rows", {f"{t:g}": len(by_t.get(t, [])) for t in grid},
                        {f"{t:g}": len(by_t[grid[0]]) for t in grid})
                chk.cmp(f"{lab}.{name}.aurc", {str(t): v for t, v in aurcs.items()}, w["aurc"])
                chk.cmp(f"{lab}.{name}.aurc_all_scores",
                        {str(t): {s: per[t][s] for s in w["aurc_all_scores"][str(t)]} for t in grid if t in per},
                        w["aurc_all_scores"])
                best = min(sorted(aurcs), key=lambda t: aurcs[t])
                chk.cmp(f"{lab}.{name}.T", best, w["T"])
                if name == spec_set:  # the committed number: the T every summary of this set and N was scored at
                    summ = json.loads((ROOT / "freeze/tier4" / sub / f"rc_oracle_n{n}.json").read_text())
                    for f, sw in summ.items():
                        chk.cmp(f"{lab}.rc_oracle.{f}.T", best, sw["T"])
    return [chk.result()]


# ------------------------------------------------------------------ 7B: the calibration split
_T4 = types.SimpleNamespace(curves_for=curves_for)  # what `_scale7b_risk_coverage` takes from `_tier4_risk_coverage`


def verify_scale7b_cal(d: Path, pair: str, mode: str, n_boot: int) -> dict:
    """`select_tk` and `gates` of `_scale7b_risk_coverage.py` on the exported cal rows. The writer-side records the
    gates read are on the reader rows: `handoff_ok` of `text` (the plain pass) and `stopped` of `textwu` (the pass
    that may say "unknown"). `landmarks.writer_closed_book` has no exported rows and is not compared."""
    res = ROOT / "experiments/scale7b/results" / pair
    arms: dict[str, dict[str, dict]] = {}
    for r in read(d, f"scale7b/{pair}/cal-s0.jsonl.gz"):
        name = s7.soft_name(r["arm"], r["T"], r["K"]) if r["arm"] in ("soft", "shufsoft") else r["arm"]
        sc = {s: dec(r[f"w_{s}"]) for s in SCORES} | {"final_margin": dec(r["r_margin"]), "final_logp": dec(r["r_logp"])}
        arms.setdefault(name, {})[r["id"]] = {**r, "keys": r["cluster"], "scores": sc}
    chk = Check("scale7b cal")
    grid = {(float(next(iter(v.values()))["T"]), int(next(iter(v.values()))["K"])): v
            for a, v in arms.items() if a.startswith("soft-")}
    sel = s7.select_tk(grid, rc, _T4)
    chk.cmp(f"{pair}.select", sel, json.loads((res / "select.json").read_text()))
    writer = {"plain": [{"name_ok": bool(r["handoff_ok"]), "withheld": r["withheld"]} for r in arms["text"].values()],
              "wu": [{"unknown": r["stopped"] == "writer-unknown", "withheld": r["withheld"]}
                     for r in arms["textwu"].values()]}
    got, want = s7.gates(arms, writer, sel, rc, _T4), json.loads((res / "gates.json").read_text())
    for g in (got, want):
        g["landmarks"] = {k: v for k, v in g["landmarks"].items() if k != "writer_closed_book"}
    chk.cmp(f"{pair}.gates", got, want)
    return chk.result()


# ------------------------------------------------------------------ two-way inhibition (tier2_inhibition.py, no torch)
INH_SHUF = (0, 1, 2)                                   # callosum.eval.inhibition.SHUF_SEEDS
INH_LANDMARKS = {"joint_fresh_key": 0.944, "dis_fresh_matched": 0.621, "dis_fresh_mismatched": 0.662}
INH_J = ("joint_fresh_key", "dis_fresh_matched")
INH_R_SPLITS = ("joint_fresh_key", "dis_fresh_matched", "dis_fresh_mismatched", "confab_fresh")
INH_POSITIVE = ("Two-way inhibition supported", "One direction suffices")
INH_SEL_PEER = {"tier2": ("a_id_test_fresh", "joint_val_key-literal"), "tier4_orig": ("d0_inline_test", "d1_inline_test"),
                "tier4_u": ("d0_inline_test", "d1_inline_test")}


def _ikeys(r: dict) -> list[str]:
    return list(r["cluster"]) or [f"row:{r['id']}"]


def _iacc(xs) -> float:
    xs = list(xs)
    return sum(xs) / max(1, len(xs))


def inh_auc(pos: list[float], neg: list[float]) -> float | None:
    """`callosum.eval.inhibition.auc`: P(a positive's score > a negative's), ties half; NaN counts as -inf."""
    if not len(pos) or not len(neg):
        return None
    neg = sorted(_num(y) for y in neg)
    tot = 0.0
    for x in map(_num, pos):
        lo, hi = 0, len(neg)
        while lo < hi:                      # the number of negatives strictly below x
            mid = (lo + hi) // 2
            lo, hi = (mid + 1, hi) if neg[mid] < x else (lo, mid)
        below, hi = lo, len(neg)
        while lo < hi:                      # ... and at or below x
            mid = (lo + hi) // 2
            lo, hi = (mid + 1, hi) if neg[mid] <= x else (lo, mid)
        tot += below + 0.5 * (lo - below)
    return tot / (len(pos) * len(neg))


def inh_derangement(n: int, seed: int) -> list[int]:
    rng = random.Random(f"{seed}:inhibition-derange:{n}")
    perm = list(range(n))
    while any(i == q for i, q in enumerate(perm)):
        rng.shuffle(perm)
    return perm


class InhFrame:
    """`tier2_inhibition.Frame`: arms' correctness on shared rows with person draws shared by every arm and split.
    preds: arm -> split -> rows. A replicate of an accuracy is sum(w * correct) / sum(w) with integer weights."""

    def __init__(self, preds: dict[str, dict[str, list[dict]]], n_boot: int = 1000, seed: int = 0):
        self.arms = list(preds)
        splits = sorted({s for a in preds.values() for s in a})
        self.n: dict[str, int] = {}
        self.hit: dict[tuple[str, str], int] = {}
        self.num: dict[tuple[str, str], list[int]] = {}
        self.den: dict[str, list[int]] = {s: [] for s in splits}
        ones: dict[tuple[str, str], list[int]] = {}
        rows: dict[str, list[dict]] = {}
        for s in splits:
            have = [a for a in self.arms if s in preds[a]]
            ids = set.intersection(*[{r["id"] for r in preds[a][s]} for a in have])
            rows[s] = [r for r in preds[have[0]][s] if r["id"] in ids]
            order = {r["id"]: i for i, r in enumerate(rows[s])}
            self.n[s] = len(order)
            for a in have:
                ones[(a, s)] = [order[r["id"]] for r in preds[a][s] if r["id"] in order and r["correct"]]
                self.hit[(a, s)], self.num[(a, s)] = len(ones[(a, s)]), []
        people = sorted({k for s in splits for r in rows[s] for k in _ikeys(r)})
        pid = {k: i for i, k in enumerate(people)}
        who = {s: [[pid[k] for k in set(_ikeys(r))] for r in rows[s]] for s in splits}
        rng = random.Random(seed)
        for _ in range(n_boot):
            draws = [0] * len(people)
            for _ in people:
                draws[rng.randrange(len(people))] += 1
            for s in splits:
                w = []
                for ks in who[s]:
                    x = 1
                    for k in ks:
                        x *= draws[k]
                    w.append(x)
                self.den[s].append(sum(w))
                for (a, s2), idx in ones.items():
                    if s2 == s:
                        self.num[(a, s)].append(sum(w[j] for j in idx))
        self.n_boot = n_boot

    def acc(self, arm: str, splits) -> tuple[float, list[float]]:
        splits = [splits] if isinstance(splits, str) else list(splits)
        point = sum(self.hit[(arm, s)] for s in splits) / sum(self.n[s] for s in splits)
        reps = [sum(self.num[(arm, s)][d] for s in splits) / max(sum(self.den[s][d] for s in splits), 1e-12)
                for d in range(self.n_boot)]
        return point, reps

    def j(self, arm: str) -> tuple[float, list[float]]:
        (pa, ra), (pb, rb) = self.acc(arm, INH_J[0]), self.acc(arm, INH_J[1])
        return 0.5 * (pa + pb), [0.5 * (x + y) for x, y in zip(ra, rb)]


def inh_stat(point: float, reps: list[float]) -> dict:
    if not reps:                            # --boot none: the point only
        return {"point": round(point, 4)}
    r = sorted(reps)
    return {"point": round(point, 4), "lo": round(r[int(0.025 * len(r))], 4), "hi": round(r[int(0.975 * len(r)) - 1], 4)}


def inh_diff(x: tuple[float, list[float]], y: tuple[float, list[float]]) -> dict:
    return inh_stat(x[0] - y[0], [a - b for a, b in zip(x[1], y[1])])


def inh_aurc_stats(arms: dict[str, list[dict]], pairs: list[tuple[str, str]], n_boot: int) -> dict:
    ids = set.intersection(*[{r["id"] for r in rows} for rows in arms.values()])
    curves, keys = {}, None
    for a, rows in arms.items():
        rs = [r for r in rows if r["id"] in ids]
        curves[a] = ([float(r["margin"]) for r in rs], [float(r["correct"]) for r in rs])
        keys = keys or [_ikeys(r) for r in rs]
    ci = rc.boot(curves, keys, pairs, n_boot) if n_boot else {}
    out = {a: {"point": round(rc.aurc(*curves[a]), 4), "ci": ci.get(a)} for a in curves}
    for a, b in pairs:
        iv = ci.get(f"{a} - {b}", [None, None])
        out[f"{a} - {b}"] = {"point": round(rc.aurc(*curves[a]) - rc.aurc(*curves[b]), 4), "lo": iv[0], "hi": iv[1]}
    return out


def inh_hypotheses_r(s: dict) -> dict:
    gain, cost = s["R2-R0|dis_fresh_matched"], s["R0-R2|joint_fresh_key"]
    au = s["AURC:R3-R0|confab_fresh"]
    return {"HI-1": {"holds": gain["point"] >= 0.15 and gain["lo"] > 0 and cost["hi"] <= 0.02,
                     "gain": gain, "joint_cost": cost},
            "HI-2": {"holds": s["J:R3-max(R1,R2)"]["lo"] > 0, "diff": s["J:R3-max(R1,R2)"]},
            "HI-3": {"holds": all(s[f"J:R3-R-shuf-s{k}"]["lo"] > 0 for k in INH_SHUF),
                     "diffs": {str(k): s[f"J:R3-R-shuf-s{k}"] for k in INH_SHUF}},
            "HI-4": {"holds": s["J:R3-R-pick"]["lo"] > 0, "diff": s["J:R3-R-pick"]},
            "HI-5": {"holds": au["hi"] is not None and au["hi"] <= 0.02, "diff": au}}


def inh_reading_r(q: dict[str, bool], h: dict[str, bool]) -> dict:
    failed = [g for g in ("Q-a", "Q-b", "Q-c", "Q-e") if not q.get(g, False)]
    if failed:
        return {"reading": "Void", "qualifier": None, "why": f"precondition failed: {', '.join(failed)}"}
    if h["HI-1"] and h["HI-2"] and h["HI-3"] and h["HI-5"]:
        reading, why = INH_POSITIVE[0], "HI-1, HI-2, HI-3 and HI-5 hold"
    elif h["HI-1"] and h["HI-3"] and h["HI-5"]:
        reading, why = INH_POSITIVE[1], "HI-1, HI-3 and HI-5 hold, HI-2 does not"
    elif not h["HI-1"] or not h["HI-3"]:
        reading = "Not supported"
        why = " and ".join(x for x, bad in (("HI-1 fails with Q-a and Q-c holding", not h["HI-1"]),
                                            ("HI-3 fails", not h["HI-3"])) if bad)
    else:
        reading, why = "Unclassified", "HI-1 and HI-3 hold but HI-5 fails: the pre-registered table has no row"
    qual = "Inhibition equals selection" if reading in INH_POSITIVE and not h["HI-4"] else None
    return {"reading": reading, "qualifier": qual, "why": why}


def inh_hypotheses_p(s: dict) -> dict:
    return {"HP-1": {"holds": s["P2-P-self"]["point"] >= 0.02 and s["P2-P-self"]["lo"] > 0
                     and s["P-oracle-P2"]["point"] <= 0.03,
                     "gain": s["P2-P-self"], "to_oracle": s["P-oracle-P2"]},
            "HP-2": {"holds": s["P2-P-wta"]["lo"] > 0, "diff": s["P2-P-wta"]}}


def inh_reading_p(q_d: bool, h: dict[str, bool]) -> dict:
    if not q_d:
        return {"reading": "Void", "qualifier": None, "why": "precondition failed: Q-d"}
    if h["HP-1"]:
        return {"reading": "Supported", "qualifier": None if h["HP-2"] else "equals routing by confidence",
                "why": "HP-1 holds" + ("" if h["HP-2"] else ", HP-2 does not")}
    return {"reading": "Not supported", "qualifier": None, "why": "HP-1 fails"}


def inh_report_r(preds: dict[str, dict[str, list[dict]]], n_boot: int, text: dict[str, list[dict]]) -> dict:
    """`tier2_inhibition.report_r` (without the hypotheses when n_boot is 0)."""
    need = ["R0", "R1", "R2", "R3", "R-pick"] + [f"R-shuf-s{k}" for k in INH_SHUF]
    fr = InhFrame(preds, n_boot)
    arms: dict = {}
    for a in fr.arms:
        row = {"acc": {s: round(_iacc(r["correct"] for r in preds[a][s]), 4) for s in INH_R_SPLITS if s in preds[a]}}
        if all(s in preds[a] for s in INH_J):
            row["J"] = inh_stat(*fr.j(a))
            row["joint_cost"] = inh_diff(fr.acc("R0", INH_J[0]), fr.acc(a, INH_J[0]))
        cf = preds[a].get("confab_fresh")
        if cf:
            unk = [r for r in cf if r.get("kind") == "unknown"]
            row["unknown_rate"] = round(_iacc(normalize_text(r["pred"]) == "unknown" for r in unk), 4)
            row["aurc_margin"] = round(rc.aurc([r["margin"] for r in cf], [float(r["correct"]) for r in cf]), 4)
            row["aurc_logp_sum"] = round(rc.aurc([r["logp_sum"] for r in cf], [float(r["correct"]) for r in cf]), 4)
        arms[a] = row
    j = {a: fr.j(a) for a in need}
    best1 = (max(j["R1"][0], j["R2"][0]), [max(x, y) for x, y in zip(j["R1"][1], j["R2"][1])])
    s = {"R2-R0|dis_fresh_matched": inh_diff(fr.acc("R2", INH_J[1]), fr.acc("R0", INH_J[1])),
         "R0-R2|joint_fresh_key": inh_diff(fr.acc("R0", INH_J[0]), fr.acc("R2", INH_J[0])),
         "J:R3-max(R1,R2)": inh_diff(j["R3"], best1), "J:R3-R-pick": inh_diff(j["R3"], j["R-pick"]),
         "J:R3-R0": inh_diff(j["R3"], j["R0"]), "J:R2-R0": inh_diff(j["R2"], j["R0"]),
         "J:R1-R0": inh_diff(j["R1"], j["R0"])}
    for k in INH_SHUF:
        s[f"J:R3-R-shuf-s{k}"] = inh_diff(j["R3"], j[f"R-shuf-s{k}"])
    for a in ("R-hard", "R-oracle", "R3-signed", "R3-emb"):
        if all(sp in preds.get(a, {}) for sp in INH_J):
            s[f"J:R3-{a}"] = inh_diff(j["R3"], fr.j(a))
    if "dis_fresh_mismatched" in preds["R2"] and "dis_fresh_mismatched" in preds["R0"]:
        s["R2-R0|dis_fresh_mismatched"] = inh_diff(fr.acc("R2", "dis_fresh_mismatched"),
                                                   fr.acc("R0", "dis_fresh_mismatched"))
    au = inh_aurc_stats({a: preds[a]["confab_fresh"] for a in ("R3", "R0")}, [("R3", "R0")], n_boot)
    s["AURC:R3-R0|confab_fresh"] = au["R3 - R0"]
    out = {"n_boot": n_boot, "arms": arms, "stats": s, "aurc_confab_fresh": au}
    if n_boot:
        out["hypotheses"] = inh_hypotheses_r(s)
    if text and text.get("confab_fresh"):
        tx = {r["id"]: r for r in text["confab_fresh"]}
        rows = [r for r in preds["R0"]["confab_fresh"] if r["id"] in tx]
        c = [float(tx[r["id"]]["correct"]) for r in rows]
        out["text"] = {"acc": {f: round(_iacc(r["correct"] for r in rs), 4) for f, rs in text.items()},
                       "aurc_confab_fresh": {"C6/B-margin": round(rc.aurc([tx[r["id"]]["margin"] for r in rows], c), 4),
                                             "C6-tau/logp_sum": round(rc.aurc([r["logp_sum"] for r in rows], c), 4)}}
    return out


def inh_report_p(preds: dict[str, dict[str, list[dict]]], pool, extra, n_boot: int) -> dict:
    """`tier2_inhibition.report_p`."""
    fr = InhFrame(preds, n_boot)
    arms = {}
    for a in fr.arms:
        if not all(s in preds[a] for s in pool):
            continue
        rows = [r for s in pool for r in preds[a][s]]
        arms[a] = {"acc_pool": inh_stat(*fr.acc(a, pool)),
                   "acc": {s: round(_iacc(r["correct"] for r in preds[a][s]), 4) for s in (*pool, *extra) if s in preds[a]},
                   "aurc_margin_pool": round(rc.aurc([r["margin"] for r in rows], [float(r["correct"]) for r in rows]), 4)}
    acc = {a: fr.acc(a, pool) for a in arms}
    s = {"P2-P-self": inh_diff(acc["P2"], acc["P-self"]), "P-oracle-P2": inh_diff(acc["P-oracle"], acc["P2"]),
         "P2-P-wta": inh_diff(acc["P2"], acc["P-wta"]), "P2-P0": inh_diff(acc["P2"], acc["P0"])}
    for k in INH_SHUF:
        if f"P-shuf-s{k}" in acc:
            s[f"P2-P-shuf-s{k}"] = inh_diff(acc["P2"], acc[f"P-shuf-s{k}"])
    out = {"n_boot": n_boot, "pool": list(pool), "arms": arms, "stats": s}
    if n_boot:
        out["hypotheses"] = inh_hypotheses_p(s)
    return out


def inh_qgate_d(rows: list[dict]) -> dict:
    """`qgate_d` on exported peer-selection rows (one per part: arm `a` / `b`)."""
    out = {}
    for part in ("a", "b"):
        mine = [r for r in rows if r["arm"] == part]
        v = inh_auc([dec(r["r_margin"]) for r in mine if r["owner"] == part],
                    [dec(r["r_margin"]) for r in mine if r["owner"] != part])
        out[part] = None if v is None else round(v, 4)
    return {"value": out, "bar": 0.70, "ok": any(v is not None and v >= 0.70 for v in out.values()),
            "n": len(rows) // 2}


def inh_qgates_r(sig: dict[tuple[str, str], list[dict]]) -> dict:
    """`qgates_r` on the exported signal rows at one T: sig[(split, arm)] in id order."""
    (jw, jh), (dw, dh) = [(sig[(s, "write")], sig[(s, "hide")]) for s in ("joint_val_key", "dis_train")]
    a = _iacc(r["correct"] for r in dh) - _iacc(r["correct"] for r in dw)
    b = _iacc(r["correct"] for r in jw) - _iacc(r["correct"] for r in jh)
    c = inh_auc([dec(r["r_margin"]) for r in dh], [dec(r["r_margin"]) for r in jh])
    rows = jw + dw
    kinds, persons = [r["kind"] for r in rows], [tuple(_ikeys(r)) for r in rows]
    moved = {}
    for k in INH_SHUF:
        perm = inh_derangement(len(rows), k)
        moved[str(k)] = sum(kinds[i] != kinds[q] or persons[i] != persons[q] for i, q in enumerate(perm)) / max(1, len(rows))
    return {"Q-a": {"value": round(a, 4), "bar": 0.10, "ok": a >= 0.10, "R0": round(_iacc(r["correct"] for r in dw), 4),
                    "R-hide": round(_iacc(r["correct"] for r in dh), 4), "n": len(dw)},
            "Q-b": {"value": round(b, 4), "bar": 0.30, "ok": b >= 0.30, "R0": round(_iacc(r["correct"] for r in jw), 4),
                    "R-hide": round(_iacc(r["correct"] for r in jh), 4), "n": len(jw)},
            "Q-c": {"value": None if c is None else round(c, 4), "bar": 0.70, "ok": c is not None and c >= 0.70},
            "Q-e": {"value": {k: round(v, 4) for k, v in moved.items()}, "bar": 0.90,
                    "ok": all(v >= 0.90 for v in moved.values())}}


def _inh_arms(rows: list[dict]) -> dict[str, dict[str, list[dict]]]:
    """arm -> split -> rows shaped like the analysis reads them; arms in sorted order (the original globs)."""
    out: dict = {}
    for r in rows:
        rec = {"id": r["id"], "cluster": r["cluster"], "correct": r["correct"], "pred": r["pred"],
               "kind": r.get("kind"), "margin": dec(r["r_margin"]), "logp_sum": dec(r.get("w_logp_sum"))}
        out.setdefault(r["arm"], {}).setdefault(r["split"], []).append(rec)
    return dict(sorted(out.items()))


def _no_ci(o):
    """Drop interval fields (for --boot none)."""
    if isinstance(o, dict):
        return {k: _no_ci(v) for k, v in o.items() if k not in ("lo", "hi", "ci", "hypotheses", "reading", "n_boot")}
    return o


def verify_inhibition(d: Path, part: str, mode: str, n_boot: int) -> dict:
    res = ROOT / "experiments/tier2/inhibition"
    nb_ = 0 if mode == "none" else n_boot
    chk = Check("inhibition")
    want_q = json.loads((res / "qgates.json").read_text())
    peer_sel: dict[str, list[dict]] = {}
    for r in read(d, "tier2/inhibition/sel_peer.jsonl.gz"):
        if r["split"] in INH_SEL_PEER[r["set"]]:
            peer_sel.setdefault(r["set"], []).append(r)

    def cmp(label: str, got: dict, want: dict) -> None:
        if nb_:
            chk.cmp(label, got, want)
        else:
            chk.cmp(label, _no_ci(got), _no_ci(want))

    if part == "r":
        want = json.loads((res / "summary.json").read_text())
        arms = _inh_arms(read(d, "tier2/inhibition/part_r.jsonl.gz"))
        text = arms.pop("text", {})
        text = {f: text[f] for f in INH_R_SPLITS if f in text}
        rep = inh_report_r(arms, nb_, text)
        sig: dict = {}
        for r in read(d, "tier2/inhibition/sel_chain.jsonl.gz"):
            sig.setdefault(float(r["T"]), {}).setdefault((r["split"], r["arm"]), []).append(r)
        q = inh_qgates_r(sig[float(want_q["T"])])
        q["Q-d"] = inh_qgate_d(peer_sel["tier2"])
        lm = {f: {"R0": round(_iacc(r["correct"] for r in arms["R0"][f]), 4), "frozen": ref} for f, ref in INH_LANDMARKS.items()}
        for v in lm.values():
            v["ok"] = abs(v["R0"] - v["frozen"]) <= 0.01   # R0's rows are the landmark pass's (the export checks it)
        q["landmarks"] = {"splits": lm, "ok": all(v["ok"] for v in lm.values())}
        chk.cmp("qgates", q, {k: v for k, v in want_q.items() if k not in ("T", "exit")})
        chk.cmp("summary.qgates", q, {k: v for k, v in want["qgates"].items() if k not in ("T", "exit")})
        if nb_:
            rep["reading"] = inh_reading_r({k: bool(q[k]["ok"]) for k in ("Q-a", "Q-b", "Q-c", "Q-e")},
                                           {k: bool(v["holds"]) for k, v in rep["hypotheses"].items()})
        cmp("summary", rep, {k: v for k, v in want.items() if k in rep or k in ("hypotheses", "reading")})
        # the T sweep of the chain selection: J of the uninhibited channel on the selection split, per T
        sel = json.loads((res / "select.json").read_text())["chain"]
        jt = {f"{t:g}": round(0.5 * (_iacc(r["correct"] for r in v[("joint_val_key", "write")])
                                     + _iacc(r["correct"] for r in v[("dis_train", "write")])), 4)
              for t, v in sorted(sig.items())}
        chk.cmp("select.T_scores_J_sel_R0", jt, sel["T_scores_J_sel_R0"])
        chk.cmp("select.T", float(max(sorted(jt, key=float), key=lambda t: jt[t])), sel["T"])
        chk.cmp("select.n", {s: len(sig[float(sel["T"])][(s, "write")]) for s in ("joint_val_key", "dis_train")}, sel["n"])
        return chk.result()
    name, sel_set, pool, extra = {"p": ("part_p", "tier2", ("a_id_test", "b_id_test"), ("confab_test",)),
                                  "tier4_orig": ("tier4_p_orig", "tier4_orig", ("d0_id_test", "d1_id_test"), ()),
                                  "tier4_u": ("tier4_p_u", "tier4_u", ("d0_id_test", "d1_id_test"), ())}[part]
    want = json.loads((res / ("summary.json" if part == "p" else f"{name}.json")).read_text())
    want = want["part_p"] if part == "p" else want
    rep = inh_report_p(_inh_arms(read(d, f"tier2/inhibition/{name}.jsonl.gz")), pool, extra, nb_)
    q_d = inh_qgate_d(peer_sel[sel_set])
    if part != "p":
        rep["Q-d"] = q_d
    if nb_:
        rep["reading"] = inh_reading_p(bool(q_d["ok"]), {k: bool(v["holds"]) for k, v in rep["hypotheses"].items()})
    cmp(name, rep, want)
    return chk.result()


# ------------------------------------------------------------------ N-best whole candidates (tier4_nbest.py as it is)
def _nbest_tree(d: Path, tmp: Path, n: int) -> None:
    """Write the exported rows of one N back as the preds files `tier4_nbest.py` reads (the fields it uses)."""
    files: dict[str, list[dict]] = {}

    def rec(r: dict, nbest: dict | None) -> dict:
        return {"id": r["id"], "keys": r["cluster"], "correct": r["correct"], "pred": r["pred"],
                "unknown_hop": r["unknown_hop"], "name_ok": r["handoff_ok"],
                "scores": {"final_margin": dec(r["r_margin"]), "logp_sum": dec(r["w_logp_sum"]),
                           "nbest_w1": dec(r.get("w_nbest_w1"))}, "nbest": nbest}

    for r in read(d, f"tier4/nbest/oracle_n{n}.jsonl.gz"):
        mode = r["arm"][len("nbest-"):]
        stem = "nbest-k1" if mode == "k1" else f"nbest-{mode}-k{r['k']}" + (
            "" if r["alt_seed"] is None else f"-shufalt{r['alt_seed']}")
        nbest = None if r["used"] is None else {
            "cands": [{"name": x, "logp": y} for x, y in zip(r.get("cands") or [], r.get("cand_logp") or [])],
            "used": r["used"], "shuffled": r["alt_shuffled"], "gold": r["bridge"], "gold_rank": r["bridge_rank"]}
        files.setdefault(f"{stem}-oracle-n{n}-{r['split']}", []).append(rec(r, nbest))
    for r in read(d, f"tier4/retrained/rc_oracle_n{n}.jsonl.gz"):
        if r["arm"] in ("c6", "c3argmax", "c3soft"):
            stem = f"c3soft-t{r['T']:g}" if r["arm"] == "c3soft" else r["arm"]
            files.setdefault(f"{stem}-oracle-n{n}-{r['split']}", []).append(rec(r, None))
    for name, rows in files.items():
        (tmp / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


def verify_nbest(d: Path, k: int, mode: str, n_boot: int) -> dict:
    """One k (2 or 3; 3 is the pre-registered primary): `confab_stats`, `known_recovery`, `pool_recovery`,
    `verdicts` and (with k = 3) `precondition` of `scripts/analysis/tier4_nbest.py`, on the exported rows."""
    want = json.loads((ROOT / "experiments/tier4/nbest.json").read_text())
    full = mode == "all" or (mode == "headline" and k == want["primary_k"])
    chk = Check("nbest")
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for n in nb.NS:
            _nbest_tree(d, tmp, n)
        if k == want["primary_k"]:
            recs = {n: [r for s in nb.PRE_FILES for r in nb._jsonl(tmp / f"nbest-k1-oracle-n{n}-n{n}_{s}.jsonl")]
                    for n in nb.NS}
            pre = {str(x): nb.precondition(recs, x) for x in nb.KS}
            pre = {"primary_k": nb.K_PRIMARY, "ok": pre[str(nb.K_PRIMARY)]["ok"], "files": list(nb.PRE_FILES), "by_k": pre}
            chk.cmp("precondition", pre, want["precondition"])
            chk.cmp("nbest_pre.json", pre, json.loads((ROOT / "experiments/tier4/nbest_pre.json").read_text()))
            chk.cmp("T", {str(n): t_ for n, t_ in nb.T_SEL.items()}, want["T"])
        stats, rec = {}, {}
        for n in nb.NS:
            stats[n] = nb.confab_stats(tmp, n, "oracle", k, n_boot if full else 0, shuffled=True)
            rec[n] = nb.known_recovery(tmp, n, "oracle", k)
            if stats[n] is None or rec[n] is None:
                raise FileNotFoundError(2, "an n-best arm", f"oracle_n{n}.jsonl.gz")
        pooled = nb.pool_recovery(rec, n_boot if full else 1)
        got = {"oracle": {str(n): s for n, s in stats.items()}, "recovery": pooled}
        if full:
            got["verdicts"] = nb.verdicts(stats, pooled)
        for key, g in got.items():
            w = want[key][str(k)]
            chk.cmp(f"k{k}.{key}", g if full else _no_ci(g), w if full else _no_ci(w))
        if full and k == want["primary_k"]:
            chk.cmp("headline", got["verdicts"], want["headline"])
    return chk.result()


# ------------------------------------------------------------------ driver
def manifest_check(d: Path) -> list[str]:
    m = d / "MANIFEST.json"
    if not m.is_file():
        return [f"missing {m.name}"]
    bad = []
    man = json.loads(m.read_text())
    for rel, info in {**man["files"], **man.get("tables", {})}.items():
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
    if "tier4_tsel" in only:
        out.append((verify_tier4_tsel, (d, mode, n_boot)))
    if "scale7b_cal" in only:
        out += [(verify_scale7b_cal, (d, pair, mode, n_boot)) for pair in SCALE7B_CAL]
    if "scale7b_ladder" in only:
        out += [(verify_scale7b_seed, (d, s, mode, n_boot, pair)) for pair in SCALE7B_LADDER for s in (0, 1, 2)]
    if "inhibition" in only:
        out += [(verify_inhibition, (d, part, mode, n_boot)) for part in ("r", "p", "tier4_orig", "tier4_u")]
    if "nbest" in only:
        out += [(verify_nbest, (d, k, mode, n_boot)) for k in (3, 2)]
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
