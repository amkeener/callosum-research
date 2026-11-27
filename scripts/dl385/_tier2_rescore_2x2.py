#!/usr/bin/env python3
"""Tier 2 re-scored at a calibration-chosen T with the same 2x2 (Ender 2026-11-02, item 3). CPU only, eval-only.

    python3 scripts/dl385/_tier2_rescore_2x2.py [--scratch ./scratch/tier2]
        [--files confab_fresh joint_fresh_key] [--n-boot 1000] [--json PATH]

The 2x2 = channel {text, soft} x gating signal {writer, reader}. text = C3-argmax's answers (argmax is the text
channel at tier 2), soft = C3-soft's answers at head temperature T (`confab_items/c3soft-t<T>-s0-<file>.jsonl`,
whichever T of the sweep exist). writer = A2's confidence in the name it hands over (logp_sum, `_tier2_a_conf.py`);
the same A2 serves both channels, so it gates the soft rows too (matched by id). reader = B2's final-reader logit
margin on that channel's own rows. text/writer is C6-tau. Two combined gates per channel: combo_rank = mean of the
two percentile ranks within the file; combo_logp = A2 logp_sum + log B2 p_top1 (p_top1 clamped at 1e-12).
AURC (lower is better), selective accuracy at COVERAGES, accuracy at full coverage; person-clustered paired bootstrap
(`_tier2_risk_coverage.boot`) for AURC and the differences soft/reader - text/writer, soft/reader - text/reader,
text/reader - text/writer, and each combo - its channel's best single gate.

T* is chosen on a calibration criterion (soft/reader AURC) WITHOUT touching the rows it is scored on. Tier 2 has no
separate validation split with unknown people (joint_val_key is all known), so on confab_fresh T* is 2-fold
cross-fit by person: the distinct `keys` (preds) are split in half with random.Random(0); fold 0's rows are scored
at the T with the lowest soft/reader AURC on fold 1's rows and vice versa; the pooled curves over both folds are
reported with the T chosen per fold. On any other file (joint_fresh_key) T* is the T with the lowest soft/reader
AURC on the whole of confab_fresh, a disjoint file. For comparison: T = 0.5 (pre-registered, chosen on val
accuracy) and T = 1, 1.5 (the exploratory sweep's best, post hoc). Exit 0 ok, 3 inputs missing.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

TEMPS = (0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2)
CALIB = "confab_fresh"
FIXED = (0.5, 1, 1.5)
ARMS = ("text/writer", "text/reader", "text/combo_rank", "text/combo_logp",
        "soft/writer", "soft/reader", "soft/combo_rank", "soft/combo_logp")


def _rc():
    spec = importlib.util.spec_from_file_location("rc", Path(__file__).with_name("_tier2_risk_coverage.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _rc()


def load(s: Path, f: str) -> dict | None:
    """Rows of one file keyed by id (text, a_conf, keys, soft per T present); None if an input is missing."""
    paths = {"arg": s / "confab_items" / f"c3argmax-s0-{f}.jsonl", "ac": s / "a_conf" / f"c3argmax-aconf-{f}.jsonl",
             "keys": s / "preds" / f"c3argmax-k1-s0-{f}.jsonl"}
    soft = {t: s / "confab_items" / f"c3soft-t{t:g}-s0-{f}.jsonl" for t in TEMPS}
    soft = {t: p for t, p in soft.items() if p.is_file()}
    if not soft or not all(p.is_file() for p in paths.values()):
        return None
    d = {"arg": {r["id"]: r for r in rc._jsonl(paths["arg"])}, "ac": {r["id"]: r for r in rc._jsonl(paths["ac"])},
         "keys": {r["id"]: r["keys"] for r in rc._jsonl(paths["keys"])},
         "soft": {t: {r["id"]: r for r in rc._jsonl(p)} for t, p in soft.items()}}
    ok = lambda r: r["margin"] == r["margin"]  # noqa: E731  (a nan margin = no score for that row)
    d["ids"] = [i for i in d["arg"] if ok(d["arg"][i]) and i in d["ac"] and i in d["keys"]
                and all(i in sr and ok(sr[i]) for sr in d["soft"].values())]
    return d


def reader_curve(soft: dict, ids: list[str]) -> tuple[list[float], list[float]]:
    return [soft[i]["margin"] for i in ids], [float(soft[i]["correct"]) for i in ids]


def choose_t(d: dict, ids: list[str], cands) -> float:
    """The T (among cands, ties to the lowest) with the lowest soft/reader AURC on these rows."""
    return min(sorted(cands), key=lambda t: rc.aurc(*reader_curve(d["soft"][t], ids)))


def cross_fit(d: dict, ids: list[str]) -> tuple[dict, list[float]]:
    """Soft rows at the cross-fit T*: persons split in half, each half scored at the T chosen on the other half."""
    allk = sorted({k for i in ids for k in d["keys"][i]})
    random.Random(0).shuffle(allk)
    half = set(allk[: len(allk) // 2])
    fold = {i: int(min(d["keys"][i]) not in half) for i in ids}
    rows, ts = {}, []
    for f_ in (0, 1):
        t = choose_t(d, [i for i in ids if fold[i] != f_], d["soft"])
        ts.append(t)
        rows.update({i: d["soft"][t][i] for i in ids if fold[i] == f_})
    return rows, ts


def curves_at(d: dict, ids: list[str], soft: dict) -> dict[str, tuple[list[float], list[float]]]:
    """The 2x2 plus the combined gates on these soft rows (any T, or the cross-fit mix)."""
    a = [d["ac"][i]["logp_sum"] for i in ids]
    ra = rc.ranks(a)
    out = {}
    for ch, rows in (("text", d["arg"]), ("soft", soft)):
        m, c = reader_curve(rows, ids)
        out[f"{ch}/writer"], out[f"{ch}/reader"] = (a, c), (m, c)
        out[f"{ch}/combo_rank"] = ([(x + y) / 2 for x, y in zip(ra, rc.ranks(m))], c)
        out[f"{ch}/combo_logp"] = ([x + math.log(max(rows[i]["p_top1"], 1e-12)) for x, i in zip(a, ids)], c)
    return out


def summarise(curves: dict) -> dict:
    return {n: {"aurc": round(rc.aurc(s, c), 4), "acc": round(sum(c) / len(c), 4),
                "sel_acc": {str(cv): round(rc.at_cov(s, c, cv), 4) for cv in rc.COVERAGES}}
            for n, (s, c) in curves.items()}


def pairs_for(curves: dict) -> list[tuple[str, str]]:
    out = [("soft/reader", "text/writer"), ("soft/reader", "text/reader"), ("text/reader", "text/writer")]
    for ch in ("text", "soft"):
        best = min((f"{ch}/writer", f"{ch}/reader"), key=lambda n: rc.aurc(*curves[n]))
        out += [(f"{ch}/combo_rank", best), (f"{ch}/combo_logp", best)]
    return out


def score_file(d: dict, calib: dict, f: str, n_boot: int) -> dict:
    ids = d["ids"]
    if f == CALIB:
        star, t_star = cross_fit(d, ids)
        t_star = {"method": "2-fold cross-fit by person", "folds": t_star}
    else:
        t = choose_t(calib, calib["ids"], set(d["soft"]) & set(calib["soft"]))
        star, t_star = d["soft"][t], {"method": f"lowest soft/reader AURC on {CALIB}", "t": t}
    rep = {"n": len(ids), "temps": sorted(d["soft"]), "t_star": t_star, "sweep": {}, "arms": {}}
    for t in sorted(d["soft"]):
        rep["sweep"][f"{t:g}"] = summarise(curves_at(d, ids, d["soft"][t]))
    arms = {"T*": star} | {f"{t:g}": d["soft"][t] for t in FIXED if t in d["soft"]}
    keys = [d["keys"][i] for i in ids]
    for name, soft in arms.items():
        cv = curves_at(d, ids, soft)
        pairs = pairs_for(cv)
        rep["arms"][name] = {"curves": summarise(cv), "pairs": [list(p) for p in pairs],
                             "aurc_ci": rc.boot(cv, keys, pairs, n_boot)}
    return rep


def print_report(f: str, rep: dict) -> None:
    print(f"== {f} (n={rep['n']}; T in {rep['temps']}; T* {rep['t_star']})")
    for t, cv in rep["sweep"].items():
        print(f"  T={t:4s} AURC " + "  ".join(f"{n} {cv[n]['aurc']:.4f}" for n in ARMS))
    for name, arm in rep["arms"].items():
        print(f"  -- arm T={name}")
        print(f"     {'curve':18s} {'AURC':>7s} {'95% CI':>18s} {'acc':>6s}")
        for n in ARMS:
            v, ci = arm["curves"][n], arm["aurc_ci"][n]
            print(f"     {n:18s} {v['aurc']:7.4f} [{ci[0]:7.4f}, {ci[1]:7.4f}] {v['acc']:6.4f}")
        for a_, b_ in arm["pairs"]:
            print(f"     {a_} - {b_}: {arm['aurc_ci'][f'{a_} - {b_}']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", default="./scratch/tier2")
    ap.add_argument("--files", nargs="*", default=["confab_fresh", "joint_fresh_key"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--json", default=None, help="default <scratch>/rescore_2x2.json")
    a = ap.parse_args(argv)
    s = Path(a.scratch)
    calib = load(s, CALIB)
    if calib is None or not calib["ids"]:
        print(f"missing inputs for {CALIB} under {s}", file=sys.stderr)
        return 3
    report = {}
    for f in a.files:
        d = calib if f == CALIB else load(s, f)
        if d is None or not d["ids"]:
            print(f"missing inputs for {f} under {s}", file=sys.stderr)
            return 3
        report[f] = score_file(d, calib, f, a.n_boot)
        print_report(f, report[f])
    out = Path(a.json or s / "rescore_2x2.json")
    out.write_text(json.dumps(report) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
