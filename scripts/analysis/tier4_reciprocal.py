#!/usr/bin/env python3
"""Reciprocal handoff, A to B to A, on tier 4 N = 2 (plan-adw-reciprocal-handoff): the integrity unit, the
preconditions P-a..P-c and the hypotheses H-R1..H-R5 as pre-registered in `experiments/tier4/README.md`, from the
preds of `scripts/dl385/_tier4_reciprocal.py`. CPU only.

    python3 scripts/analysis/tier4_reciprocal.py pre  [--dir DIR] [--sets retrained original]
        [--json experiments/tier4/reciprocal_pre.json]
    python3 scripts/analysis/tier4_reciprocal.py check-pre [--json experiments/tier4/reciprocal_pre.json]
    python3 scripts/analysis/tier4_reciprocal.py main [--dir DIR] [--sets retrained original]
        [--pre-json experiments/tier4/reciprocal_pre.json] [--per-item experiments/per_item/tier4]
        [--n-boot 1000] [--json experiments/tier4/reciprocal.json]

DIR = the runner's --out ($CALLOSUM_SCRATCH/tier4/compose_recip): <DIR>/<set>/preds/<stem>-<file>.jsonl. The
primary set is `retrained`; `original` is the replication, analysed the same way and reported next to it.

Integrity unit (first; exit 7 and nothing is written when it fails). Row for row on `pred` and `correct`:
  soft-soft = c3soft at T, argmax-argmax = c3argmax, text-text = c6, oracle = c6o, none = c2, each against the
  reference arm run in the same job through the plain executor (validation and test); and on the test rows
  soft-soft, argmax-argmax, text-text against the committed per-item export of the frozen predictions
  (`experiments/per_item/tier4/<set>/rc_oracle_n2.jsonl.gz`, split n2_joint_test3; its `pred` is
  whitespace-stripped, so both sides are stripped).

Preconditions (`pre`; the 3-hop rows of n2_joint_val; accuracy = the mean of `correct`, pooled over both orders):
  P-a  oracle >= 0.90.
  P-b  each specialist alone on the original question <= 0.05 (d0 alone and d1 alone, each over every row: a row's
       hop-1/3 owner alone is arm `none`, its hop-2 owner alone is arm `alone-b`), and arm `none` <= 0.05.
  P-c  forward-only <= 0.10 and return-only <= 0.10.
  A set whose preconditions fail is void. `pre` exits 4 when the primary set's fail.

Hypotheses (`main`; n2_joint_test3; paired on the same rows, subject-clustered bootstrap, 1,000 draws, 95 %
percentile, the same draws for every arm; every quantity also per owner order 010 and 101):
  H-R1  acc(soft-soft) >= acc(oracle) - 0.05 (point estimates, all rows).
  H-R2  acc(soft-soft) - mean over seeds 0, 1, 2 of acc(shuffle-1): interval above zero; and the same for
        shuffle-2. Both, on all rows.
  H-R3  loss-1 = acc(text-text) - acc(soft-text), loss-2 = acc(text-text) - acc(text-soft);
        |loss-2 - loss-1| <= 0.02 (point estimates, all rows). The signed difference and its interval are reported.
  H-R4  H-R1's inequality on the 010 rows and on the 101 rows, each separately.
  H-R5  |acc(soft-soft) - acc(argmax-argmax)| <= 0.02 (point estimates, all rows). Reported, not decisive.
Prediction (plan): H-R1, H-R2, H-R4 and H-R5 hold; H-R3 fails (the second handoff costs more).

Exit: 0 ok, 2 usage, 3 preds or the precondition file missing, 4 the primary set's preconditions failed, 7 the
integrity unit failed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from callosum.eval.bootstrap import _all_keys, _weights  # noqa: E402

N = 2
SETS = ("retrained", "original")
PRIMARY = "retrained"
SEEDS = (0, 1, 2)
VAL_FILE, TEST_FILE = f"n{N}_joint_val", f"n{N}_joint_test3"
IDENTITIES = {"soft-soft": "c3soft", "argmax-argmax": "c3argmax", "text-text": "c6", "oracle": "c6o", "none": "c2"}
FROZEN_ARMS = ("soft-soft", "argmax-argmax", "text-text")   # the per-item export holds c3soft, c3argmax, c6
PRE_ARMS = ("oracle", "none", "alone-b", "forward-only", "return-only")
BASE_ARMS = ("soft-soft", "argmax-argmax", "text-text", "oracle", "none", "alone-b", "forward-only", "return-only",
             "soft-text", "text-soft")
SHUFFLES = ("shuffle-1", "shuffle-2", "shuffle-both")
P_A_MIN, P_B_MAX, P_C_MAX = 0.90, 0.05, 0.10
R1_MARGIN, R3_TOL, R5_TOL = 0.05, 0.02, 0.02
EPS = 1e-9
PREDICTION = {"H-R1": True, "H-R2": True, "H-R3": False, "H-R4": True, "H-R5": True}
EXIT_INTEGRITY = 7


class IntegrityError(Exception):
    pass


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def order_of(rec: dict) -> str:
    return "".join(str(k) for k in rec["owners"])


def acc(flags: Sequence[float]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


# ---------------------------------------------------------------- integrity (pure; unit-tested)


def mismatches(got: Sequence[dict], ref: Sequence[dict], strip: bool = False) -> list[str]:
    """Ids where `pred` or `correct` differ (rows matched by id; both sides must hold the same ids)."""
    by = {r["id"]: r for r in ref}
    if len(by) != len(ref) or len(got) != len(ref) or {r["id"] for r in got} != set(by):
        raise IntegrityError(f"the two sides hold different rows ({len(got)} against {len(ref)})")

    def pred(r: dict):
        return r["pred"].strip() if strip and isinstance(r["pred"], str) else r["pred"]

    return [r["id"] for r in got if pred(r) != pred(by[r["id"]]) or int(r["correct"]) != int(by[r["id"]]["correct"])]


def integrity(arms: dict[str, list[dict]], refs: dict[str, list[dict]], frozen: dict[str, list[dict]] | None) -> dict:
    """arms[tag] = the reciprocal arm's records; refs[tag] = the in-job reference arm's; frozen[tag] = the
    per-item export's rows (or None: validation). Raises IntegrityError on any mismatch."""
    out: dict = {"checks": {}, "ok": True}
    sides = [("in-job", refs, list(IDENTITIES), False)]
    if frozen is not None:
        sides.append(("frozen per-item export", frozen, list(FROZEN_ARMS), True))
    for side, src, tags, strip in sides:
        for tag in tags:
            if tag not in arms or tag not in src:
                raise IntegrityError(f"{tag}: no rows for the {side} check")
            bad = mismatches(arms[tag], src[tag], strip)
            out["checks"][f"{tag} = {IDENTITIES[tag]} [{side}]"] = {"n": len(arms[tag]), "mismatch": len(bad),
                                                                   "ids": bad[:20]}
            out["ok"] = out["ok"] and not bad
    if not out["ok"]:
        bad = {k: v for k, v in out["checks"].items() if v["mismatch"]}
        raise IntegrityError(f"an identity arm does not reproduce its reference: {bad}")
    return out


# ---------------------------------------------------------------- preconditions (pure; unit-tested)


def alone_by_domain(none: Sequence[dict], alone_b: Sequence[dict]) -> dict[str, list[int]]:
    """d<k> alone on every row: the row's hop-1/3 owner alone is arm `none`, its hop-2 owner alone is `alone-b`."""
    out: dict[str, list[int]] = {}
    for recs, hop in ((none, 0), (alone_b, 1)):
        for r in recs:
            out.setdefault(f"d{r['owners'][hop]}", []).append(int(r["correct"]))
    return dict(sorted(out.items()))


def preconditions(val: dict[str, list[dict]]) -> dict:
    """val[arm] = validation records for the arms of PRE_ARMS."""
    a = {arm: acc([r["correct"] for r in val[arm]]) for arm in PRE_ARMS}
    dom = {d: acc(f) for d, f in alone_by_domain(val["none"], val["alone-b"]).items()}
    checks = {"P-a oracle >= 0.90": a["oracle"] >= P_A_MIN - EPS,
              "P-b each specialist alone <= 0.05": all(v <= P_B_MAX + EPS for v in dom.values()),
              "P-b none <= 0.05": a["none"] <= P_B_MAX + EPS,
              "P-c forward-only <= 0.10": a["forward-only"] <= P_C_MAX + EPS,
              "P-c return-only <= 0.10": a["return-only"] <= P_C_MAX + EPS}
    orders = sorted({order_of(r) for r in val["oracle"]})
    by_order = {o: {arm: acc([r["correct"] for r in val[arm] if order_of(r) == o]) for arm in PRE_ARMS}
                for o in orders}
    return {"n": len(val["oracle"]), "n_by_order": {o: sum(order_of(r) == o for r in val["oracle"]) for o in orders},
            "accuracy": a, "alone_by_domain": dom, "alone_by_role": {"A (= none)": a["none"], "B": a["alone-b"]},
            "accuracy_by_order": by_order, "checks": checks,
            "P-a": checks["P-a oracle >= 0.90"],
            "P-b": checks["P-b each specialist alone <= 0.05"] and checks["P-b none <= 0.05"],
            "P-c": checks["P-c forward-only <= 0.10"] and checks["P-c return-only <= 0.10"],
            "ok": all(checks.values())}


# ---------------------------------------------------------------- paired clustered bootstrap of accuracies


def boot(cols: dict[str, list[float]], keys: list[list[str]], combos: dict[str, list[tuple[float, str]]],
         n_boot: int = 1000, seed: int = 0) -> dict:
    """cols: name -> per-row 0..1 on the same rows; combos: label -> [(coefficient, column)], a linear combination
    of accuracies (a paired difference is [(1, a), (-1, b)]). Rows are resampled by subject cluster
    (`callosum.eval.bootstrap`), the same draw for every column. -> {"acc": {name: point}, "ci": {name: [lo, hi]},
    "diff": {label: {"point", "ci"}}} (percentile 95 %)."""
    n = len(keys)
    point = {c: (sum(v) / n if n else 0.0) for c, v in cols.items()}
    items = [{"keys": k} for k in keys]
    rng, allk = random.Random(seed), _all_keys(items)
    reps: dict[str, list[float]] = {c: [] for c in cols} | {lab: [] for lab in combos}
    for _ in range(n_boot if n else 0):
        w = _weights(items, rng, allk)
        tot = sum(w)
        if not tot:
            continue
        v = {c: sum(wi * x for wi, x in zip(w, col)) / tot for c, col in cols.items()}
        for c in cols:
            reps[c].append(v[c])
        for lab, terms in combos.items():
            reps[lab].append(sum(a * v[c] for a, c in terms))

    def ci(r: list[float]) -> list[float] | None:
        r = sorted(r)
        return [round(r[int(0.025 * len(r))], 4), round(r[int(0.975 * len(r)) - 1], 4)] if r else None

    return {"acc": {c: round(v, 4) for c, v in point.items()}, "ci": {c: ci(reps[c]) for c in cols},
            "diff": {lab: {"point": round(sum(a * point[c] for a, c in terms), 4), "ci": ci(reps[lab])}
                     for lab, terms in combos.items()}}


def combos(seeds: Sequence[int] = SEEDS) -> dict[str, list[tuple[float, str]]]:
    out: dict[str, list[tuple[float, str]]] = {
        "soft-soft - oracle": [(1, "soft-soft"), (-1, "oracle")],
        "soft-soft - argmax-argmax": [(1, "soft-soft"), (-1, "argmax-argmax")],
        "soft-soft - text-text": [(1, "soft-soft"), (-1, "text-text")],
        "loss-1 (text-text - soft-text)": [(1, "text-text"), (-1, "soft-text")],
        "loss-2 (text-text - text-soft)": [(1, "text-text"), (-1, "text-soft")],
        "loss-2 - loss-1": [(1, "soft-text"), (-1, "text-soft")],
        "soft-soft - forward-only": [(1, "soft-soft"), (-1, "forward-only")],
        "soft-soft - return-only": [(1, "soft-soft"), (-1, "return-only")]}
    for sh in SHUFFLES:
        out[f"soft-soft - {sh}"] = [(1, "soft-soft")] + [(-1 / len(seeds), f"{sh}-s{s}") for s in seeds]
        for s in seeds:
            out[f"soft-soft - {sh} s{s}"] = [(1, "soft-soft"), (-1, f"{sh}-s{s}")]
    return out


def split_stats(arms: dict[str, list[dict]], n_boot: int, seeds: Sequence[int] = SEEDS) -> dict:
    """arms[tag] = test records, every arm on the same rows in the same order. -> {"all" | "010" | "101": boot's
    output + n + the mean accuracy of each shuffle over its seeds}."""
    base = arms["soft-soft"]
    ids = [r["id"] for r in base]
    for tag, recs in arms.items():
        if [r["id"] for r in recs] != ids:
            raise ValueError(f"arm {tag}: its rows are not the rows of soft-soft")
    out = {}
    for name in ["all", *sorted({order_of(r) for r in base})]:
        keep = [i for i, r in enumerate(base) if name == "all" or order_of(r) == name]
        cols = {tag: [float(recs[i]["correct"]) for i in keep] for tag, recs in arms.items()}
        st = boot(cols, [base[i]["keys"] for i in keep], combos(seeds), n_boot)
        st["n"] = len(keep)
        for sh in SHUFFLES:
            st["acc"][f"{sh} (mean of seeds)"] = round(sum(st["acc"][f"{sh}-s{s}"] for s in seeds) / len(seeds), 4)
            st["acc"][f"{sh} (range over seeds)"] = [min(st["acc"][f"{sh}-s{s}"] for s in seeds),
                                                     max(st["acc"][f"{sh}-s{s}"] for s in seeds)]
        out[name] = st
    return out


# ---------------------------------------------------------------- verdicts (pure; unit-tested)


def verdicts(stats: dict[str, dict]) -> dict:
    """stats = split_stats' output ("all" and one entry per owner order)."""
    al = stats["all"]
    orders = sorted(k for k in stats if k != "all")

    def r1(st: dict) -> bool:
        return st["acc"]["soft-soft"] >= st["acc"]["oracle"] - R1_MARGIN - EPS

    def above(st: dict, label: str) -> bool:
        ci = st["diff"][label]["ci"]
        return ci is not None and ci[0] > 0

    d3 = al["diff"]["loss-2 - loss-1"]
    d5 = al["diff"]["soft-soft - argmax-argmax"]
    h2 = {sh: above(al, f"soft-soft - {sh}") for sh in ("shuffle-1", "shuffle-2")}
    out = {
        "H-R1": {"holds": r1(al), "soft-soft": al["acc"]["soft-soft"], "oracle": al["acc"]["oracle"],
                 "margin": R1_MARGIN, "diff": al["diff"]["soft-soft - oracle"]},
        "H-R2": {"holds": all(h2.values()), "per_handoff": h2,
                 "diff": {sh: al["diff"][f"soft-soft - {sh}"] for sh in SHUFFLES},
                 "per_seed": {sh: {f"s{s}": al["diff"][f"soft-soft - {sh} s{s}"] for s in SEEDS} for sh in SHUFFLES},
                 "per_order": {o: {sh: {**stats[o]["diff"][f"soft-soft - {sh}"],
                                        "above_zero": above(stats[o], f"soft-soft - {sh}")} for sh in SHUFFLES}
                               for o in orders}},
        "H-R3": {"holds": abs(d3["point"]) <= R3_TOL + EPS, "tolerance": R3_TOL,
                 "loss-1": al["diff"]["loss-1 (text-text - soft-text)"],
                 "loss-2": al["diff"]["loss-2 (text-text - text-soft)"], "loss-2 - loss-1": d3,
                 "one_sided_return_costs_at_most_0.02_more": d3["point"] <= R3_TOL + EPS,
                 "per_order": {o: {"loss-1": stats[o]["diff"]["loss-1 (text-text - soft-text)"],
                                   "loss-2": stats[o]["diff"]["loss-2 (text-text - text-soft)"],
                                   "loss-2 - loss-1": stats[o]["diff"]["loss-2 - loss-1"]} for o in orders}},
        "H-R4": {"holds": bool(orders) and all(r1(stats[o]) for o in orders),
                 "per_order": {o: {"holds": r1(stats[o]), "soft-soft": stats[o]["acc"]["soft-soft"],
                                   "oracle": stats[o]["acc"]["oracle"], "n": stats[o]["n"],
                                   "diff": stats[o]["diff"]["soft-soft - oracle"]} for o in orders}},
        "H-R5": {"holds": abs(d5["point"]) <= R5_TOL + EPS, "tolerance": R5_TOL, "diff": d5, "decisive": False,
                 "per_order": {o: stats[o]["diff"]["soft-soft - argmax-argmax"] for o in orders}},
    }
    out["prediction"] = dict(PREDICTION)
    out["as_predicted"] = {h: out[h]["holds"] == p for h, p in PREDICTION.items()}
    return out


def descriptives(arms: dict[str, list[dict]]) -> dict:
    """Per arm: each writer's step accuracy (the row's own writers at hop 1 and hop 2), and for the shuffled arms
    how many handoffs were shuffled, how often the foreign message named the row's true bridge anyway, and the
    accuracy without those rows."""
    out: dict = {}
    for tag, recs in arms.items():
        d: dict = {}
        for h in (0, 1):
            ok = [r["name_ok"][h] for r in recs if len(r.get("name_ok") or []) > h and r["name_ok"][h] is not None]
            if ok:
                d[f"writer_hop{h + 1}_acc"] = acc(ok)
        if tag.startswith("shuffle-"):
            flags = [x for r in recs for x in r["recip"]["shuffled"] if x is not None]
            d["shuffled_frac"] = acc(flags)
            chance = [any(s and ok for s, ok in zip(r["recip"]["shuffled"], r["recip"]["msg_ok"])) for r in recs]
            d["foreign_message_names_true_bridge_frac"] = acc(chance)
            d["acc_without_those_rows"] = acc([r["correct"] for r, c in zip(recs, chance) if not c])
            own = [r["recip"].get("own_source") for r in recs]
            if any(x is not None for x in own):
                d["own_source_frac"] = acc([bool(x) for x in own])
        out[tag] = d
    return out


# ---------------------------------------------------------------- reading preds


def _stem(tag: str, temp: float | None = None) -> str:
    if tag in IDENTITIES.values():   # a reference arm (chain.preds_tag)
        t = f"-t{temp:g}" if tag == "c3soft" else ""
        return f"{tag}{t}-oracle-n{N}"
    return f"recip-{tag}-oracle-n{N}"


def read_arms(preds: Path, file: str, tags: Sequence[str]) -> dict[str, list[dict]] | None:
    paths = {t: preds / f"{_stem(t)}-{file}.jsonl" for t in tags}
    miss = [str(p) for p in paths.values() if not p.is_file()]
    if miss:
        print(f"missing {miss}", file=sys.stderr)
        return None
    return {t: _jsonl(p) for t, p in paths.items()}


def read_refs(preds: Path, file: str, temp: float) -> dict[str, list[dict]] | None:
    paths = {tag: preds / f"{_stem(ref, temp)}-{file}.jsonl" for tag, ref in IDENTITIES.items()}
    miss = [str(p) for p in paths.values() if not p.is_file()]
    if miss:
        print(f"missing {miss}", file=sys.stderr)
        return None
    return {t: _jsonl(p) for t, p in paths.items()}


def soft_temp(arms: dict[str, list[dict]]) -> float:
    ts = {r["recip"]["T"] for r in arms["soft-soft"]}
    if len(ts) != 1 or None in ts:
        raise IntegrityError(f"soft-soft rows carry no single T: {ts}")
    return float(ts.pop())


def read_frozen(per_item: Path, name: str, temp: float) -> dict[str, list[dict]] | None:
    """The per-item export's c3soft / c3argmax / c6 rows of n2_joint_test3 for one specialist set, oracle routing."""
    p = per_item / name / f"rc_oracle_n{N}.jsonl.gz"
    if not p.is_file():
        print(f"missing {p}", file=sys.stderr)
        return None
    want = {IDENTITIES[t]: t for t in FROZEN_ARMS}
    out: dict[str, list[dict]] = {t: [] for t in FROZEN_ARMS}
    with gzip.open(p, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("split") != TEST_FILE or r.get("arm") not in want or r.get("router", "oracle") != "oracle":
                continue
            if r["arm"] == "c3soft" and float(r["T"]) != temp:
                raise IntegrityError(f"{p}: the frozen c3soft rows are at T = {r['T']}, the run's soft arms at {temp}")
            out[want[r["arm"]]].append(r)
    return out


# ---------------------------------------------------------------- commands


def cmd_pre(a) -> int:
    rep: dict = {"primary": PRIMARY, "file": VAL_FILE, "rows": "3-hop rows only", "sets": {}}
    for name in a.sets:
        preds = Path(a.dir) / name / "preds"
        arms = read_arms(preds, VAL_FILE, sorted({*IDENTITIES, *PRE_ARMS}))
        if arms is None:
            return 3
        temp = soft_temp(arms)
        refs = read_refs(preds, VAL_FILE, temp)
        if refs is None:
            return 3
        integ = integrity(arms, refs, None)
        pre = preconditions(arms)
        rep["sets"][name] = {"T": temp, "integrity": integ, **pre}
        print(f"== {name} (T = {temp:g}), {pre['n']} validation rows {pre['n_by_order']}: integrity ok "
              f"({len(integ['checks'])} identities)")
        print(f"  accuracy {pre['accuracy']}  alone by domain {pre['alone_by_domain']}")
        for k, v in pre["checks"].items():
            print(f"  {k}: {'holds' if v else 'FAILS'}")
    if PRIMARY not in rep["sets"]:
        print(f"the primary set {PRIMARY} was not analysed", file=sys.stderr)
        return 2
    rep["ok"] = rep["sets"][PRIMARY]["ok"]
    rep["replication_ok"] = {s: v["ok"] for s, v in rep["sets"].items() if s != PRIMARY}
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(rep, indent=1) + "\n")
    print("PRECONDITIONS " + ("HOLD" if rep["ok"] else "FAIL: the experiment is void") + f" ({PRIMARY}); replication "
          f"{rep['replication_ok']}")
    return 0 if rep["ok"] else 4


def cmd_check(a) -> int:
    p = Path(a.json)
    if not p.is_file():
        print(f"missing {p}: run the precondition job first", file=sys.stderr)
        return 3
    ok = bool(json.loads(p.read_text()).get("ok"))
    print(f"preconditions {'hold' if ok else 'failed'} ({p})")
    return 0 if ok else 4


def cmd_main(a) -> int:
    pre = json.loads(Path(a.pre_json).read_text()) if Path(a.pre_json).is_file() else None
    report: dict = {"precondition": pre, "void": not (pre and pre.get("ok")), "primary": PRIMARY, "file": TEST_FILE,
                    "n_boot": a.n_boot, "seeds": list(SEEDS), "sets": {}}
    tags = [*BASE_ARMS, *(f"{sh}-s{s}" for sh in SHUFFLES for s in SEEDS)]
    for name in a.sets:
        preds = Path(a.dir) / name / "preds"
        arms = read_arms(preds, TEST_FILE, tags)
        if arms is None:
            return 3
        temp = soft_temp(arms)
        refs = read_refs(preds, TEST_FILE, temp)
        frozen = read_frozen(Path(a.per_item), name, temp)
        if refs is None or frozen is None:
            return 3
        integ = integrity(arms, refs, frozen)
        stats = split_stats(arms, a.n_boot)
        v = verdicts(stats)
        set_pre = ((pre or {}).get("sets") or {}).get(name) or {}
        report["sets"][name] = {"T": temp, "void": not set_pre.get("ok", False), "integrity": integ, "stats": stats,
                                "descriptives": descriptives(arms), "verdicts": v}
        print(f"== {name} (T = {temp:g}), {stats['all']['n']} rows: integrity ok ({len(integ['checks'])} identities)")
        for split, st in stats.items():
            print(f"  [{split}] n={st['n']} " + " ".join(f"{t} {st['acc'][t]:.3f}" for t in BASE_ARMS)
                  + " " + " ".join(f"{sh} {st['acc'][f'{sh} (mean of seeds)']:.3f}" for sh in SHUFFLES))
            for lab in ("soft-soft - oracle", "soft-soft - shuffle-1", "soft-soft - shuffle-2", "loss-2 - loss-1",
                        "soft-soft - argmax-argmax"):
                print(f"    {lab}: {st['diff'][lab]}")
        print(f"  {name}: " + ", ".join(f"{h} {'holds' if v[h]['holds'] else 'fails'}"
                                        f"{'' if v['as_predicted'][h] else ' (not as predicted)'}" for h in PREDICTION))
    if PRIMARY not in report["sets"]:
        print(f"the primary set {PRIMARY} was not analysed", file=sys.stderr)
        return 2
    report["headline"] = report["sets"][PRIMARY]["verdicts"]
    if report["void"]:
        print("NOTE: the precondition file is missing or failed: the experiment is void, the verdicts are "
              "descriptive only")
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(report, indent=1) + "\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    scratch = os.environ.get("CALLOSUM_SCRATCH", "./scratch")
    default_dir = os.path.join(scratch, "tier4", "compose_recip")
    pre_json = str(ROOT / "experiments/tier4/reciprocal_pre.json")
    p = sub.add_parser("pre")
    p.add_argument("--dir", default=default_dir)
    p.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    p.add_argument("--json", default=pre_json)
    p = sub.add_parser("check-pre")
    p.add_argument("--json", default=pre_json)
    p = sub.add_parser("main")
    p.add_argument("--dir", default=default_dir)
    p.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    p.add_argument("--pre-json", default=pre_json)
    p.add_argument("--per-item", default=str(ROOT / "experiments/per_item/tier4"))
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--json", default=str(ROOT / "experiments/tier4/reciprocal.json"))
    a = ap.parse_args(argv)
    try:
        return {"pre": cmd_pre, "check-pre": cmd_check, "main": cmd_main}[a.cmd](a)
    except IntegrityError as e:
        print(f"INTEGRITY UNIT FAILED: {e}", file=sys.stderr)
        return EXIT_INTEGRITY


if __name__ == "__main__":
    sys.exit(main())
