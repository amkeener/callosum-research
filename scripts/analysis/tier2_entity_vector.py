#!/usr/bin/env python3
"""One vector per entity on tier 2 (plan-adw-channel-options E2): the precondition and H-V1..H-V4 as pre-registered
in `experiments/tier2/README.md` ("Entity vector (E2)"), from the outputs of `scripts/dl385/_tier2_entity_vector.py`.
CPU only.

    python3 scripts/analysis/tier2_entity_vector.py pre [--dir DIR] [--json experiments/tier2/entity_vector/pre.json]
    python3 scripts/analysis/tier2_entity_vector.py check-pre [--json experiments/tier2/entity_vector/pre.json]
    python3 scripts/analysis/tier2_entity_vector.py main [--dir DIR] [--pre-json PATH] [--n-boot 1000]
        [--json experiments/tier2/entity_vector/summary.json]

Precondition: the identity probe's accuracy on joint_val_key (held-out people) is >= 0.90 on each of the three fit
seeds. Otherwise E2 is void.

Hypotheses, per vec arm (vec-ridge, vec-mlp) and per fit seed (0, 1, 2); every difference is paired on the same
rows with subject-clustered bootstrap draws (1,000, 95 % percentile, the same draws for every arm and seed of a
file):
  S     (the shuffled-state control, required before any positive reading) the arm minus its shuffled-state control
        on joint_fresh_key accuracy has its interval above zero. On a seed where S fails, H-V1..H-V3 fail for that arm.
  H-V1  argmax minus the arm on joint_fresh_key accuracy is <= 0.05 (point).
  H-V2  the arm minus text-1step on joint_fresh_key accuracy has its interval above zero.
  H-V3  AURC on confab_fresh, gated on the reader's margin: the arm minus C3-soft has its interval's upper end <= +0.02.
  H-V4  the arm's writer time per query at batch 128 is <= 0.5 of the T-step writer's (timing.json; seed 0's map).
An arm's hypothesis HOLDS when it holds on all three seeds, FAILS when it holds on none, and is SPLIT otherwise
(reported per seed, no claim). A hypothesis holds for E2 when it holds for at least one of the two arms (the arm is
named); it fails when it fails for both; otherwise it is split.
Prediction (plan): the precondition holds; H-V1 holds with vec-mlp, not with vec-ridge; H-V2 and H-V4 hold; H-V3 is
a coin flip (no prediction).

Exit: 0 ok, 2 usage, 3 an input is missing, 4 the precondition failed.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from callosum.eval.bootstrap import _all_keys, _weights  # noqa: E402
from tier4_nbest import aurc_sorted  # noqa: E402

SEEDS = (0, 1, 2)
VEC = ("vec-ridge", "vec-mlp")
PROBE_MIN = 0.90
V1_TOL = 0.05
V3_TOL = 0.02
V4_MAX = 0.5
JOINT = "joint_fresh_key"
CONFAB = "confab_fresh"
VAL = "joint_val_key"
FIXED = ("argmax", "text", "text-1step", "c3soft")
PER_SEED = ("vec-ridge", "vec-ridge-snap", "vec-mlp", "vec-ridge-shuf", "vec-mlp-shuf")
PREDICTION = {"H-V1": True, "H-V2": True, "H-V3": None, "H-V4": True}
PREDICTION_ARM = {"H-V1": {"vec-ridge": False, "vec-mlp": True}}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _num(x) -> float:
    x = float(x)
    return float("-inf") if math.isnan(x) else x


# ---------------------------------------------------------------- paired clustered bootstrap


def _ci(r: list[float]) -> list[float]:
    r = sorted(r)
    return [round(r[int(0.025 * len(r))], 6), round(r[int(0.975 * len(r)) - 1], 6)] if r else [0.0, 0.0]


def boot(keys: list[list[str]], acc: dict[str, Sequence[float]], curves: dict[str, tuple[list, list]],
         acc_combos: dict[str, list[tuple[float, str]]], aurc_combos: dict[str, list[tuple[float, str]]],
         n_boot: int = 1000, seed: int = 0) -> dict:
    """One set of subject-cluster draws for every accuracy (0/1 flags, or (flags, mask): the mean over the rows whose
    mask is 1) and AURC curve (scores, correct) on the same rows. Combos are linear combinations ([(1, a), (-1, b)]
    = a - b). -> points and percentile 95 % intervals."""
    n = len(keys)
    order = {k: sorted(range(n), key=lambda i, s=s: -s[i]) for k, (s, _) in curves.items()}
    acc = {k: (v if isinstance(v, tuple) else (v, [1.0] * n)) for k, v in acc.items()}

    def mean(f, m, w=None):
        w = [1.0] * n if w is None else w
        z = sum(wi * mi for wi, mi in zip(w, m))
        return sum(wi * mi * fi for wi, mi, fi in zip(w, m, f)) / z if z else 0.0

    pa = {k: mean(f, m) for k, (f, m) in acc.items()}
    pc = {k: aurc_sorted(order[k], c) for k, (_, c) in curves.items()}
    items = [{"keys": k} for k in keys]
    rng, allk = random.Random(seed), _all_keys(items)
    ra: dict[str, list[float]] = {k: [] for k in acc_combos}
    rc: dict[str, list[float]] = {k: [] for k in aurc_combos}
    ca: dict[str, list[float]] = {k: [] for k in curves}
    for _ in range(n_boot):
        w = _weights(items, rng, allk)
        tot = sum(w)
        if not tot:
            continue
        va = {k: mean(f, m, w) for k, (f, m) in acc.items()}
        vc = {k: aurc_sorted(order[k], c, w) for k, (_, c) in curves.items()}
        for k in curves:
            ca[k].append(vc[k])
        for lab, terms in acc_combos.items():
            ra[lab].append(sum(x * va[a] for x, a in terms))
        for lab, terms in aurc_combos.items():
            rc[lab].append(sum(x * vc[a] for x, a in terms))
    return {"n": n, "acc": {k: round(v, 6) for k, v in pa.items()},
            "aurc": {k: round(v, 6) for k, v in pc.items()}, "aurc_ci": {k: _ci(v) for k, v in ca.items()},
            "acc_diff": {lab: {"point": round(sum(x * pa[a] for x, a in t), 6), "ci": _ci(ra[lab])}
                         for lab, t in acc_combos.items()},
            "aurc_diff": {lab: {"point": round(sum(x * pc[a] for x, a in t), 6), "ci": _ci(rc[lab])}
                          for lab, t in aurc_combos.items()}}


# ---------------------------------------------------------------- decision logic (pure; unit-tested)


def precondition(probe: dict, seeds: Sequence[int] = SEEDS) -> dict:
    per = {str(s): (probe.get("per_seed") or {}).get(str(s)) for s in seeds}
    accs = {s: (r or {}).get("acc") for s, r in per.items()}
    ok = all(a is not None and a >= PROBE_MIN for a in accs.values())
    return {"threshold": PROBE_MIN, "acc": accs, "ok": ok, "per_seed": per,
            "limit": probe.get("limit"), "probe_file": probe.get("probe_file")}


def combine(per_seed: dict[str, bool]) -> str:
    v = list(per_seed.values())
    if v and all(v):
        return "holds"
    if not any(v):
        return "fails"
    return "split"


def verdicts(joint: dict, confab: dict, timing: dict | None, seeds: Sequence[int] = SEEDS) -> dict:
    """joint / confab = `boot` outputs on joint_fresh_key / confab_fresh with the labels built by `labels`;
    timing = timing.json (None: H-V4 not testable)."""
    per: dict[str, dict] = {}
    for arm in VEC:
        s_ok = {str(s): joint["acc_diff"][f"{arm}-s{s} - shuf"]["ci"][0] > 0 for s in seeds}
        v1 = {str(s): s_ok[str(s)] and joint["acc_diff"][f"argmax - {arm}-s{s}"]["point"] <= V1_TOL for s in seeds}
        v2 = {str(s): s_ok[str(s)] and joint["acc_diff"][f"{arm}-s{s} - text-1step"]["ci"][0] > 0 for s in seeds}
        v3 = {str(s): s_ok[str(s)] and confab["aurc_diff"][f"{arm}-s{s} - c3soft"]["ci"][1] <= V3_TOL for s in seeds}
        ratio = None if timing is None else (timing.get("ratio") or {}).get(arm)
        per[arm] = {"S": {"per_seed": s_ok, "reading": combine(s_ok)},
                    "H-V1": {"per_seed": v1, "reading": combine(v1)},
                    "H-V2": {"per_seed": v2, "reading": combine(v2)},
                    "H-V3": {"per_seed": v3, "reading": combine(v3)},
                    "H-V4": {"ratio": ratio, "reading": None if ratio is None else
                             ("holds" if ratio <= V4_MAX else "fails")}}
    out: dict = {"per_arm": per}
    for h in ("H-V1", "H-V2", "H-V3", "H-V4"):
        rd = {arm: per[arm][h]["reading"] for arm in VEC}
        if any(r is None for r in rd.values()):
            out[h] = {"reading": "not testable", "arms": rd}
            continue
        holds = [a for a, r in rd.items() if r == "holds"]
        reading = "holds" if holds else ("fails" if all(r == "fails" for r in rd.values()) else "split")
        out[h] = {"reading": reading, "arms_holding": holds, "arms": rd}
    out["prediction"] = dict(PREDICTION)
    out["prediction_arm"] = PREDICTION_ARM
    out["as_predicted"] = {h: (None if p is None else (out[h]["reading"] == "holds") == p)
                           for h, p in PREDICTION.items()}
    return out


def labels(seeds: Sequence[int] = SEEDS) -> tuple[dict, dict]:
    acc: dict[str, list[tuple[float, str]]] = {}
    aurc: dict[str, list[tuple[float, str]]] = {}
    for s in seeds:
        for arm in VEC:
            a = f"{arm}-s{s}"
            acc[f"argmax - {a}"] = [(1, "argmax"), (-1, a)]
            acc[f"{a} - text-1step"] = [(1, a), (-1, "text-1step")]
            acc[f"{a} - shuf"] = [(1, f"{a}@S"), (-1, f"{arm}-shuf-s{s}@S")]   # rows actually shuffled
            acc[f"{a} - c3soft"] = [(1, a), (-1, "c3soft")]
            aurc[f"{a} - c3soft"] = [(1, a), (-1, "c3soft")]
            aurc[f"{a} - c6tau"] = [(1, a), (-1, "c6tau")]
        acc[f"argmax - vec-ridge-snap-s{s}"] = [(1, "argmax"), (-1, f"vec-ridge-snap-s{s}")]
        aurc[f"vec-ridge-snap-s{s} - c3soft"] = [(1, f"vec-ridge-snap-s{s}"), (-1, "c3soft")]
    acc["argmax - text"] = [(1, "argmax"), (-1, "text")]
    acc["c3soft - argmax"] = [(1, "c3soft"), (-1, "argmax")]
    aurc["c3soft - c6tau"] = [(1, "c3soft"), (-1, "c6tau")]
    return acc, aurc


# ---------------------------------------------------------------- reading preds


def load_file(d: Path, f: str, seeds: Sequence[int] = SEEDS) -> dict[str, dict[str, dict]] | None:
    paths = {a: d / f"{a}-{f}.jsonl" for a in FIXED}
    paths |= {f"{a}-s{s}": d / f"{a}-s{s}-{f}.jsonl" for a in PER_SEED for s in seeds}
    miss = [str(p) for p in paths.values() if not p.is_file()]
    if miss:
        print(f"missing {miss}", file=sys.stderr)
        return None
    return {a: {r["id"]: r for r in _jsonl(p)} for a, p in paths.items()}


def file_stats(recs: dict[str, dict[str, dict]], n_boot: int, seeds: Sequence[int] = SEEDS) -> dict:
    ids = sorted(set.intersection(*(set(r) for r in recs.values())))
    keys = [recs["argmax"][i]["keys"] for i in ids]
    acc = {a: [float(r[i]["correct"]) for i in ids] for a, r in recs.items()}
    curves = {a: ([_num(r[i]["margin"]) for i in ids], acc[a]) for a, r in recs.items()}
    for s in seeds:   # the S gate: only rows whose state was taken from another row (a one-row call is not)
        for arm in VEC:
            m = [float(bool(recs[f"{arm}-shuf-s{s}"][i].get("shuffled"))) for i in ids]
            acc[f"{arm}-s{s}@S"] = (acc[f"{arm}-s{s}"], m)
            acc[f"{arm}-shuf-s{s}@S"] = (acc[f"{arm}-shuf-s{s}"], m)
    curves["c6tau"] = ([_num(recs["text"][i]["writer"]["logp_sum"]) for i in ids], acc["text"])
    a_lab, c_lab = labels(seeds)
    out = boot(keys, acc, curves, a_lab, c_lab, n_boot)
    unk = [i for i in ids if recs["argmax"][i].get("kind") == "unknown"]
    out["unknown_rate_on_unknown_rows"] = {a: round(sum("unknown" in (r[i]["pred"] or "").lower() for i in unk)
                                                    / len(unk), 4) for a, r in recs.items()} if unk else None
    diag = {}
    for s in seeds:
        for arm in ("vec-ridge", "vec-mlp"):
            rs = [recs[f"{arm}-s{s}"][i] for i in ids if recs[f"{arm}-s{s}"][i].get("bridge")]
            if rs:
                diag[f"{arm}-s{s}"] = {
                    "snap_name_is_bridge": round(sum(r.get("snap_name") == r["bridge"] for r in rs) / len(rs), 4),
                    "decoded_name_is_bridge": round(sum(r.get("decoded_name") == r["bridge"] for r in rs) / len(rs), 4),
                    "len_decode_ok": round(sum(bool(r.get("len_decode_ok")) for r in rs) / len(rs), 4),   # spliced
                    "len_head_ok": round(sum(bool(r.get("len_head_ok")) for r in rs) / len(rs), 4)}       # recorded
        sh = [recs[f"vec-ridge-shuf-s{s}"][i] for i in ids]
        base = recs["argmax"]
        same = [base[r["donor"]].get("bridge") == r.get("bridge") for r in sh
                if r.get("bridge") and r.get("donor") in base]
        diag[f"shuf-s{s}"] = {"shuffled_frac": round(sum(bool(r.get("shuffled")) for r in sh) / max(1, len(sh)), 4),
                              "donor_same_bridge_frac": round(sum(same) / len(same), 4) if same else None}
    out["diagnostics"] = diag
    out["seed_summary"] = {arm: _mean_range([out["acc"][f"{arm}-s{s}"] for s in seeds]) for arm in PER_SEED}
    out["seed_summary_aurc"] = {arm: _mean_range([out["aurc"][f"{arm}-s{s}"] for s in seeds]) for arm in PER_SEED}
    return out


def _mean_range(xs: list[float]) -> dict:
    return {"mean": round(sum(xs) / len(xs), 4), "range": [round(min(xs), 4), round(max(xs), 4)]}


# ---------------------------------------------------------------- commands


def cmd_pre(a) -> int:
    p = Path(a.dir) / "probe.json"
    if not p.is_file():
        print(f"missing {p}", file=sys.stderr)
        return 3
    rep = precondition(json.loads(p.read_text()))
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(rep, indent=1) + "\n")
    print(f"precondition: identity probe on held-out people {rep['acc']} (needs >= {PROBE_MIN} on every seed)")
    print("PRECONDITION " + ("HOLDS" if rep["ok"] else "FAILS: E2 is void"))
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
    stats = {}
    for f in (JOINT, CONFAB, VAL):
        recs = load_file(d / "preds", f)
        if recs is None:
            if f == VAL:
                continue   # descriptive
            return 3
        stats[f] = file_stats(recs, a.n_boot)
    tp = d / "timing.json"
    timing = json.loads(tp.read_text()) if tp.is_file() else None
    lp = d / "landmarks.json"
    v = verdicts(stats[JOINT], stats[CONFAB], timing)
    report = {"precondition": pre, "void": not (pre and pre.get("ok")), "n_boot": a.n_boot, "seeds": list(SEEDS),
              "landmarks": json.loads(lp.read_text()) if lp.is_file() else None, "timing": timing,
              "files": stats, "verdicts": v}
    for f, s in stats.items():
        print(f"== {f} n={s['n']}: acc " + ", ".join(f"{k} {x:.4f}" for k, x in s["acc"].items() if "-s" not in k))
        for arm, mr in s["seed_summary"].items():
            print(f"  {arm:16s} acc mean {mr['mean']:.4f} range {mr['range']}  AURC {s['seed_summary_aurc'][arm]}")
    for h in ("H-V1", "H-V2", "H-V3", "H-V4"):
        print(f"{h}: {v[h]['reading']} {v[h]['arms']}")
    if report["void"]:
        print("NOTE: the precondition file is missing or failed: E2 is void, the verdicts are descriptive only")
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(report, indent=1) + "\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    scratch = os.environ.get("CALLOSUM_SCRATCH", "./scratch")
    default_dir = os.path.join(scratch, "tier2", "entity_vector")
    pre_json = str(ROOT / "experiments/tier2/entity_vector/pre.json")
    p = sub.add_parser("pre")
    p.add_argument("--dir", default=default_dir)
    p.add_argument("--json", default=pre_json)
    p = sub.add_parser("check-pre")
    p.add_argument("--json", default=pre_json)
    p = sub.add_parser("main")
    p.add_argument("--dir", default=default_dir)
    p.add_argument("--pre-json", default=pre_json)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--json", default=str(ROOT / "experiments/tier2/entity_vector/summary.json"))
    a = ap.parse_args(argv)
    return {"pre": cmd_pre, "check-pre": cmd_check, "main": cmd_main}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
