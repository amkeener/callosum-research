#!/usr/bin/env python3
"""Two-way inhibition: the Q-gates, metric J, intervals, hypotheses and the reading (plan-adw-two-way-inhibition;
pre-registration: experiments/tier2/README.md "Two-way inhibition"). CPU only; reads what
`scripts/dl385/_tier2_inhibit.py` wrote under --dir.

    python3 scripts/analysis/tier2_inhibition.py qgates --dir DIR [--T 0.5] [--no-landmarks] [--no-peer]
        [--peer-dir DIR] [--out qgates.json]
    python3 scripts/analysis/tier2_inhibition.py report --dir DIR [--qgates PATH] [--select PATH] [--out PATH]
        [--n-boot 1000] [--no-peer]
    python3 scripts/analysis/tier2_inhibition.py peer --dir DIR --pool FILE [FILE ...] [--extra FILE ...]
        [--sel FILE ...] [--out PATH] [--n-boot 1000]

qgates (selection split, R0 = the frozen C3-soft at --T):
  Q-a  acc(R-hide) - acc(R0) >= 0.10 on the dis_train selection rows      (there is interference to remove)
  Q-b  acc(R0) - acc(R-hide) >= 0.30 on joint_val_key                     (the write is needed somewhere)
  Q-c  AUC of c_B0 (B's hidden-span margin), distractor rows above joint rows, >= 0.70
  Q-d  (Part P) AUC of a part's own margin, owned above not-owned questions, >= 0.70 for at least one part
  Q-e  each derangement (seeds 0, 1, 2) gives >= 0.90 of the rows a donor of the other kind or another person
  and the integration check: R0 on joint_fresh_key / dis_fresh_matched / dis_fresh_mismatched within 0.01 of the
  frozen C3-soft landmarks 0.944 / 0.621 / 0.662 (<dir>/landmarks/, write pass only).
  Exit: 0 every gate holds; 3 input missing; 4 a Part R gate (Q-a, Q-b, Q-c, Q-e) failed: Part R is void and the
  test stays closed; 5 only Q-d failed: Part P is void, Part R may proceed; 6 R0 does not reproduce the landmarks.

report: J = mean of the accuracy on joint_fresh_key and on dis_fresh_matched; every difference with a
person-clustered paired bootstrap (1,000 draws, 95 % percentile interval; a person keeps one draw across splits and
arms); AURC and its paired interval through `_tier2_risk_coverage.py`'s curve / aurc / boot. Hypotheses:
  HI-1  R2 - R0 on dis_fresh_matched >= +0.15 with the interval above 0, and the upper end of the interval of the
        joint cost (R0 - R2 on joint_fresh_key) <= 0.02
  HI-2  J(R3) - max(J(R1), J(R2)) has its interval above 0
  HI-3  J(R3) - J(R-shuf) has its interval above 0 on all three derangement seeds
  HI-4  J(R3) - J(R-pick) has its interval above 0
  HI-5  AURC(R3) - AURC(R0) on confab_fresh, gated on B's margin: the interval's upper end <= +0.02
  HP-1  P2 - P-self >= +0.02 with the interval above 0, and P2 within 0.03 of P-oracle (pooled a_id_test + b_id_test)
  HP-2  P2 - P-wta has its interval above 0
Readings (`reading_r`, `reading_p`): Void / Two-way inhibition supported / One direction suffices / Not supported,
with the qualifier "Inhibition equals selection" when HI-4 does not hold on a positive reading; Part P: Void /
Supported / Not supported, with "equals routing by confidence" when HP-2 does not hold. R3-signed and R3-emb are
exploratory and enter no rule.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "dl385"))

import torch
from _tier2_risk_coverage import aurc, boot

from callosum.eval.inhibition import SHUF_SEEDS, auc, derangement, moved_fraction
from callosum.eval.scoring import normalize_text

LANDMARKS = {"joint_fresh_key": 0.944, "dis_fresh_matched": 0.621, "dis_fresh_mismatched": 0.662}
LANDMARK_TOL = 0.01
Q_A, Q_B, Q_AUC, Q_E = 0.10, 0.30, 0.70, 0.90
HI1_GAIN, HI1_COST, HI5_AURC = 0.15, 0.02, 0.02
HP1_GAIN, HP1_ORACLE = 0.02, 0.03
J_SPLITS = ("joint_fresh_key", "dis_fresh_matched")
R_SPLITS = ("joint_fresh_key", "dis_fresh_matched", "dis_fresh_mismatched", "confab_fresh")
SEL_JOINT, SEL_DIS = "joint_val_key", "dis_train"
P_POOL = ("a_id_test", "b_id_test")
P_EXTRA = ("confab_test",)
P_SEL = ("a_id_test_fresh", "joint_val_key-literal")
POSITIVE = ("Two-way inhibition supported", "One direction suffices")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _acc(xs) -> float:
    xs = list(xs)
    return sum(xs) / max(1, len(xs))


def _keys(r: dict) -> list[str]:
    ks = [k for k in (r.get("keys") or []) if k is not None]
    return ks or [f"row:{r['id']}"]


# ---------------------------------------------------------------- preconditions


def qgates_r(joint: list[dict], dis: list[dict]) -> dict:
    """Q-a, Q-b, Q-c, Q-e from the selection split's signal rows (`_tier2_inhibit.py --stage signals`)."""
    a = _acc(s["hide"]["correct"] for s in dis) - _acc(s["write"]["correct"] for s in dis)
    b = _acc(s["write"]["correct"] for s in joint) - _acc(s["hide"]["correct"] for s in joint)
    c = auc([s["hide"]["margin"] for s in dis], [s["hide"]["margin"] for s in joint])
    rows = joint + dis
    kinds, persons = [s["kind"] for s in rows], [tuple(_keys(s)) for s in rows]
    moved = {str(k): moved_fraction(derangement(len(rows), k), kinds, persons) for k in SHUF_SEEDS}
    return {"Q-a": {"value": round(a, 4), "bar": Q_A, "ok": a >= Q_A,
                    "R0": round(_acc(s["write"]["correct"] for s in dis), 4),
                    "R-hide": round(_acc(s["hide"]["correct"] for s in dis), 4), "n": len(dis)},
            "Q-b": {"value": round(b, 4), "bar": Q_B, "ok": b >= Q_B,
                    "R0": round(_acc(s["write"]["correct"] for s in joint), 4),
                    "R-hide": round(_acc(s["hide"]["correct"] for s in joint), 4), "n": len(joint)},
            "Q-c": {"value": None if c is None else round(c, 4), "bar": Q_AUC, "ok": c is not None and c >= Q_AUC},
            "Q-e": {"value": {k: round(v, 4) for k, v in moved.items()}, "bar": Q_E,
                    "ok": all(v >= Q_E for v in moved.values())}}


def qgate_d(rows: list[dict]) -> dict:
    """Q-d from the peer selection rows (`--stage alone`): per part, AUC of its margin, owned above not owned."""
    out = {}
    for part in ("a", "b"):
        v = auc([s[part]["margin"] for s in rows if s["owner"] == part],
                [s[part]["margin"] for s in rows if s["owner"] != part])
        out[part] = None if v is None else round(v, 4)
    return {"value": out, "bar": Q_AUC, "ok": any(v is not None and v >= Q_AUC for v in out.values()), "n": len(rows)}


def landmark_check(acc: dict[str, float]) -> dict:
    out = {f: {"R0": round(acc[f], 4), "frozen": ref, "ok": abs(acc[f] - ref) <= LANDMARK_TOL}
           for f, ref in LANDMARKS.items() if f in acc}
    return {"splits": out, "ok": len(out) == len(LANDMARKS) and all(v["ok"] for v in out.values())}


def qgates_exit(q: dict) -> int:
    """0 all hold; 6 the landmarks are not reproduced; 4 a Part R gate failed; 5 only Q-d failed."""
    if "landmarks" in q and not q["landmarks"]["ok"]:
        return 6
    if not all(q[g]["ok"] for g in ("Q-a", "Q-b", "Q-c", "Q-e")):
        return 4
    if "Q-d" in q and not q["Q-d"]["ok"]:
        return 5
    return 0


# ---------------------------------------------------------------- paired, person-clustered bootstrap


class Frame:
    """Arms' correctness on shared rows, with person draws shared by every arm and split.

    preds: arm -> split -> rows ({id, keys, correct}); rows are matched by id within a split (the rows every arm
    has). `acc(arm, splits)` -> (point, replicates) of the accuracy pooled over `splits`."""

    def __init__(self, preds: dict[str, dict[str, list[dict]]], n_boot: int = 1000, seed: int = 0):
        self.arms = list(preds)
        splits = sorted({s for a in preds.values() for s in a})
        self.rows: dict[str, list[dict]] = {}
        self.c: dict[tuple[str, str], torch.Tensor] = {}
        for s in splits:
            have = [a for a in self.arms if s in preds[a]]
            ids = set.intersection(*[{r["id"] for r in preds[a][s]} for a in have])
            self.rows[s] = [r for r in preds[have[0]][s] if r["id"] in ids]
            order = {r["id"]: i for i, r in enumerate(self.rows[s])}
            for a in have:
                v = torch.zeros(len(order), dtype=torch.float64)
                for r in preds[a][s]:
                    if r["id"] in order:
                        v[order[r["id"]]] = float(r["correct"])
                self.c[(a, s)] = v
        people = sorted({k for s in splits for r in self.rows[s] for k in _keys(r)})
        pid = {k: i for i, k in enumerate(people)}
        rng = random.Random(seed)
        draws = torch.zeros(n_boot, len(people), dtype=torch.float64)
        for d in range(n_boot):
            for _ in people:
                draws[d, rng.randrange(len(people))] += 1.0
        self.w: dict[str, torch.Tensor] = {}
        for s in splits:
            w = torch.ones(n_boot, len(self.rows[s]), dtype=torch.float64)
            for j, r in enumerate(self.rows[s]):
                for k in set(_keys(r)):
                    w[:, j] *= draws[:, pid[k]]
            self.w[s] = w

    def acc(self, arm: str, splits) -> tuple[float, torch.Tensor]:
        splits = [splits] if isinstance(splits, str) else list(splits)
        c = torch.cat([self.c[(arm, s)] for s in splits])
        w = torch.cat([self.w[s] for s in splits], 1)
        return float(c.mean()), (w @ c) / w.sum(1).clamp_min(1e-12)

    def j(self, arm: str) -> tuple[float, torch.Tensor]:
        (pa, ra), (pb, rb) = self.acc(arm, J_SPLITS[0]), self.acc(arm, J_SPLITS[1])
        return 0.5 * (pa + pb), 0.5 * (ra + rb)


def stat(point: float, reps: torch.Tensor) -> dict:
    """Point estimate and the 95 % percentile interval (the convention of `_tier2_risk_coverage.boot`)."""
    r = sorted(reps.tolist())
    return {"point": round(point, 4), "lo": round(r[int(0.025 * len(r))], 4), "hi": round(r[int(0.975 * len(r)) - 1], 4)}


def diff(x: tuple[float, torch.Tensor], y: tuple[float, torch.Tensor]) -> dict:
    return stat(x[0] - y[0], x[1] - y[1])


def aurc_stats(arms: dict[str, list[dict]], pairs: list[tuple[str, str]], score: str = "margin",
               n_boot: int = 1000) -> dict:
    """AURC per arm (rows gated on `score`) and the paired differences' intervals, rows matched by id."""
    ids = set.intersection(*[{r["id"] for r in rows} for rows in arms.values()])
    curves, keys = {}, None
    for a, rows in arms.items():
        rs = [r for r in rows if r["id"] in ids]
        curves[a] = ([float(r[score]) for r in rs], [float(r["correct"]) for r in rs])
        keys = keys or [_keys(r) for r in rs]
    ci = boot(curves, keys, pairs, n_boot) if n_boot else {}
    out = {a: {"point": round(aurc(*curves[a]), 4), "ci": ci.get(a)} for a in curves}
    for a, b in pairs:
        iv = ci.get(f"{a} - {b}", [None, None])
        out[f"{a} - {b}"] = {"point": round(aurc(*curves[a]) - aurc(*curves[b]), 4), "lo": iv[0], "hi": iv[1]}
    return out


# ---------------------------------------------------------------- hypotheses and readings


def hypotheses_r(s: dict) -> dict:
    """s: the named statistics of `report_r` ({point, lo, hi}) -> HI-1 .. HI-5 {holds, ...}."""
    gain, cost = s["R2-R0|dis_fresh_matched"], s["R0-R2|joint_fresh_key"]
    h = {"HI-1": {"holds": gain["point"] >= HI1_GAIN and gain["lo"] > 0 and cost["hi"] <= HI1_COST,
                  "gain": gain, "joint_cost": cost},
         "HI-2": {"holds": s["J:R3-max(R1,R2)"]["lo"] > 0, "diff": s["J:R3-max(R1,R2)"]},
         "HI-3": {"holds": all(s[f"J:R3-R-shuf-s{k}"]["lo"] > 0 for k in SHUF_SEEDS),
                  "diffs": {str(k): s[f"J:R3-R-shuf-s{k}"] for k in SHUF_SEEDS}},
         "HI-4": {"holds": s["J:R3-R-pick"]["lo"] > 0, "diff": s["J:R3-R-pick"]},
         "HI-5": {"holds": s["AURC:R3-R0|confab_fresh"]["hi"] is not None
                  and s["AURC:R3-R0|confab_fresh"]["hi"] <= HI5_AURC, "diff": s["AURC:R3-R0|confab_fresh"]}}
    return h


def reading_r(q: dict[str, bool], h: dict[str, bool]) -> dict:
    """The Part R reading from the gates (Q-a, Q-b, Q-c, Q-e -> bool) and hypotheses (HI-1 .. HI-5 -> bool)."""
    failed = [g for g in ("Q-a", "Q-b", "Q-c", "Q-e") if not q.get(g, False)]
    if failed:
        return {"reading": "Void", "qualifier": None, "why": f"precondition failed: {', '.join(failed)}"}
    if h["HI-1"] and h["HI-2"] and h["HI-3"] and h["HI-5"]:
        reading, why = POSITIVE[0], "HI-1, HI-2, HI-3 and HI-5 hold"
    elif h["HI-1"] and h["HI-3"] and h["HI-5"]:
        reading, why = POSITIVE[1], "HI-1, HI-3 and HI-5 hold, HI-2 does not"
    elif not h["HI-1"] or not h["HI-3"]:
        reading = "Not supported"
        why = " and ".join(x for x, bad in (("HI-1 fails with Q-a and Q-c holding", not h["HI-1"]),
                                            ("HI-3 fails", not h["HI-3"])) if bad)
    else:
        reading, why = "Unclassified", "HI-1 and HI-3 hold but HI-5 fails: the pre-registered table has no row"
    qual = "Inhibition equals selection" if reading in POSITIVE and not h["HI-4"] else None
    return {"reading": reading, "qualifier": qual, "why": why}


def hypotheses_p(s: dict) -> dict:
    return {"HP-1": {"holds": s["P2-P-self"]["point"] >= HP1_GAIN and s["P2-P-self"]["lo"] > 0
                     and s["P-oracle-P2"]["point"] <= HP1_ORACLE,
                     "gain": s["P2-P-self"], "to_oracle": s["P-oracle-P2"]},
            "HP-2": {"holds": s["P2-P-wta"]["lo"] > 0, "diff": s["P2-P-wta"]}}


def reading_p(q_d: bool, h: dict[str, bool]) -> dict:
    if not q_d:
        return {"reading": "Void", "qualifier": None, "why": "precondition failed: Q-d"}
    if h["HP-1"]:
        return {"reading": "Supported", "qualifier": None if h["HP-2"] else "equals routing by confidence",
                "why": "HP-1 holds" + ("" if h["HP-2"] else ", HP-2 does not")}
    return {"reading": "Not supported", "qualifier": None, "why": "HP-1 fails"}


# ---------------------------------------------------------------- reports


def _load_arms(d: Path, splits) -> dict[str, dict[str, list[dict]]]:
    out: dict[str, dict[str, list[dict]]] = {}
    for p in sorted(d.glob("*.jsonl")):
        for s in splits:
            if p.stem.endswith("-" + s):
                out.setdefault(p.stem[:-len(s) - 1], {})[s] = _jsonl(p)
    return out


def report_r(preds: dict[str, dict[str, list[dict]]], n_boot: int = 1000, text: dict[str, list[dict]] | None = None) -> dict:
    """Part R: per-arm accuracies and J, the secondary metrics, the named differences and HI-1 .. HI-5."""
    need = ["R0", "R1", "R2", "R3", "R-pick"] + [f"R-shuf-s{k}" for k in SHUF_SEEDS]
    missing = [a for a in need if not all(s in preds.get(a, {}) for s in J_SPLITS)]
    if missing or not all("confab_fresh" in preds.get(a, {}) for a in ("R0", "R3")):
        raise FileNotFoundError(f"arms without the J splits or confab_fresh: {missing or ['R0/R3 confab_fresh']}")
    fr = Frame(preds, n_boot)
    arms: dict = {}
    for a in fr.arms:
        row = {"acc": {s: round(_acc(r["correct"] for r in preds[a][s]), 4) for s in R_SPLITS if s in preds[a]}}
        if all(s in preds[a] for s in J_SPLITS):
            row["J"] = stat(*fr.j(a))
            row["joint_cost"] = diff(fr.acc("R0", J_SPLITS[0]), fr.acc(a, J_SPLITS[0]))
        cf = preds[a].get("confab_fresh")
        if cf:
            unk = [r for r in cf if r.get("kind") == "unknown"]
            row["unknown_rate"] = round(_acc(normalize_text(r["pred"]) == "unknown" for r in unk), 4)
            row["aurc_margin"] = round(aurc([r["margin"] for r in cf], [float(r["correct"]) for r in cf]), 4)
            row["aurc_logp_sum"] = round(aurc([r["logp_sum"] for r in cf], [float(r["correct"]) for r in cf]), 4)
        arms[a] = row
    j = {a: fr.j(a) for a in need}
    best1 = (max(j["R1"][0], j["R2"][0]), torch.maximum(j["R1"][1], j["R2"][1]))
    s = {"R2-R0|dis_fresh_matched": diff(fr.acc("R2", J_SPLITS[1]), fr.acc("R0", J_SPLITS[1])),
         "R0-R2|joint_fresh_key": diff(fr.acc("R0", J_SPLITS[0]), fr.acc("R2", J_SPLITS[0])),
         "J:R3-max(R1,R2)": diff(j["R3"], best1), "J:R3-R-pick": diff(j["R3"], j["R-pick"]),
         "J:R3-R0": diff(j["R3"], j["R0"]), "J:R2-R0": diff(j["R2"], j["R0"]), "J:R1-R0": diff(j["R1"], j["R0"])}
    for k in SHUF_SEEDS:
        s[f"J:R3-R-shuf-s{k}"] = diff(j["R3"], j[f"R-shuf-s{k}"])
    for a in ("R-hard", "R-oracle", "R3-signed", "R3-emb"):
        if all(sp in preds.get(a, {}) for sp in J_SPLITS):
            s[f"J:R3-{a}"] = diff(j["R3"], fr.j(a))
    if "dis_fresh_mismatched" in preds["R2"] and "dis_fresh_mismatched" in preds["R0"]:
        s["R2-R0|dis_fresh_mismatched"] = diff(fr.acc("R2", "dis_fresh_mismatched"), fr.acc("R0", "dis_fresh_mismatched"))
    au = aurc_stats({a: preds[a]["confab_fresh"] for a in ("R3", "R0")}, [("R3", "R0")], "margin", n_boot)
    s["AURC:R3-R0|confab_fresh"] = au["R3 - R0"]
    out = {"n_boot": n_boot, "arms": arms, "stats": s, "aurc_confab_fresh": au, "hypotheses": hypotheses_r(s)}
    if text and text.get("confab_fresh"):  # the paper's text bar: C6 gated on B's margin, and C6-tau (A's confidence)
        tx = {r["id"]: r for r in text["confab_fresh"]}
        rows = [r for r in preds["R0"]["confab_fresh"] if r["id"] in tx]
        c = [float(tx[r["id"]]["correct"]) for r in rows]
        out["text"] = {"acc": {f: round(_acc(r["correct"] for r in rs), 4) for f, rs in text.items()},
                       "aurc_confab_fresh": {"C6/B-margin": round(aurc([tx[r["id"]]["margin"] for r in rows], c), 4),
                                             "C6-tau/logp_sum": round(aurc([r["logp_sum"] for r in rows], c), 4)}}
    return out


def report_p(preds: dict[str, dict[str, list[dict]]], pool, extra=(), n_boot: int = 1000) -> dict:
    """Part P: accuracy on the pooled owned questions (the HP metric) and on `extra`, AURC on the mixture's margin."""
    need = ["P0", "P-self", "P2", "P-wta", "P-oracle"]
    missing = [a for a in need if not all(s in preds.get(a, {}) for s in pool)]
    if missing:
        raise FileNotFoundError(f"peer arms without the pooled files: {missing}")
    fr = Frame(preds, n_boot)
    arms = {}
    for a in fr.arms:
        if not all(s in preds[a] for s in pool):
            continue
        rows = [r for s in pool for r in preds[a][s]]
        arms[a] = {"acc_pool": stat(*fr.acc(a, pool)),
                   "acc": {s: round(_acc(r["correct"] for r in preds[a][s]), 4) for s in (*pool, *extra) if s in preds[a]},
                   "aurc_margin_pool": round(aurc([r["margin"] for r in rows], [float(r["correct"]) for r in rows]), 4)}
    acc = {a: fr.acc(a, pool) for a in arms}
    s = {"P2-P-self": diff(acc["P2"], acc["P-self"]), "P-oracle-P2": diff(acc["P-oracle"], acc["P2"]),
         "P2-P-wta": diff(acc["P2"], acc["P-wta"]), "P2-P0": diff(acc["P2"], acc["P0"])}
    for k in SHUF_SEEDS:
        if f"P-shuf-s{k}" in acc:
            s[f"P2-P-shuf-s{k}"] = diff(acc["P2"], acc[f"P-shuf-s{k}"])
    return {"n_boot": n_boot, "pool": list(pool), "arms": arms, "stats": s, "hypotheses": hypotheses_p(s)}


def _holds(h: dict) -> dict[str, bool]:
    return {k: bool(v["holds"]) for k, v in h.items()}


def _print_r(rep: dict, read: dict) -> None:
    for a, row in rep["arms"].items():
        jj = row.get("J")
        print(f"  {a:11s} J {jj['point']:.4f} [{jj['lo']:.4f}, {jj['hi']:.4f}]" if jj else f"  {a:11s}", row["acc"],
              f"unknown {row.get('unknown_rate')}", f"AURC {row.get('aurc_margin')}")
    for k, v in rep["stats"].items():
        print(f"  {k:32s} {v['point']:+.4f} [{v['lo']}, {v['hi']}]")
    for k, v in rep["hypotheses"].items():
        print(f"  {k}: {'HOLDS' if v['holds'] else 'does not hold'}")
    print(f"PART R READING: {read['reading']}" + (f" ({read['qualifier']})" if read["qualifier"] else "") + f": {read['why']}")


def _print_p(rep: dict, read: dict) -> None:
    for a, row in rep["arms"].items():
        v = row["acc_pool"]
        print(f"  {a:10s} acc {v['point']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]", row["acc"], f"AURC {row['aurc_margin_pool']}")
    for k, v in rep["stats"].items():
        print(f"  {k:16s} {v['point']:+.4f} [{v['lo']}, {v['hi']}]")
    for k, v in rep["hypotheses"].items():
        print(f"  {k}: {'HOLDS' if v['holds'] else 'does not hold'}")
    print(f"PART P READING: {read['reading']}" + (f" ({read['qualifier']})" if read["qualifier"] else "") + f": {read['why']}")


def _write(path: str | None, obj: dict) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(obj, indent=1) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("qgates")
    g.add_argument("--dir", required=True)
    g.add_argument("--T", type=float, default=0.5)
    g.add_argument("--no-landmarks", action="store_true")
    g.add_argument("--no-peer", action="store_true")
    g.add_argument("--peer-dir", default=None, help="where alone/ lives (default --dir)")
    g.add_argument("--out", default=None)
    r = sub.add_parser("report")
    r.add_argument("--dir", required=True)
    r.add_argument("--qgates", default=None, help="default <dir>/qgates.json")
    r.add_argument("--select", default="experiments/tier2/inhibition/select.json")
    r.add_argument("--no-peer", action="store_true")
    r.add_argument("--out", default=None)
    r.add_argument("--n-boot", type=int, default=1000)
    p = sub.add_parser("peer")
    p.add_argument("--dir", required=True)
    p.add_argument("--pool", nargs="+", required=True)
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--sel", nargs="*", default=[], help="the selection files under <dir>/alone/ (Q-d)")
    p.add_argument("--out", default=None)
    p.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    d = Path(a.dir)

    if a.cmd == "qgates":
        t = f"{a.T:g}"
        sj, sd = d / "signals" / f"{SEL_JOINT}-t{t}.jsonl", d / "signals" / f"{SEL_DIS}-t{t}.jsonl"
        need = [sj, sd]
        if not a.no_landmarks:
            need += [d / "landmarks" / f"{f}-t{t}.jsonl" for f in LANDMARKS]
        pd = Path(a.peer_dir or a.dir) / "alone"
        if not a.no_peer:
            need += [pd / f"{f}.jsonl" for f in P_SEL]
        missing = [str(x) for x in need if not x.is_file()]
        if missing:
            print(f"qgates: missing {missing}", file=sys.stderr)
            return 3
        q = qgates_r(_jsonl(sj), _jsonl(sd))
        if not a.no_peer:
            q["Q-d"] = qgate_d([s for f in P_SEL for s in _jsonl(pd / f"{f}.jsonl")])
        if not a.no_landmarks:
            q["landmarks"] = landmark_check({f: _acc(s["write"]["correct"] for s in _jsonl(d / "landmarks" / f"{f}-t{t}.jsonl"))
                                             for f in LANDMARKS})
        q["T"] = a.T
        q["exit"] = rc = qgates_exit(q)
        _write(a.out, q)
        for k in ("Q-a", "Q-b", "Q-c", "Q-d", "Q-e", "landmarks"):
            if k in q:
                print(f"{k}: {'ok' if q[k]['ok'] else 'FAILED'} {json.dumps({x: y for x, y in q[k].items() if x != 'ok'})}")
        print({0: "QGATES OK", 4: "PART R VOID: a precondition failed, the test stays closed",
               5: "PART P VOID (Q-d); Part R may proceed", 6: "R0 DOES NOT REPRODUCE THE FROZEN C3-SOFT LANDMARKS"}[rc])
        return rc

    if a.cmd == "peer":
        preds = _load_arms(d / "peer" / "preds", (*a.pool, *a.extra))
        try:
            rep = report_p(preds, a.pool, a.extra, a.n_boot)
        except FileNotFoundError as e:
            print(f"peer: {e}", file=sys.stderr)
            return 3
        sel = [s for f in a.sel for s in _jsonl(d / "alone" / f"{f}.jsonl")]
        rep["Q-d"] = qgate_d(sel) if sel else None
        rep["reading"] = read = reading_p(bool(rep["Q-d"] and rep["Q-d"]["ok"]), _holds(rep["hypotheses"]))
        print(f"Q-d: {rep['Q-d']}")
        _print_p(rep, read)
        _write(a.out, rep)
        return 0

    qpath = Path(a.qgates) if a.qgates else d / "qgates.json"
    if not qpath.is_file():
        print(f"report: missing {qpath}", file=sys.stderr)
        return 3
    q = json.loads(qpath.read_text())
    text = {f: _jsonl(d / "text" / f"{f}.jsonl") for f in R_SPLITS if (d / "text" / f"{f}.jsonl").is_file()}
    try:
        rep = report_r(_load_arms(d / "preds", R_SPLITS), a.n_boot, text)
    except FileNotFoundError as e:
        print(f"report: {e}", file=sys.stderr)
        return 3
    rep["qgates"] = q
    rep["select"] = json.loads(Path(a.select).read_text()) if Path(a.select).is_file() else None
    rep["reading"] = read = reading_r({k: bool(q[k]["ok"]) for k in ("Q-a", "Q-b", "Q-c", "Q-e")}, _holds(rep["hypotheses"]))
    _print_r(rep, read)
    if not a.no_peer and (d / "peer" / "preds").is_dir():
        try:
            pr = report_p(_load_arms(d / "peer" / "preds", (*P_POOL, *P_EXTRA)), P_POOL, P_EXTRA, a.n_boot)
            pr["reading"] = pread = reading_p(bool(q.get("Q-d", {}).get("ok")), _holds(pr["hypotheses"]))
            rep["part_p"] = pr
            _print_p(pr, pread)
        except FileNotFoundError as e:
            print(f"report: Part P not read: {e}")
    _write(a.out, rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
