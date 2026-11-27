"""Aggregate C2C evaluator summaries into experiments/c2c/results.jsonl with Table 4 deltas.

  python collect_results.py --approach A experiments/c2c/raw/A-* [--check] [--results PATH]

Each raw dir holds meta.json (written by eval_released.sh) and one *_summary.json from
unified_evaluator.py. One results row per job; a "gap" row per (approach, tag, seed)
once all four benchmarks exist for rosetta and a two_stage reference is available; and
when several seeds exist for one approach, a "gap-agg" row with the mean and range.

Every delta is computed within our own runs (receiver / sharer / two_stage measured here,
approach A rows serve as the reference for C and B). Table 4 values are carried along as
`table4` / `delta_vs_table4` for information only; the paper's baselines are not the
reference because a 1-2 pt baseline offset is half the effect size we are looking for.

Each accuracy carries a binomial standard error `se_pp` = 100*sqrt(p(1-p)/n). A delta
between two modes gets `se_delta` = sqrt(se1^2 + se2^2) (unpaired, conservative) and
`resolvable` = |delta| > 2*se_delta. openbookqa (500 items, se ~2.2 pp) cannot resolve a
gain under ~4 pts in one run; mmlu-redux and ai2-arc (se ~1 pp) can show a 3-pt effect.

Capacity controls (approaches S self-fusion, N shuffled sharer, E eval-time shuffle, L matched
LoRA, T self-two-stage) get a "control" row per (approach, tag, seed) once all four benchmarks
exist: accuracy per benchmark, gain over our receiver, delta vs the 10 % fuser (approach C,
seed mean), delta vs the released fuser (A rosetta), and the pre-registered flag
`within_2pt_of_C` on the two resolvable benchmarks. T also reports delta vs A two_stage, E the
drop vs the same checkpoint evaluated unshuffled. "control-agg" rows give seed mean and range.

--check exits 4 if the approach's acceptance thresholds fail (see check()); for control
approaches it only requires a complete control row.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

DATASETS = ["mmlu-redux", "openbookqa", "ai2-arc", "ceval"]
# Paper Table 4, Qwen3-0.6B receiver + Qwen2.5-0.5B-Instruct sharer (percent).
TABLE4: Dict[str, Dict[str, float]] = {
    "receiver": {"mmlu-redux": 35.53, "openbookqa": 39.20, "ai2-arc": 41.04, "ceval": 32.04},
    "sharer": {"mmlu-redux": 38.42, "openbookqa": 45.60, "ai2-arc": 42.09, "ceval": 40.21},
    "two_stage": {"mmlu-redux": 41.03, "openbookqa": 44.00, "ai2-arc": 49.48, "ceval": 35.88},
    "rosetta": {"mmlu-redux": 42.92, "openbookqa": 52.60, "ai2-arc": 54.52, "ceval": 41.77},
}
TABLE4_GAP = 5.35
GAP_RANGE = (3.3, 7.4)
PER_CELL_TOL = 2.0  # receiver/sharer drift from Table 4 beyond this is reported as a warning only
BASELINES = ("receiver", "sharer", "two_stage")
CONTROL_MODE = {"S": "rosetta", "N": "rosetta", "E": "rosetta", "L": "receiver", "T": "two_stage"}
RESOLVABLE = ("mmlu-redux", "ai2-arc")
# ceval is reported, not used (two_stage on its 12k items costs more than all other evals;
# the ceval two_stage jobs were stopped 2026-10-19). Rows close once these three exist.
REQUIRED = ("mmlu-redux", "openbookqa", "ai2-arc")
CONTROL_TOL = 2.0


def _complete(cells: Dict[str, Any]) -> bool:
    return all(d in cells for d in REQUIRED)


def _ds(*dicts: Dict[str, Any]) -> List[str]:
    """Datasets present in every dict, in DATASETS order."""
    return [d for d in DATASETS if all(d in x for x in dicts)]


def se_pp(acc_pct: float, n: Optional[int]) -> Optional[float]:
    """Binomial standard error of an accuracy, in percentage points."""
    if not n:
        return None
    p = acc_pct / 100.0
    return round(100.0 * math.sqrt(max(p * (1 - p), 0.0) / n), 2)


def _n_items(summ: Dict[str, Any]) -> Optional[int]:
    subs = summ.get("length_statistics", {}).get("subjects", {})
    n = sum(int(v.get("total_samples", 0)) for v in subs.values() if isinstance(v, dict))
    return n or None


def read_job(d: Path) -> Optional[Dict[str, Any]]:
    meta_p = d / "meta.json"
    sums = sorted(d.glob("*_summary.json"))
    if not meta_p.exists() or not sums:
        return None
    meta = json.loads(meta_p.read_text())
    summ = json.loads(sums[-1].read_text())
    acc = float(summ["overall_accuracy"]) * 100.0
    n_items = _n_items(summ)
    mode, ds = meta["mode"], meta["dataset"]
    t4 = TABLE4.get(mode, {}).get(ds)
    return {
        "date": date.today().isoformat(),
        "approach": meta.get("approach", "A"),
        "mode": mode,
        "dataset": ds,
        "tag": meta.get("tag", ""),
        "answer_method": meta.get("answer_method"),
        "include_response": meta.get("include_response", False),
        "limit": meta.get("limit"),
        "seed": meta.get("seed"),
        "acc": round(acc, 2),
        "n_items": n_items,
        "se_pp": se_pp(acc, n_items),
        "table4": t4,
        "delta_vs_table4": round(acc - t4, 2) if t4 is not None else None,
        "checkpoint": meta.get("checkpoint"),
        "receiver": meta.get("receiver"),
        "sharer": meta.get("sharer"),
        "source_shuffle": meta.get("source_shuffle", "none"),
        "config_path": meta.get("config_path"),
        "summary_file": str(sums[-1]),
        "gpu_hours": round(meta.get("elapsed_s", 0) / 3600.0, 3),
    }


def _sel(rows: List[Dict[str, Any]], mode: str, tag: str, seed: Any) -> Dict[str, float]:
    return {r["dataset"]: r["acc"] for r in rows if r["mode"] == mode and r["tag"] == tag and r["seed"] == seed}


def _avg(sel: Dict[str, float], ds: List[str]) -> Optional[float]:
    if not ds or not all(d in sel for d in ds):
        return None
    return sum(sel[d] for d in ds) / len(ds)


def _base_tag(tag: str) -> str:
    """Strip the seed suffix: 's42' -> '', 'inclresp-s42' -> 'inclresp'."""
    return re.sub(r"(^|-)s\d+$", "", tag or "")


def baseline_cells(rows: List[Dict[str, Any]], ref_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """{mode: {dataset: row}} for receiver/sharer/two_stage, own untagged rows first, then the
    approach-A reference rows (so C and B are judged against baselines measured here)."""
    cells: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in BASELINES}
    for src in (ref_rows, rows):
        for r in src:
            if r["mode"] in BASELINES and (r.get("tag") or "") == "" and r.get("approach", "A") == "A" \
                    and r.get("source_shuffle", "none") == "none":
                cells[r["mode"]][r["dataset"]] = r
    return cells


def add_own_deltas(rows: List[Dict[str, Any]], cells: Dict[str, Dict[str, Dict[str, Any]]]) -> None:
    """Attach own-run deltas (vs receiver, vs two_stage) with unpaired SE and resolvability."""
    for r in rows:
        if r["mode"] not in ("rosetta", "two_stage", "sharer"):
            continue
        for ref_mode, key in (("receiver", "receiver"), ("two_stage", "two_stage")):
            if r["mode"] == ref_mode or (ref_mode == "two_stage" and r["mode"] != "rosetta"):
                continue
            ref = cells.get(ref_mode, {}).get(r["dataset"])
            if ref is None:
                continue
            d = round(r["acc"] - ref["acc"], 2)
            se_d = None
            if r.get("se_pp") is not None and ref.get("se_pp") is not None:
                se_d = round(math.sqrt(r["se_pp"] ** 2 + ref["se_pp"] ** 2), 2)
            r[f"delta_vs_{key}"] = d
            r[f"se_delta_vs_{key}"] = se_d
            r[f"resolvable_vs_{key}"] = (abs(d) > 2 * se_d) if se_d else None


def gap_rows(rows: List[Dict[str, Any]], approach: str, t2t_ref: Optional[float],
             cells: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    cells = cells or {}
    keys = sorted({(r["tag"], r["seed"]) for r in rows if r["mode"] == "rosetta"}, key=str)
    for tag, seed in keys:
        ros_sel = _sel(rows, "rosetta", tag, seed)
        if not _complete(ros_sel):
            continue
        t2t_sel = _sel(rows, "two_stage", tag, seed)
        if not _complete(t2t_sel):
            t2t_sel = _sel(rows, "two_stage", "", None)
        if _complete(t2t_sel):
            ds = _ds(ros_sel, t2t_sel)
            t2t = _avg(t2t_sel, ds)
        else:
            ds = _ds(ros_sel)
            t2t = t2t_ref
        c2c = _avg(ros_sel, ds)
        if c2c is None or t2t is None:
            continue
        g: Dict[str, Any] = {
            "date": date.today().isoformat(), "approach": approach, "mode": "gap", "tag": tag, "seed": seed,
            "datasets": ds, "c2c_avg": round(c2c, 2), "t2t_avg": round(t2t, 2), "gap": round(c2c - t2t, 2),
            "table4_gap": TABLE4_GAP, "gpu_hours": round(sum(r["gpu_hours"] for r in rows), 3),
        }
        # per-dataset gain over our own receiver, the headroom (sharer - receiver), and whether
        # the gains order like the headroom (pre-registered expectation: ceval > openbookqa >
        # mmlu-redux > ai2-arc for this pair).
        ros = {r["dataset"]: r for r in rows if r["mode"] == "rosetta" and r["tag"] == tag and r["seed"] == seed}
        rec, sha = cells.get("receiver", {}), cells.get("sharer", {})
        if _complete(rec):
            dr = _ds(ros, rec)
            g["gain_vs_receiver"] = {d: round(ros[d]["acc"] - rec[d]["acc"], 2) for d in dr}
            g["gain_resolvable"] = {d: ros[d].get("resolvable_vs_receiver") for d in dr}
            if _complete(sha):
                dh = _ds(ros, rec, sha)
                g["headroom"] = {d: round(sha[d]["acc"] - rec[d]["acc"], 2) for d in dh}
                # Communication alone cannot lift the receiver past the sharer by more than the
                # two models' complementary errors allow; gain in excess of the headroom is a
                # per-benchmark estimate of the capacity / fine-tuning component.
                g["rosetta_minus_sharer"] = {d: round(ros[d]["acc"] - sha[d]["acc"], 2) for d in dh}
                g["excess_over_headroom"] = {d: round(g["gain_vs_receiver"][d] - g["headroom"][d], 2) for d in dh}
                g["excess_over_headroom_avg"] = round(statistics.mean(g["excess_over_headroom"].values()), 2)
                by_head = sorted(dh, key=lambda d: -g["headroom"][d])
                by_gain = sorted(dh, key=lambda d: -g["gain_vs_receiver"][d])
                g["headroom_order"] = by_head
                g["gain_order"] = by_gain
                g["largest_gain_matches_largest_headroom"] = by_head[0] == by_gain[0]
        out.append(g)
    # mean and range over seeds for the primary (untagged-or-seed-only) gap rows
    by_tag: Dict[str, List[Dict[str, Any]]] = {}
    for g in out:
        by_tag.setdefault(_base_tag(g["tag"]), []).append(g)
    for tag, gs in by_tag.items():
        if len(gs) >= 2:
            gaps = [g["gap"] for g in gs]
            out.append({
                "date": date.today().isoformat(), "approach": approach, "mode": "gap-agg", "tag": tag,
                "seeds": [g["seed"] for g in gs], "n_seeds": len(gs),
                "gap_mean": round(statistics.mean(gaps), 2), "gap_min": min(gaps), "gap_max": max(gaps),
                "c2c_avg_mean": round(statistics.mean(g["c2c_avg"] for g in gs), 2),
            })
    return out


def _cells_by_dataset(rows: List[Dict[str, Any]], approach: str, mode: str, tag: str = "", seed: Any = None,
                      shuffle: str = "none") -> Dict[str, Dict[str, Any]]:
    return {r["dataset"]: r for r in rows if r.get("approach") == approach and r.get("mode") == mode
            and (r.get("tag") or "") == tag and r.get("seed") == seed and r.get("source_shuffle", "none") == shuffle}


def c_reference(existing: List[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    """Seed-mean accuracy per dataset of the 10 % fuser (approach C, rosetta, untagged-or-seed tag)."""
    per: Dict[str, List[float]] = {d: [] for d in DATASETS}
    for r in existing:
        if r.get("approach") == "C" and r.get("mode") == "rosetta" and _base_tag(r.get("tag", "")) == "" \
                and r.get("source_shuffle", "none") == "none" and r.get("dataset") in per:
            per[r["dataset"]].append(r["acc"])
    if not all(per[d] for d in REQUIRED):
        return None
    return {d: round(statistics.mean(per[d]), 2) for d in DATASETS if per[d]}


def control_rows(rows: List[Dict[str, Any]], approach: str, existing: List[Dict[str, Any]],
                 cells: Dict[str, Dict[str, Dict[str, Any]]]) -> List[Dict[str, Any]]:
    mode = CONTROL_MODE[approach]
    out: List[Dict[str, Any]] = []
    rec = cells.get("receiver", {})
    a_ros = _cells_by_dataset(existing, "A", "rosetta")
    a_t2t = _cells_by_dataset(existing, "A", "two_stage")
    c_ref = c_reference(existing)
    keys = sorted({(r["tag"], r["seed"]) for r in rows if r["mode"] == mode}, key=str)
    for tag, seed in keys:
        sel = {r["dataset"]: r for r in rows if r["mode"] == mode and r["tag"] == tag and r["seed"] == seed}
        if not _complete(sel):
            continue
        ds = _ds(sel)
        acc = {d: sel[d]["acc"] for d in ds}
        g: Dict[str, Any] = {
            "date": date.today().isoformat(), "approach": approach, "mode": "control", "tag": _base_tag(tag),
            "run_tag": tag, "seed": seed, "measured_mode": mode, "datasets": ds, "acc": acc,
            "acc_avg": round(statistics.mean(acc.values()), 2),
            "checkpoint": sel[ds[0]].get("checkpoint"), "receiver": sel[ds[0]].get("receiver"),
            "sharer": sel[ds[0]].get("sharer"), "source_shuffle": sel[ds[0]].get("source_shuffle", "none"),
            "gpu_hours": round(sum(sel[d]["gpu_hours"] for d in ds), 3),
        }
        if _complete(rec):
            g["gain_vs_receiver"] = {d: round(acc[d] - rec[d]["acc"], 2) for d in _ds(sel, rec)}
        if _complete(a_ros):
            g["delta_vs_A_rosetta"] = {d: round(acc[d] - a_ros[d]["acc"], 2) for d in _ds(sel, a_ros)}
        if c_ref is not None:
            g["delta_vs_C"] = {d: round(acc[d] - c_ref[d], 2) for d in _ds(sel, c_ref)}
            g["within_2pt_of_C"] = {d: abs(g["delta_vs_C"][d]) <= CONTROL_TOL for d in RESOLVABLE}
        else:
            g["delta_vs_C"] = None
            g["within_2pt_of_C"] = None
        if approach == "T" and _complete(a_t2t):
            g["delta_vs_A_two_stage"] = {d: round(acc[d] - a_t2t[d]["acc"], 2) for d in _ds(sel, a_t2t)}
        if approach == "E":
            ck = g["checkpoint"]
            un = {r["dataset"]: r for r in existing + rows
                  if r.get("mode") == "rosetta" and r.get("checkpoint") == ck and r.get("source_shuffle", "none") == "none"}
            if ck and _complete(un):
                du = _ds(sel, un)
                g["unshuffled_acc"] = {d: un[d]["acc"] for d in du}
                g["drop_vs_unshuffled"] = {d: round(un[d]["acc"] - acc[d], 2) for d in du}
                if _complete(rec):
                    dg = _ds(sel, un, rec)
                    gain = {d: un[d]["acc"] - rec[d]["acc"] for d in dg}
                    g["drop_fraction_of_gain"] = {d: (round(g["drop_vs_unshuffled"][d] / gain[d], 2) if abs(gain[d]) > 1e-9 else None)
                                                  for d in dg}
        out.append(g)
    # seed aggregation also picks up control rows of this approach collected in an earlier call
    emitted = {(g["tag"], g["seed"]) for g in out}
    prior = [e for e in existing if e.get("approach") == approach and e.get("mode") == "control"
             and (e.get("tag", ""), e.get("seed")) not in emitted]
    by_tag: Dict[str, List[Dict[str, Any]]] = {}
    for g in out + prior:
        by_tag.setdefault(g["tag"], []).append(g)
    for tag, gs in by_tag.items():
        if len(gs) < 2:
            continue
        gs = sorted(gs, key=lambda g: str(g["seed"]))
        da = _ds(*[g["acc"] for g in gs])
        agg: Dict[str, Any] = {
            "date": date.today().isoformat(), "approach": approach, "mode": "control-agg", "tag": tag,
            "seeds": [g["seed"] for g in gs], "n_seeds": len(gs), "datasets": da,
            "acc_mean": {d: round(statistics.mean(g["acc"][d] for g in gs), 2) for d in da},
            "acc_min": {d: min(g["acc"][d] for g in gs) for d in da},
            "acc_max": {d: max(g["acc"][d] for g in gs) for d in da},
        }
        if all("gain_vs_receiver" in g for g in gs):
            agg["gain_vs_receiver_mean"] = {d: round(statistics.mean(g["gain_vs_receiver"][d] for g in gs), 2)
                                            for d in _ds(*[g["gain_vs_receiver"] for g in gs])}
        if c_ref is not None:
            agg["delta_vs_C_mean"] = {d: round(agg["acc_mean"][d] - c_ref[d], 2) for d in _ds(agg["acc_mean"], c_ref)}
            agg["within_2pt_of_C"] = {d: abs(agg["delta_vs_C_mean"][d]) <= CONTROL_TOL for d in RESOLVABLE}
        out.append(agg)
    return out


def warnings(rows: List[Dict[str, Any]]) -> List[str]:
    """Non-fatal notes: baseline drift from Table 4 and unresolvable per-dataset deltas."""
    out: List[str] = []
    for r in rows:
        if r["mode"] in ("receiver", "sharer") and r.get("delta_vs_table4") is not None \
                and abs(r["delta_vs_table4"]) > PER_CELL_TOL:
            out.append(f"{r['mode']}/{r['dataset']} drifts from Table 4 by {r['delta_vs_table4']:+.2f} (own run is the reference)")
        if r["mode"] == "rosetta" and r.get("resolvable_vs_receiver") is False:
            out.append(f"rosetta/{r['dataset']} gain {r['delta_vs_receiver']:+.2f} < 2*SE {r['se_delta_vs_receiver']:.2f}: not resolvable in one run")
    return out


def check(approach: str, rows: List[Dict[str, Any]], gaps: List[Dict[str, Any]], ref_c2c_avg: Optional[float]) -> List[str]:
    """Return a list of threshold failures (empty = pass). All deltas are within our own runs."""
    fails: List[str] = []
    if approach in CONTROL_MODE:
        if not [x for x in gaps if x["mode"] == "control"]:
            fails.append(f"no complete control row for {approach} (need {CONTROL_MODE[approach]} on mmlu-redux, openbookqa and ai2-arc; ceval optional)")
        return fails
    if approach == "A":
        g = [x for x in gaps if x["mode"] == "gap" and x["tag"] == ""]
        if not g:
            fails.append("no gap row (need rosetta + two_stage on mmlu-redux, openbookqa and ai2-arc; ceval optional)")
        elif not (GAP_RANGE[0] <= g[0]["gap"] <= GAP_RANGE[1]):
            fails.append(f"gap {g[0]['gap']:.2f} outside {GAP_RANGE}")
    elif approach == "C":
        agg = [x for x in gaps if x["mode"] == "gap-agg"]
        single = [x for x in gaps if x["mode"] == "gap"]
        if agg:
            if agg[0]["gap_mean"] <= 0:
                fails.append(f"seed-mean gap {agg[0]['gap_mean']:.2f} not > 0")
        elif single:
            if single[0]["gap"] <= 0:
                fails.append(f"gap {single[0]['gap']:.2f} not > 0 (single seed)")
        else:
            fails.append("no gap row for C")
    elif approach == "B":
        g = [x for x in gaps if x["mode"] == "gap"]
        if not g:
            fails.append("no gap row for B")
        else:
            if not (GAP_RANGE[0] <= g[0]["gap"] <= GAP_RANGE[1]):
                fails.append(f"gap {g[0]['gap']:.2f} outside {GAP_RANGE}")
            if ref_c2c_avg is not None and abs(g[0]["c2c_avg"] - ref_c2c_avg) > PER_CELL_TOL:
                fails.append(f"C2C avg {g[0]['c2c_avg']:.2f} vs A {ref_c2c_avg:.2f} differs by more than {PER_CELL_TOL}")
    return fails


def load_existing(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _control_report(approach: str, gaps: List[Dict[str, Any]], recipe: str) -> str:
    aggs = [x for x in gaps if x["mode"] == "control-agg"]
    singles = [x for x in gaps if x["mode"] == "control"]
    parts: List[str] = []
    if aggs:
        for a in aggs:
            label = f"{approach}{'/' + a['tag'] if a['tag'] else ''}"
            for d in RESOLVABLE:
                gm = a.get("gain_vs_receiver_mean", {}).get(d)
                core = f"{label}-minus-receiver {d} {gm:+.2f}" if gm is not None else f"{label} {d} {a['acc_mean'][d]:.2f}"
                core += f" range [{a['acc_min'][d]:.2f}, {a['acc_max'][d]:.2f}] over seeds {a['seeds']}"
                if a.get("delta_vs_C_mean"):
                    core += f" vs C {a['delta_vs_C_mean'][d]:+.2f} (within 2 pt: {'yes' if a['within_2pt_of_C'][d] else 'no'})"
                parts.append(core)
    elif singles:
        for s in singles:
            label = f"{approach}{'/' + s['tag'] if s['tag'] else ''}"
            for d in RESOLVABLE:
                gm = s.get("gain_vs_receiver", {}).get(d)
                core = f"{label}-minus-receiver {d} {gm:+.2f}" if gm is not None else f"{label} {d} {s['acc'][d]:.2f}"
                core += f" (seed {s['seed']}, single run)"
                if s.get("delta_vs_C"):
                    core += f" vs C {s['delta_vs_C'][d]:+.2f} (within 2 pt: {'yes' if s['within_2pt_of_C'][d] else 'no'})"
                if s.get("drop_vs_unshuffled"):
                    core += f" drop vs unshuffled {s['drop_vs_unshuffled'][d]:+.2f}"
                if s.get("delta_vs_A_two_stage"):
                    core += f" vs sharer-T2T {s['delta_vs_A_two_stage'][d]:+.2f}"
                parts.append(core)
    else:
        parts.append("no complete control row yet")
    return f"[{approach}] " + "; ".join(parts) + f" — {recipe}"


def report_line(approach: str, gaps: List[Dict[str, Any]], recipe: str) -> str:
    if approach in CONTROL_MODE:
        return _control_report(approach, gaps, recipe)
    g = [x for x in gaps if x["mode"] == "gap"]
    agg = [x for x in gaps if x["mode"] == "gap-agg"]
    if agg:
        a = agg[0]
        core = f"C2C-minus-T2T avg {a['gap_mean']:.2f} range [{a['gap_min']:.2f}, {a['gap_max']:.2f}] over seeds {a['seeds']}"
    elif g:
        core = f"C2C-minus-T2T avg {g[0]['gap']:.2f} (C2C {g[0]['c2c_avg']:.2f}, T2T {g[0]['t2t_avg']:.2f}; paper {TABLE4_GAP})"
    else:
        core = "no complete gap yet"
    return f"[{approach}] {core} — {recipe}"


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--approach", required=True, choices=["A", "C", "B", *CONTROL_MODE])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--results", default=str(Path(__file__).with_name("results.jsonl")))
    ap.add_argument("--recipe", default="experiments/c2c/recipes/C2C_0.6+0.5_fp16_full.json")
    ap.add_argument("--c2c-commit", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)

    commit = a.c2c_commit
    if commit is None:
        try:
            txt = Path(__file__).with_name("setup_venv.sh").read_text()
            commit = next(line.split('"')[1] for line in txt.splitlines() if line.startswith("C2C_COMMIT="))
        except (StopIteration, FileNotFoundError, IndexError):
            commit = None
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False).stdout.strip() or None
    except OSError:
        head = None

    rows: List[Dict[str, Any]] = []
    for d in a.dirs:
        r = read_job(Path(d))
        if r is None:
            print(f"skip {d}: no meta.json + *_summary.json", file=sys.stderr)
            continue
        if r["approach"] != a.approach:
            continue
        r["c2c_commit"] = commit
        r["git_head"] = head
        rows.append(r)
    if not rows:
        print("no rows", file=sys.stderr)
        return 2

    results_path = Path(a.results)
    existing = load_existing(results_path)
    a_t2t = None
    a_c2c = None
    for e in existing:
        if e.get("approach") == "A" and e.get("mode") == "gap" and e.get("tag", "") == "":
            a_t2t, a_c2c = e.get("t2t_avg"), e.get("c2c_avg")
    if a.approach == "A":
        own = _sel(rows, "two_stage", "", None)
        a_t2t = _avg(own, _ds(own)) if _complete(own) else a_t2t
    ref_rows = [e for e in existing if e.get("approach") == "A" and e.get("mode") in BASELINES]
    cells = baseline_cells(rows, ref_rows)
    add_own_deltas(rows, cells)
    if a.approach in CONTROL_MODE:
        gaps = control_rows(rows, a.approach, existing, cells)
    else:
        gaps = gap_rows(rows, a.approach, a_t2t, cells)
    for g in gaps:
        g["c2c_commit"] = commit
        g["git_head"] = head

    # replace rows of this approach that share (mode, dataset, tag, seed); keep everything else
    def key(r: Dict[str, Any]):
        return (r.get("approach"), r.get("mode"), r.get("dataset"), r.get("tag", ""), str(r.get("seed")))
    new_keys = {key(r) for r in rows + gaps}
    merged = [e for e in existing if key(e) not in new_keys] + rows + gaps
    if not a.no_write:
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in merged))

    for r in rows:
        se = f"{r['se_pp']:.2f}" if r.get("se_pp") is not None else "n/a"
        own = ""
        if r.get("delta_vs_receiver") is not None:
            own += f"  vs_recv {r['delta_vs_receiver']:+.2f}"
        if r.get("delta_vs_two_stage") is not None:
            own += f"  vs_t2t {r['delta_vs_two_stage']:+.2f}"
        t4 = f"{r['delta_vs_table4']:+.2f}" if r["delta_vs_table4"] is not None else "n/a"
        print(f"{r['approach']} {r['mode']:9s} {r['dataset']:10s} {r['tag'] or '-':12s} acc {r['acc']:6.2f} ±{se}{own}  (t4 {t4}; {r['gpu_hours']:.2f} gpu-h)")
    for g in gaps:
        print(json.dumps(g, sort_keys=True))
    for w in warnings(rows):
        print("WARN " + w)
    for g in gaps:
        if g.get("excess_over_headroom"):
            print("capacity component (gain over receiver minus sharer-receiver headroom):")
            print("  " + "  ".join(f"{d} {v:+.2f}" for d, v in g['excess_over_headroom'].items())
                  + f"  avg {g['excess_over_headroom_avg']:+.2f}")
    print(report_line(a.approach, gaps, a.recipe))

    if a.check:
        fails = check(a.approach, rows, gaps, a_c2c if a.approach == "B" else None)
        if fails:
            print("CHECK FAILED:\n  " + "\n  ".join(fails), file=sys.stderr)
            return 4
        print("CHECK OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
