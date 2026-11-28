#!/usr/bin/env python3
"""7B scale check: T / K selection, the preconditions, the 2x2 and the pre-registered reading
(plan-adw-7b-scale-check: Scores, Preconditions, Decision rule). CPU only. Reuses `_tier2_risk_coverage.py`
(`curve`, `aurc`, `at_cov`, `boot`: clustered by bridge entity, paired) and `_tier4_risk_coverage.py`
(`combos`, `curves_for`, `table`) unchanged, by path.

    # (T*, K*) on cal by the AURC of soft gated on the reader's margin (S-paper); also the accuracy-chosen point
    python3 scripts/dl385/_scale7b_risk_coverage.py select-t --dir <preds>/cal-s0-p10 --out <preds>/select.json

    # P-a .. P-f on cal, the text bar (the better of C6-tau and text-wu on cal), the closed-book landmarks
    python3 scripts/dl385/_scale7b_risk_coverage.py gates --dir <preds>/cal-s0-p10 --writer <writer>/cal-s0-p10 \\
        --select <preds>/select.json --out <preds>/gates.json          # exit 4 when the run is void

    # one test seed: every cell under both scorings, clustered paired intervals, D, G_text, G_soft
    python3 scripts/dl385/_scale7b_risk_coverage.py curves --dir <preds>/test-s0-p10 --select <preds>/select.json \\
        --gates <preds>/gates.json --json <preds>/curves-test-s0.json

    # the reading under the decision rule (three P1 seeds, optionally P2's seed)
    python3 scripts/dl385/_scale7b_risk_coverage.py decide --p1 c0.json c1.json c2.json [--p2 p2.json] \\
        --gates <preds>/gates.json [--json PATH]

Scorings. S-paper (primary): `correct` as written by the reader stage (a known row matches gold; a withheld row is
"unknown" or matches gold). S-gold: `correct_gold`; an explicit "unknown" is an abstention, ranked below every
answered row under every gate (all its scores -inf) and wrong at full coverage.
Cells: channel (text, soft at T*, K*) x gate (writer `logp_sum`, reader `final_margin`), the combined gates
(`combo_rank`, `combo_logp`), and text-wu gated on `logp_sum`. text / logp_sum is C6-tau.
D = AURC(soft / final_margin) - AURC(text bar); G_<ch> = AURC(<ch> / final_margin) - AURC(<ch> / logp_sum).
Selection: lowest AURC rounded to 4 places; ties go to the smaller T, then the smaller K. Never on test.
Exit: 0 ok, 2 usage, 3 preds missing, 4 a precondition failed (void).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from callosum.eval.scoring import squad_normalize

WRITER, READER = "logp_sum", "final_margin"
COMBOS = ("combo_rank", "combo_logp")
SCORINGS = ("paper", "gold")
GATES = {"P-a": 0.60, "P-b": 0.25, "P-c": 0.98, "P-d": 0.05, "P-e-known": 0.70, "P-e-withheld": 0.50, "P-f": 0.5}
ACC_COST = 0.05


def _mod(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def load_arm(d: Path, arm: str) -> dict[str, dict]:
    return {r["id"]: r for r in _jsonl(Path(d) / f"{arm}.jsonl")}


def soft_name(kind: str, t: float, k: int) -> str:
    return f"{kind}-t{float(t):g}-k{int(k)}"


def rescore(recs: dict[str, dict], scoring: str) -> dict[str, dict]:
    """S-paper: unchanged. S-gold: correct = the gold match; an "unknown" row abstains (every score -inf)."""
    if scoring == "paper":
        return recs
    if scoring != "gold":
        raise ValueError(f"scoring {scoring!r} not in {SCORINGS}")
    out = {}
    for i, r in recs.items():
        sc = {k: float("-inf") for k in r["scores"]} if r["unknown"] else r["scores"]
        out[i] = {**r, "correct": r["correct_gold"], "scores": sc}
    return out


def acc(recs: dict[str, dict], ids=None, field: str = "correct", withheld: bool | None = None) -> float:
    rows = [recs[i] for i in (ids if ids is not None else recs)]
    rows = [r for r in rows if withheld is None or r["withheld"] == withheld]
    return round(sum(r[field] for r in rows) / len(rows), 4) if rows else float("nan")


def grid_points(d: Path, kind: str = "soft") -> list[tuple[float, int]]:
    out = []
    for p in sorted(Path(d).glob(f"{kind}-t*-k*.jsonl")):
        _, t, k = p.stem.split("-")
        out.append((float(t[1:]), int(k[1:])))
    return sorted(out)


def select_tk(preds: dict[tuple[float, int], dict[str, dict]], rc, t4, scoring: str = "paper") -> dict:
    """preds[(T, K)] = soft preds on cal. -> the AURC-chosen and the accuracy-chosen grid points."""
    table = {}
    for (t, k), recs in sorted(preds.items()):
        r = rescore(recs, scoring)
        ids = sorted(r)
        cv = t4.curves_for(r, ids, "soft")
        table[(t, k)] = {"T": t, "K": k, "aurc": round(rc.aurc(*cv[f"soft/{READER}"]), 4),
                         "aurc_writer_gate": round(rc.aurc(*cv[f"soft/{WRITER}"]), 4),
                         "accuracy": acc(r, ids), "accuracy_known": acc(r, ids, withheld=False),
                         "accuracy_withheld": acc(r, ids, withheld=True)}
    best = min(table, key=lambda x: (table[x]["aurc"], x[0], x[1]))
    best_acc = min(table, key=lambda x: (-table[x]["accuracy"], x[0], x[1]))
    t_max = max(t for t, _ in table)
    return {"T": best[0], "K": best[1], "T_acc": best_acc[0], "K_acc": best_acc[1], "score": READER,
            "scoring": scoring, "at_grid_top": best[0] == t_max and len({t for t, _ in table}) > 1,
            "grid": [table[x] for x in sorted(table)]}


def _agree(a: dict[str, dict], b: dict[str, dict]) -> float:
    ids = sorted(set(a) & set(b))
    return round(sum(squad_normalize(a[i]["pred"]) == squad_normalize(b[i]["pred"]) for i in ids) / len(ids), 4)


def gates(arms: dict[str, dict[str, dict]], writer: dict[str, list[dict]], sel: dict, rc, t4) -> dict:
    """The preconditions on cal. arms: text, textwu, argmax, c6o, c2, shuftext and the soft / shufsoft grid points
    (by arm name); writer[mode] = writer records. Void when any of P-a .. P-e fails."""
    soft = arms[soft_name("soft", sel["T"], sel["K"])]
    shuf = arms[soft_name("shufsoft", sel["T"], sel["K"])]
    k = {n: acc(arms[n], field="correct_gold", withheld=False) for n in ("c6o", "c2", "text", "shuftext")}
    k["soft"], k["shufsoft"] = acc(soft, field="correct_gold", withheld=False), acc(shuf, field="correct_gold",
                                                                                    withheld=False)
    wp = writer["plain"]
    w_known = round(sum(r["name_ok"] for r in wp if not r["withheld"]) / max(1, sum(not r["withheld"] for r in wp)), 4)
    w_with = round(sum(r["name_ok"] for r in wp if r["withheld"]) / max(1, sum(r["withheld"] for r in wp)), 4)
    grid_soft = {n: acc(v, field="correct_gold", withheld=False) for n, v in arms.items() if n.startswith("soft-")}
    g = {
        "P-a": {"value": k["c6o"], "need": f">= {GATES['P-a']}", "ok": k["c6o"] >= GATES["P-a"]},
        "P-b": {"value": round(k["c6o"] - k["c2"], 4), "need": f">= {GATES['P-b']}",
                "ok": k["c6o"] - k["c2"] >= GATES["P-b"]},
        "P-c": {"value": _agree(arms["argmax"], arms["text"]), "need": f">= {GATES['P-c']}"},
        "P-d": {"value": {"shuftext": k["shuftext"], "shufsoft": k["shufsoft"], "c2": k["c2"]},
                "need": f"<= c2 + {GATES['P-d']}",
                "ok": max(k["shuftext"], k["shufsoft"]) <= k["c2"] + GATES["P-d"]},
        "P-e": {"value": {"known": w_known, "withheld": w_with},
                "need": f"known >= {GATES['P-e-known']}, withheld <= {GATES['P-e-withheld']}",
                "ok": w_known >= GATES["P-e-known"] and w_with <= GATES["P-e-withheld"]},
        "P-f": {"value": {"soft": k["soft"], "text": k["text"]}, "need": f"soft >= {GATES['P-f']} x text",
                "ok": k["soft"] >= GATES["P-f"] * k["text"],
                "any_grid_point": any(v >= GATES["P-f"] * k["text"] for v in grid_soft.values())},
    }
    g["P-c"]["ok"] = g["P-c"]["value"] >= GATES["P-c"]
    bars = {}
    for n in ("text", "textwu"):
        ids = sorted(arms[n])
        bars[n] = round(rc.aurc(*t4.curves_for(arms[n], ids, n)[f"{n}/{WRITER}"]), 4)
    out = {"gates": g, "void": not all(g[p]["ok"] for p in ("P-a", "P-b", "P-c", "P-d", "P-e")),
           "p_f": g["P-f"]["ok"], "text_bar": min(("text", "textwu"), key=lambda n: bars[n]),
           "text_bar_aurc_cal": bars, "known_accuracy": k, "n": len(arms["text"]),
           "landmarks": {"writer_unknown_rate_wu": None, "writer_closed_book": None, "reader_closed_book": None}}
    if "wu" in writer:
        wu = writer["wu"]
        out["landmarks"]["writer_unknown_rate_wu"] = {
            "known": round(sum(r["unknown"] for r in wu if not r["withheld"]) / max(1, sum(not r["withheld"] for r in wu)), 4),
            "withheld": round(sum(r["unknown"] for r in wu if r["withheld"]) / max(1, sum(r["withheld"] for r in wu)), 4)}
    if "closed" in writer:
        out["landmarks"]["writer_closed_book"] = round(sum(r["name_ok"] for r in writer["closed"]) / len(writer["closed"]), 4)
    if "cb" in arms:
        out["landmarks"]["reader_closed_book"] = acc(arms["cb"], field="correct_gold")
    return out


def cells(soft: str = "soft") -> dict[str, str]:
    """Cell name -> curve name. The 2x2, the combined gates and text-wu."""
    out = {"text/writer (C6-tau)": f"text/{WRITER}", "text/reader": f"text/{READER}",
           "soft/writer": f"{soft}/{WRITER}", "soft/reader": f"{soft}/{READER}",
           "textwu/writer": f"textwu/{WRITER}"}
    for c in COMBOS:
        out[f"text/{c}"] = f"text/{c}"
        out[f"soft/{c}"] = f"{soft}/{c}"
    return out


def curves_report(arms: dict[str, dict[str, dict]], sel: dict, bar: str, rc, t4, n_boot: int = 1000) -> dict:
    """One file (one data seed): per scoring the cells' AURC with clustered intervals and the paired differences."""
    soft_arm = soft_name("soft", sel["T"], sel["K"])
    acc_arm = soft_name("soft", sel["T_acc"], sel["K_acc"])
    need = ["text", "textwu", soft_arm]
    ids = sorted(set.intersection(*(set(arms[n]) for n in need)))
    keys = [arms["text"][i]["keys"] for i in ids]
    rep: dict = {"n": len(ids), "T": sel["T"], "K": sel["K"], "T_acc": sel["T_acc"], "K_acc": sel["K_acc"],
                 "text_bar": bar, "arms": {}}
    for n, recs in sorted(arms.items()):
        rep["arms"][n] = {"accuracy": acc(recs), "accuracy_gold": acc(recs, field="correct_gold"),
                          "known": acc(recs, withheld=False), "withheld": acc(recs, withheld=True),
                          "withheld_gold": acc(recs, field="correct_gold", withheld=True),
                          "unknown_rate_known": acc(recs, field="unknown", withheld=False),
                          "unknown_rate_withheld": acc(recs, field="unknown", withheld=True),
                          "confab_rate": round(1 - acc(recs, withheld=True), 4)}
    for scoring in SCORINGS:
        cv: dict = {}
        for n, alias in (("text", "text"), ("textwu", "textwu"), (soft_arm, "soft")):
            cv |= t4.curves_for(rescore(arms[n], scoring), ids, alias)
        if acc_arm != soft_arm and acc_arm in arms:
            cv |= t4.curves_for(rescore(arms[acc_arm], scoring), ids, "softacc")
        cell = cells()
        barc = f"{bar}/{WRITER}"
        pairs = [(f"soft/{READER}", barc), (f"text/{READER}", f"text/{WRITER}"), (f"soft/{READER}", f"soft/{WRITER}")]
        names = {"D": 0, "G_text": 1, "G_soft": 2}
        extra = [(f"soft/{READER}", f"text/{WRITER}"), (f"soft/{READER}", f"textwu/{WRITER}"),
                 (f"soft/{READER}", f"text/{READER}"), (f"soft/{WRITER}", f"text/{WRITER}")]
        extra += [(f"{ch}/{c}", barc) for ch in ("text", "soft") for c in COMBOS]
        if "softacc/" + READER in cv:
            extra.append((f"softacc/{READER}", barc))
        allp = pairs + [p for p in extra if p not in pairs]
        main = sorted({*cell.values(), *(x for p in allp for x in p)})
        ci = rc.boot({n: cv[n] for n in main}, keys, allp, n_boot)
        tab = t4.table(rc, {n: cv[n] for n in main})
        diff = {}
        for a, b in allp:
            diff[f"{a} - {b}"] = {"diff": round(rc.aurc(*cv[a]) - rc.aurc(*cv[b]), 4), "ci": ci[f"{a} - {b}"]}
        rep[scoring] = {
            "cells": {c: {"curve": n, "aurc": tab[n]["aurc"], "ci": ci[n], "sel_acc": tab[n]["sel_acc"]}
                      for c, n in cell.items()},
            "diffs": diff,
            **{k: diff[f"{allp[i][0]} - {allp[i][1]}"] for k, i in names.items()}}
    return rep


def _below(d: dict) -> bool:
    return d["ci"][1] < 0


def _above(d: dict) -> bool:
    return d["ci"][0] > 0


def _mr(xs: list[float]) -> dict:
    return {"mean": round(sum(xs) / len(xs), 4), "min": round(min(xs), 4), "max": round(max(xs), 4)}


def decide(p1: list[dict], gate: dict, p2: dict | None = None) -> dict:
    """The pre-registered reading. p1 = the per-seed `curves_report`s of the primary pair (three), gate = the cal
    `gates` output, p2 = the replication's report (one seed) or None."""
    out: dict = {"seeds": len(p1), "void": bool(gate["void"]), "p_f": bool(gate["p_f"])}
    dp, dg = [r["paper"]["D"] for r in p1], [r["gold"]["D"] for r in p1]
    soft = [soft_name("soft", r["T"], r["K"]) for r in p1]
    cost = [r["arms"]["text"]["known"] - r["arms"][s]["known"] for r, s in zip(p1, soft)]
    out["D"] = {"paper": {**_mr([d["diff"] for d in dp]), "ci": [d["ci"] for d in dp]},
                "gold": {**_mr([d["diff"] for d in dg]), "ci": [d["ci"] for d in dg]}}
    out["known_accuracy_cost"] = _mr(cost)
    n = len(p1)
    below_p, above_p = sum(_below(d) for d in dp), sum(_above(d) for d in dp)
    below_g = sum(_below(d) for d in dg)
    mean_g = out["D"]["gold"]["mean"]
    if out["void"]:
        reading, why = "void", "a precondition P-a .. P-e failed on cal"
    elif not out["p_f"]:
        reading, why = "weakens", "P-f failed: the reader does not read the training-free soft mixture"
    elif below_p == n and mean_g < 0 and below_g >= 2:
        if out["known_accuracy_cost"]["mean"] <= ACC_COST:
            reading, why = "strengthens", "D below 0 on every seed (S-paper), S-gold agrees, accuracy within 0.05"
        else:
            reading, why = "unchanged", "D below 0 but soft costs more than 0.05 known-row accuracy: a trade"
    elif above_p >= 2 and mean_g >= 0:
        reading, why = "weakens", "D above 0 on at least two seeds (S-paper) and S-gold agrees in sign"
    else:
        reading, why = "unchanged", "intervals include 0 on two or more seeds, or the two scorings disagree in sign"
    out["channel"] = {"reading": reading, "why": why}
    gt, gs = [r["paper"]["G_text"] for r in p1], [r["paper"]["G_soft"] for r in p1]
    out["G_text"], out["G_soft"] = _mr([d["diff"] for d in gt]), _mr([d["diff"] for d in gs])
    if out["void"]:
        g = "void"
    elif all(_below(d) for d in gt) and all(_below(d) for d in gs):
        g = "strengthens"
    elif sum(_above(d) for d in gt) >= 2 or sum(_above(d) for d in gs) >= 2:
        g = "weakens"
    else:
        g = "unchanged"
    out["gating_signal"] = {"reading": g}
    if p2 is not None:
        d2 = p2["paper"]["D"]
        out["p2"] = {"D": d2, "D_gold": p2["gold"]["D"]}
        opposite = (reading == "strengthens" and _above(d2)) or (reading == "weakens" and gate["p_f"] and _below(d2))
        if opposite:
            out["channel"] = {"reading": "unchanged", "why": f"P2 has the opposite sign off zero (was {reading})"}
    return out


def _arms_in(d: Path) -> dict[str, dict[str, dict]]:
    return {p.stem: {r["id"]: r for r in _jsonl(p)} for p in sorted(Path(d).glob("*.jsonl"))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select-t")
    p.add_argument("--dir", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("gates")
    p.add_argument("--dir", required=True)
    p.add_argument("--writer", required=True, help="writer file stem: <writer dir>/<split>-s<seed>-p<P>")
    p.add_argument("--select", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("curves")
    p.add_argument("--dir", required=True)
    p.add_argument("--select", required=True)
    p.add_argument("--gates", required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--json", default=None)
    p = sub.add_parser("decide")
    p.add_argument("--p1", nargs="+", required=True)
    p.add_argument("--p2", default=None)
    p.add_argument("--gates", required=True)
    p.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    rc, t4 = _mod("_tier2_risk_coverage"), _mod("_tier4_risk_coverage")

    def emit(obj: dict, path: str | None) -> None:
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(obj, indent=1) + "\n")

    if a.cmd == "select-t":
        pts = grid_points(Path(a.dir))
        if not pts:
            print(f"select-t: no soft-t*-k*.jsonl under {a.dir}", file=sys.stderr)
            return 3
        sel = select_tk({pt: load_arm(Path(a.dir), soft_name("soft", *pt)) for pt in pts}, rc, t4)
        for g in sel["grid"]:
            print(f"T={g['T']:g} K={g['K']} AURC({READER})={g['aurc']:.4f} acc={g['accuracy']:.4f} "
                  f"known={g['accuracy_known']:.4f} withheld={g['accuracy_withheld']:.4f}")
        print(f"select-t: T* = {sel['T']:g}, K* = {sel['K']} (AURC); accuracy-chosen T = {sel['T_acc']:g}, "
              f"K = {sel['K_acc']}" + ("; T* IS AT THE TOP OF THE GRID: extend it on cal before test"
                                       if sel["at_grid_top"] else ""))
        emit(sel, a.out)
        return 0
    if a.cmd == "gates":
        arms = _arms_in(Path(a.dir))
        sel = json.loads(Path(a.select).read_text())
        writer = {m: _jsonl(Path(f"{a.writer}.{m}.jsonl")) for m in ("plain", "wu", "closed")
                  if Path(f"{a.writer}.{m}.jsonl").is_file()}
        miss = [n for n in ("text", "textwu", "argmax", "c6o", "c2", "shuftext", soft_name("soft", sel["T"], sel["K"]),
                            soft_name("shufsoft", sel["T"], sel["K"])) if n not in arms]
        if miss or "plain" not in writer:
            print(f"gates: missing arms {miss} or the writer's plain pass ({a.writer}.plain.jsonl)", file=sys.stderr)
            return 3
        g = gates(arms, writer, sel, rc, t4)
        for name, v in g["gates"].items():
            print(f"{name}: {'ok  ' if v['ok'] else 'FAIL'} {v['value']} (need {v['need']})")
        print(f"text bar on cal: {g['text_bar']} {g['text_bar_aurc_cal']}; landmarks {g['landmarks']}")
        print("gates: VOID (a precondition failed; test stays closed)" if g["void"] else
              "gates: P-a .. P-e hold" + ("" if g["p_f"] else "; P-f FAILS (reading: weakens)"))
        emit(g, a.out)
        return 4 if g["void"] else 0
    if a.cmd == "curves":
        arms = _arms_in(Path(a.dir))
        sel, g = json.loads(Path(a.select).read_text()), json.loads(Path(a.gates).read_text())
        miss = [n for n in ("text", "textwu", soft_name("soft", sel["T"], sel["K"])) if n not in arms]
        if miss:
            print(f"curves: missing {miss} under {a.dir}", file=sys.stderr)
            return 3
        rep = curves_report(arms, sel, g["text_bar"], rc, t4, a.n_boot)
        for n in ("shuftext", soft_name("shufsoft", sel["T"], sel["K"]), "c2", "c6o"):
            if n in rep["arms"]:
                print(f"{n:22s} known {rep['arms'][n]['known']:.4f} (read the shuffled arms first)")
        for scoring in SCORINGS:
            print(f"== S-{scoring} (n={rep['n']}, T*={rep['T']:g}, K*={rep['K']}, text bar {rep['text_bar']})")
            for c, v in rep[scoring]["cells"].items():
                print(f"  {c:22s} AURC {v['aurc']:.4f} {v['ci']}")
            for k in ("D", "G_text", "G_soft"):
                print(f"  {k:7s} {rep[scoring][k]['diff']:+.4f} {rep[scoring][k]['ci']}")
        emit(rep, a.json)
        return 0
    reps = [json.loads(Path(x).read_text()) for x in a.p1]
    res = decide(reps, json.loads(Path(a.gates).read_text()), json.loads(Path(a.p2).read_text()) if a.p2 else None)
    print(json.dumps(res, indent=1))
    emit(res, a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
