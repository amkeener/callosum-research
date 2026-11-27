#!/usr/bin/env python3
"""_tier3_c8_gate.py - the tier 3 G0 (plan step 9): C8-LLaVA s42 trained to its own plateau and clear of the blind control.

    python3 scripts/dl385/_tier3_c8_gate.py --run $CALLOSUM_SCRATCH/tier3/runs/c8llava-tier3-s42 \
        --results $CALLOSUM_SCRATCH/tier3/results.jsonl [--blind c7] [--margin 0.15] [--plateau 0.005] [--tail 0.2]

Criterion (research/2026-10-30-tier3-reading.md s2): plateau = the held-out CoGenT-A val accuracy (the run's quick
evals of `--val-file`, metrics.jsonl) moves < 0.5 points across the last 20 % of steps (max - min over the evals in
that window; at least two evals needed); clearance = its vqa_test accuracy (results.jsonl, its condition and seed)
minus the blind control's on the same split (condition `--blind`: C7 reading the questions as text; newest row)
>= 15 points. The chain aborts on a non-zero exit, so nothing after this line runs on a failed gate.
Exit: 0 pass, 1 fail, 3 inputs missing.

Revised bar (Ender 2026-10-30, set before it was computed; the first run failed the bar above at +2.0 points and had
not plateaued): `--family attr` scores clearance on the vqa_test rows whose CLEVR program is a zero-hop
single-attribute query (scene -> filter_* / unique -> query_colour|size|material|shape: "what colour is the small
cube?"), where the image is necessary and the question simple, from the per-item preds of C8 and the blind control;
`--plateau-mode means` = mean of the select-file evals in the last `tail` of steps minus the mean over the `tail`
before it < `--plateau` (a max - min spread over 256-row evals is below their own noise).
Tightened (Ender 2026-10-30, before any number on it): 135 vqa_test rows were too few, so the bar's test set is
`vqa_attr_test` (`_tier3_attr_rows.py`: 1,283 attribute queries on 1,146 held-out valA scenes; `--family file` = every
row of `--test-file`, scored from the preds), and the pass needs the point estimate >= `--margin` AND the 95 %
bootstrap interval of C8 - blind (paired, resampling scenes, `--boot` draws) excluding 0.
Precondition (Ender 2026-10-31): the tier 3 precondition is the margin and the interval only; `--plateau-report-only`
still computes and prints the plateau (`plateau_ok`) but leaves it out of `pass`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def plateau(evals: list[tuple[int, float]], total_steps: int, tail: float) -> tuple[bool | None, float | None]:
    """(< threshold is checked by the caller) -> (enough evals?, max - min over the last `tail` of steps)."""
    start = total_steps * (1 - tail)
    window = [a for s, a in evals if s >= start]
    if len(window) < 2:
        return None, None
    return True, max(window) - min(window)


def plateau_means(evals: list[tuple[int, float]], total_steps: int, tail: float) -> tuple[bool | None, float | None]:
    """-> (enough evals?, mean over the last `tail` of steps - mean over the `tail` before it)."""
    last = [a for s, a in evals if s >= total_steps * (1 - tail)]
    prev = [a for s, a in evals if total_steps * (1 - 2 * tail) <= s < total_steps * (1 - tail)]
    if len(last) < 2 or len(prev) < 2:
        return None, None
    return True, sum(last) / len(last) - sum(prev) / len(prev)


ATTR_QUERIES = {"query_color", "query_size", "query_material", "query_shape"}


def is_attr_query(program: list[dict]) -> bool:
    """A zero-hop single-attribute query: scene, filters, unique, then one query_<attribute>."""
    fns = [f.get("function", f.get("type")) for f in program]
    return (len(fns) >= 2 and fns[0] == "scene" and fns[-1] in ATTR_QUERIES
            and all(f == "unique" or f.startswith("filter_") for f in fns[1:-1]))


def attr_ids(rows: list[dict], questions: list[dict]) -> set[str]:
    """Row ids (vqa rows: image_index + question) whose CLEVR program is an attribute query."""
    progs = {(q["image_index"], q["question"]): q["program"] for q in questions}
    return {r["id"] for r in rows if is_attr_query(progs.get((r["image_index"], r["question"]), []))}


def item_correct(path: Path, ids: set[str]) -> dict[str, int]:
    if not path.is_file():
        return {}
    got = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return {g["id"]: int(g["correct"]) for g in got if g["id"] in ids}


def paired_boot(a: dict[str, int], b: dict[str, int], cluster: dict[str, int], n: int, seed: int = 0) -> list[float]:
    """95 % interval of mean(a) - mean(b) over the shared ids, resampling clusters (scenes) with replacement."""
    import random
    groups: dict[int, list[str]] = {}
    for i in sorted(set(a) & set(b)):
        groups.setdefault(cluster.get(i, hash(i)), []).append(i)
    keys = sorted(groups)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        ids = [i for k in rng.choices(keys, k=len(keys)) for i in groups[k]]
        diffs.append(sum(a[i] - b[i] for i in ids) / len(ids))
    diffs.sort()
    return [round(diffs[int(0.025 * n)], 4), round(diffs[min(n - 1, int(0.975 * n))], 4)]


def latest(results: list[dict], condition: str, split: str, seed: int | None = None) -> float | None:
    rows = [r for r in results if r.get("condition") == condition and r.get("split") == split
            and (seed is None or r.get("seed") == seed)]
    return rows[-1]["accuracy"] if rows else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--val-file", default="vqa_val")
    ap.add_argument("--test-file", default="vqa_test")
    ap.add_argument("--blind", default="c7", help="condition of the blind control (text only) on --test-file")
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--plateau", type=float, default=0.005)
    ap.add_argument("--tail", type=float, default=0.2)
    ap.add_argument("--plateau-mode", choices=("spread", "means"), default="spread")
    ap.add_argument("--plateau-report-only", action="store_true", help="plateau printed, not part of pass")
    ap.add_argument("--family", choices=("all", "attr", "file"), default="all")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap draws (--family attr / file)")
    ap.add_argument("--questions", help="CLEVR questions JSON of the test file's images (--family attr)")
    ap.add_argument("--data", default="data/tier3", help="row files (--family attr)")
    ap.add_argument("--preds", help="per-item preds dir (--family attr), <condition>-s<seed>-<test file>.jsonl")
    ap.add_argument("--blind-seed", type=int, default=42)
    a = ap.parse_args(argv)
    run = Path(a.run)
    if not (run / "metrics.jsonl").is_file() or not (run / "summary.json").is_file() or not Path(a.results).is_file():
        print("c8-gate: run metrics / summary or results missing", file=sys.stderr)
        return 3
    summary = json.loads((run / "summary.json").read_text())
    evals = [(m["step"], m["eval"][a.val_file]) for m in map(json.loads, (run / "metrics.jsonl").read_text().splitlines())
             if "eval" in m and a.val_file in m["eval"]]
    results = [json.loads(x) for x in Path(a.results).read_text().splitlines() if x.strip()]
    enough, spread = (plateau_means if a.plateau_mode == "means" else plateau)(evals, summary["steps_done"], a.tail)
    rep = {"run": run.name, "evals_in_tail": enough, "plateau_mode": a.plateau_mode, "tail_spread": spread}
    ci = None
    if a.family in ("attr", "file"):
        rows = [json.loads(x) for x in (Path(a.data) / f"{a.test_file}.jsonl").read_text().splitlines() if x.strip()]
        ids = (attr_ids(rows, json.loads(Path(a.questions).read_text())["questions"]) if a.family == "attr"
               else {r["id"] for r in rows})
        preds = Path(a.preds)
        g8 = item_correct(preds / f"{summary['condition']}-s{summary['seed']}-{a.test_file}.jsonl", ids)
        gb = item_correct(preds / f"{a.blind}-s{a.blind_seed}-{a.test_file}.jsonl", ids)
        c8 = sum(g8.values()) / len(g8) if g8 else None
        blind = sum(gb.values()) / len(gb) if gb else None
        if g8 and gb:
            ci = paired_boot(g8, gb, {r["id"]: r.get("image_index") for r in rows}, a.boot)
        rep.update({"family": a.family, "test_file": a.test_file, "n_family": len(ids), "n_c8": len(g8),
                    "n_blind": len(gb), "diff_ci95": ci})
    else:
        c8 = latest(results, summary["condition"], a.test_file, summary["seed"])
        blind = latest(results, a.blind, a.test_file)
    rep.update({"c8_test": c8, "blind_test_same_split": blind})
    rep["plateau_ok"] = bool(enough) and spread < a.plateau
    ok = (rep["plateau_ok"] or a.plateau_report_only) and c8 is not None and blind is not None and c8 - blind >= a.margin
    ok = ok and (ci is None or ci[0] > 0)
    rep["pass"] = ok
    print(json.dumps(rep))
    if c8 is None or blind is None:
        return 3
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
