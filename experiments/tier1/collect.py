#!/usr/bin/env python3
"""collect.py - pull tier 1 eval rows from dl385 and tabulate mean [min, max] over seeds.

    python3 experiments/tier1/collect.py [--tier 1|2] [--pull] [--check COND ...] [--splits ...]
        [--diff COND[:k] COND[:k] ...]      e.g. --diff c3:16 c7 c3:16 c3shuf:16

--pull copies $CALLOSUM_SCRATCH/tier1/results.jsonl from dl385 (via scripts/remote/run.sh
--no-sync) to experiments/tier1/results.jsonl. Rows are keyed by (condition, k, split); the
latest row per (condition, k, seed, split) wins (a re-eval replaces the old one). Writes
experiments/tier1/summary.jsonl (one row per condition x k x split with n_seeds, mean, min, max,
seeds) and prints the table for the decisive splits. --check exits 1 unless every named
condition has >= 3 seeds on every split (deterministic conditions need 1).
Intervals: with per-item files (experiments/tier1/preds/, pulled with --pull) each cell also
gets a key-clustered 95 % bootstrap interval of the seed-averaged accuracy
(callosum/eval/bootstrap.py): items sharing a key fail together, so keys, not items, are resampled.
--diff prints the paired difference and its interval on each split.
--tier 2 (2026-10-29) reads and writes experiments/tier2/ and pulls $CALLOSUM_SCRATCH/tier2/; its default splits
are tier 2's (joint_ood_key decisive, joint_val_key the selection split). Items cluster on the A-hop subject.
Exit: 0 ok, 1 check failed, 3 no results.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments" / "tier1"
RESULTS = HERE / "results.jsonl"
PREDS = HERE / "preds"
SUMMARY = HERE / "summary.jsonl"
DECISIVE = ["joint_ood_key", "joint_id_test", "joint_ood_template", "joint_ood_both",
            "a_id_test", "b_id_test"]
DECISIVE_T2 = ["joint_ood_key", "joint_val_key", "joint_id_test", "joint_ood_template", "joint_ood_hop3",
               "a_id_test", "b_id_test", "confab_test"]
DETERMINISTIC = {"specialist-a", "specialist-b", "c2", "c6a", "c6b", "c6o", "c6s", "g0b", "model"}
TIER = "tier1"


def use_tier(n: int) -> None:
    global HERE, RESULTS, PREDS, SUMMARY, TIER
    TIER = f"tier{n}"
    HERE = ROOT / "experiments" / TIER
    RESULTS, PREDS, SUMMARY = HERE / "results.jsonl", HERE / "preds", HERE / "summary.jsonl"


def pull() -> int:
    r = subprocess.run([str(ROOT / "scripts/remote/run.sh"), "--no-sync", "dl385",
                        f'cat "$CALLOSUM_SCRATCH/{TIER}/results.jsonl"'],
                       capture_output=True, text=True)
    rows = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if not rows:
        print(f"collect: nothing pulled (rc={r.returncode}) {r.stderr[-300:]}", file=sys.stderr)
        return 0
    RESULTS.write_text("\n".join(rows) + "\n")
    return len(rows)


def pull_preds() -> int:
    sys.path.insert(0, str(ROOT))
    r = subprocess.run(["bash", "-c", f". {ROOT}/scripts/remote/lib.sh && rh_resolve dl385 && "
                        f'rsync -a "$RH_USER@$RH_IP:$RH_SCRATCH/{TIER}/preds/" "{PREDS}/"'],
                       capture_output=True, text=True)
    if r.returncode:
        print(f"collect: preds rsync failed: {r.stderr[-300:]}", file=sys.stderr)
    return len(list(PREDS.glob("*.jsonl"))) if PREDS.is_dir() else 0


def load_items(cond: str, k, split: str) -> list[dict] | None:
    """Per-item correctness averaged over every seed file of (cond, k, split)."""
    stem = cond + (f"-k{k}" if k is not None else "")
    files = sorted(PREDS.glob(f"{stem}-s*-{split}.jsonl")) or sorted(PREDS.glob(f"{stem}-{split}.jsonl"))
    if not files:
        return None
    acc: dict[str, dict] = {}
    for f in files:
        for ln in f.read_text().splitlines():
            it = json.loads(ln)
            a = acc.setdefault(it["id"], {"id": it["id"], "keys": it["keys"], "sum": 0, "n": 0})
            a["sum"] += it["correct"]
            a["n"] += 1
    return [{"id": a["id"], "keys": a["keys"], "correct": a["sum"] / a["n"]} for a in acc.values()]


def latest(rows: list[dict]) -> list[dict]:
    by: dict[tuple, dict] = {}
    for r in rows:
        key = (r["condition"], r.get("k"), r.get("seed"), r["split"])
        if key not in by or r["timestamp"] >= by[key]["timestamp"]:
            by[key] = r
    return list(by.values())


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in latest(rows):
        groups[(r["condition"], r.get("k"), r["split"])].append(r)
    out = []
    for (cond, k, split), rs in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1] or 0, x[0][2])):
        acc = [r["accuracy"] for r in rs]
        out.append({"condition": cond, "k": k, "split": split, "n_seeds": len(rs),
                    "seeds": sorted(r.get("seed") for r in rs if r.get("seed") is not None),
                    "mean": round(sum(acc) / len(acc), 4), "min": min(acc), "max": max(acc),
                    "n": rs[0]["n"], "trainable_params": rs[0].get("trainable_params"),
                    "pct_of_2N": rs[0].get("pct_of_2N"),
                    "gpu_hours_train_mean": _mean([r.get("gpu_hours_train") for r in rs])})
        items = load_items(cond, k, split)
        if items:
            from callosum.eval.bootstrap import ci
            c = ci(items, n_boot=1000)
            out[-1].update({"ci_lo": round(c["lo"], 4), "ci_hi": round(c["hi"], 4),
                            "ci_keys": c["n_keys"]})
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def table(summary: list[dict], splits: list[str]) -> str:
    conds = sorted({(s["condition"], s["k"]) for s in summary}, key=lambda c: (c[0], c[1] or 0))
    idx = {(s["condition"], s["k"], s["split"]): s for s in summary}
    lines = ["| condition | k | " + " | ".join(splits) + " |",
             "|---|---|" + "---|" * len(splits)]
    for c, k in conds:
        cells = []
        for sp in splits:
            s = idx.get((c, k, sp))
            if s is None:
                cells.append("—")
            else:
                cell = f"{100 * s['mean']:.1f}"
                if s["n_seeds"] > 1:
                    cell += f" [{100 * s['min']:.1f}, {100 * s['max']:.1f}]"
                if "ci_lo" in s:
                    cell += f" ({100 * s['ci_lo']:.1f}-{100 * s['ci_hi']:.1f})"
                cells.append(cell)
        lines.append(f"| {c} | {k if k is not None else ''} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", type=int, choices=[1, 2], default=1)
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--check", nargs="*", default=None)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--results", default=None)
    ap.add_argument("--diff", nargs="*", default=[], help="pairs COND[:k] COND[:k]")
    a = ap.parse_args(argv)
    if a.tier != 1:  # tier 1 keeps the module paths (tests point them at temp dirs)
        use_tier(a.tier)
    a.splits = a.splits or (DECISIVE_T2 if a.tier == 2 else DECISIVE)
    a.results = a.results or str(RESULTS)
    if a.pull:
        print(f"collect: pulled {pull()} rows -> {RESULTS}; {pull_preds()} preds files")
    path = Path(a.results)
    if not path.is_file():
        print(f"collect: {path} missing", file=sys.stderr)
        return 3
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    summary = summarize(rows)
    SUMMARY.write_text("".join(json.dumps(s) + "\n" for s in summary))
    print(table(summary, a.splits))
    print("cells: mean over seeds [seed min, max] (key-clustered 95 % CI of the seed mean)")
    for x, y in zip(a.diff[::2], a.diff[1::2]):
        from callosum.eval.bootstrap import diff_ci
        cx, _, kx = x.partition(":")
        cy, _, ky = y.partition(":")
        for sp in a.splits:
            ia, ib = load_items(cx, int(kx) if kx else None, sp), load_items(cy, int(ky) if ky else None, sp)
            if ia and ib:
                d = diff_ci(ia, ib, n_boot=1000)
                print(f"{x} - {y} on {sp}: {100 * d['mean']:+.1f} pts "
                      f"(key-clustered 95 % CI {100 * d['lo']:+.1f} to {100 * d['hi']:+.1f})")
    if a.check:
        bad = []
        for c in a.check:
            need = 1 if c in DETERMINISTIC else 3
            have = [s for s in summary if s["condition"] == c]
            if not have or any(s["n_seeds"] < need for s in have):
                bad.append(c)
        if bad:
            print(f"collect: check failed (fewer seeds than needed): {bad}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
