#!/usr/bin/env python3
"""E split (Andrew, 2026-10-25): does the released C2C fuser's item-level transfer sit in the single-token bucket?

    python3 experiments/c2c/e_split.py [--eval-root $CALLOSUM_SCRATCH/c2c/eval] [--datasets ...]
        [--tokenizer Qwen/Qwen2.5-0.5B-Instruct] [--out experiments/c2c/e_split.json]

Tier 1 found that a latent channel read from the writer's prompt pass carries at most the writer's
next-token decision. Prediction for C2C: whatever item-level transfer the fuser shows (A = fuser with the
right item's sharer, E = fuser with the previous item's sharer; A - E is the item-level part) should be
confined to items whose answer the sharer would produce in one token. Buckets: the gold option's text,
tokenised with the sharer's tokenizer after a leading space, is one token ("single") or more ("multi").
Crossed with whether the sharer alone answered the item correctly ("sharer knows"). Per bucket: n,
receiver / sharer / A / E accuracy, A - E with its paired SE (discordant pairs), A - receiver with the
paired SE. Items are joined on question_id across the four per-item CSVs the C2C evaluator wrote
(`*_cot.csv`) on (subject, question_id, question text); nothing is re-run. Exit 0 ok, 3 a file is missing.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from pathlib import Path

DATASETS = ["mmlu-redux", "openbookqa", "ai2-arc", "ceval"]
# The pair buckets (2026-11-04, note Section 5): who answers alone, sharer x receiver.
PAIR = {(True, False): "sharer only", (True, True): "both", (False, True): "receiver only", (False, False): "neither"}
KEYS = ("all", "single", "multi", "single & sharer knows", "single & sharer misses", "multi & sharer knows",
        "multi & sharer misses", *PAIR.values())
RUNS = {"A": "A-rosetta-{ds}", "E": "E-rosetta-{ds}-shuf", "receiver": "A-receiver-{ds}", "sharer": "A-sharer-{ds}"}


def load(root: Path, name: str) -> dict[str, dict] | None:
    files = sorted(glob.glob(str(root / name / "*_cot.csv")))
    if not files:
        return None
    csv.field_size_limit(1 << 26)
    rows = list(csv.DictReader(open(files[-1], newline="", encoding="utf-8")))
    # question_id restarts per subject (mmlu-redux, ceval): key on subject + id + the question text
    return {(r["subject"], r["question_id"], r["question"].strip()[:200]): r for r in rows}


def paired(a: list[bool], b: list[bool]) -> tuple[float, float]:
    """mean(a) - mean(b) in points and its SE from the discordant pairs."""
    n = len(a)
    d = [int(x) - int(y) for x, y in zip(a, b)]
    diff = sum(d) / n
    var = sum((x - diff) ** 2 for x in d) / max(n - 1, 1)
    return 100 * diff, 100 * math.sqrt(var / n)


def acc(v: list[bool]) -> float:
    return 100 * sum(v) / len(v) if v else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", default=os.path.join(os.environ.get("CALLOSUM_SCRATCH", "./scratch"), "c2c", "eval"))
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="experiments/c2c/e_split.json")
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    root = Path(a.eval_root)
    out: dict = {"tokenizer": a.tokenizer, "datasets": {}}
    pooled: dict[str, dict[str, list]] = {}
    print("| dataset | bucket | n | receiver | sharer | A (fuser) | E (prev-item sharer) | A - E (SE) | A - receiver (SE) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for ds in a.datasets:
        runs = {k: load(root, v.format(ds=ds)) for k, v in RUNS.items()}
        missing = [k for k, v in runs.items() if v is None]
        if missing:
            print(f"e_split: {ds}: missing {missing}", file=sys.stderr)
            return 3
        ids = set.intersection(*(set(r) for r in runs.values()))
        buckets: dict[str, dict[str, list]] = {}
        for qid in sorted(ids):
            rA = runs["A"][qid]
            gold = rA["true_answer"].strip()
            text = rA.get(gold, "").strip()
            n_tok = len(tok(" " + text, add_special_tokens=False)["input_ids"]) if text else 0
            size = "single" if n_tok == 1 else "multi"
            knows = runs["sharer"][qid]["is_correct"] == "True"
            r_ok = runs["receiver"][qid]["is_correct"] == "True"
            for key in (size, f"{size} & sharer {'knows' if knows else 'misses'}", "all", PAIR[(knows, r_ok)]):
                b = buckets.setdefault(key, {k: [] for k in RUNS})
                for k in RUNS:
                    b[k].append(runs[k][qid]["is_correct"] == "True")
                p = pooled.setdefault(key, {k: [] for k in RUNS})
                for k in RUNS:
                    p[k].append(runs[k][qid]["is_correct"] == "True")
        out["datasets"][ds] = {}
        for key in KEYS:
            if key not in buckets:
                continue
            b = buckets[key]
            dAE, seAE = paired(b["A"], b["E"])
            dAR, seAR = paired(b["A"], b["receiver"])
            cell = {"n": len(b["A"]), "receiver": acc(b["receiver"]), "sharer": acc(b["sharer"]), "A": acc(b["A"]),
                    "E": acc(b["E"]), "A_minus_E": dAE, "A_minus_E_se": seAE, "A_minus_receiver": dAR,
                    "A_minus_receiver_se": seAR}
            out["datasets"][ds][key] = cell
            print(f"| {ds} | {key} | {cell['n']} | {cell['receiver']:.1f} | {cell['sharer']:.1f} | {cell['A']:.1f} | {cell['E']:.1f} "
                  f"| {dAE:+.2f} ({seAE:.2f}) | {dAR:+.2f} ({seAR:.2f}) |")
    out["pooled"] = {}
    for key in KEYS:
        if key not in pooled:
            continue
        b = pooled[key]
        dAE, seAE = paired(b["A"], b["E"])
        dAR, seAR = paired(b["A"], b["receiver"])
        out["pooled"][key] = {"n": len(b["A"]), "receiver": acc(b["receiver"]), "sharer": acc(b["sharer"]), "A": acc(b["A"]),
                              "E": acc(b["E"]), "A_minus_E": dAE, "A_minus_E_se": seAE, "A_minus_receiver": dAR,
                              "A_minus_receiver_se": seAR}
        print(f"| pooled | {key} | {len(b['A'])} | {acc(b['receiver']):.1f} | {acc(b['sharer']):.1f} | {acc(b['A']):.1f} | {acc(b['E']):.1f} "
              f"| {dAE:+.2f} ({seAE:.2f}) | {dAR:+.2f} ({seAR:.2f}) |")
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
