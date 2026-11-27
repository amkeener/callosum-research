#!/usr/bin/env python3
"""Row-by-row comparison of two preds files (tier1_eval.write_preds format): the step-cache accuracy check.

    python3 scripts/dl385/_compare_preds.py <reference.jsonl> <candidate.jsonl> [--json out.json]

Prints rows, rows whose prediction differs, accuracy of each and the difference; exit 1 if the row sets differ.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    load = lambda p: {r["id"]: r for r in map(json.loads, Path(p).read_text().splitlines())}  # noqa: E731
    ref, cand = load(a.ref), load(a.cand)
    if set(ref) != set(cand):
        print(f"row sets differ: {len(ref)} vs {len(cand)}", file=sys.stderr)
        return 1
    n = len(ref)
    acc_r = sum(r["correct"] for r in ref.values()) / n
    acc_c = sum(r["correct"] for r in cand.values()) / n
    res = {"ref": a.ref, "cand": a.cand, "n": n, "pred_differ": sum(ref[i]["pred"] != cand[i]["pred"] for i in ref),
           "correct_differ": sum(ref[i]["correct"] != cand[i]["correct"] for i in ref),
           "acc_ref": round(acc_r, 4), "acc_cand": round(acc_c, 4), "delta": round(acc_c - acc_r, 4)}
    print(json.dumps(res))
    if a.json:
        with open(a.json, "a") as fh:
            fh.write(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
