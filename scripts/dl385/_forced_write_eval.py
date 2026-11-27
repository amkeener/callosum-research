#!/usr/bin/env python3
"""Aux-only pass test (Andrew, 2026-10-25): feed a trained interp bridge's write into B as a patch.

    python3 scripts/dl385/_forced_write_eval.py <run dir> [--files joint_id_test joint_ood_key]
        [--limit 2000] [--device cuda] [--batch 100] [--gate 1.0]

Evaluates the run twice: with its learned gate, and with m forced to --gate on every key-span position
(Bus.set_force_gate). Pre-registered pass criterion for the aux-only check: forced-write joint_id_test
>= 0.5 x the block-3 patching ceiling (0.949), i.e. >= 0.47. Results rows go to the usual file with
condition "<condition>-forced".
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from callosum.data.adapters import load_rows
from callosum.eval.scoring import score_rows
from callosum.eval.tier1_eval import _git_head, _scratch, load_run, predict, write_preds
from callosum.train.trainees import load_tokenizer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--files", nargs="*", default=["joint_id_test", "joint_ood_key"])
    ap.add_argument("--data", default="data/tier1")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--gate", type=float, default=1.0)
    ap.add_argument("--slots", type=int, nargs="*", default=None, help="force only these reader slots (others m = 0)")
    ap.add_argument("--results", default=os.path.join(_scratch(), "tier1", "results.jsonl"))
    ap.add_argument("--preds-dir", default=os.path.join(_scratch(), "tier1", "preds"))
    a = ap.parse_args(argv)
    cfg, summary, tr = load_run(Path(a.run), a.device)
    tok = load_tokenizer(cfg.tokenizer)
    tr.pad = tok.pad_token_id
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"| split | learned gate | forced m={a.gate:g}{'' if a.slots is None else ' on slots ' + str(a.slots)} |\n|---|---|---|")
    for f in a.files:
        rows = load_rows(Path(a.data) / f"{f}.jsonl")[:a.limit]
        accs = {}
        for tag, g in (("learned", None), ("forced", a.gate)):
            tr.cm.bus.set_force_gate(g, None if g is None else a.slots)
            preds = predict(tr, tok, rows, a.device, a.batch)
            accs[tag] = score_rows(rows, preds)["accuracy"]
            if tag == "forced":
                stag = "" if a.slots is None else "-s" + "".join(str(x) for x in a.slots)
                meta = {"condition": f"{cfg.condition}-forced{stag}", "k": cfg.bus.k, "seed": summary["seed"]}
                write_preds(a.preds_dir, meta, f, rows, preds)
                with Path(a.results).open("a") as fh:
                    fh.write(json.dumps({**meta, "split": f, "n": len(rows), "accuracy": round(accs[tag], 4),
                                         "checkpoint": str(Path(a.run) / "final"), "eval_shuffle": False,
                                         "limit": a.limit, "forced_gate": a.gate, "git_head": _git_head(),
                                         "timestamp": stamp}) + "\n")
        tr.cm.bus.set_force_gate(None)
        print(f"| {f} | {accs['learned']:.4f} | {accs['forced']:.4f} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
