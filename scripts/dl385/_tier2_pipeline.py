#!/usr/bin/env python3
"""Tier 2 training-free step pipeline (pre-registration (2)'s landmark): A's own step tokens through B's codebook.

    python3 scripts/dl385/_tier2_pipeline.py --config configs/tier2/c3step-tier2-k1.yaml
        [--files joint_ood_key joint_id_test] [--slots 0 1 2] [--limit N] [--device cuda] [--batch 512]
        [--results PATH] [--preds-dir DIR]

Nothing trains. The c3step bridge is built untrained, its codebook from joint_train (B's literal-prompt state mean
per span offset and entity token), and the write at each span token is the codebook entry of the token A itself
emitted for that position (dynamic alignment, `ComposedModel.writer_token_classes`) with the gate forced to 1 on
--slots (0 = B block 3; others forced shut). The learned C3 should land within 0.1 of this (tier 1: 0.656 vs
c3step 0.59-0.64). Rows go to --results with condition "pipeline" (+ "-slots<..>" when not all slots).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.eval.scoring import score_rows
from callosum.eval.tier1_eval import _git_head, predict, write_preds
from callosum.train.config import RunConfig
from callosum.train.data import collate_train, encode, to_device
from callosum.train.trainees import build_trainee, load_tokenizer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/tier2/c3step-tier2-k1.yaml")
    ap.add_argument("--files", nargs="*", default=["joint_ood_key", "joint_id_test"])
    ap.add_argument("--slots", type=int, nargs="*", default=None, help="slots written (default all)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--no-step-cache", action="store_true", help="steps re-run each prefix (reference path)")
    scratch = os.environ.get("CALLOSUM_SCRATCH", "./scratch")
    ap.add_argument("--results", default=f"{scratch}/tier2/results.jsonl")
    ap.add_argument("--preds-dir", default=f"{scratch}/tier2/preds")
    a = ap.parse_args(argv)
    cfg = RunConfig.from_yaml(a.config)
    tok = load_tokenizer(cfg.tokenizer)
    tr = build_trainee(cfg, a.device, 0)
    tr.pad = tok.pad_token_id
    data = Path(cfg.data_dir)
    cb_rows = encode(tok, load_rows(data / "joint_train.jsonl")[:cfg.aux.codebook_rows], cfg.train.max_len,
                     vocab=tr.vocab)
    bs = cfg.train.batch
    with torch.no_grad():
        tr.build_codebook(to_device(collate_train(cb_rows[i:i + bs], tok.pad_token_id, cfg.bus.writer_steps), a.device)
                          for i in range(0, len(cb_rows), bs))
    tr.cm.writer_token_classes = {t: i for i, t in enumerate(tr.vocab)}
    tr.cm.bus.set_force_gate(1.0, a.slots)
    tr.cm.step_kv_cache = not a.no_step_cache
    tr.train_mode(False)
    cond = "pipeline" + ("" if a.slots is None else "-slots" + "".join(map(str, a.slots))) + \
        ("-nocache" if a.no_step_cache else "")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for f in a.files:
        rows = load_rows(data / f"{f}.jsonl")
        rows = rows[:a.limit] if a.limit else rows
        preds = predict(tr, tok, rows, a.device, a.batch)
        s = score_rows(rows, preds)
        write_preds(a.preds_dir, {"condition": cond}, f, rows, preds)
        row = {"condition": cond, "k": None, "seed": None, "split": f, "n": s["n"], "accuracy": round(s["accuracy"], 4),
               "no_answer": s["no_answer"], "config_path": a.config, "codebook_classes": tr.info.get("codebook_classes"),
               "git_head": _git_head(), "timestamp": stamp, "eval_shuffle": False, "limit": a.limit}
        Path(a.results).parent.mkdir(parents=True, exist_ok=True)
        with open(a.results, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{cond} {f:20s} n={s['n']:5d} acc={s['accuracy']:.4f} no_answer={s['no_answer']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
