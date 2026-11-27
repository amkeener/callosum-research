#!/usr/bin/env python3
"""Tier 2 H3 gate readout: what the signed gate does on the span, per split and slot.

    python3 scripts/dl385/_tier2_gate_readout.py <bridge run dir> [--files dis_test_matched dis_test_mismatched
        joint_ood_key] [--limit N] [--device cuda] [--batch 256] [--json out.jsonl]

For every span token of every row the reader's gate m (signed, in [-1, 1]) is collected per slot; reported:
mean m, the share of span tokens suppressed (m < -0.1), closed (|m| <= 0.1) and open (m > 0.5), and an
8-bin histogram over [-1, 1]. Suppression shows as a negative-m share on distractor rows that is absent on
joint rows. One JSON line per (run, split, slot) is appended to --json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.eval.tier1_eval import load_run
from callosum.train.data import collate_prompt, encode, to_device
from callosum.train.trainees import load_tokenizer


@torch.no_grad()
def span_gates(tr, tok, rows: list[dict], device, batch: int) -> list[torch.Tensor]:
    enc = encode(tok, rows, 256, vocab=tr.vocab)
    reader = tr.reader
    per_slot: list[list[torch.Tensor]] = [[] for _ in tr.cm.taps[reader]]
    for i in range(0, len(enc), batch):
        bt = to_device(collate_prompt(enc[i:i + batch], tok.pad_token_id, tr.writer_steps), device)
        r = bt["reader"]
        tr.cm(reader, r, {w: bt["writer"] for w in tr.writers})
        on = r["write_mask"].bool()
        for s in range(len(per_slot)):
            m = next(iter(tr.cm.bus.readers[s][reader].last_gate.values())).float().squeeze(-1)
            per_slot[s].append(m[on].cpu())
    return [torch.cat(x) for x in per_slot]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--files", nargs="*", default=["dis_test_matched", "dis_test_mismatched", "joint_ood_key"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cfg, summary, tr = load_run(Path(a.run), a.device)
    tok = load_tokenizer(cfg.tokenizer or cfg.models[cfg.reader])
    tr.pad = tok.pad_token_id
    tr.train_mode(False)
    for f in a.files:
        rows = load_rows(Path(cfg.data_dir) / f"{f}.jsonl")
        rows = rows[:a.limit] if a.limit else rows
        for s, m in enumerate(span_gates(tr, tok, rows, a.device, a.batch)):
            res = {"run": a.run, "condition": cfg.condition, "seed": summary["seed"], "split": f, "slot": s,
                   "n_tokens": int(m.numel()), "mean": round(m.mean().item(), 4),
                   "frac_suppressed": round((m < -0.1).float().mean().item(), 4),
                   "frac_closed": round((m.abs() <= 0.1).float().mean().item(), 4),
                   "frac_open": round((m > 0.5).float().mean().item(), 4),
                   "hist": torch.histc(m, bins=8, min=-1, max=1).int().tolist()}
            print(json.dumps(res), flush=True)
            if a.json:
                Path(a.json).parent.mkdir(parents=True, exist_ok=True)
                with open(a.json, "a") as fh:
                    fh.write(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
