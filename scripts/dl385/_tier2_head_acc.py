#!/usr/bin/env python3
"""Tier 2 reader-head accuracy (Andrew 2026-10-29): does the learned name-token classifier generalise to new people?

    python3 scripts/dl385/_tier2_head_acc.py <bridge run dir> [--checkpoint STEP]
        [--files joint_train joint_val_key joint_ood_key joint_id_test] [--limit 2000] [--device cuda]
        [--batch 256] [--json out.jsonl]

The bridged forward of training (no teacher forcing): per slot, the head's top-1 class at every aligned span
position against the true class (the literal name token at that offset; leading for the span tokens before the
name). Reported over name positions, leading positions, and whole names (every name position right). A's own
greedy step tokens score 0.97-0.98 per offset on held-out people (step probe), so a head well below that on
joint_ood_key / joint_val_key but near 1 on joint_train is the overfit classifier.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.eval.tier1_eval import load_run
from callosum.train.data import collate_train, encode, to_device
from callosum.train.trainees import load_tokenizer


@torch.no_grad()
def head_acc(tr, tok, rows, device, batch) -> dict:
    enc = [e for e in encode(tok, rows, 256, vocab=tr.vocab) if e.pairs]
    n_cls = tr.n_classes
    n_slots = len(tr.cm.taps[tr.reader])
    hit = {s: [] for s in range(n_slots)}
    lead_mask, row_of = [], []
    for i in range(0, len(enc), batch):
        b = to_device(collate_train(enc[i:i + batch], tok.pad_token_id, tr.writer_steps), device)
        r = b["reader"]
        tr.cm(tr.reader, {k: r.get(k) for k in ("input_ids", "attention_mask", "write_mask", "slot_ids",
                                                 "step_index")}, tr._writer_inputs(b, train=False))
        rows_i, kpos, _ = b["aux"]["idx"]
        true = b["aux"]["cls"] % n_cls
        for s in range(n_slots):
            lg = next(iter(tr.cm.bus.readers[s][tr.reader].last_logits.values()))
            hit[s].append((lg[rows_i, kpos].argmax(-1) == true).cpu())
        lead_mask.append((true == n_cls - 1).cpu())
        row_of.append((rows_i + i).cpu())
    lead, row = torch.cat(lead_mask), torch.cat(row_of)
    out = {"n_rows": len(enc), "n_positions": int(lead.numel())}
    for s in range(n_slots):
        h = torch.cat(hit[s]).float()
        name_ok = torch.ones(len(enc)).index_reduce_(0, row[~lead], h[~lead], "amin")
        out[f"s{s}"] = {"name_pos": round(h[~lead].mean().item(), 4), "leading": round(h[lead].mean().item(), 4),
                        "whole_name": round(name_ok.mean().item(), 4)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--checkpoint", type=int, default=None)
    ap.add_argument("--files", nargs="*", default=["joint_train", "joint_val_key", "joint_ood_key", "joint_id_test"])
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cfg, summary, tr = load_run(Path(a.run), a.device)
    if a.checkpoint is not None:
        st = torch.load(Path(a.run) / f"checkpoint-{a.checkpoint}" / "state.pt", map_location=a.device,
                        weights_only=False)
        tr.load_trainable_state(st["trainable"])
    tok = load_tokenizer(cfg.tokenizer or cfg.models[cfg.reader])
    tr.pad = tok.pad_token_id
    data = Path(cfg.data_dir)
    for f in a.files:
        res = {"run": a.run, "condition": cfg.condition, "seed": summary["seed"], "checkpoint": a.checkpoint,
               "split": f, **head_acc(tr, tok, load_rows(data / f"{f}.jsonl")[:a.limit], a.device, a.batch)}
        print(json.dumps(res), flush=True)
        if a.json:
            Path(a.json).parent.mkdir(parents=True, exist_ok=True)
            with open(a.json, "a") as fh:
                fh.write(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
