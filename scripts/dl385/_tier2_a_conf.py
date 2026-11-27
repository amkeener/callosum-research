#!/usr/bin/env python3
"""Tier 2 C6-tau input (Andrew 2026-10-29): A2's own confidence in the name it hands over, per row.

    python3 scripts/dl385/_tier2_a_conf.py <bridge run dir (a_unembed, temperature 1)> [--files confab_fresh
        joint_fresh_key] [--device cuda] [--batch 256] [--out DIR]

The bridged forward of the run (as eval: no teacher forcing). At every aligned span position (A2's decision states;
the leading positions carry the forced eos logits and are skipped) A2's head gives a distribution p over the name
tokens. Per row, over those positions:
  pmax_min   min of max p        pmax_mean  mean of max p      logp_sum  sum of log max p (the name's probability)
  margin_min min of (top-1 - top-2) p                           neg_ent   minus the mean entropy
A text channel that sends "unknown" below a threshold on one of these is C6-tau; the risk-coverage script sweeps it.
Rows with no aligned position get -inf on every score. Writes <out>/<condition>-aconf-<file>.jsonl.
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

SCORES = ("pmax_min", "pmax_mean", "logp_sum", "margin_min", "neg_ent")


@torch.no_grad()
def a_conf(tr, tok, rows, device, batch) -> list[dict]:
    enc = encode(tok, rows, 256, vocab=tr.vocab)
    out = []
    for i in range(0, len(enc), batch):
        chunk = enc[i:i + batch]
        b = to_device(collate_train(chunk, tok.pad_token_id, tr.writer_steps), device)
        r = b["reader"]
        tr.cm(tr.reader, {k: r.get(k) for k in ("input_ids", "attention_mask", "write_mask", "slot_ids",
                                                 "step_index")}, tr._writer_inputs(b, train=False))
        lg = next(iter(tr.cm.bus.readers[0][tr.reader].last_logits.values())).float()
        aligned = r["write_mask"].bool() & (lg[..., -1] < 1e3)
        p = lg.softmax(-1)
        top = p.topk(2, -1).values
        ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
        for j, e in enumerate(chunk):
            m = aligned[j]
            if not m.any():
                out.append({"id": e.id, "n_steps": 0, **{s: float("-inf") for s in SCORES}})
                continue
            pm, mg, en = top[j, m, 0], top[j, m, 0] - top[j, m, 1], ent[j, m]
            out.append({"id": e.id, "n_steps": int(m.sum()), "pmax_min": pm.min().item(),
                        "pmax_mean": pm.mean().item(), "logp_sum": pm.clamp_min(1e-12).log().sum().item(),
                        "margin_min": mg.min().item(), "neg_ent": -en.mean().item()})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--files", nargs="*", default=["confab_fresh", "joint_fresh_key"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out", default="./scratch/tier2/a_conf")
    a = ap.parse_args(argv)
    cfg, _, tr = load_run(Path(a.run), a.device)
    if cfg.bus.head_temp != 1.0:
        raise SystemExit("a_conf reads A2's head at temperature 1: pass a T = 1 run (c3argmax-tier2)")
    tok = load_tokenizer(cfg.tokenizer or cfg.models[cfg.reader])
    tr.pad = tok.pad_token_id
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in a.files:
        res = a_conf(tr, tok, load_rows(Path(cfg.data_dir) / f"{f}.jsonl"), a.device, a.batch)
        (out / f"{cfg.condition}-aconf-{f}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in res))
        print(f"{f}: {len(res)} rows, no aligned step {sum(x['n_steps'] == 0 for x in res)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
