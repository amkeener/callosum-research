#!/usr/bin/env python3
"""Two-gate H3 readout (README "H3 with two gates", prediction H5): the learned hide and write gates per split.

    python3 scripts/dl385/_tier2_gate_readout2.py <run dir> [--files joint_fresh_key dis_fresh_matched
        dis_fresh_mismatched] [--device cuda] [--batch 256] [--json PATH]

The bridged forward of the run (as eval). Hide gate g: mean over the pre-name span tokens (write_mask positions
without an aligned decision state, where the head's logits are the forced eos pattern). Write gate m: mean over the
aligned name positions, and the share with m < -0.1 (signed suppression) and |m| <= 0.1 (closed). Hide
pre-activation s (g = clamp(tanh(s), 0, 1)): mean and share s < 0 on the same positions (s < 0 = a dead gate, no
gradient).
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
def readout(tr, tok, rows, device, batch) -> dict:
    enc = encode(tok, rows, 256, vocab=tr.vocab)
    hide, write, pre = [], [], []
    mod0 = tr.cm.bus.readers[0][tr.reader]
    raw: dict = {}
    hooks = [g.register_forward_hook(lambda _m, _i, o: raw.__setitem__("s", o.detach()))
             for g in getattr(mod0, "hide_gates", {}).values()]
    for i in range(0, len(enc), batch):
        b = to_device(collate_train(enc[i:i + batch], tok.pad_token_id, tr.writer_steps), device)
        r = b["reader"]
        tr.cm(tr.reader, {k: r.get(k) for k in ("input_ids", "attention_mask", "write_mask", "slot_ids",
                                                 "step_index")}, tr._writer_inputs(b, train=False))
        mod = tr.cm.bus.readers[0][tr.reader]
        lg = next(iter(mod.last_logits.values())).float()
        wm = r["write_mask"].bool()
        lead = wm & (lg[..., -1] >= 1e3)
        aligned = wm & ~lead
        if mod.last_hide is not None:
            hide.append(mod.last_hide.float()[lead].cpu())
            if "s" in raw:
                pre.append(raw["s"].float().squeeze(-1)[lead].cpu())
        m = next(iter(mod.last_raw.values())).float().squeeze(-1)
        write.append(m[aligned].cpu())
    for hk in hooks:
        hk.remove()
    h = torch.cat(hide) if hide else torch.zeros(0)
    sp = torch.cat(pre) if pre else torch.zeros(0)
    w = torch.cat(write)
    return {"n_rows": len(enc), "hide_mean": round(h.mean().item(), 4) if h.numel() else None,
            "hide_gt_0.5": round((h > 0.5).float().mean().item(), 4) if h.numel() else None,
            "hide_pre_mean": round(sp.mean().item(), 4) if sp.numel() else None,
            "hide_pre_neg": round((sp < 0).float().mean().item(), 4) if sp.numel() else None,
            "write_mean": round(w.mean().item(), 4), "write_neg": round((w < -0.1).float().mean().item(), 4),
            "write_closed": round((w.abs() <= 0.1).float().mean().item(), 4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--files", nargs="*", default=["joint_fresh_key", "dis_fresh_matched", "dis_fresh_mismatched"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cfg, summary, tr = load_run(Path(a.run), a.device)
    tok = load_tokenizer(cfg.tokenizer or cfg.models[cfg.reader])
    tr.pad = tok.pad_token_id
    for f in a.files:
        res = {"run": a.run, "condition": cfg.condition, "seed": summary["seed"], "split": f,
               **readout(tr, tok, load_rows(Path(cfg.data_dir) / f"{f}.jsonl"), a.device, a.batch)}
        print(json.dumps(res), flush=True)
        if a.json:
            with open(a.json, "a") as fh:
                fh.write(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
