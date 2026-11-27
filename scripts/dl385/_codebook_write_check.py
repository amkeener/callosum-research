#!/usr/bin/env python3
"""Why does the bus's codebook write at block 3 score 0.02 where patching the same class means scores 0.77?

    python3 scripts/dl385/_codebook_write_check.py <run dir> [--slots 0] [--files joint_id_test joint_ood_key]
        [--limit 2000] [--device cuda] [--batch 100]

The aux-only run (c3cbaux, digit CE 0.145) and the trained C3 (c3v4) both collapse when slot 0 is forced
to m = 1 (0.023 / 0.033), yet `_classmean_patch.py` writes the same codebook means at the same block and
gets 0.766. The write differs from the patch in (a) the soft digit mix (softmax of the digit head's
logits instead of a one-hot), (b) the context correction, and (c) the standardise / de-standardise
round trip. This evaluates the forced write (other slots m = 0) in four modes:

    soft     the write as trained (softmax mix + correction)
    hard     one-hot of the digit head's argmax (+ correction)
    oracle   one-hot of the true class (the value digit at the span's last token, "leading" elsewhere)
    *-nocorr the same three with the correction zeroed; oracle-nocorr = the codebook mean alone through
             the bus path, soft-/hard-nocorr = what the trained digit head delivers without the correction

oracle-nocorr should equal the patch (0.766). If it does, the mode that first drops tells which of
(a) / (b) is the loss; if it does not, the loss is in the bus path itself (c). Results are printed only.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.eval.scoring import score_rows
from callosum.eval.tier1_eval import MAX_NEW_TOKENS, load_run
from callosum.train.data import collate_prompt, encode, prompt_text, to_device
from callosum.train.trainees import load_tokenizer

KEY = re.compile(r"K\d{4}")
MODES = ("soft", "hard", "oracle", "soft-nocorr", "hard-nocorr", "oracle-nocorr")
STATE: dict = {"mode": "soft", "digits": None}   # digits: (B, T) long, true class per span token, -1 elsewhere


class DigitOverride(torch.nn.Module):
    """Wraps a reader's digit head: returns the trained logits, or a one-hot of the argmax / true class."""

    def __init__(self, head: torch.nn.Module):
        super().__init__()
        self.head = head

    def forward(self, ctx):
        logits = self.head(ctx)
        mode = STATE["mode"]
        if mode == "soft":
            return logits
        if mode == "soft-nocorr":
            return logits
        if mode.startswith("hard"):
            cls = logits.argmax(-1)
        else:
            d = STATE["digits"]
            if d is None or d.shape != logits.shape[:2]:
                return logits          # KV-cache decode steps: the span mask is all False there anyway
            cls = d.clamp_min(0).to(logits.device)
        return torch.nn.functional.one_hot(cls, logits.shape[-1]).to(logits.dtype) * 1e4


class CorrOverride(torch.nn.Module):
    def __init__(self, corr: torch.nn.Module):
        super().__init__()
        self.corr = corr

    def forward(self, x):
        out = self.corr(x)
        return torch.zeros_like(out) if STATE["mode"].endswith("nocorr") else out


def true_digits(texts: list[str], slot_ids: torch.Tensor, values: dict[str, int]) -> torch.Tensor:
    """Class per span token from its slot id (key index, offset from the span end): the value digit at
    offset 1, 10 (leading) elsewhere; -1 off the span. Matches `callosum.train.data.span_class`."""
    out = torch.full_like(slot_ids, -1)
    for b, t in enumerate(texts):
        vals = [values[k] for k in KEY.findall(t)]
        for p in (slot_ids[b] >= 0).nonzero().flatten().tolist():
            s = int(slot_ids[b, p])
            ki, off = s // 11, s % 11
            out[b, p] = vals[min(ki, len(vals) - 1)] if off == 1 else 10
    return out


@torch.no_grad()
def evaluate(tr, tok, rows, values, device, batch):
    enc = encode(tok, rows, 128)
    preds = {}
    for i in range(0, len(enc), batch):
        items = enc[i:i + batch]
        b = to_device(collate_prompt(items, tok.pad_token_id), device)
        STATE["digits"] = true_digits([prompt_text(r) for r in rows[i:i + batch]], b["reader"]["slot_ids"].cpu(), values)
        gen = tr.generate(b, MAX_NEW_TOKENS)
        n_in = b["reader"]["input_ids"].shape[1]
        preds.update(zip(b["ids"], tok.batch_decode(gen[:, n_in:], skip_special_tokens=True)))
        print(f"  {i + len(items)}/{len(rows)}", file=sys.stderr, end="\r")
    return score_rows(rows, preds)["accuracy"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--slots", type=int, nargs="*", default=[0])
    ap.add_argument("--files", nargs="*", default=["joint_id_test", "joint_ood_key"])
    ap.add_argument("--data", default="data/tier1")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=100)
    a = ap.parse_args(argv)
    cfg, summary, tr = load_run(Path(a.run), a.device)
    if cfg.bus.write != "codebook":
        print("not a codebook-write run", file=sys.stderr)
        return 2
    tok = load_tokenizer(cfg.tokenizer)
    tr.pad = tok.pad_token_id
    values = {r["key"]: r["value"] for r in load_rows(Path(a.data) / "keys.jsonl")}
    for readers in tr.cm.bus.readers:
        for mod in readers.values():
            for w in list(mod.digit_head.keys()):
                mod.digit_head[w] = DigitOverride(mod.digit_head[w])
                if mod.corr is not None:       # corr_cap 0 (c3v4nc, aligned reader): no correction to zero
                    mod.corr[w] = CorrOverride(mod.corr[w])
    print(f"run {a.run} ({cfg.condition}); forced m = 1 on slots {a.slots}, other slots 0; {a.limit} rows per split")
    print("| split | learned (no force) | " + " | ".join(MODES) + " |\n|---|---|" + "---|" * len(MODES))
    for f in a.files:
        rows = load_rows(Path(a.data) / f"{f}.jsonl")[:a.limit]
        STATE["mode"] = "soft"
        tr.cm.bus.set_force_gate(None)
        cells = [evaluate(tr, tok, rows, values, a.device, a.batch)]
        tr.cm.bus.set_force_gate(1.0, a.slots)
        for mode in MODES:
            STATE["mode"] = mode
            cells.append(evaluate(tr, tok, rows, values, a.device, a.batch))
        tr.cm.bus.set_force_gate(None)
        print(f"| {f} | " + " | ".join(f"{c:.3f}" for c in cells) + " |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
