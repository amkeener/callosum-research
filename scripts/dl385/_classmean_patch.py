#!/usr/bin/env python3
"""Class-mean patching (Andrew, 2026-10-25): is B's number state at the key span a codebook?

    python3 scripts/dl385/_classmean_patch.py <B dir> [--b-layer 4] [--fit-rows 800]
        [--files joint_ood_key joint_id_test] [--limit 1000] [--device cuda]

B's literal-prompt states at block 3 (the patching ceiling, 0.95) are averaged over joint_train items
per class, then written into the key span of the test prompts using the key's TRUE digits (the codebook
side alone; A decodes the first digit at 0.99). Alignment as in patching (mode pad): value digits
right-aligned on the key digits, the leading key tokens take the state of the space before the value.
Classes:
  coarse  (offset from the span end, digit)  for digit positions;  (offset from the span end)  for leading tokens
  fine    the same, also keyed by the key's index in the expression (1st / 2nd / 3rd key)
Near the ceiling: the channel is ~13 bits per key (digit decode on A, codebook on B) and the dense target
should be the codebook. Poor: B's digit states are too context-dependent for a fixed write per digit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from _cross_patch import _enc, hidden
from _patch_probe import Patcher
from callosum.data.adapters import load_rows
from callosum.eval.scoring import score_rows
from callosum.eval.tier1_eval import MAX_NEW_TOKENS
from callosum.train.data import KEY, literal_prompt, prompt_text, tok_spans
from callosum.train.trainees import load_tokenizer


def span_classes(text: str, offs, values: dict[str, int]):
    """-> list of (key position, coarse class, fine class, literal position or None) for every key-span token."""
    lit, kspans, vspans = literal_prompt(text, values)
    ktoks = tok_spans(offs, kspans)
    out = []
    for ki, (m, kt) in enumerate(zip(KEY.finditer(text), ktoks)):
        v = str(values[m.group(0)])
        n = len(kt)
        for j, p in enumerate(kt):
            off = n - j  # 1 = last token
            if off <= len(v):
                digit = v[len(v) - off]
                coarse, fine = ("d", off, digit), ("d", ki, off, digit)
            else:
                coarse, fine = ("lead", off), ("lead", ki, off)
            out.append((p, coarse, fine))
    return out, lit, vspans


@torch.no_grad()
def fit_means(b, tok, rows, values, b_layer, batch, device):
    sums = {"coarse": {}, "fine": {}}
    counts = {"coarse": {}, "fine": {}}
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [prompt_text(r) for r in chunk]
        ids, mask, offs = _enc(tok, texts, device)
        cls = [span_classes(t, o, values) for t, o in zip(texts, offs)]
        lids, lmask, loffs = _enc(tok, [c[1] for c in cls], device)
        hb = hidden(b, lids, lmask, [b_layer])[b_layer].float()
        for r_i, (entries, _, vspans) in enumerate(cls):
            vtoks = tok_spans(loffs[r_i], vspans)
            # literal position per span token: digits -> aligned value token; leading -> token before the value
            keys_entries: dict[int, list] = {}
            for p, coarse, fine in entries:
                ki = fine[1]
                keys_entries.setdefault(ki, []).append((p, coarse, fine))
            for ki, ents in keys_entries.items():
                vt = vtoks[ki]
                for p, coarse, fine in ents:
                    off = coarse[1]
                    lp = vt[len(vt) - off] if coarse[0] == "d" and off <= len(vt) else max(vt[0] - 1, 0)
                    h = hb[r_i, lp].cpu()
                    for kind, c in (("coarse", coarse), ("fine", fine)):
                        sums[kind][c] = sums[kind].get(c, 0) + h
                        counts[kind][c] = counts[kind].get(c, 0) + 1
        print(f"  fit {i + len(chunk)}/{len(rows)}", file=sys.stderr, end="\r")
    means = {k: {c: sums[k][c] / counts[k][c] for c in sums[k]} for k in sums}
    return means, counts


@torch.no_grad()
def evaluate(b, tok, rows, values, means, kind, b_layer, batch, device):
    preds, missing = {}, 0
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [prompt_text(r) for r in chunk]
        ids, mask, offs = _enc(tok, texts, device)
        src = torch.zeros(ids.shape[0], ids.shape[1], next(iter(means[kind].values())).shape[0], device=device)
        rr, kk = [], []
        for r_i, (t, o) in enumerate(zip(texts, offs)):
            entries, _, _ = span_classes(t, o, values)
            for p, coarse, fine in entries:
                c = coarse if kind == "coarse" else fine
                if c in means[kind]:
                    src[r_i, p] = means[kind][c].to(device)
                    rr.append(r_i), kk.append(p)
                else:
                    missing += 1
        patcher = Patcher(b, b_layer)
        patcher.src = src.to(torch.float16 if ids.device.type == "cuda" else torch.float32)
        idx = (torch.tensor(rr, device=device), torch.tensor(kk, device=device))
        patcher.idx = (idx[0], idx[1], idx[1])
        gen = b.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                         pad_token_id=tok.pad_token_id)
        patcher.remove()
        out = tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
        preds.update({r["id"]: t for r, t in zip(chunk, out)})
        print(f"  eval {kind} {i + len(chunk)}/{len(rows)}", file=sys.stderr, end="\r")
    return score_rows(rows, preds)["accuracy"], missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("b")
    ap.add_argument("--b-layer", type=int, default=4)
    ap.add_argument("--fit-rows", type=int, default=800)
    ap.add_argument("--files", nargs="*", default=["joint_ood_key", "joint_id_test"])
    ap.add_argument("--data", default="data/tier1")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=100)
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM
    dtype = torch.float16 if torch.device(args.device).type == "cuda" else torch.float32
    tok = load_tokenizer("Qwen/Qwen3-0.6B")
    tok.padding_side = "left"
    b = AutoModelForCausalLM.from_pretrained(args.b, dtype=dtype).to(args.device).eval()
    values = {r["key"]: r["value"] for r in load_rows(Path(args.data) / "keys.jsonl")}
    fit_rows = load_rows(Path(args.data) / "joint_train.jsonl")[: args.fit_rows]
    means, counts = fit_means(b, tok, fit_rows, values, args.b_layer, args.batch, args.device)
    print(f"\nclass means from {len(fit_rows)} joint_train rows at B layer {args.b_layer} (block {args.b_layer - 1}): "
          f"{len(means['coarse'])} coarse classes (min count {min(counts['coarse'].values())}), "
          f"{len(means['fine'])} fine classes (min count {min(counts['fine'].values())})")
    print("| classes | " + " | ".join(args.files) + " |\n|---|" + "---|" * len(args.files))
    for kind in ("coarse", "fine"):
        cells, miss = [], 0
        for f in args.files:
            rows = load_rows(Path(args.data) / f"{f}.jsonl")[: args.limit]
            acc, m = evaluate(b, tok, rows, values, means, kind, args.b_layer, args.batch, args.device)
            cells.append(acc)
            miss += m
        print(f"| {kind} | " + " | ".join(f"{c:.3f}" for c in cells) + f" |  (unmatched span tokens: {miss})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
