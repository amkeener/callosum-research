#!/usr/bin/env python3
"""Training-free channel, end to end (Andrew, 2026-10-25): A's probe decodes the digits, B gets the codebook.

    python3 scripts/dl385/_tf_pipeline.py <A dir> <B dir> [--a-layer 28] [--b-layer 4] [--fit-rows 800]
        [--files joint_ood_key joint_id_test] [--limit 1000] [--device cuda]

1. On --fit-rows joint_train items (training keys only): a ridge classifier over the 100 values from A's
   layer --a-layer state at each key's last token (standardised; lambda by 5-fold CV), and the fine
   class-mean codebook of B's block-3 literal states (`_classmean_patch.fit_means`).
2. On the test items: decode every key's value from A, write codebook[(key index, offset, decoded digit)]
   into B's key span, generate, score. Decode accuracy on the held-out keys is reported beside it.
The expected joint_ood_key is about 0.71 (codebook with true digits) x decode accuracy. This is the
LatentMAS-style training-free baseline done properly and the number a trained bridge must beat
(its own arm: condition c9tf). Nothing is trained; the codebook and the decoder never see a held-out key.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from _classmean_patch import fit_means, span_classes
from _cross_patch import _enc, hidden
from _patch_probe import Patcher
from _tap_probe import LAMS, _fit
from callosum.data.adapters import load_rows
from callosum.eval.scoring import score_rows
from callosum.eval.tier1_eval import MAX_NEW_TOKENS
from callosum.train.data import KEY, prompt_text, tok_spans
from callosum.train.trainees import load_tokenizer


@torch.no_grad()
def key_states(a, tok, rows, a_layer, batch, device):
    """-> X (N_keys, d) A's state at each key's last token, y (N_keys,) values, and (row index, key index)."""
    X, y, where = [], [], []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [prompt_text(r) for r in chunk]
        ids, mask, offs = _enc(tok, texts, device)
        ha = hidden(a, ids, mask, [a_layer])[a_layer]
        for r_i, (r, t) in enumerate(zip(chunk, texts)):
            spans = [(m.start(), m.end()) for m in KEY.finditer(t)]
            for ki, kt in enumerate(tok_spans(offs[r_i], spans)):
                X.append(ha[r_i, kt[-1]].float().cpu())
                y.append(VALUES[KEY.findall(t)[ki]])
                where.append((i + r_i, ki))
        print(f"  A states {i + len(chunk)}/{len(rows)}", file=sys.stderr, end="\r")
    return torch.stack(X), torch.tensor(y), where


def fit_decoder(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = ((X - mu) / sd).double()
    Y = torch.nn.functional.one_hot(y, 100).double()
    folds = torch.randperm(len(Z), generator=torch.Generator().manual_seed(0)).chunk(5)
    best, best_acc = LAMS[0], -1.0
    for lam in LAMS:
        acc = 0.0
        for f in folds:
            keep = torch.ones(len(Z), dtype=torch.bool)
            keep[f] = False
            W = _fit(Z[keep], Y[keep], lam)
            acc += ((Z[f] @ W).argmax(-1) == y[f]).float().mean().item() / len(folds)
        if acc > best_acc:
            best, best_acc = lam, acc
    return {"W": _fit(Z, Y, best), "mu": mu, "sd": sd, "lam": best, "cv_acc": best_acc}


def decode(dec, X):
    return ((((X - dec["mu"]) / dec["sd"]).double()) @ dec["W"]).argmax(-1)


@torch.no_grad()
def evaluate(b, tok, rows, decoded, means, b_layer, batch, device):
    """decoded: {(row index, key index): value}; the codebook is indexed with these values."""
    preds = {}
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [prompt_text(r) for r in chunk]
        ids, mask, offs = _enc(tok, texts, device)
        src = torch.zeros(ids.shape[0], ids.shape[1], next(iter(means.values())).shape[0], device=device)
        rr, kk = [], []
        for r_i, (t, o) in enumerate(zip(texts, offs)):
            fake = {k: decoded[(i + r_i, ki)] for ki, k in enumerate(KEY.findall(t))}
            entries, _, _ = span_classes(t, o, fake)
            for p, _, fine in entries:
                if fine in means:
                    src[r_i, p] = means[fine].to(device)
                    rr.append(r_i), kk.append(p)
        patcher = Patcher(b, b_layer)
        patcher.src = src.to(torch.float16 if ids.device.type == "cuda" else torch.float32)
        idx = (torch.tensor(rr, device=device), torch.tensor(kk, device=device))
        patcher.idx = (idx[0], idx[1], idx[1])
        gen = b.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                         pad_token_id=tok.pad_token_id)
        patcher.remove()
        out = tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
        preds.update({r["id"]: t for r, t in zip(chunk, out)})
        print(f"  eval {i + len(chunk)}/{len(rows)}", file=sys.stderr, end="\r")
    return score_rows(rows, preds)["accuracy"]


VALUES: dict[str, int] = {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--a-layer", type=int, default=28)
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
    a = AutoModelForCausalLM.from_pretrained(args.a, dtype=dtype).to(args.device).eval()
    b = AutoModelForCausalLM.from_pretrained(args.b, dtype=dtype).to(args.device).eval()
    VALUES.update({r["key"]: r["value"] for r in load_rows(Path(args.data) / "keys.jsonl")})
    fit_rows = load_rows(Path(args.data) / "joint_train.jsonl")[: args.fit_rows]
    X, y, _ = key_states(a, tok, fit_rows, args.a_layer, args.batch, args.device)
    dec = fit_decoder(X, y)
    means, _ = fit_means(b, tok, fit_rows, VALUES, args.b_layer, args.batch, args.device)
    print(f"\ndecoder: A layer {args.a_layer} (block {args.a_layer - 1}) at the key's last token, {len(y)} training key "
          f"occurrences, lambda {dec['lam']:g}, 5-fold CV value accuracy {dec['cv_acc']:.3f}; codebook: {len(means['fine'])} fine classes")
    print("| split | keys | decode acc (value) | pipeline (decoded digits -> codebook -> B) | codebook with true digits |\n|---|---|---|---|---|")
    for f in args.files:
        rows = load_rows(Path(args.data) / f"{f}.jsonl")[: args.limit]
        Xt, yt, where = key_states(a, tok, rows, args.a_layer, args.batch, args.device)
        pred = decode(dec, Xt)
        dacc = (pred == yt).float().mean().item()
        decoded = {w: int(v) for w, v in zip(where, pred.tolist())}
        truth = {w: int(v) for w, v in zip(where, yt.tolist())}
        acc = evaluate(b, tok, rows, decoded, means["fine"], args.b_layer, args.batch, args.device)
        ref = evaluate(b, tok, rows, truth, means["fine"], args.b_layer, args.batch, args.device)
        print(f"| {f} | {len(yt)} | {dacc:.3f} | **{acc:.3f}** | {ref:.3f} |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
