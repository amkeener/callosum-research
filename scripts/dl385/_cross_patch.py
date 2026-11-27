#!/usr/bin/env python3
"""Cross-depth patch, no bridge (Andrew, 2026-10-25): A's late-layer key-span states into B's block 3.

    python3 scripts/dl385/_cross_patch.py <A dir> <B dir> [--a-layers 25 27 28] [--b-layer 4]
        [--fit-rows 800] [--lams 1 10 100 1000] [--files joint_ood_key joint_id_test] [--limit 1000]

A and B both branched from Qwen3-0.6B, so their residual streams share a basis; A (inline recall)
holds the key's value at the key token in blocks 24-27. Both read the same joint prompt, so the key
span sits at the same positions in both. Two handoffs, scored by B's answers:
  direct   B.h[block 3][span] <- A.h[layer][span]
  linear   B.h[block 3][span] <- W A.h[layer][span] + b, W fitted by ridge regression (standardised
           per dim, lambda by held-out MSE) on --fit-rows joint_train items whose target is B's own
           state on the literal prompt at the patching alignment (`align_pairs`, mode pad). The fit
           never sees a held-out key; joint_ood_key is the test. The fit's held-out standardised MSE
           per dim is reported next to the tolerance table (0.2 sd of noise -> 0.04 accuracy).
Layer L = hidden_states[L] (L = block L-1 output; 28 = final block output, before the final norm).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from _patch_probe import Patcher
from callosum.data.adapters import load_rows
from callosum.eval.scoring import score_rows
from callosum.eval.tier1_eval import MAX_NEW_TOKENS
from callosum.train.data import align_pairs, key_spans, literal_prompt, prompt_text, tok_spans
from callosum.train.trainees import load_tokenizer


def _enc(tok, texts, device):
    e = tok(texts, add_special_tokens=False, return_offsets_mapping=True, padding=True, return_tensors="pt")
    offs = [[(s, ee) if m else (0, 0) for (s, ee), m in zip(o.tolist(), am.tolist())]
            for o, am in zip(e["offset_mapping"], e["attention_mask"])]
    return e["input_ids"].to(device), e["attention_mask"].to(device), offs


@torch.no_grad()
def hidden(model, ids, mask, layers):
    hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
    return {L: hs[L] for L in layers}


@torch.no_grad()
def collect_fit(a, b, tok, rows, values, a_layers, b_layer, batch, device):
    """X[L] (P, d): A's state at every key-span token; Y (P, d): B's literal state at the aligned position."""
    X = {L: [] for L in a_layers}
    Y = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [prompt_text(r) for r in chunk]
        lit = [literal_prompt(t, values) for t in texts]
        ids, mask, offs = _enc(tok, texts, device)
        lids, lmask, loffs = _enc(tok, [t for t, _, _ in lit], device)
        ha = hidden(a, ids, mask, a_layers)
        hb = hidden(b, lids, lmask, [b_layer])[b_layer]
        for r_i, (_, ks, vs) in enumerate(lit):
            pairs = align_pairs(tok_spans(offs[r_i], ks), tok_spans(loffs[r_i], vs))
            kp = torch.tensor([p for p, _ in pairs], device=device)
            lp = torch.tensor([q for _, q in pairs], device=device)
            for L in a_layers:
                X[L].append(ha[L][r_i, kp].float().cpu())
            Y.append(hb[r_i, lp].float().cpu())
        print(f"  fit {i + len(chunk)}/{len(rows)}", file=sys.stderr, end="\r")
    return {L: torch.cat(v) for L, v in X.items()}, torch.cat(Y)


def fit_ridge(X, Y, lams):
    """Standardised ridge with a held-out fifth; returns (W, bx, sx, my, sy, lam, heldout MSE per dim in sd units)."""
    n = len(X)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=g)
    te, tr = perm[: n // 5], perm[n // 5:]
    mx, sx = X[tr].mean(0), X[tr].std(0) + 1e-6
    my, sy = Y[tr].mean(0), Y[tr].std(0) + 1e-6
    Zx, Zy = ((X - mx) / sx).double(), ((Y - my) / sy).double()
    d = X.shape[1]
    G = Zx[tr].T @ Zx[tr]
    R = Zx[tr].T @ Zy[tr]
    best = None
    for lam in lams:
        W = torch.linalg.solve(G + lam * torch.eye(d, dtype=G.dtype), R)
        mse = (Zx[te] @ W - Zy[te]).pow(2).mean().item()
        if best is None or mse < best[1]:
            best = (W, mse, lam)
    W, mse, lam = best
    base = Zy[te].pow(2).mean().item()  # predicting the mean
    return {"W": W.float(), "mx": mx, "sx": sx, "my": my, "sy": sy, "lam": lam, "mse": mse, "base": base}


def apply_map(fit, h):
    z = (h.float() - fit["mx"].to(h.device)) / fit["sx"].to(h.device)
    return fit["my"].to(h.device) + fit["sy"].to(h.device) * (z @ fit["W"].to(h.device))


@torch.no_grad()
def evaluate(a, b, tok, rows, a_layer, b_layer, fit, batch, device):
    preds = {}
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [prompt_text(r) for r in chunk]
        ids, mask, offs = _enc(tok, texts, device)
        ha = hidden(a, ids, mask, [a_layer])[a_layer]
        src = apply_map(fit, ha).to(ha.dtype) if fit is not None else ha
        rr, kk = [], []
        for r_i, t in enumerate(texts):
            for p, s in enumerate(key_spans(t, offs[r_i])):
                if s:
                    rr.append(r_i), kk.append(p)
        patcher = Patcher(b, b_layer)
        patcher.src = src
        idx = (torch.tensor(rr, device=device), torch.tensor(kk, device=device))
        patcher.idx = (idx[0], idx[1], idx[1])
        gen = b.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                         pad_token_id=tok.pad_token_id)
        patcher.remove()
        out = tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
        preds.update({r["id"]: t for r, t in zip(chunk, out)})
        print(f"  eval {i + len(chunk)}/{len(rows)}", file=sys.stderr, end="\r")
    return score_rows(rows, preds)["accuracy"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--a-layers", type=int, nargs="*", default=[25, 27, 28])
    ap.add_argument("--b-layer", type=int, default=4)
    ap.add_argument("--fit-rows", type=int, default=800)
    ap.add_argument("--lams", type=float, nargs="*", default=[1.0, 10.0, 100.0, 1000.0, 10000.0])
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
    values = {r["key"]: r["value"] for r in load_rows(Path(args.data) / "keys.jsonl")}
    fit_rows = load_rows(Path(args.data) / "joint_train.jsonl")[: args.fit_rows]
    X, Y = collect_fit(a, b, tok, fit_rows, values, args.a_layers, args.b_layer, args.batch, args.device)
    fits = {L: fit_ridge(X[L], Y, args.lams) for L in args.a_layers}
    print(f"\nfit on {len(fit_rows)} joint_train rows = {len(Y)} span pairs; target B layer {args.b_layer} (block {args.b_layer - 1})")
    print("| A layer (block) | lambda | held-out MSE per dim (sd units) | mean-only baseline |\n|---|---|---|---|")
    for L in args.a_layers:
        f = fits[L]
        print(f"| {L} (block {L - 1}) | {f['lam']:g} | {f['mse']:.3f} | {f['base']:.3f} |")
    evals = {f: load_rows(Path(args.data) / f"{f}.jsonl")[: args.limit] for f in args.files}
    print("\n| handoff | " + " | ".join(args.files) + " |\n|---|" + "---|" * len(args.files))
    for L in args.a_layers:
        for name, fit in (("direct", None), ("linear", fits[L])):
            cells = [evaluate(a, b, tok, evals[f], L, args.b_layer, fit, args.batch, args.device) for f in args.files]
            print(f"| A {L} (block {L - 1}) -> B block {args.b_layer - 1}, {name} | " + " | ".join(f"{c:.3f}" for c in cells) + " |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
