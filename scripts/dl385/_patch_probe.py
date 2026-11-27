#!/usr/bin/env python3
"""Activation patching: the latent-level c6o ceiling for a frozen B (Andrew, 2026-10-25).

    python3 scripts/dl385/_patch_probe.py <B dir> [--file joint_ood_key] [--limit 1000]
        [--layers 0 1 2 ...] [--device cuda] [--batch 100]

Run B on the literal-value version of each joint item (c6o's prompt) and record its hidden states
at layer L; run B on the key version with the literal-run states patched in at the key-token
positions (nothing else changes); generate; score. This is what a bridge would achieve if it wrote
the perfect delta at that tap and position: if patching at some layer recovers most of c6o (97.5)
the bridge has a transport problem there; if only the embedding layer works the taps must move to
the bottom of B; if nothing works a frozen B cannot integrate operands delivered as hidden-state
deltas on this task.

Layer L = hidden_states[L]: 0 = embedding output, L = output of block L-1 (the bus taps B at blocks
7 / 14 / 21 = layers 8 / 15 / 22). Alignment of a value span onto a key span (Qwen3 splits
" K0714" into " K" 0 7 1 4 and " 19" into " " 1 9):
  tail  value digits onto the last key digits; the leading key tokens keep their key-run states
  pad   as tail, and the leading key tokens get the literal run's state of the space before the value
Baselines on the same rows: none (key prompt, no patch) and literal (c6o).
--noise S: Gaussian noise with per-dim std S x sd_dim (sd over the literal batch's tokens at that layer)
is added to the patched states, i.e. a per-dim MSE of S^2 in standardised units: the tolerance of B's
integration to an approximate write (2026-10-25, after the aux-only check reached MSE 0.40 and scored 0).
--pca R: the patched states are replaced by their projection onto the top-R principal components of the
literal batch's span states at that layer (plus the mean): does a low-dimensional write suffice?
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.eval.scoring import score_rows
from callosum.eval.tier1_eval import MAX_NEW_TOKENS
from callosum.train.data import align_pairs, literal_prompt, prompt_text
from callosum.train.data import tok_spans as _tok_spans
from callosum.train.trainees import load_tokenizer



def literal(row: dict, values: dict[str, int]):
    """-> literal prompt, key char spans, value char spans (shared with the dense target, data.py)."""
    return literal_prompt(prompt_text(row), values)


def tok_spans(offs, mask, spans):
    offs = [(s, e) if m else (0, 0) for (s, e), m in zip(offs, mask)]
    return _tok_spans(offs, spans)


def pairs(kt, vt, mode):
    return align_pairs(kt, vt, mode)


class Patcher:
    def __init__(self, model, layer: int):
        mod = model.model.embed_tokens if layer == 0 else model.model.layers[layer - 1]
        self.h = mod.register_forward_hook(self._hook)
        self.src: torch.Tensor | None = None  # (B, T, d) literal-run states at `layer`
        self.idx: tuple | None = None         # (rows, key positions, literal positions)

    def _hook(self, module, args, output):
        if self.src is None or output.shape[1] == 1:  # decode steps: nothing to patch
            return None
        out = output.clone()
        r, kp, lp = self.idx
        out[r, kp] = self.src[r, lp].to(out.dtype)
        return out

    def remove(self):
        self.h.remove()


@torch.no_grad()
def run(model, tok, rows, values, layer: int | None, mode: str, batch: int, device,
        noise: float = 0.0, pca: int = 0) -> dict[str, str]:
    preds = {}
    g = torch.Generator(device=device).manual_seed(0)
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        lit = [literal(r, values) for r in chunk]
        ktexts = [prompt_text(r) for r in chunk]
        ltexts = [t for t, _, _ in lit]
        texts = ltexts if layer == "literal" else ktexts
        enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True, padding=True,
                  return_tensors="pt")
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        patcher = None
        if isinstance(layer, int):
            lenc = tok(ltexts, add_special_tokens=False, return_offsets_mapping=True, padding=True,
                       return_tensors="pt")
            hs = model(input_ids=lenc["input_ids"].to(device),
                       attention_mask=lenc["attention_mask"].to(device),
                       output_hidden_states=True).hidden_states[layer]
            if noise > 0:
                hf = hs.float()
                sd = hf[lenc["attention_mask"].bool().to(device)].std(0)
                hs = (hf + noise * sd * torch.randn(hf.shape, generator=g, device=device)).to(hs.dtype)
            rr, kk, ll = [], [], []
            if pca > 0:  # fit on this batch's value-span tokens, project every literal state
                span = torch.zeros(hs.shape[:2], dtype=torch.bool, device=device)
                for b, (_, _, vs) in enumerate(lit):
                    for toks in tok_spans(lenc["offset_mapping"][b].tolist(), lenc["attention_mask"][b].tolist(), vs):
                        span[b, toks] = True
                X = hs.float()[span]
                mu = X.mean(0)
                _, _, Vt = torch.linalg.svd(X - mu, full_matrices=False)
                P = Vt[:pca].T @ Vt[:pca]
                hs = (mu + (hs.float() - mu) @ P).to(hs.dtype)
            for b, (_, ks, vs) in enumerate(lit):
                kt = tok_spans(enc["offset_mapping"][b].tolist(), enc["attention_mask"][b].tolist(), ks)
                vt = tok_spans(lenc["offset_mapping"][b].tolist(), lenc["attention_mask"][b].tolist(), vs)
                for kp, lp in pairs(kt, vt, mode):
                    rr.append(b), kk.append(kp), ll.append(lp)
            patcher = Patcher(model, layer)
            patcher.src = hs
            patcher.idx = tuple(torch.tensor(x, device=device) for x in (rr, kk, ll))
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS,
                             do_sample=False, pad_token_id=tok.pad_token_id)
        if patcher:
            patcher.remove()
        texts_out = tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
        preds.update({r["id"]: t for r, t in zip(chunk, texts_out)})
        print(f"  {layer} {mode} {i + len(chunk)}/{len(rows)}", file=sys.stderr, end="\r")
    return preds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("b")
    ap.add_argument("--file", default="joint_ood_key")
    ap.add_argument("--data", default="data/tier1")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--layers", type=int, nargs="*", default=[0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 22, 25])
    ap.add_argument("--modes", nargs="*", default=["tail", "pad"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--noise", type=float, nargs="*", default=[0.0], help="per-dim noise std in sd units")
    ap.add_argument("--pca", type=int, nargs="*", default=[0], help="project patched states onto top-R PCs")
    a = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32
    tok = load_tokenizer("Qwen/Qwen3-0.6B")
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.b, dtype=dtype).to(a.device).eval()
    values = {r["key"]: r["value"] for r in load_rows(Path(a.data) / "keys.jsonl")}
    rows = load_rows(Path(a.data) / f"{a.file}.jsonl")[:a.limit]
    # record the token split and the alignment of the first row
    lt, ks, vs = literal(rows[0], values)
    for text, spans in ((prompt_text(rows[0]), ks), (lt, vs)):
        e = tok([text], add_special_tokens=False, return_offsets_mapping=True)
        toks = tok.convert_ids_to_tokens(e["input_ids"][0])
        print(repr(text), toks, tok_spans(e["offset_mapping"][0], [1] * len(toks), spans))
    print(f"\n{a.file} n={len(rows)} B={a.b}\n| layer (block) | " + " | ".join(a.modes) + " |\n|---|" + "---|" * len(a.modes))
    for name in ("none", "literal"):
        acc = score_rows(rows, run(model, tok, rows, values, name, "-", a.batch, a.device))["accuracy"]
        print(f"| {name} | " + " | ".join(f"{acc:.3f}" for _ in a.modes) + " |", flush=True)
    for layer in a.layers:
        for nz in a.noise:
            for r in a.pca:
                cells = [score_rows(rows, run(model, tok, rows, values, layer, m, a.batch, a.device, nz, r))["accuracy"]
                         for m in a.modes]
                tag = ("emb" if layer == 0 else f"block {layer - 1}") + (f", noise {nz:g}" if nz else "") + \
                    (f", pca {r}" if r else "")
                print(f"| {layer} ({tag}) | " + " | ".join(f"{c:.3f}" for c in cells) + " |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
