"""(c) LatentMAS-style KV-cache handoff between the frozen specialists (training-free, eval only).

    python -m callosum.eval.kv_handoff --a DIR --b DIR [--latent-steps M] [--keep all|latent] [--no-realign]
        [--files joint_ood_key joint_id_test] [--data data/tier1_v4] [--limit N] [--batch 64] [--results PATH]

LatentMAS (arXiv 2511.20639, `methods/latent_mas.py` run_batch, `models.py` generate_latent_batch; see
ai_docs/latentmas.md): the writer runs its prompt with a KV cache, takes M latent steps (its post-final-norm
last-layer state, realigned by W_a = (W_out^T W_out + 1e-5 I)^-1 W_out^T W_in and rescaled to the mean input-
embedding norm, fed back as the next input embedding), and hands its per-layer K/V to the next agent, which
reads its own prompt after that cache. `--keep all` = prompt + latent positions (sequential_info_only);
`--keep latent` = the M latent positions only (latent_only). LatentMAS has one model for every agent; here
the writer is specialist A and the reader specialist B (same architecture, different weights), so B reads
K/V that A's weights wrote. `--a` = B's own path is the lossless self-check (Theorem 3.3: a model reading
its own cache equals reading the text).

Rows go to the tier 1 results file with condition `latentmas-m{M}-{keep}` (`-self` for the self-check).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.eval.scoring import score_rows
from callosum.eval.tier1_eval import MAX_NEW_TOKENS, _git_head, _scratch, write_preds
from callosum.train.data import collate_prompt, encode, to_device
from callosum.train.trainees import load_tokenizer


def realign_matrix(model) -> tuple[torch.Tensor, torch.Tensor]:
    """W_a and the target norm, as LatentMAS `_build_latent_realign_matrix` (fp32)."""
    w_in = model.get_input_embeddings().weight.detach().float()
    w_out = model.get_output_embeddings().weight.detach().float()
    gram = w_out.T @ w_out + 1e-5 * torch.eye(w_out.shape[1], device=w_out.device)
    return torch.linalg.solve(gram, w_out.T @ w_in), w_in.norm(dim=1).mean()


def realign(h: torch.Tensor, w_a: torch.Tensor | None, target_norm: torch.Tensor) -> torch.Tensor:
    x = h.float()
    if w_a is not None:
        x = x @ w_a
    return (x * (target_norm / x.norm(dim=-1, keepdim=True).clamp_min(1e-6))).to(h.dtype)


def _cache_tensors(cache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    out = []
    for layer in cache.layers:
        k = getattr(layer, "keys", None)
        v = getattr(layer, "values", None)
        if k is None:
            k, v = layer.key_cache, layer.value_cache
        out.append((k, v))
    return out


def crop_last(cache, m: int):
    """A new cache holding only the last m positions of every layer (LatentMAS latent_only)."""
    from transformers import DynamicCache
    new = DynamicCache()
    for i, (k, v) in enumerate(_cache_tensors(cache)):
        new.update(k[:, :, -m:].contiguous(), v[:, :, -m:].contiguous(), i)
    return new


@torch.no_grad()
def writer_cache(a, ids: torch.Tensor, mask: torch.Tensor, m: int, w_a, target_norm):
    """A's prompt pass + m latent steps; returns (cache, mask over the cached positions)."""
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    out = a(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, output_hidden_states=True)
    cache, last = out.past_key_values, out.hidden_states[-1][:, -1]
    cmask = mask
    for _ in range(m):
        emb = realign(last, w_a, target_norm).unsqueeze(1)
        cmask = torch.cat([cmask, torch.ones_like(cmask[:, :1])], 1)
        pos = (cmask.sum(-1, keepdim=True) - 1)
        out = a(inputs_embeds=emb, attention_mask=cmask, position_ids=pos, past_key_values=cache,
                use_cache=True, output_hidden_states=True)
        cache, last = out.past_key_values, out.hidden_states[-1][:, -1]
    return cache, cmask


@torch.no_grad()
def handoff_generate(a, b, ids: torch.Tensor, mask: torch.Tensor, m: int, keep: str, w_a, target_norm,
                     pad_id: int, max_new_tokens: int = MAX_NEW_TOKENS) -> torch.Tensor:
    """B generates after A's cache; returns the generated tokens only (B, new)."""
    cache, cmask = writer_cache(a, ids, mask, m, w_a, target_norm)
    if keep == "latent":
        if m == 0:
            raise ValueError("--keep latent needs --latent-steps >= 1")
        cache, cmask = crop_last(cache, m), cmask[:, -m:]
    n_cached = cmask.shape[1]
    full_ids = torch.cat([torch.full((ids.shape[0], n_cached), pad_id, dtype=ids.dtype, device=ids.device), ids], 1)
    full_mask = torch.cat([cmask, mask], 1)
    gen = b.generate(input_ids=full_ids, attention_mask=full_mask, past_key_values=cache,
                     max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id)
    return gen[:, full_ids.shape[1]:]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--latent-steps", type=int, default=0)
    ap.add_argument("--keep", choices=["all", "latent"], default="all")
    ap.add_argument("--no-realign", action="store_true", help="W_a = I (norm rescale only)")
    ap.add_argument("--files", nargs="*", default=["joint_ood_key", "joint_id_test"])
    ap.add_argument("--data", default="data/tier1_v4")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--results", default=os.path.join(_scratch(), "tier1", "results.jsonl"))
    ap.add_argument("--preds-dir", default=os.path.join(_scratch(), "tier1", "preds"))
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM
    dtype = torch.float16 if torch.device(args.device).type == "cuda" else torch.float32
    tok = load_tokenizer(args.tokenizer)
    a = AutoModelForCausalLM.from_pretrained(args.a, dtype=dtype).to(args.device).eval()
    b = a if os.path.realpath(args.a) == os.path.realpath(args.b) else \
        AutoModelForCausalLM.from_pretrained(args.b, dtype=dtype).to(args.device).eval()
    w_a, target_norm = realign_matrix(a)
    if args.no_realign:
        w_a = None
    cond = f"latentmas-m{args.latent_steps}-{args.keep}" + ("-self" if a is b else "") + \
        ("-norealign" if args.no_realign else "")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = Path(args.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    for f in args.files:
        path = Path(args.data) / f"{f}.jsonl"
        rows = load_rows(path)[:args.limit] if args.limit else load_rows(path)
        enc = encode(tok, rows, 128)
        preds: dict[str, str] = {}
        for i in range(0, len(enc), args.batch):
            bt = to_device(collate_prompt(enc[i:i + args.batch], tok.pad_token_id, 0), args.device)
            r = bt["reader"]
            gen = handoff_generate(a, b, r["input_ids"], r["attention_mask"], args.latent_steps, args.keep,
                                   w_a, target_norm, tok.pad_token_id)
            preds.update(zip(bt["ids"], tok.batch_decode(gen, skip_special_tokens=True)))
        s = score_rows(rows, preds)
        write_preds(args.preds_dir, {"condition": cond}, f, rows, preds)
        row = {"condition": cond, "k": None, "seed": None, "split": f, "n": s["n"],
               "accuracy": round(s["accuracy"], 4), "no_answer": s["no_answer"],
               "checkpoint": f"a={args.a} b={args.b}", "latent_steps": args.latent_steps, "keep": args.keep,
               "eval_shuffle": False, "limit": args.limit, "git_head": _git_head(), "timestamp": stamp,
               "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{cond} {f:20s} n={s['n']:5d} acc={s['accuracy']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
