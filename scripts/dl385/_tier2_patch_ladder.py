#!/usr/bin/env python3
"""Tier 2 patch ladder (Andrew 2026-10-29): where does B lose a name written as hidden states?

    python3 scripts/dl385/_tier2_patch_ladder.py <B dir> [--file joint_ood_key] [--limit 1000]
        [--layers 0 1 2 3 4 8] [--fit-rows 12792] [--device cuda] [--batch 250] [--json out.json]

The tier 1 patching probe on names. B runs on the literal prompt (the bridge entity's name in place of the A-hop
phrase, c6o's prompt) and its states at layer L are written into the key prompt's span at the prefill; generate,
score. Layer L = hidden_states[L]: 0 = embeddings, L = output of block L-1 (the bus taps B at blocks 3 / 7 / 14 =
layers 4 / 8 / 15). Alignment = the bridge's (`align_pairs`, `token_pair_classes`): name tokens right-aligned on
the span end, the leading span tokens take the state of the token before the name. Per layer, seven cells:
  exact/pad    the literal run's own states at every span token (what a perfect context-aware write delivers)
  exact/names  name positions only; the leading span tokens keep the key run's states
  exact/drop   name positions only; the leading span tokens are masked out of B's attention (positions close up,
               so at the embeddings this is the literal prompt)
  mean/pad     the class mean (span offset, true name token; leading by offset) over --fit-rows joint_train
               literal runs: the bridge's codebook with A's tokens 100% right (the pipeline's ceiling)
  mean/names   the codebook on the name positions only
  mean/drop    the codebook on the name positions, leading masked
  mix/pad      the codebook on the name positions, the literal run's exact state on the leading ones
exact >> mean at block 3: averaging is the loss (the write needs context). exact low at block 3 but high at the
embeddings / block 1: the write is too late for B to assemble the name. At layer 0 mean = exact on name tokens
(embeddings are context-free), the check on the alignment. Baselines on the same rows: none, literal (c6o).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.eval.scoring import score_rows
from callosum.eval.tier1_eval import MAX_NEW_TOKENS
from callosum.train.data import _pad, encode, entity_vocab
from callosum.train.trainees import load_tokenizer


def name_pairs(e, n_cls: int):
    """-> (pairs, classes) with the leading span tokens dropped (class token = n_cls - 1)."""
    keep = [i for i, c in enumerate(e.cls) if c % n_cls != n_cls - 1]
    return [e.pairs[i] for i in keep], [e.cls[i] for i in keep]


@torch.no_grad()
def literal_states(model, items, pad, layers, device):
    lids, lmask = _pad([e.lit for e in items], pad, left=False)  # right padding: literal positions unshifted
    hs = model(input_ids=lids.to(device), attention_mask=lmask.to(device), output_hidden_states=True).hidden_states
    return {L: hs[L] for L in layers}


@torch.no_grad()
def fit_means(model, enc, pad, layers, n_classes, batch, device):
    d = model.config.hidden_size
    sums = {L: torch.zeros(n_classes, d, device=device) for L in layers}
    counts = torch.zeros(n_classes, device=device)
    for i in range(0, len(enc), batch):
        items = [e for e in enc[i:i + batch] if e.lit]
        hs = literal_states(model, items, pad, layers, device)
        rr = torch.tensor([b for b, e in enumerate(items) for _ in e.pairs], device=device)
        lp = torch.tensor([p for e in items for _, p in e.pairs], device=device)
        cls = torch.tensor([c for e in items for c in e.cls], device=device)
        for L in layers:
            sums[L].index_add_(0, cls, hs[L][rr, lp].float())
        counts.index_add_(0, cls, torch.ones_like(cls, dtype=torch.float))
        print(f"  fit {i + len(items)}/{len(enc)}", file=sys.stderr, end="\r")
    seen = counts > 0
    out = {}
    for L in layers:
        m = sums[L] / counts.clamp_min(1).unsqueeze(-1)
        m[~seen] = sums[L].sum(0) / counts.sum()
        out[L] = m
    return out, int(seen.sum())


class Patch:
    """Writes src (P, d) at (rows, positions) of a block's output on the prefill (decode steps pass through)."""

    def __init__(self, model, layer: int, rows, pos, src):
        mod = model.model.embed_tokens if layer == 0 else model.model.layers[layer - 1]
        self.rows, self.pos, self.src = rows, pos, src
        self.h = mod.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] == 1:
            return None
        h = h.clone()
        h[self.rows, self.pos] = self.src.to(h.dtype)
        return (h, *output[1:]) if isinstance(output, tuple) else h


@torch.no_grad()
def run(model, tok, enc, n_cls, layer, source, mode, means, batch, device) -> dict[str, str]:
    preds = {}
    for i in range(0, len(enc), batch):
        items = enc[i:i + batch]
        ids, mask = _pad([e.lit if layer == "literal" else e.prompt for e in items], tok.pad_token_id, left=True)
        ids, mask = ids.to(device), mask.to(device)
        patch = None
        if isinstance(layer, int):
            n = ids.shape[1]
            rr, kk, ll, cc = [], [], [], []
            for b, e in enumerate(items):
                pairs, cls = (e.pairs, e.cls) if mode == "pad" else name_pairs(e, n_cls)
                for (kp, lp), c in zip(pairs, cls):
                    rr.append(b), kk.append(n - len(e.prompt) + kp), ll.append(lp), cc.append(c)
                if mode == "drop":  # the leading span tokens leave B's attention (positions close up)
                    for (kp, _), c in zip(e.pairs, e.cls):
                        if c % n_cls == n_cls - 1:
                            mask[b, n - len(e.prompt) + kp] = 0
            rr, kk, ll, cc = (torch.tensor(x, dtype=torch.long, device=device) for x in (rr, kk, ll, cc))
            src = means[layer][cc]
            if source in ("exact", "mix"):
                ex = literal_states(model, items, tok.pad_token_id, [layer], device)[layer][rr, ll].float()
                src = ex if source == "exact" else torch.where((cc % n_cls == n_cls - 1).unsqueeze(-1), ex, src)
            patch = Patch(model, layer, rr, kk, src)
        try:
            gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        finally:
            if patch:
                patch.h.remove()
        outs = tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
        preds.update({e.id: t for e, t in zip(items, outs)})
    return preds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("b")
    ap.add_argument("--file", default="joint_ood_key")
    ap.add_argument("--data", default="data/tier2")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--layers", type=int, nargs="*", default=[0, 1, 2, 3, 4, 8])
    ap.add_argument("--fit-rows", type=int, default=12792)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32
    tok = load_tokenizer("Qwen/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained(a.b, dtype=dtype).to(a.device).eval()
    data = Path(a.data)
    vocab = entity_vocab(tok, data)
    n_cls = len(vocab) + 1
    rows = load_rows(data / f"{a.file}.jsonl")[:a.limit]
    enc = encode(tok, rows, 256, vocab=vocab)
    fit = encode(tok, load_rows(data / "joint_train.jsonl")[:a.fit_rows], 256, vocab=vocab)
    means, seen = fit_means(model, fit, tok.pad_token_id, a.layers, 11 * n_cls, a.batch, a.device)
    e0 = enc[0]
    print(repr(rows[0]["question"]), tok.convert_ids_to_tokens(e0.prompt), "pairs", e0.pairs,
          "names", name_pairs(e0, n_cls)[0], f"classes seen {seen}")
    cells = [("exact", "pad"), ("exact", "names"), ("exact", "drop"), ("mean", "pad"), ("mean", "names"),
             ("mean", "drop"), ("mix", "pad")]
    res = {"b": a.b, "file": a.file, "n": len(rows), "fit_rows": len(fit), "classes_seen": seen, "rows": []}

    def score(layer, source="-", mode="-"):
        return score_rows(rows, run(model, tok, enc, n_cls, layer, source, mode, means, a.batch, a.device))["accuracy"]

    base = {name: score(name) for name in ("none", "literal")}
    res["none"], res["literal"] = base["none"], base["literal"]
    print(f"\n{a.file} n={len(rows)}  none {base['none']:.3f}  literal (c6o) {base['literal']:.3f}\n"
          "| layer | " + " | ".join(f"{s}/{m}" for s, m in cells) + " |\n|---|" + "---|" * len(cells), flush=True)
    for L in a.layers:
        accs = [score(L, s, m) for s, m in cells]
        tag = "emb" if L == 0 else f"block {L - 1}"
        res["rows"].append({"layer": L, "tag": tag, **{f"{s}/{m}": v for (s, m), v in zip(cells, accs)}})
        print(f"| {L} ({tag}) | " + " | ".join(f"{v:.3f}" for v in accs) + " |", flush=True)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
