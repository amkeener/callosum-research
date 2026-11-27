#!/usr/bin/env python3
"""Two-gate H3 diagnostic (Ender 2026-10-30): could the write gate see that a row is a distractor?

    python3 scripts/dl385/_tier2_write_gate_probe.py <run dir> [--n-train 4000] [--device cuda] [--json PATH]

The write gate is Linear(gin), gin = [z, c, ctx] at each aligned name position: z = B2's standardised state at its
tap (the embedding layer: context-free), c = the soft codebook write, ctx = A2's decision state (A's steps run on the
prompt prefix up to the span's end, so ctx sees the cue and the phrase but not B's question). gin does not depend on
any trained gate parameter, so the probe reads the same features in every run with the same A2 / B2 / temperature.

A logistic probe on the row mean of gin over the aligned positions, distractor (1) vs joint (0): fitted on
dis_train vs joint_train (n each, 20 % held out to pick the L2 strength), tested on dis_fresh_matched +
dis_fresh_mismatched vs joint_fresh_key. Also per component (z / c / ctx) and the learned gate's own row-mean
pre-activation s (its AUC is what training achieved; the probe's is what it could have).
Probe near chance: the gate had no signal (H3 untestable as built). Probe high: the signal was there (a genuine fail
or a saturation trap; next arm: write gate initialised half open).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.eval.tier1_eval import load_run
from callosum.train.data import collate_train, encode, to_device
from callosum.train.trainees import load_tokenizer


@torch.no_grad()
def features(tr, tok, rows, device, batch) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (row-mean gin (R, D), row-mean gate pre-activation s (R,)) over the aligned name positions."""
    enc = encode(tok, rows, 256, vocab=tr.vocab)
    mod = tr.cm.bus.readers[0][tr.reader]
    lin = next(iter(mod.gates.values()))
    cap: dict = {}
    hk = lin.register_forward_hook(lambda _m, i, o: cap.update(gin=i[0].detach(), s=o.detach()))
    fs, ss = [], []
    try:
        for i in range(0, len(enc), batch):
            b = to_device(collate_train(enc[i:i + batch], tok.pad_token_id, tr.writer_steps), device)
            r = b["reader"]
            tr.cm(tr.reader, {k: r.get(k) for k in ("input_ids", "attention_mask", "write_mask", "slot_ids",
                                                     "step_index")}, tr._writer_inputs(b, train=False))
            lg = next(iter(mod.last_logits.values())).float()
            wm = r["write_mask"].bool()
            aligned = (wm & ~(lg[..., -1] >= 1e3)).float()
            n = aligned.sum(1, keepdim=True).clamp_min(1)
            fs.append(((cap["gin"].float() * aligned.unsqueeze(-1)).sum(1) / n).cpu())
            ss.append(((cap["s"].float().squeeze(-1) * aligned).sum(1) / n.squeeze(1)).cpu())
    finally:
        hk.remove()
    return torch.cat(fs), torch.cat(ss)


def auc(score: torch.Tensor, y: torch.Tensor) -> float:
    """Rank AUC: P(score of a positive > score of a negative), ties half."""
    pos, neg = score[y == 1], score[y == 0]
    gt = (pos.unsqueeze(1) > neg.unsqueeze(0)).float().mean()
    eq = (pos.unsqueeze(1) == neg.unsqueeze(0)).float().mean()
    return round((gt + 0.5 * eq).item(), 4)


def fit_probe(xtr, ytr, xte, yte, seed: int) -> dict:
    """L2 logistic regression (full-batch LBFGS) on standardised features; L2 picked on a 20 % held-out part."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(xtr), generator=g)
    nv = len(xtr) // 5
    va, fi = perm[:nv], perm[nv:]
    mu, sd = xtr[fi].mean(0), xtr[fi].std(0).clamp_min(1e-6)
    z = lambda x: (x - mu) / sd  # noqa: E731

    def train(x, y, lam):
        w = torch.zeros(x.shape[1], requires_grad=True)
        b = torch.zeros((), requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y) + lam * w.pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return w.detach(), b.detach()

    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        w, b = train(z(xtr[fi]), ytr[fi], lam)
        a = auc(z(xtr[va]) @ w + b, ytr[va])
        if best is None or a > best[0]:
            best = (a, lam)
    w, b = train(z(xtr[fi]), ytr[fi], best[1])
    sc = z(xte) @ w + b
    pred = (sc > 0).float()
    bal = 0.5 * ((pred[yte == 1] == 1).float().mean() + (pred[yte == 0] == 0).float().mean())
    return {"auc": auc(sc, yte), "bal_acc": round(bal.item(), 4), "val_auc": best[0], "l2": best[1]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cfg, summary, tr = load_run(Path(a.run), a.device)
    tok = load_tokenizer(cfg.tokenizer or cfg.models[cfg.reader])
    tr.pad = tok.pad_token_id
    d = Path(cfg.data_dir)
    rng = random.Random(a.seed)

    def rows(name, n=None):
        r = load_rows(d / f"{name}.jsonl")
        return rng.sample(r, n) if n is not None and n < len(r) else r

    def xy(neg, pos):
        fn, sn = features(tr, tok, neg, a.device, a.batch)
        fp, sp = features(tr, tok, pos, a.device, a.batch)
        return torch.cat([fn, fp]), torch.cat([sn, sp]), torch.cat([torch.zeros(len(fn)), torch.ones(len(fp))])

    xtr, str_, ytr = xy(rows("joint_train", a.n_train), rows("dis_train", a.n_train))
    xte, ste, yte = xy(rows("joint_fresh_key"), rows("dis_fresh_matched") + rows("dis_fresh_mismatched"))
    dm = tr.cm.bus.readers[0][tr.reader].std.mu.numel()
    parts = {"gin": slice(None), "z": slice(0, dm), "c": slice(dm, 2 * dm), "ctx": slice(2 * dm, None)}
    res = {"run": a.run, "condition": cfg.condition, "seed": summary["seed"], "n_train": len(ytr), "n_test": len(yte),
           "gate_s_auc_test": auc(ste, yte), "gate_s_auc_train": auc(str_, ytr),
           "gate_s_mean": {"joint": round(ste[yte == 0].mean().item(), 3), "dis": round(ste[yte == 1].mean().item(), 3)},
           "gate_m_mean": {"joint": round(torch.tanh(ste[yte == 0]).mean().item(), 4),
                           "dis": round(torch.tanh(ste[yte == 1]).mean().item(), 4)},
           "probe": {k: fit_probe(xtr[:, s], ytr, xte[:, s], yte, a.seed) for k, s in parts.items()}}
    print(json.dumps(res), flush=True)
    if a.json:
        with open(a.json, "a") as fh:
            fh.write(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
