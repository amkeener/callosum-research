#!/usr/bin/env python3
"""What of the value does A expose in a prompt-only forward of the joint prompt? (2026-10-25)

    python3 scripts/dl385/_a_value_probe.py <A dir> [--layers 26 27 28] [--fit-rows 800] [--limit 1000]

The training-free pipeline decoded the 100-class value from A's last-block state at the key's last token
at 0.70 on seen keys but 0.04 on held-out keys, while the first digit alone probed at 0.99. A-inline
generates the tens digit at the key token and the units digit one step later, so the units digit may not
exist anywhere in A's prompt-only pass. Ridge probes (standardised, lambda by 5-fold CV grouped by key,
scored on the held-out keys of joint_ood_key) for tens / units / value, from A's state at the key's last
token and at the token after the key (the operator or bracket), per key index in the expression.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from _cross_patch import _enc, hidden
from _tap_probe import LAMS, _fit
from callosum.data.adapters import load_rows
from callosum.train.data import KEY, prompt_text, tok_spans
from callosum.train.trainees import load_tokenizer

POS = ("key", "next")


@torch.no_grad()
def states(a, tok, rows, values, layers, batch, device):
    feats = {(L, p): [] for L in layers for p in POS}
    y, ki_all, keys = [], [], []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [prompt_text(r) for r in chunk]
        ids, mask, offs = _enc(tok, texts, device)
        hs = hidden(a, ids, mask, layers)
        for r_i, t in enumerate(texts):
            spans = [(m.start(), m.end()) for m in KEY.finditer(t)]
            names = KEY.findall(t)
            for ki, kt in enumerate(tok_spans(offs[r_i], spans)):
                for L in layers:
                    feats[(L, "key")].append(hs[L][r_i, kt[-1]].float().cpu())
                    feats[(L, "next")].append(hs[L][r_i, min(kt[-1] + 1, ids.shape[1] - 1)].float().cpu())
                y.append(values[names[ki]])
                ki_all.append(ki)
                keys.append(names[ki])
        print(f"  {i + len(chunk)}/{len(rows)}", file=sys.stderr, end="\r")
    return {k: torch.stack(v) for k, v in feats.items()}, torch.tensor(y), torch.tensor(ki_all), keys


def grouped_ridge(Xtr, ytr, keys_tr, Xte, yte, n_classes):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Ztr, Zte = ((Xtr - mu) / sd).double(), ((Xte - mu) / sd).double()
    Y = torch.nn.functional.one_hot(ytr, n_classes).double()
    uk = sorted(set(keys_tr))
    g = torch.Generator().manual_seed(0)
    fold_of_key = {k: int(f) for k, f in zip(uk, torch.randint(0, 5, (len(uk),), generator=g))}
    fold = torch.tensor([fold_of_key[k] for k in keys_tr])
    best, best_acc = LAMS[0], -1.0
    for lam in LAMS:
        acc = 0.0
        for f in range(5):
            te = fold == f
            W = _fit(Ztr[~te], Y[~te], lam)
            acc += ((Ztr[te] @ W).argmax(-1) == ytr[te]).float().mean().item() / 5
        if acc > best_acc:
            best, best_acc = lam, acc
    W = _fit(Ztr, Y, best)
    return ((Zte @ W).argmax(-1) == yte).float().mean().item(), best_acc, best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("--layers", type=int, nargs="*", default=[26, 27, 28])
    ap.add_argument("--fit-rows", type=int, default=800)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--data", default="data/tier1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=100)
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM
    dtype = torch.float16 if torch.device(args.device).type == "cuda" else torch.float32
    tok = load_tokenizer("Qwen/Qwen3-0.6B")
    tok.padding_side = "left"
    a = AutoModelForCausalLM.from_pretrained(args.a, dtype=dtype).to(args.device).eval()
    values = {r["key"]: r["value"] for r in load_rows(Path(args.data) / "keys.jsonl")}
    tr_rows = load_rows(Path(args.data) / "joint_train.jsonl")[: args.fit_rows]
    te_rows = load_rows(Path(args.data) / "joint_ood_key.jsonl")[: args.limit]
    Ftr, ytr, kitr, keys_tr = states(a, tok, tr_rows, values, args.layers, args.batch, args.device)
    Fte, yte, kite, _ = states(a, tok, te_rows, values, args.layers, args.batch, args.device)
    targets = {"tens": lambda v: v // 10, "units": lambda v: v % 10, "value": lambda v: v}
    ncls = {"tens": 10, "units": 10, "value": 100}
    print(f"\nA = {args.a}; fit {len(ytr)} key occurrences ({len(set(keys_tr))} training keys), test {len(yte)} "
          f"occurrences of held-out keys; cells: held-out accuracy (grouped-CV accuracy on training keys)")
    print("| layer (block) | pos | tens | units | value | tens by key index 1/2/3 |\n|---|---|---|---|---|---|")
    for L in args.layers:
        for p in POS:
            cells = []
            for name, fn in targets.items():
                acc, cv, _ = grouped_ridge(Ftr[(L, p)], fn(ytr), keys_tr, Fte[(L, p)], fn(yte), ncls[name])
                cells.append(f"{acc:.2f} ({cv:.2f})")
            by_ki = []
            for ki in range(3):
                m_tr, m_te = kitr == ki, kite == ki
                if m_te.sum() < 20:
                    by_ki.append("-")
                    continue
                acc, _, _ = grouped_ridge(Ftr[(L, p)][m_tr], (ytr // 10)[m_tr], [k for k, m in zip(keys_tr, m_tr) if m],
                                          Fte[(L, p)][m_te], (yte // 10)[m_te], 10)
                by_ki.append(f"{acc:.2f}")
            print(f"| {L} (block {L - 1}) | {p} | " + " | ".join(cells) + " | " + " / ".join(by_ki) + " |", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
