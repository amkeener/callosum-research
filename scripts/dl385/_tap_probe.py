"""Debug probe (2026-10-25): is a key's VALUE decodable from specialist A's hidden states, and where?

    python3 scripts/dl385/_tap_probe.py <A checkpoint dir> [--device cpu] [--batch 100]

After the decisive arms failed (C3 = shuffled = C7 on joint_ood_key, loss plateau 1.3 from step 60):
the bridge taps A at blocks 7 / 14 / 21 on the joint prompt. If A only retrieves a value when asked
"What is the value of K?" (at the answer position, late layers), nothing at the taps carries it inside
"Compute: K0017 + K0204" and no bridge can read it.

Texts are prompt + " " (the target's leading space is its own token under Qwen's digit-splitting
pre-tokeniser). Positions: `key` = last token of the probed key, `last` = final prompt token (":"),
`ans` = the space, where A predicts the first digit. Formats: recall (A_PHRASINGS[0]), joint_first /
joint_second (JOINT_PHRASINGS[0] over "K + K'", probed key first or second). Per layer:
  value   ridge probe over the 100 values (chance 0.01), lambda chosen by 5-fold CV on the train keys
  digit   ridge probe over the first digit of the value (chance ~0.1; 10 classes, the only thing the
          `ans` position has to encode)
  lens    logit lens: A's own final norm + lm_head on that layer's state; hit = argmax is the first digit
Fit on the 1600 joint-train keys, scored on the 400 held-out keys. At layer 28 recall@ans the lens
must reproduce A's 0.96 recall (positive control).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.data.tier1 import A_PHRASINGS, JOINT_PHRASINGS
from callosum.train.data import prompt_text

POSITIONS = ("key", "last", "ans")
LAMS = (1.0, 10.0, 100.0, 1000.0)


def key_positions(tok, texts: list[str], keys: list[str]) -> tuple[dict, dict[str, list[int]]]:
    enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True, padding=True)
    pos: dict[str, list[int]] = {p: [] for p in POSITIONS}
    for text, k, offs, mask in zip(texts, keys, enc["offset_mapping"], enc["attention_mask"]):
        start = text.index(k)
        end = start + len(k)
        toks = [i for i, (s, e) in enumerate(offs) if e > 0 and s < end and e > start]
        n = sum(mask)
        assert text[offs[n - 1][0]:offs[n - 1][1]] == " ", (text, offs[n - 1])
        pos["key"].append(toks[-1])
        pos["last"].append(n - 2)
        pos["ans"].append(n - 1)
    enc.pop("offset_mapping")
    return enc, pos


@torch.no_grad()
def features(model, tok, texts, keys, batch: int, device):
    """-> {pos_name: (N, n_layers+1, d)} hidden states at POSITIONS."""
    out: dict[str, list] = {p: [] for p in POSITIONS}
    for i in range(0, len(texts), batch):
        enc, pos = key_positions(tok, texts[i:i + batch], keys[i:i + batch])
        ids = torch.tensor(enc["input_ids"], device=device)
        mask = torch.tensor(enc["attention_mask"], device=device)
        hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        H = torch.stack(hs, dim=1)  # (B, L+1, T, d)
        ar = torch.arange(ids.shape[0], device=device)
        for p in POSITIONS:
            out[p].append(H[ar, :, torch.tensor(pos[p], device=device)].float().cpu())
        print(f"  {i + ids.shape[0]}/{len(texts)}", file=sys.stderr, end="\r")
    return {k: torch.cat(v) for k, v in out.items()}


def _fit(Z, Y, lam):
    return torch.linalg.solve(Z.T @ Z + lam * torch.eye(Z.shape[1], dtype=Z.dtype), Z.T @ Y)


def ridge_acc(X: torch.Tensor, y: torch.Tensor, train: torch.Tensor, n_classes: int) -> tuple[float, float]:
    """Held-out accuracy and the CV-chosen lambda. Features standardised on the train keys."""
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Z = ((X - mu) / sd).double()
    Y = torch.nn.functional.one_hot(y, n_classes).double()
    tr_idx = train.nonzero().flatten()
    folds = tr_idx[torch.randperm(len(tr_idx), generator=torch.Generator().manual_seed(0))].chunk(5)
    best, best_acc = LAMS[0], -1.0
    for lam in LAMS:
        acc = 0.0
        for f in folds:
            keep = torch.ones(len(Z), dtype=torch.bool)
            keep[f] = False
            keep &= train
            W = _fit(Z[keep], Y[keep], lam)
            acc += ((Z[f] @ W).argmax(-1) == y[f]).float().mean().item() / len(folds)
        if acc > best_acc:
            best, best_acc = lam, acc
    W = _fit(Z[train], Y[train], best)
    return ((Z[~train] @ W).argmax(-1) == y[~train]).float().mean().item(), best


@torch.no_grad()
def lens_acc(model, X: torch.Tensor, digit_ids: torch.Tensor, train: torch.Tensor) -> float:
    logits = model.lm_head(model.model.norm(X.to(model.device)))
    return (logits.argmax(-1).cpu() == digit_ids)[~train].float().mean().item()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a_dir")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--data", default="data/tier1")
    a = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(a.a_dir, dtype=torch.float32).to(a.device).eval()
    keys = load_rows(Path(a.data) / "keys.jsonl")
    names = [k["key"] for k in keys]
    y = torch.tensor([k["value"] for k in keys])
    d1 = torch.tensor([int(str(k["value"])[0]) for k in keys])
    digit_ids = torch.tensor([tok.convert_tokens_to_ids(str(k["value"])[0]) for k in keys])
    train = torch.tensor([not k["heldout"] for k in keys])
    rng = random.Random(0)
    fmts = {
        "recall": [A_PHRASINGS[0].format(k=k) for k in names],
        "joint_first": [JOINT_PHRASINGS[0].format(e=f"{k} + {rng.choice(names)}") for k in names],
        "joint_second": [JOINT_PHRASINGS[0].format(e=f"{rng.choice(names)} + {k}") for k in names],
    }
    n_layers = model.config.num_hidden_layers
    taps = [round(f * n_layers) for f in (0.25, 0.5, 0.75)]
    print(f"A={a.a_dir} layers={n_layers} taps={taps} train_keys={int(train.sum())} "
          f"test_keys={int((~train).sum())} digit chance={max(torch.bincount(d1[~train])).item() / int((~train).sum()):.2f}")
    for f, texts in fmts.items():
        print(f"features: {f}", file=sys.stderr)
        feats = features(model, tok, [prompt_text({"question": q}) + " " for q in texts], names,
                         a.batch, a.device)
        print(f"\n### {f}\n")
        cols = [f"value@{p}" for p in ("key", "ans")] + [f"digit@{p}" for p in POSITIONS] + \
               [f"lens@{p}" for p in ("key", "ans")]
        print("| layer | " + " | ".join(cols) + " |")
        print("|---|" + "---|" * len(cols))
        for layer in range(n_layers + 1):
            cells = []
            for p in ("key", "ans"):
                acc, lam = ridge_acc(feats[p][:, layer], y, train, 100)
                cells.append(f"{acc:.2f} (λ{lam:g})")
            for p in POSITIONS:
                acc, lam = ridge_acc(feats[p][:, layer], d1, train, 10)
                cells.append(f"{acc:.2f} (λ{lam:g})")
            for p in ("key", "ans"):
                cells.append(f"{lens_acc(model, feats[p][:, layer], digit_ids, train):.2f}")
            mark = " <- tap" if layer in taps else ""
            print(f"| {layer}{mark} | " + " | ".join(cells) + " |")
    print("\ncells: held-out-key accuracy (CV-chosen ridge lambda); layer 0 = embeddings, layer i = block i-1 output")
    return 0


if __name__ == "__main__":
    sys.exit(main())
