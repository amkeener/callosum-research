#!/usr/bin/env python3
"""How much of the key's value reaches B's tap-layer states through a trained bridge (2026-10-25).

    python3 scripts/dl385/_bridged_probe.py <run dir> [--files a_id_test joint_ood_key]
        [--limit 2000] [--device cuda] [--batch 100]

For each row the reader B runs on the prompt three ways: bus off (plain B), bus on (writer A sees the
same prompt), bus shuffled (A sees the next row's prompt). B's hidden states are captured at the
bridge's own tap blocks right after the bus read, at two positions: the last key token and the last
prompt token (where B starts generating). A ridge probe (lambda by 5-fold CV on 80 % of the keys,
scored on the other 20 %) over the 100 values and over the first digit says how decodable the value
is in each state. Also reported, from the same forward: where the bus writes on B's sequence, as
mean |gate| and rms(delta)/rms(h) at key positions, at the other prompt positions and at the last
position. Layer L below = hidden_states[L] = output of block L-1 (probe convention).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

from _tap_probe import ridge_acc
from callosum.data.adapters import load_rows
from callosum.eval.tier1_eval import load_run
from callosum.models.specialists import TapHooks
from callosum.train.data import collate_prompt, encode, prompt_text, slot_ids
from callosum.train.trainees import load_tokenizer

KEY = re.compile(r"K\d{4}")
CONDS = ("off", "on", "shuf")


def key_last_positions(tok, texts: list[str]):
    """Left-padded encoding; per row the last token of the first key and the last prompt token."""
    enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True, padding=True,
              return_tensors="pt")
    kpos, keymask = [], torch.zeros(enc["input_ids"].shape, dtype=torch.bool)
    sids = torch.full(enc["input_ids"].shape, -1, dtype=torch.long)  # `write: codebook` needs them
    for b, text in enumerate(texts):
        offs = enc["offset_mapping"][b].tolist()
        m = KEY.search(text)
        toks = [i for i, (s, e) in enumerate(offs) if enc["attention_mask"][b, i] and e > s
                and s < m.end() and e > m.start()]
        kpos.append(toks[-1])
        key_toks = []
        for mm in KEY.finditer(text):
            kt = [i for i, (s, e) in enumerate(offs)
                  if enc["attention_mask"][b, i] and e > s and s < mm.end() and e > mm.start()]
            keymask[b, kt] = True
            key_toks.append(kt)
        sids[b] = torch.tensor(slot_ids(sids.shape[1], key_toks))
    return enc, torch.tensor(kpos), keymask, sids


@torch.no_grad()
def collect(tr, tok, rows, batch, device):
    cm, B = tr.cm, tr.cm.specialists[tr.reader]
    taps = cm.taps[tr.reader]
    feats = {c: {p: [] for p in ("key", "last")} for c in CONDS}
    where = {"gate": torch.zeros(len(taps), 3), "rel": torch.zeros(len(taps), 3), "n": torch.zeros(3)}
    steps = int(getattr(tr, "writer_steps", 0) or 0)
    si = None
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        if steps:  # phase 1b step bridges: the training collate carries key_ends / step_index
            items = encode(tok, chunk, 128)
            cb = collate_prompt(items, tok.pad_token_id, steps)
            enc, keymask, sids = cb["reader"], cb["reader"]["write_mask"], cb["reader"]["slot_ids"]
            n = enc["input_ids"].shape[1]
            kpos = torch.tensor([n - len(e.prompt) + e.key_ends[0] for e in items])
            si = cb["reader"]["step_index"].to(device)
            wextra = {"key_ends": cb["writer"]["key_ends"].to(device)}
        else:
            enc, kpos, keymask, sids = key_last_positions(tok, [prompt_text(r) for r in chunk])
            wextra = {}
        inp = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device)}
        ar = torch.arange(len(chunk))
        last = torch.full((len(chunk),), inp["input_ids"].shape[1] - 1)
        prompt = enc["attention_mask"].bool()
        lastmask = torch.zeros_like(prompt)
        lastmask[:, -1] = True
        groups = (keymask, prompt & ~keymask & ~lastmask, lastmask)
        for cond in CONDS:
            pre, post = TapHooks(B, taps), TapHooks(B, taps)
            if cond == "off":
                with post:
                    B(**inp)
            else:
                w = {**inp, **wextra}
                w = w if cond == "on" else {k: v.roll(1, 0) for k, v in w.items()}
                bus = cm.write_all({n: w for n in tr.writers})
                with pre, cm._reading(tr.reader, bus, keymask.to(device), sids.to(device), si), post:
                    B(**inp)
            for s in range(len(taps)):
                h = post.captured[s].float().cpu()
                feats[cond]["key"].append(h[ar, kpos])
                feats[cond]["last"].append(h[ar, last])
                if cond == "on":
                    d = (h - pre.captured[s].float().cpu())
                    rel = d.pow(2).mean(-1).sqrt() / (pre.captured[s].float().cpu().pow(2).mean(-1).sqrt() + 1e-6)
                    g = cm.bus.readers[s][tr.reader].last_gate[tr.writers[0]].float().cpu().squeeze(-1).abs()
                    for gi, gm in enumerate(groups):
                        where["gate"][s, gi] += g[gm].sum()
                        where["rel"][s, gi] += rel[gm].sum()
        for gi, gm in enumerate(groups):
            where["n"][gi] += gm.sum()
        print(f"  {i + len(chunk)}/{len(rows)}", file=sys.stderr, end="\r")
    # feats[c][p] holds one (B, d) block per batch per slot, slot-major within a batch -> (N, n_taps, d)
    out = {c: {p: torch.stack([torch.cat(v[s::len(taps)]) for s in range(len(taps))], 1)
               for p, v in d.items()} for c, d in feats.items()}
    return out, where, taps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--files", nargs="*", default=["a_id_test", "joint_ood_key"])
    ap.add_argument("--data", default="data/tier1")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=100)
    a = ap.parse_args(argv)
    cfg, summary, tr = load_run(Path(a.run), a.device)
    tok = load_tokenizer(cfg.tokenizer)
    tok.padding_side = "left"
    tr.pad = tok.pad_token_id
    values = {r["key"]: r["value"] for r in load_rows(Path(a.data) / "keys.jsonl")}
    print(f"run {a.run} condition {cfg.condition} taps {tr.cm.taps} standardize {tr.info.get('standardize', True)}")
    for f in a.files:
        rows = load_rows(Path(a.data) / f"{f}.jsonl")[:a.limit]
        feats, where, taps = collect(tr, tok, rows, a.batch, a.device)
        keys = [KEY.search(r["question"]).group(0) for r in rows]
        y = torch.tensor([values[k] for k in keys])
        d1 = torch.tensor([int(str(values[k])[0]) for k in keys])
        uk = sorted(set(keys))
        g = torch.Generator().manual_seed(0)
        test_keys = set(uk[i] for i in torch.randperm(len(uk), generator=g)[:len(uk) // 5].tolist())
        train = torch.tensor([k not in test_keys for k in keys])
        print(f"\n## {f} n={len(rows)} ({len(uk)} keys, {len(test_keys)} probe-test keys)")
        print("| layer (block) | pos | value off | on | shuf | digit off | on | shuf |\n|---|---|---|---|---|---|---|---|")
        for s, blk in enumerate(taps):
            for p in ("key", "last"):
                cells = []
                for lab, ncls in ((y, 100), (d1, 10)):
                    for c in CONDS:
                        acc, _ = ridge_acc(feats[c][p][:, s], lab, train, ncls)
                        cells.append(f"{acc:.2f}")
                print(f"| {blk + 1} (block {blk}) | {p} | " + " | ".join(cells) + " |", flush=True)
        print("\nwhere the bus writes (bus on): mean |gate| / rms(delta)/rms(h) at key tokens, other prompt tokens, last token")
        for s, blk in enumerate(taps):
            cells = [f"{where['gate'][s, gi] / where['n'][gi]:.2f} / {where['rel'][s, gi] / where['n'][gi]:.2f}"
                     for gi in range(3)]
            print(f"| {blk + 1} (block {blk}) | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
