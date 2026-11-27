#!/usr/bin/env python3
"""Where does the dense channel target's residual live? (2026-10-25, after the aux-only check: MSE 0.40
per dim in standardised units, forced write scores 0.)

    python3 scripts/dl385/_aux_residual.py <run dir> [--rows 512] [--device cuda]

On joint_train rows (the target exists only there) and, for the write's content, joint_ood_key rows:
  - per-token rms of the target z_lit at span positions vs the write's fixed rms (= |a|): a write with
    one rms per writer cannot fit targets whose norms vary;
  - residual MSE split: leading key tokens (target = the space's state) vs value digits; per slot;
  - top residual dims and their share of the total;
  - ridge decodability of the write itself (last digit position) for the value / first digit, on
    joint_train keys (seen) and joint_ood_key keys (never a target): does the write carry the value?
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from _tap_probe import ridge_acc
from callosum.data.adapters import load_rows
from callosum.eval.tier1_eval import load_run
from callosum.models.specialists import TapHooks
from callosum.train.data import collate_train, encode, to_device
from callosum.train.trainees import load_tokenizer


@torch.no_grad()
def forward(tr, batch):
    r = batch["reader"]
    tr.cm(tr.reader, {"input_ids": r["input_ids"], "attention_mask": r["attention_mask"],
                      "write_mask": r["write_mask"]}, {n: batch["writer"] for n in tr.writers})
    aux = batch["aux"]
    model = tr.cm.specialists[tr.reader]
    taps = tr.cm.taps[tr.reader]
    with TapHooks(model, taps) as hooks:
        model(input_ids=aux["lit_ids"], attention_mask=aux["lit_mask"])
    rows, kpos, lpos = aux["idx"]
    out = []
    for s in range(len(taps)):
        reader = tr.cm.bus.readers[s][tr.reader]
        z_lit = reader.std(hooks.captured[s])[rows, lpos].float()
        c = reader.last_write[tr.writers[0]][rows, kpos].float()
        out.append((c.cpu(), z_lit.cpu()))
    return out, (rows.cpu(), kpos.cpu())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--data", default="data/tier1")
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(argv)
    cfg, summary, tr = load_run(Path(a.run), a.device)
    tok = load_tokenizer(cfg.tokenizer)
    tr.pad = tok.pad_token_id
    values = {r["key"]: r["value"] for r in load_rows(Path(a.data) / "keys.jsonl")}
    taps = tr.cm.taps[tr.reader]
    for split in ("joint_train", "joint_ood_key"):
        rows = load_rows(Path(a.data) / f"{split}.jsonl")[:a.rows]
        enc = encode(tok, rows, cfg.train.max_len, values=values)
        per_slot = [([], []) for _ in taps]
        is_digit, last_digit_c, labels = [], [[] for _ in taps], []
        for i in range(0, len(enc), a.batch):
            items = enc[i:i + a.batch]
            batch = to_device(collate_train(items, tok.pad_token_id), a.device)
            outs, _ = forward(tr, batch)
            for s, (c, z) in enumerate(outs):
                per_slot[s][0].append(c)
                per_slot[s][1].append(z)
            # which pairs are value digits (the last min(len) of each key's span) vs leading tokens
            for e in items:
                digits = set()
                # leading tokens all map to the same literal position (the space); digits map 1:1
                lp_count = {}
                for kp, lp in e.pairs:
                    lp_count[lp] = lp_count.get(lp, 0) + 1
                for kp, lp in e.pairs:
                    digits.add(kp) if lp_count[lp] == 1 else None
                is_digit += [kp in digits for kp, _ in e.pairs]
            # the write at each key's last span token, labelled with that key's value (first key only)
            for j, (e, r) in enumerate(zip(items, rows[i:i + a.batch])):
                span_pos = [p for p, m in enumerate(e.span) if m]
                # first key's span = the first contiguous run of span positions
                run = [span_pos[0]]
                for p in span_pos[1:]:
                    if p == run[-1] + 1:
                        run.append(p)
                    else:
                        break
                first_key_end = run[-1]
                for s in range(len(taps)):
                    reader = tr.cm.bus.readers[s][tr.reader]
                    last_digit_c[s].append(reader.last_write[tr.writers[0]][j, first_key_end].float().cpu())
                labels.append(values[r["keys"][0]])
        is_digit = torch.tensor(is_digit)
        y = torch.tensor(labels)
        d1 = torch.tensor([int(str(v)[0]) for v in labels])
        g = torch.Generator().manual_seed(0)
        train = torch.rand(len(y), generator=g) < 0.8
        print(f"\n## {split} n={len(rows)} pairs={len(is_digit)} (digits {int(is_digit.sum())}, leading {int((~is_digit).sum())})")
        print("| slot (block) | |a| | target rms mean/sd/min/max | MSE all | digits | leading | top-5 dims share | value acc (write, last digit) | digit acc |")
        print("|---|---|---|---|---|---|---|---|---|")
        for s, blk in enumerate(taps):
            c = torch.cat(per_slot[s][0])
            z = torch.cat(per_slot[s][1])
            res = (c - z).pow(2)
            per_dim = res.mean(0)
            top = per_dim.topk(5)
            rms_t = z.pow(2).mean(-1).sqrt()
            a_val = float(tr.cm.bus.readers[s][tr.reader].scales[tr.writers[0]].abs())
            X = torch.stack(last_digit_c[s])
            vacc, _ = ridge_acc(X, y, train, 100)
            dacc, _ = ridge_acc(X, d1, train, 10)
            print(f"| {s} (block {blk}) | {a_val:.2f} | {rms_t.mean():.2f} / {rms_t.std():.2f} / {rms_t.min():.2f} / {rms_t.max():.2f} "
                  f"| {res.mean():.3f} | {res[is_digit].mean():.3f} | {res[~is_digit].mean():.3f} "
                  f"| {top.values.sum() / per_dim.sum():.2f} ({top.indices.tolist()}) | {vacc:.2f} | {dacc:.2f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
