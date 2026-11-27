#!/usr/bin/env python3
"""Do the writer's step states reach the aligned reader through an UNTRAINED step bridge? (phase 1b, step 10)

    python3 scripts/dl385/_step_bridge_check.py --config configs/tier1/c3step-tier1-k1.yaml
        [--fit-rows 800] [--limit 1000] [--device cuda] [--batch 64] [--json out.json]

Builds the trainee from the config with no training (digit heads random, gates zero), runs the composed
model's pass 1 (`write_all`, prompt states ++ step states) on joint_train (fit) and joint_ood_key (test)
rows collated exactly as training and eval do (`collate_prompt(..., writer_steps)`), and gathers, per
slot, the writer's latent (d_bus, after the untrained standardise -> LayerNorm -> proj) at the position
each span token's `step_index` points to: offset 1 (the last key token) -> the state after step 1,
offset 2 -> the key token's own prompt state. A ridge (grouped CV by key, `_a_value_probe.grouped_ridge`)
decodes the units digit from the offset-1 latent and the tens digit from the offset-2 latent. The raw
state probe gave units 0.917 / tens 0.898 at block 27 (slot 0 here); a random 1024 -> 512 projection
should keep most of that. Also checks G0: the composed logits equal B alone at init.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from _a_value_probe import grouped_ridge
from callosum.data.adapters import load_rows
from callosum.models.specialists import TapHooks
from callosum.train.config import RunConfig
from callosum.train.data import collate_prompt, encode, to_device
from callosum.train.trainees import build_trainee, load_tokenizer


@torch.no_grad()
def gather(tr, tok, rows, values, batch, device, g0: bool = False):
    """-> per slot {offset: (N, d_bus)}, units (N,), tens (N,), keys (N,) over every key occurrence."""
    cm = tr.cm
    steps = tr.writer_steps
    enc = encode(tok, rows, 128)
    feats = {s: {1: [], 2: [], -1: [], -2: []} for s in range(cm.bus.cfg.n_slots)}  # -off = raw state
    units, tens, keys = [], [], []
    g0_ok = True
    for i in range(0, len(enc), batch):
        items = enc[i:i + batch]
        b = to_device(collate_prompt(items, tok.pad_token_id, steps), device)
        w = {n: b["writer"] for n in tr.writers}
        bus = cm.write_all(w)
        if g0:
            alone = cm.specialists[tr.reader](input_ids=b["reader"]["input_ids"],
                                              attention_mask=b["reader"]["attention_mask"]).logits
            g0_ok &= torch.equal(cm(tr.reader, b["reader"], w), alone)
        sid = b["reader"]["slot_ids"]
        si = b["reader"].get("step_index")
        n = sid.shape[1]
        own = torch.arange(n, device=device).unsqueeze(0).expand(sid.shape[0], -1)
        idx = own if si is None else torch.where(si >= 0, si, own)
        # the same positions in the writer's RAW tapped states (prompt pass ++ step states), bypassing the bus
        A = cm.specialists[tr.writers[0]]
        with TapHooks(A, cm.taps[tr.writers[0]]) as hooks:
            pl = A(input_ids=b["writer"]["input_ids"], attention_mask=b["writer"]["attention_mask"]).logits
        raw = [hooks.captured[s].float() for s in range(cm.bus.cfg.n_slots)]
        if steps:
            st, _ = cm._step_states(A, tr.writers[0], b["writer"], pl)
            raw = [torch.cat([r, t.float()], 1) for r, t in zip(raw, st)]
        for off in (1, 2):
            sel = (sid >= 0) & (sid % 11 == off)
            for s in range(cm.bus.cfg.n_slots):
                lat, _ = bus[s][tr.writers[0]]
                pos = idx.clamp(max=lat.shape[1] - 1)
                feats[s][off].append(lat.gather(1, pos.unsqueeze(-1).expand(-1, -1, lat.shape[-1]))[sel].float().cpu())
                feats[s][-off].append(raw[s].gather(1, pos.unsqueeze(-1).expand(-1, -1, raw[s].shape[-1]))[sel].cpu())
            if off == 1:
                for r_i, e in enumerate(items):
                    ks = [m for m in __import__("re").finditer(r"K\d{4}", rows[i + r_i]["question"])]
                    n_sel = int(sel[r_i].sum())
                    assert n_sel == len(e.key_ends) == len(ks), (n_sel, len(e.key_ends), len(ks))
                    for m in ks:
                        v = values[m.group(0)]
                        units.append(v % 10)
                        tens.append(v // 10)
                        keys.append(m.group(0))
        print(f"  {i + len(items)}/{len(enc)}", file=sys.stderr, end="\r")
    out = {s: {o: torch.cat(v) for o, v in d.items()} for s, d in feats.items()}
    return out, torch.tensor(units), torch.tensor(tens), keys, g0_ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/tier1/c3step-tier1-k1.yaml")
    ap.add_argument("--fit-rows", type=int, default=800)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cfg = RunConfig.from_yaml(a.config)
    tr = build_trainee(cfg, a.device, 0)
    tok = load_tokenizer(cfg.tokenizer or cfg.models[cfg.reader])
    tr.pad = tok.pad_token_id
    from callosum.train.data import N_CLASSES
    d = tr.cm.specialists[tr.reader].config.hidden_size
    tr.set_codebook(torch.zeros(tr.cm.bus.cfg.n_slots, N_CLASSES, d))  # untrained: any codebook; gates are 0
    data = Path(cfg.data_dir)
    values = {r["key"]: r["value"] for r in load_rows(data / "keys.jsonl")}
    ftr, utr, ttr, ktr, g0 = gather(tr, tok, load_rows(data / "joint_train.jsonl")[: a.fit_rows], values, a.batch, a.device, g0=True)
    fte, ute, tte, _, _ = gather(tr, tok, load_rows(data / "joint_ood_key.jsonl")[: a.limit], values, a.batch, a.device)
    res = {"config": a.config, "writer_steps": tr.writer_steps, "g0_identity": bool(g0),
           "fit_occurrences": len(ktr), "test_occurrences": int(ute.numel()), "slots": {}}
    print(f"\n{a.config}: writer_steps {tr.writer_steps}; G0 identity at init: {g0}; fit {len(ktr)} key occurrences, "
          f"test {ute.numel()} (joint_ood_key)")
    print("| slot (A block) | units: offset-1 latent (step 1) | tens: offset-2 latent (key) | units: raw step state | tens: raw key state |")
    print("|---|---|---|---|---|")
    for s in range(tr.cm.bus.cfg.n_slots):
        r = {"a_block": tr.cm.taps[tr.writers[0]][s]}
        for name, off, ytr, yte in (("units", 1, utr, ute), ("tens", 2, ttr, tte),
                                    ("units_raw", -1, utr, ute), ("tens_raw", -2, ttr, tte)):
            acc, cv, _ = grouped_ridge(ftr[s][off], ytr, ktr, fte[s][off], yte, 10)
            r[name], r[name + "_cv"] = acc, cv
        res["slots"][s] = r
        print(f"| {s} ({r['a_block']}) | " + " | ".join(f"{r[k]:.3f} ({r[k + '_cv']:.3f})"
                                                     for k in ("units", "tens", "units_raw", "tens_raw")) + " |", flush=True)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
