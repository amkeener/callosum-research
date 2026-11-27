#!/usr/bin/env python3
"""Check (2026-10-28): KV-cached token steps vs the reference path on the real tier 1 writer.

    python3 scripts/dl385/_step_cache_check.py [--config configs/tier1/c3steptf-tier1-k1.yaml] [--steps 1 4]
        [--rows 256] [--batch 128] [--device cuda] [--split joint_ood_key]

Per T: fraction of fed step tokens that agree, max / mean abs diff of the tapped step states (valid columns,
relative to their mean abs), and write_all wall time per batch with the cache on and off (after one warm-up).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.train.config import RunConfig
from callosum.train.data import collate_prompt, encode, to_device
from callosum.train.trainees import build_trainee, load_tokenizer


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tier1/c3steptf-tier1-k1.yaml")
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="joint_ood_key")
    a = ap.parse_args(argv)
    cfg = RunConfig.from_yaml(a.config)
    tok = load_tokenizer(cfg.tokenizer)
    rows = load_rows(Path(cfg.data_dir) / f"{a.split}.jsonl")[: a.rows]
    items = encode(tok, rows, cfg.train.max_len)
    bad = 0
    for T in a.steps:
        cfg.bus.writer_steps = T
        tr = build_trainee(cfg, a.device, 0)
        cm, A = tr.cm, tr.cm.specialists["a"]
        agree = tot = 0
        dmax = 0.0
        dsum = scale = 0.0
        times = {True: 0.0, False: 0.0}
        for i in range(0, len(items), a.batch):
            w = to_device(collate_prompt(items[i:i + a.batch], tok.pad_token_id, T), a.device)["writer"]
            res = {}
            for cached in (False, True):
                cm.step_kv_cache = cached
                with torch.no_grad():
                    if i == 0:
                        cm.write_all({"a": w})  # warm-up
                    _sync(a.device)
                    t0 = time.perf_counter()
                    cm.write_all({"a": w})
                    _sync(a.device)
                    times[cached] += time.perf_counter() - t0
                    o = A(input_ids=w["input_ids"], attention_mask=w["attention_mask"], use_cache=cached)
                    st, valid = cm._step_states(A, "a", w, o.logits, None, o.past_key_values if cached else None)
                res[cached] = (st, valid, cm.last_step_tokens.clone())
            (sr, vr, tr_), (sc, vc, tc) = res[False], res[True]
            assert torch.equal(vr, vc)
            v = vr.cpu()
            agree += int((tr_[v] == tc[v]).sum())
            tot += int(v.sum())
            for x, y in zip(sc, sr):
                d = (x[vr] - y[vr]).abs()
                dmax = max(dmax, float(d.max()))
                dsum += float(d.sum())
                scale += float(y[vr].abs().sum())
        rel = dsum / max(scale, 1e-9)
        speed = times[False] / max(times[True], 1e-9)
        print(f"T={T}: step tokens agree {agree}/{tot} = {agree / max(tot, 1):.4f}; state |diff| max {dmax:.4g}, "
              f"mean rel {rel:.3g}; write_all {times[False]:.2f}s reference vs {times[True]:.2f}s cached "
              f"({speed:.2f}x)", flush=True)
        bad += int(agree / max(tot, 1) < 0.99 or rel > 1e-2)
        del tr, cm, A
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
    print("step_cache_check:", "FAIL" if bad else "ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
