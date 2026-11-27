#!/usr/bin/env python3
"""_tier3_crop_oracle.py - stage-2 pre-check (a): a trained one-way arm on clutter rows, full image vs oracle crop.

    python3 scripts/dl385/_tier3_crop_oracle.py --run $CALLOSUM_SCRATCH/tier3/runs/c8llava-tier3-s42 \
        [--files clutter_test] [--crop-px 160] [--clevr-root DIR] [--limit N] [--device cuda] [--json OUT] [--print]

Both views are encoded live by the run's frozen SigLIP at 224 px (the full 480 x 320 image resized, or a crop-px
square centred on the queried object's pixel_coords x, y; callosum.eval.tier3_precheck.crop_box), so the only
difference is the crop. Prints and appends one JSON line {run, split, crop_px, n, acc_full, acc_crop, fixed, broken}.
Not run yet (2026-10-30). Exit: 0 ok, 2 usage, 3 run, data or images missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def predict_with(trainee, tok, rows: list[dict], feats_fn, device, batch: int, max_new_tokens: int = 12) -> dict:
    """id -> greedy text from the trained vision arm with `feats_fn(rows) -> (B, N, d)` as its image features."""
    from callosum.train.data import collate_prompt, encode, to_device
    out = {}
    enc = encode(tok, rows, 128)
    for i in range(0, len(rows), batch):
        b = to_device(collate_prompt(enc[i:i + batch], tok.pad_token_id), device)
        f = feats_fn(rows[i:i + batch]).to(device)
        r = b["reader"]
        gen = trainee.vh.generate(r["input_ids"], r["attention_mask"], f, max_new_tokens=max_new_tokens,
                                  pad_token_id=tok.pad_token_id)
        out.update(zip(b["ids"], tok.batch_decode(gen[:, r["input_ids"].shape[1]:], skip_special_tokens=True)))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--files", nargs="*", default=["clutter_test"])
    ap.add_argument("--data", default=None, help="default: the run's data_dir")
    ap.add_argument("--clevr-root", default=None, help="default: generator.clevr_root in configs/data/tier3.yaml")
    ap.add_argument("--crop-px", type=int, default=160)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default=None)
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    import yaml

    from callosum.data.adapters import load_rows
    run = Path(a.run)
    if not (run / "run_config.json").is_file() or not (run / "final" / "vision.pt").is_file():
        print(f"crop: {run} is not a finished vision run", file=sys.stderr)
        return 3
    rc = json.loads((run / "run_config.json").read_text())
    data = Path(a.data or rc["data_dir"])
    root = Path(a.clevr_root or yaml.safe_load(Path("configs/data/tier3.yaml").read_text())["generator"]["clevr_root"])
    missing = [f for f in a.files if not (data / f"{f}.jsonl").is_file()]
    if missing:
        print(f"crop: missing {missing} in {data}", file=sys.stderr)
        return 3
    if a.print:
        print(f"crop: {run} files={a.files} crop_px={a.crop_px} root={root}")
        return 0
    from callosum.data.tier3 import load_image
    from callosum.eval.tier1_eval import load_run
    from callosum.eval.tier3_precheck import crop_to_target, oracle_crop_report
    from callosum.models.encoders import encode_patches, load_siglip_vision, preprocess
    from callosum.train.trainees import load_tokenizer
    cfg, summary, tr = load_run(run, a.device)
    tok = load_tokenizer(cfg.tokenizer or cfg.models[cfg.reader])
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32
    enc = load_siglip_vision(cfg.vision.encoder, dtype, a.device)

    def feats(rows, crop: bool):
        imgs = [load_image(root, {"image": r["image"], "overlay": r.get("overlay")}) for r in rows]
        if crop:
            imgs = [crop_to_target(im, r, a.crop_px) for im, r in zip(imgs, rows)]
        with torch.no_grad():
            return encode_patches(enc, torch.stack([preprocess(im) for im in imgs]).to(a.device, dtype))

    for f in a.files:
        rows = load_rows(data / f"{f}.jsonl")[:a.limit] if a.limit else load_rows(data / f"{f}.jsonl")
        full = predict_with(tr, tok, rows, lambda rs: feats(rs, False), a.device, a.batch)
        crop = predict_with(tr, tok, rows, lambda rs: feats(rs, True), a.device, a.batch)
        rep = {"run": run.name, "split": f, "crop_px": a.crop_px, **oracle_crop_report(rows, full, crop)}
        print(json.dumps(rep), flush=True)
        if a.json:
            with open(a.json, "a") as fh:
                fh.write(json.dumps(rep) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
