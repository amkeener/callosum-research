#!/usr/bin/env python3
"""_tier3_siglip_conf.py - stage-2 pre-check (b): SigLIP's text tower as a confidence on CLEVR attribute bindings.

    python3 scripts/dl385/_tier3_siglip_conf.py [--data data/tier3] [--clevr-root DIR] \
        [--model google/siglip-base-patch16-224] [--limit N] [--device cuda] [--json OUT] [--print]

Scenes: the images of vqa_val (fit) and vqa_test (report), from the valA scene JSON. Items and scoring:
callosum.eval.tier3_precheck (true vs swapped colour-shape binding; present vs absent colour), template
"This is a photo of {}.", padding="max_length" (SigLIP's text tower needs it), logit = cos * exp(t) + b. Percentile
ranks of the margin are fitted on val and applied unchanged to test. Not run yet (2026-10-30).
Exit: 0 ok, 2 usage, 3 data missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def split_scenes(data: Path, root: Path, split_file: str, limit: int | None) -> list[dict]:
    from callosum.data.adapters import load_rows
    from callosum.data.tier3 import load_clevr
    rows = load_rows(data / f"{split_file}.jsonl")
    want = sorted({(r["image_split"], r["image_index"]) for r in rows})[:limit] if limit else \
        sorted({(r["image_split"], r["image_index"]) for r in rows})
    cache: dict[str, dict] = {}
    out = []
    for split, idx in want:
        if split not in cache:
            cache[split] = load_clevr(root, split)[0]
        out.append({**cache[split][idx], "_split": split})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/tier3")
    ap.add_argument("--clevr-root", default=None)
    ap.add_argument("--model", default="google/siglip-base-patch16-224")
    ap.add_argument("--val", default="vqa_val")
    ap.add_argument("--test", default="vqa_test")
    ap.add_argument("--limit", type=int, default=None, help="scenes per split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default=None)
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    import yaml
    data = Path(a.data)
    root = Path(a.clevr_root or yaml.safe_load(Path("configs/data/tier3.yaml").read_text())["generator"]["clevr_root"])
    missing = [f for f in (a.val, a.test) if not (data / f"{f}.jsonl").is_file()]
    if missing:
        print(f"siglip-conf: missing {missing} in {data}", file=sys.stderr)
        return 3
    if a.print:
        print(f"siglip-conf: {a.model} val={a.val} test={a.test} root={root}")
        return 0
    import torch
    from transformers import AutoProcessor, SiglipModel

    from callosum.data.tier3 import image_path, load_image
    from callosum.eval.tier3_precheck import run_confidence
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32
    model = SiglipModel.from_pretrained(a.model, dtype=dtype).to(a.device).eval()
    proc = AutoProcessor.from_pretrained(a.model)

    @torch.no_grad()
    def scorer(scene: dict, phrases: list[str]) -> list[float]:
        img = load_image(root, {"image": image_path(scene["_split"], scene), "overlay": None})
        inp = proc(text=phrases, images=img, padding="max_length", return_tensors="pt").to(a.device)
        inp["pixel_values"] = inp["pixel_values"].to(dtype)
        return model(**inp).logits_per_image[0].float().tolist()

    rep = run_confidence(split_scenes(data, root, a.val, a.limit), split_scenes(data, root, a.test, a.limit),
                         scorer, a.seed)
    out = {"model": a.model, "val": a.val, "test": a.test, "limit": a.limit, "report": rep}
    print(json.dumps(out, indent=2))
    if a.json:
        with open(a.json, "a") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
