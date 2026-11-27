#!/usr/bin/env python3
"""_tier3_cache_features.py - cache SigLIP pass-1 features for every image (+ overlay) the tier 3 rows name (dl385).

    python3 scripts/dl385/_tier3_cache_features.py --print                     # dry run: counts, bytes, df
    python3 scripts/dl385/_tier3_cache_features.py [--data data/tier3] [--clevr-root DIR] [--out DIR] \
        [--encoder google/siglip-base-patch16-224] [--batch 64] [--limit N] [--device cuda] [--min-free-gb 20]

Plan step 8 (pass 1 only; pass 2 runs live with prompts). Keys come from callosum.data.tier3.collect_feature_specs
(the image path, plus an overlay hash for hub-owned conflict rows; the overlay is drawn here, before preprocessing).
Disk guard FIRST: estimated bytes = keys x 196 x 768 x 2 (fp16); abort if `df` would leave less than --min-free-gb
after the write. Output in --out (default $CALLOSUM_SCRATCH/tier3/features): features.npy (N, 196, 768) fp16
written through a memmap, and index.json {keys, encoder, image_px, shape, dtype, pillow, data_manifest_sha256,
complete}; complete flips to true only after the last batch, and CachedFeatures refuses an incomplete cache.
--limit N caches the first N keys only (the cached-vs-live check on 100 images). Not run yet (2026-10-30).
Exit: 0 ok, 2 usage, 3 data or images missing, 10 disk guard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

N_PATCH, WIDTH, BYTES = 196, 768, 2
SCRATCH = Path(os.environ.get("CALLOSUM_SCRATCH", "./scratch"))


def needed_bytes(n_keys: int, n_patch: int = N_PATCH, width: int = WIDTH) -> int:
    return n_keys * n_patch * width * BYTES


def disk_check(path: Path, need: int, min_free_gb: float,
               free_fn: Callable[[Path], int] | None = None) -> tuple[bool, float]:
    """(ok, free GB after the write) for the filesystem holding `path` (its nearest existing parent)."""
    p = path
    while not p.exists():
        p = p.parent
    free = (free_fn or (lambda q: shutil.disk_usage(q).free))(p)
    after = (free - need) / 2**30
    return after >= min_free_gb, round(after, 2)


def write_cache(specs: dict[str, dict], featurize: Callable[[list[str]], "object"], out: Path, batch: int,
                meta: dict, log=print) -> int:
    """Run `featurize(keys) -> (b, n_patch, d)` over `specs` in batches into out/features.npy; returns rows written."""
    import numpy as np

    from callosum.models.encoders import FEATURES_FILE, INDEX_FILE
    keys = list(specs)
    out.mkdir(parents=True, exist_ok=True)
    arr = None
    index = {**meta, "keys": keys, "complete": False}
    (out / INDEX_FILE).write_text(json.dumps(index))
    for i in range(0, len(keys), batch):
        f = featurize(keys[i:i + batch])
        f = f.detach().float().cpu().numpy().astype(np.float16)
        if arr is None:
            arr = np.lib.format.open_memmap(out / FEATURES_FILE, mode="w+", dtype=np.float16,
                                            shape=(len(keys), *f.shape[1:]))
        arr[i:i + len(f)] = f
        if (i // batch) % 50 == 0:
            log(f"cache: {i + len(f)}/{len(keys)}")
    if arr is not None:
        arr.flush()
        index["shape"] = list(arr.shape)
    index["complete"] = True
    (out / INDEX_FILE).write_text(json.dumps(index))
    return len(keys)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/tier3")
    ap.add_argument("--data-config", default="configs/data/tier3.yaml")
    ap.add_argument("--clevr-root", default=None, help="default: generator.clevr_root of --data-config")
    ap.add_argument("--out", default=str(SCRATCH / "tier3" / "features"))
    ap.add_argument("--encoder", default="google/siglip-base-patch16-224")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    import yaml

    from callosum.data.tier3 import collect_feature_specs
    data = Path(a.data)
    if not (data / "manifest.json").is_file():
        print(f"cache: {data}/manifest.json missing (run python -m callosum.data.tier3 first)", file=sys.stderr)
        return 3
    root = Path(a.clevr_root or yaml.safe_load(Path(a.data_config).read_text())["generator"]["clevr_root"])
    specs = collect_feature_specs(data)
    if a.limit:
        specs = dict(list(specs.items())[:a.limit])
    need = needed_bytes(len(specs))
    out = Path(a.out)
    ok, after = disk_check(out, need, a.min_free_gb)
    print(f"cache: {len(specs)} keys, {need / 2**30:.2f} GB -> {out}; {after} GB free after the write "
          f"(min {a.min_free_gb})")
    if not ok:
        print("cache: disk guard: not enough space; nothing written", file=sys.stderr)
        return 10
    if a.print:
        return 0
    missing = [s["image"] for s in specs.values() if not (root / s["image"]).is_file()]
    if missing:
        print(f"cache: {len(missing)} images missing under {root}, e.g. {missing[0]}", file=sys.stderr)
        return 3
    import PIL
    import torch

    from callosum.models.encoders import LiveFeatures, load_siglip_vision
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32
    live = LiveFeatures(load_siglip_vision(a.encoder, dtype, a.device), root, specs, a.device, dtype)
    meta = {"encoder": a.encoder, "image_px": 224, "dtype": "float16", "pillow": PIL.__version__,
            "data_manifest_sha256": hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest(),
            "limit": a.limit}
    n = write_cache(specs, live.get, out, a.batch, meta)
    print(f"cache: done, {n} features")
    return 0


if __name__ == "__main__":
    sys.exit(main())
