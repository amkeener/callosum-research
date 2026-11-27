"""Key-clustered bootstrap for tier 1 accuracies (Andrew, 2026-10-24).

Joint items that share a key are not independent: if A misremembers K0017, every item using
K0017 fails together. Resampling items would understate the spread, so resample **keys** with
replacement: an item's weight in one replicate is the product, over its distinct keys, of how many
times each key was drawn (0 if any key is missing). Items without keys (B's literal rows) fall back
to an ordinary item bootstrap.

`ci(items)` gives the point estimate and a percentile interval for one condition;
`diff_ci(a, b)` the same for a paired difference on identical items (C3 - C7, C3 - shuffled), using
the same key draws for both sides.
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence


def _weights(items: Sequence[dict], rng: random.Random, keys: list[str]) -> list[float]:
    if not keys:
        idx = Counter(rng.randrange(len(items)) for _ in items)
        return [float(idx.get(i, 0)) for i in range(len(items))]
    draw = Counter(rng.choice(keys) for _ in keys)
    out = []
    for it in items:
        w = 1.0
        for k in set(it["keys"]):
            w *= draw.get(k, 0)
            if w == 0:
                break
        out.append(w)
    return out


def _all_keys(items: Sequence[dict]) -> list[str]:
    return sorted({k for it in items for k in it["keys"]})


def ci(items: Sequence[dict], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """items: dicts with `keys` (list) and `correct` (0..1, e.g. averaged over seeds)."""
    point = sum(it["correct"] for it in items) / len(items)
    rng, keys, reps = random.Random(seed), _all_keys(items), []
    for _ in range(n_boot):
        w = _weights(items, rng, keys)
        tot = sum(w)
        if tot:
            reps.append(sum(wi * it["correct"] for wi, it in zip(w, items)) / tot)
    reps.sort()
    lo, hi = reps[int(alpha / 2 * len(reps))], reps[int((1 - alpha / 2) * len(reps)) - 1]
    return {"mean": point, "lo": lo, "hi": hi, "n_items": len(items), "n_keys": len(keys),
            "n_boot": len(reps)}


def diff_ci(a: Sequence[dict], b: Sequence[dict], n_boot: int = 2000, alpha: float = 0.05,
            seed: int = 0) -> dict:
    """Paired a - b on the same items (matched by id); the same key draws weight both sides."""
    bi = {it["id"]: it for it in b}
    pairs = [(it, bi[it["id"]]) for it in a if it["id"] in bi]
    items = [{"id": x["id"], "keys": x["keys"], "correct": x["correct"] - y["correct"]}
             for x, y in pairs]
    return ci(items, n_boot, alpha, seed)
