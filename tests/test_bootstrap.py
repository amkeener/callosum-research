"""Key-clustered bootstrap."""
from __future__ import annotations

import random

from callosum.eval.bootstrap import ci, diff_ci


def _items(n_keys=50, per_key=20, p=0.5, seed=0):
    rng = random.Random(seed)
    items = []
    good = {f"K{i:04d}": rng.random() < p for i in range(n_keys)}
    for i in range(n_keys * per_key):
        ks = rng.sample(sorted(good), 2)
        items.append({"id": str(i), "keys": ks, "correct": float(all(good[k] for k in ks))})
    return items


def test_key_clustering_widens_the_interval():
    items = _items()
    clustered = ci(items, n_boot=500)
    naive = ci([{**it, "keys": []} for it in items], n_boot=500)  # item bootstrap
    assert abs(clustered["mean"] - naive["mean"]) < 1e-12
    assert (clustered["hi"] - clustered["lo"]) > 1.5 * (naive["hi"] - naive["lo"])


def test_diff_ci_paired_zero_for_identical():
    items = _items()
    d = diff_ci(items, items, n_boot=200)
    assert d["mean"] == 0 and d["lo"] == 0 and d["hi"] == 0


def test_interval_contains_mean():
    r = ci(_items(seed=3), n_boot=300)
    assert r["lo"] <= r["mean"] <= r["hi"] and r["n_keys"] == 50
