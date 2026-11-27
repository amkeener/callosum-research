"""scripts/dl385/_tier4_spec_conf.py's rank-based AUC (known vs unknown): perfect separation, reversed, ties count half,
random is near 0.5, -inf rows rank lowest, an empty side is nan."""
from __future__ import annotations

import importlib.util
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("spec_conf", ROOT / "scripts" / "dl385" / "_tier4_spec_conf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_auc_perfect_and_reversed():
    m = _mod()
    assert m.auc([0.9, 0.8, 0.7], [0.1, 0.2, 0.3]) == 1.0
    assert m.auc([0.1, 0.2, 0.3], [0.9, 0.8, 0.7]) == 0.0


def test_auc_ties_count_half():
    m = _mod()
    assert m.auc([0.5, 0.5], [0.5, 0.5]) == 0.5
    # pos {1, 0.5}, neg {0.5, 0}: pairs (1>0.5, 1>0, 0.5=0.5 half, 0.5>0) = 3.5 / 4
    assert math.isclose(m.auc([1.0, 0.5], [0.5, 0.0]), 0.875)
    # -inf (no generated token) ranks below everything, ties among -inf count half
    assert m.auc([0.2, float("-inf")], [float("-inf")]) == 0.75


def test_auc_random_near_half_and_empty_nan():
    m = _mod()
    rng = random.Random(0)
    pos = [rng.random() for _ in range(2000)]
    neg = [rng.random() for _ in range(2000)]
    assert abs(m.auc(pos, neg) - 0.5) < 0.03
    assert math.isnan(m.auc([], [0.1]))
    assert math.isnan(m.auc([0.1], []))
