"""CPU tests for scripts/analysis/c2c_equivalence.py (synthetic per-item CSVs, no model)."""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "c2c_equivalence", ROOT / "scripts" / "analysis" / "c2c_equivalence.py")
eq = importlib.util.module_from_spec(_spec)
sys.modules["c2c_equivalence"] = eq
_spec.loader.exec_module(eq)

N = {"mmlu-redux": 600, "ai2-arc": 300, "openbookqa": 200}


def _write(root: Path, name: str, correct) -> None:
    d = root / name
    d.mkdir(parents=True)
    with open(d / "M_x_generate_1_cot.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["subject", "question_id", "question", "is_correct"])
        for i, c in enumerate(correct):
            # question_id restarts per subject, as on mmlu-redux
            w.writerow([f"sub{i % 3}", i // 3, f"question {i}", "True" if c else "False"])


def _make(root: Path, acc: dict[str, list[float]], seed: int = 0) -> None:
    """acc: arm -> per-seed accuracy; items share a latent difficulty so pairs are correlated."""
    rng = np.random.default_rng(seed)
    for ds, n in N.items():
        u = rng.random(n)
        _write(root, eq.RECEIVER.format(ds=ds), u < 0.35)
        for arm, accs in acc.items():
            for k, p in enumerate(accs):
                noise = rng.random(n)
                _write(root, eq.ARMS[arm].format(ds=ds) + str(42 + k),
                       np.where(rng.random(n) < 0.8, u, noise) < p)


def test_t_quantile_matches_tables():
    assert eq.t_quantile(0.975, 1) == pytest.approx(12.7062, abs=1e-3)
    assert eq.t_quantile(0.975, 2) == pytest.approx(4.3027, abs=1e-3)
    assert eq.t_quantile(0.95, 6) == pytest.approx(1.9432, abs=1e-3)
    assert eq.t_quantile(0.975, 1e6) == pytest.approx(1.95996, abs=1e-3)
    with pytest.raises(ValueError):
        eq.t_quantile(0.4, 3)


def test_verdict_ci_inclusion():
    assert eq.verdict([-1.0, 1.5], 2.0) == {"equivalent": True, "non_inferior": True}
    assert eq.verdict([-1.0, 2.5], 2.0) == {"equivalent": False, "non_inferior": True}
    assert eq.verdict([-2.5, 0.5], 2.0) == {"equivalent": False, "non_inferior": False}
    assert eq.verdict(None, 2.0) == {"equivalent": None, "non_inferior": None}
    assert eq.verdict([-1.0, 1.0], float("nan"))["equivalent"] is None


def test_analyse_synthetic(tmp_path):
    _make(tmp_path, {"C": [0.45, 0.47], "S": [0.46, 0.46, 0.46], "N": [0.46],
                     "L768": [0.30, 0.30], "L32": [0.46, 0.45, 0.47]})
    res = eq.analyse(tmp_path, n_boot=400, seed=1)
    assert res["n_items"] == N and set(res["comparisons"]) == {"S", "N", "L768", "L32"}
    assert res["inventory"]["S"]["seeds_used"] == [42, 43, 44]
    s = res["comparisons"]["S"]["mmlu-redux"]
    # the estimate is the difference of seed-mean accuracies
    arms = res["arms"]["mmlu-redux"]["seed_mean"]
    assert s["diff"] == pytest.approx(arms["S"] - arms["C"], abs=0.02)
    lo, hi = s["intervals"]["95"]["item"]["ci"]
    lo90, hi90 = s["intervals"]["90"]["item"]["ci"]
    assert lo <= lo90 < s["diff"] < hi90 <= hi
    # bootstrap SE agrees with the analytic paired SE: 95 % half-width ~ 1.96 SE
    assert (hi - lo) / 2 == pytest.approx(1.96 * s["se_item"], rel=0.2)
    # pooled scope has all items and the total interval is wider than the item one
    p = res["comparisons"]["S"]["pooled"]
    assert p["n_items"] == sum(N.values())
    t = p["intervals"]["90"]["total_pooled"]["ci"]
    i = p["intervals"]["90"]["item"]["ci"]
    assert t[1] - t[0] > i[1] - i[0]
    # a one-seed arm has no Welch interval but has the pooled-SD one
    n = res["comparisons"]["N"]["ai2-arc"]["intervals"]["90"]
    assert n["total_welch"]["ci"] is None and n["total_pooled"]["ci"] is not None
    assert n["total_welch"]["verdicts"]["prereg"]["non_inferior"] is None
    # an arm 15 points below C is not non-inferior at any margin of a few points
    bad = res["comparisons"]["L768"]["mmlu-redux"]["intervals"]["90"]["item"]["verdicts"]
    assert bad["prereg"] == {"equivalent": False, "non_inferior": False}
    assert "| S (3) vs C (2) | pooled |" in eq.markdown(res)


def test_identical_arm_is_equivalent_and_incomplete_seed_skipped(tmp_path):
    _make(tmp_path, {"C": [0.5, 0.5]})
    # S = exact copies of C's two runs; a third S seed exists on one dataset only
    for ds in eq.DATASETS:
        for s in (42, 43):
            src = tmp_path / (eq.ARMS["C"].format(ds=ds) + str(s))
            dst = tmp_path / (eq.ARMS["S"].format(ds=ds) + str(s))
            dst.mkdir()
            (dst / "x_cot.csv").write_text((src / "M_x_generate_1_cot.csv").read_text())
    _write(tmp_path, eq.ARMS["S"].format(ds="ai2-arc") + "44", [True] * N["ai2-arc"])
    res = eq.analyse(tmp_path, n_boot=200, seed=2)
    assert res["inventory"]["S"] == {"seeds_used": [42, 43],
                                     "incomplete": {"44": ["mmlu-redux", "openbookqa"]}}
    assert set(res["comparisons"]) == {"S"}
    r = res["comparisons"]["S"]["pooled"]
    assert r["diff"] == 0.0 and r["intervals"]["95"]["item"]["ci"] == [0.0, 0.0]
    assert r["intervals"]["95"]["item"]["verdicts"]["prereg"]["equivalent"] is True


def test_missing_reference_exits_3(tmp_path):
    assert eq.main(["--eval-root", str(tmp_path), "--out", str(tmp_path / "o.json")]) == 3
    assert eq.main(["--boot", "5"]) == 2
