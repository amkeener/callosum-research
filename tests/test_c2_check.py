"""C2 sanity check plumbing with trivial baselines on generated tmp data."""
from __future__ import annotations

import pytest
import yaml

from callosum.data import tier1
from callosum.eval import c2_check
from test_tier1_data import small_config_dict


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c2")
    d = small_config_dict()
    tier1.write(tier1.Tier1Config.from_dict(d), yaml.safe_dump(d), tmp / "data")
    return tmp


def _acc(results):
    return {r["split"]: r["accuracy"] for r in results}


@pytest.mark.parametrize("baseline", ["majority", "random"])
def test_trivial_baselines_near_zero_on_joint(data, baseline):
    res = _acc(c2_check.run_baseline(baseline, data / "data", data / "out"))
    for split, acc in res.items():
        # v7 (single-digit values): answers on the template splits pile up on small integers
        # (top answer "2" at 0.27 on the committed data); the key splits stay near uniform.
        if split in ("joint_id_test", "joint_ood_key"):
            assert acc < 0.08, (split, acc)
        elif split.startswith("joint"):
            assert acc < 0.35, (split, acc)
    assert (data / "out" / f"tier1-c2-check-{baseline}.jsonl").is_file()


def test_oracles_solve_their_own_family(data):
    a = _acc(c2_check.run_baseline("oracle-a", data / "data", data / "out"))
    b = _acc(c2_check.run_baseline("oracle-b", data / "data", data / "out"))
    assert a["a_id_test"] == 1.0 and b["b_id_test"] == 1.0 and b["b_ood_template"] == 1.0
    assert a["joint_ood_key"] < 0.05 and b["joint_ood_key"] < 0.05


def test_cli_exit_codes(tmp_path, data):
    assert c2_check.main(["--baseline", "majority", "--data", str(tmp_path)]) == 3
    assert c2_check.main(["--baseline", "majority", "--print", "--data", str(data / "data")]) == 0
