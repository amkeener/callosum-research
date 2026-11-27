"""scripts/dl385/_tier4_probe_4b.py on CPU: argument parsing, the report shape and exit codes (the probe itself
needs CUDA and Qwen3-4B and runs on dl385)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("probe4b", ROOT / "scripts/dl385/_tier4_probe_4b.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_defaults(monkeypatch):
    monkeypatch.setenv("CALLOSUM_SCRATCH", "/tmp/x")
    a = probe.parse_args([])
    assert (a.rows, a.steps, a.model) == (256, 200, "Qwen/Qwen3-4B")
    assert a.json == Path("/tmp/x/tier4/probe_4b.json") and a.data == Path("~/callosum/data/tier2").expanduser()


@pytest.mark.parametrize("argv", [["--rows", "0"], ["--json", "/path/to/local-judges/x.json"], ["--bogus"]])
def test_bad_arguments_exit_3(argv):
    with pytest.raises(SystemExit) as e:
        probe.parse_args(argv)
    assert e.value.code == 3


def test_attempt_order_follows_the_plan():
    assert probe.ATTEMPTS[0] == (256, False, 64, 1) and probe.ATTEMPTS[1] == (256, False, 64, 2)
    assert [r for r, *_ in probe.ATTEMPTS] == [256] * 4 + [128] * 4
    assert all(b % acc == 0 for _, _, b, acc in probe.ATTEMPTS)


def test_verdict_codes():
    base = probe.empty_report(probe.parse_args([]))
    assert set(base) >= {"probe", "model", "precision", "overflow", "fit", "verdict"} and "no bf16" in base["precision"]
    assert probe.verdict(base)["exit"] == 0
    assert probe.verdict({**base, "overflow": {"overflow": True}, "fit": {"chosen": None}})["exit"] == 1
    assert probe.verdict({**base, "overflow": {"overflow": False}, "fit": {"chosen": None}})["exit"] == 2
    ok = probe.verdict({**base, "overflow": {"overflow": False}, "fit": {"chosen": {"tag": "r256"}}})
    assert ok == {"overflow": False, "fits": True, "exit": 0, "reason": "ok"}
    assert probe.rows_per_gpu_hour(200, 64, 0.5) == 25600 and probe.rows_per_gpu_hour(1, 64, 0.0) is None


def test_missing_inputs_exit_3_and_write_report(tmp_path):
    out = tmp_path / "deep" / "probe.json"
    rc = probe.main(["--data", str(tmp_path / "no-data"), "--json", str(out)])
    assert rc == 3
    rep = json.loads(out.read_text())
    assert rep["verdict"]["exit"] == 3 and any("a_train.jsonl" in m for m in rep["verdict"]["missing"])


# ---------------------------------------------------------------- _tier4_byte_identity.sh (argument handling only)

SH = ROOT / "scripts/dl385/_tier4_byte_identity.sh"


def _sh(*args, tmp):
    import subprocess
    import sys
    return subprocess.run(["bash", str(SH), "--out", str(tmp / "bi"), *args], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PYTHON": sys.executable, "CALLOSUM_SCRATCH": str(tmp)})


def test_byte_identity_print_and_usage(tmp_path):
    r = _sh("--print", tmp=tmp_path)
    assert r.returncode == 0 and "callosum.data.tier2 --config configs/data/tier2.yaml" in r.stdout
    assert "--tier2 " + str(tmp_path / "bi" / "tier2") in r.stdout and not (tmp_path / "bi").exists()
    assert _sh("--bogus", tmp=tmp_path).returncode == 3
    assert _sh("--tiers", "tier3", tmp=tmp_path).returncode == 3  # tier3 needs the regenerated tier2
    assert _sh("--tiers", "tier2 tier3", "--clevr-root", str(tmp_path / "nope"), tmp=tmp_path).returncode == 3
