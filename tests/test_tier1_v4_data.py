"""Data v4 beside v7 (plan-adw-phase1b-writer-steps step 2): the restored config regenerates the
committed manifest, shares its b files with v7, and chain.sh can regenerate a second data dir."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import yaml

from callosum.data import tier1

ROOT = Path(__file__).resolve().parents[1]
V4_CFG = ROOT / "configs/data/tier1_v4.yaml"
CHAIN = ROOT / "experiments/tier1/chain.sh"


def _manifest(d: str) -> dict:
    """The committed manifest (git), so the test also runs on dl385, where /data/ is not synced. Without git
    metadata (an archive export of the public tree) it falls back to the shipped `<d>/manifest.json`."""
    try:
        text = subprocess.run(["git", "show", f"HEAD:{d}/manifest.json"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        text = (ROOT / d / "manifest.json").read_text()
    return json.loads(text)["files"]


def test_manifest_falls_back_to_shipped_file_without_git(monkeypatch):
    """An export without .git (or without a git binary) still reads the manifest that ships with the data."""
    def no_git(*args, **kwargs):
        raise subprocess.CalledProcessError(128, args[0] if args else "git")

    monkeypatch.setattr(subprocess, "run", no_git)
    shipped = json.loads((ROOT / "data/tier1_v4/manifest.json").read_text())["files"]
    assert _manifest("data/tier1_v4") == shipped


def test_v4_config_differs_from_v7_only_in_values_and_dir():
    v4 = yaml.safe_load(V4_CFG.read_text())
    v7 = yaml.safe_load((ROOT / "configs/data/tier1.yaml").read_text())
    assert v4["output"]["dir"] == "data/tier1_v4" and v4["keys"]["value_max"] == 99
    v4["output"]["dir"], v4["keys"]["value_max"] = v7["output"]["dir"], v7["keys"]["value_max"]
    assert v4 == v7


def test_v4_manifest_b_files_equal_v7_and_joint_differs():
    v4, v7 = _manifest("data/tier1_v4"), _manifest("data/tier1")
    assert set(v4) == set(v7)
    for name in v4:
        if name.startswith("b_"):
            assert v4[name] == v7[name], name
        else:
            assert v4[name]["sha256"] != v7[name]["sha256"], name


def test_v4_regenerates_committed_manifest(tmp_path):
    """The full v4 set (~5 s on yoga): chain.sh's hash check for data/tier1_v4, run on CPU."""
    cfg = tier1.Tier1Config.from_yaml(str(V4_CFG))
    m = tier1.write(cfg, V4_CFG.read_text(), tmp_path / "v4")
    assert m["files"] == _manifest("data/tier1_v4")


def _chain_print(stages: Path) -> list[str]:
    env = dict(os.environ, CALLOSUM_SCRATCH=str(stages.parent / "scratch"))
    out = subprocess.run(["bash", str(CHAIN), "--stages", str(stages), "--print"], cwd=ROOT, env=env,
                         capture_output=True, text=True).stdout
    return [ln.split(" ", 1)[1] if ln[:4].isdigit() else ln for ln in out.splitlines()]


def test_chain_data_stage_line(tmp_path):
    plain = tmp_path / "plain.txt"
    plain.write_text("cmd echo hi\n")
    extra = tmp_path / "extra.txt"
    extra.write_text("data configs/data/tier1_v4.yaml\ncmd echo hi\n")
    p, e = _chain_print(plain), _chain_print(extra)
    default = ["data START", "  would run: python3 -m callosum.data.tier1 --config configs/data/tier1.yaml"]
    assert p[1:3] == default and e[1:3] == default
    assert e[3:5] == ["data-tier1_v4 START",
                      "  would run: python3 -m callosum.data.tier1 --config configs/data/tier1_v4.yaml"]
    assert "data-tier1_v4 START" not in p
    assert p[-1] == e[-1] == "DONE"
