"""Tier 4 configs (plan-adw-phase4-tier4 step 6) against the committed data/tier4 manifest: every config loads, every
file it names exists, fp16 only (no bf16 anywhere), generalists at each N see the same data, and the stage file runs
through chain.sh --tier 4 --print. Step 14's update configs (specialist_d0v2, router_n8v2) read data/tier4_v2 and its
committed manifest."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from callosum.train.config import RunConfig, expand_files

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/tier4"
MANIFESTS = {d: json.loads((ROOT / d / "manifest.json").read_text())["files"] for d in ("data/tier4", "data/tier4_v2", "data/tier4_u")
             if (ROOT / d / "manifest.json").is_file()}
MANIFEST = MANIFESTS["data/tier4"]
ALL = sorted(CFG.glob("*.yaml"))
UPDATE = {"specialist_d0v2", "router_n8v2"}  # step 14: data/tier4_v2
RETRAINED = {f"specialist_d{k}u" for k in range(8)}  # Ender 2026-11-01: 3x unknown rows, data/tier4_u


def _load(name: str) -> RunConfig:
    return RunConfig.from_yaml(CFG / f"{name}.yaml")


def test_expected_configs_exist():
    names = {p.stem for p in ALL}
    assert names == {f"specialist_d{k}" for k in range(8)} | {f"router_n{n}" for n in (2, 4, 8)} | {
        f"c1cot17-n{n}" for n in (2, 4, 8)} | {f"c1cot17e-n{n}" for n in (2, 4, 8)} | {f"c1cot17r-n{n}" for n in (2, 4, 8)} | {"c1cot17ee-n2", "c1cot4b-n8"} | UPDATE | RETRAINED


@pytest.mark.parametrize("path", ALL, ids=lambda p: p.stem)
def test_loads_and_files_in_manifest(path):
    cfg = RunConfig.from_yaml(path)
    assert cfg.data_dir == ("data/tier4_v2" if path.stem in UPDATE else "data/tier4_u" if path.stem in RETRAINED else "data/tier4")
    files = cfg.train_files + cfg.eval_files + ([cfg.train.select_file] if cfg.train.select_file else [])
    for es in (cfg.early_stop or {}).get("all", []):
        files.append(es["file"])
    if cfg.data_dir not in MANIFESTS:
        pytest.skip(f"{cfg.data_dir}/manifest.json not generated yet (dl385)")
    missing = [f for f in files if f not in MANIFESTS[cfg.data_dir]]
    assert not missing, missing
    # specialists: pure fp32 as B3r (owner 2026-10-31); generalists: fp16 + GradScaler; never bf16. The N = 8 router
    # is fp32 too (2026-11-01: its fp16 run went non-finite at step 3440; N = 2 and 4 finished clean and stand), and
    # so are step 14's update runs (the retrained specialist and the N = 8 router refit)
    assert cfg.train.fp16 is not path.stem.startswith(("specialist_", "router_n8"))
    assert "bf16" not in path.read_text().replace("never bf16", "")
    assert cfg.run.endswith("-tier4")


def test_specialists_follow_b3r():
    for k in range(8):
        c = _load(f"specialist_d{k}")
        assert c.target == "full" and list(c.models.values()) == ["Qwen/Qwen3-0.6B"]
        assert c.train_files == [f"d{k}_train", f"d{k}_unknown_train"]
        assert (c.train.lr, c.train.batch, c.train.budget_gpu_hours, c.train.save_steps) == (5e-5, 128, 0.6, 0)
        assert c.train.keep is None
        bars = {b["file"]: b["accuracy"] for b in c.early_stop["all"]}
        assert bars == {f"d{k}_inline_test": 0.95, f"d{k}_id_test": 0.85}


def test_routers_one_per_n():
    for n in (2, 4, 8):
        c = _load(f"router_n{n}")
        assert c.target == "full" and c.train_files == [f"n{n}_router_train"] and c.train.select_file is None


def test_update_configs_follow_step14():
    """specialist_d0v2 = specialist_d0's recipe on the v2 files; router_n8v2 = a refit of the trained N = 8 router."""
    d0, v2 = _load("specialist_d0"), _load("specialist_d0v2")
    assert v2.run == "spec-d0v2-tier4" and v2.models == d0.models and v2.target == "full"
    assert v2.train == d0.train and v2.train.budget_gpu_hours == 0.6 and v2.train.fp16 is False
    assert v2.train_files == ["d0v2_train", "d0v2_unknown_train"]
    assert v2.eval_files == [f.replace("d0_", "d0v2_") for f in d0.eval_files]
    assert {b["file"]: b["accuracy"] for b in v2.early_stop["all"]} == {"d0v2_inline_test": 0.95, "d0v2_id_test": 0.85}
    r8, rv = _load("router_n8"), _load("router_n8v2")
    assert rv.run == "router-n8v2-tier4" and rv.target == "full" and rv.tokenizer == "Qwen/Qwen3-0.6B"
    assert list(rv.models.values()) == [os.path.expandvars("${CALLOSUM_SCRATCH}/tier4/runs/router-n8-tier4-s42/final")]
    assert rv.train_files == ["n8v2_router_train"] and rv.eval_files == ["n8_router_test"]
    assert (rv.train.epochs, rv.train.lr, rv.train.batch, rv.train.fp16, rv.train.budget_gpu_hours) == \
        (2.0, r8.train.lr, r8.train.batch, False, 0.2)
    assert rv.train.select_file is None and rv.train.save_steps == 0
    v2m = MANIFESTS["data/tier4_v2"]
    for f in MANIFEST:  # the v1 files of data/tier4_v2 are byte-identical to data/tier4's
        assert v2m[f] == MANIFEST[f], f
    assert {f for f in v2m if f not in MANIFEST} == {f"d0v2_{x}" for x in (
        "train", "unknown_train", "id_test", "inline_test", "unknown_test", "changed_test", "unchanged_test", "facts")} \
        | {"n8v2_joint_test2_changed", "n8v2_joint_test2_unchanged", "n8v2_router_train"}


def _generalist_data(n: int) -> list[str]:
    return [f"d{k}_train" for k in range(n)] + [f"d{k}_unknown_train" for k in range(n)] + [f"n{n}_joint_train"]


def test_generalists_matched_data_at_each_n():
    for n in (2, 4, 8):
        c = _load(f"c1cot17-n{n}")
        assert sorted(c.train_files) == sorted(_generalist_data(n))  # the N-world's specialist corpora + joint
        spec = [f for k in range(n) for f in _load(f"specialist_d{k}").train_files]
        assert set(spec) <= set(c.train_files)
        assert c.cot and c.target == "lora" and c.lora.rank == 256 and c.train.keep == "best+final"
        assert c.train.select_file == f"n{n}_joint_val" and c.models == {"g": "Qwen/Qwen3-1.7B"}
        assert c.train.budget_gpu_hours is None and "TODO(step 11)" in (CFG / f"c1cot17-n{n}.yaml").read_text()
    big = _load("c1cot4b-n8")
    assert big.train_files == _load("c1cot17-n8").train_files and big.eval_files == _load("c1cot17-n8").eval_files
    assert big.models == {"g": "Qwen/Qwen3-4B"} and big.train.grad_checkpointing and big.train.keep == "best+final"
    assert big.train.budget_gpu_hours == 9.0 and big.train.save_at_gpu_hours is None
    assert "set from the probe" in (CFG / "c1cot4b-n8.yaml").read_text()


def test_eval_globs_cover_every_domain():
    assert expand_files(ROOT / "data/tier4" / "sample", ["d*_id_test"]) == [f"d{k}_id_test" for k in range(8)]


def test_specialists4_stage_file_prints_through_chain(tmp_path):
    r = subprocess.run(["bash", str(ROOT / "experiments/tier1/chain.sh"), "--tier", "4", "--stages",
                        str(ROOT / "experiments/tier4/stages/specialists4.txt"), "--print"],
                       capture_output=True, text=True, cwd=ROOT,
                       env={"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "CALLOSUM_SCRATCH": str(tmp_path)})
    assert r.stdout.rstrip().endswith("DONE"), r.stderr  # --print ends on note DONE (its exit status is 1 at any tier)
    assert "callosum.data.tier4 --config configs/data/tier4.yaml" in r.stdout
    assert r.stdout.count("train-spec-d") == 8 and f"{tmp_path}/tier4/runs/spec-d7-tier4-s0" in r.stdout
    bad = subprocess.run(["bash", str(ROOT / "experiments/tier1/chain.sh"), "--tier", "5", "--stages",
                          str(ROOT / "experiments/tier4/stages/specialists4.txt"), "--print"],
                         capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode == 2


def test_upgrade4_stage_file_prints_through_chain(tmp_path):
    r = subprocess.run(["bash", str(ROOT / "experiments/tier1/chain.sh"), "--tier", "4", "--stages",
                        str(ROOT / "experiments/tier4/stages/upgrade4.txt"), "--print"],
                       capture_output=True, text=True, cwd=ROOT,
                       env={"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "CALLOSUM_SCRATCH": str(tmp_path)})
    assert r.stdout.rstrip().endswith("DONE"), r.stderr
    assert "callosum.data.tier4 --config configs/data/tier4.yaml" in r.stdout  # data/tier4 first, then v2
    assert "callosum.data.tier4 --config configs/data/tier4_v2.yaml" in r.stdout
    assert f"{tmp_path}/tier4/runs/spec-d0v2-tier4-s0 --resume-from auto" in r.stdout
    assert f"{tmp_path}/tier4/runs/router-n8v2-tier4-s42 --resume-from auto" in r.stdout
    assert r.stdout.count("--spec-override 0=spec-d0v2-tier4-s0") == 2 and "--tag v1" in r.stdout
    assert r.stdout.count("--files n8v2_joint_test2_changed n8v2_joint_test2_unchanged") == 3
    assert "_tier4_upgrade_b.py" in r.stdout.splitlines()[-2]
