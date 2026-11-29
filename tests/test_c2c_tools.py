"""CPU tests for the C2C reproduction tooling (no model loads)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
C2C = ROOT / "experiments" / "c2c"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, C2C / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mec = _load("make_eval_config")
cr = _load("collect_results")

BASE_YAML = {
    "model": {
        "model_name": "Rosetta",
        "rosetta_config": {"base_model": "x", "teacher_model": "y", "is_do_alignment": False,
                           "checkpoints_dir": "local/ckpt"},
        "generation_config": {"do_sample": False, "max_new_tokens": 64},
    },
    "output": {"output_dir": "local/out"},
    "eval": {"dataset": "mmlu-redux", "gpu_ids": [0], "answer_method": "generate", "use_cot": False,
             "use_template": True, "sample_interval": 1, "math_grading_method": "comprehensive"},
}


@pytest.mark.parametrize("mode", mec.MODES)
@pytest.mark.parametrize("dataset", [d for d in mec.DATASETS if d not in mec.CLOSEDBOOK])
def test_build_config_modes(mode, dataset):
    cfg = mec.build_config(BASE_YAML, mode, dataset, "/tmp/out", checkpoint="/ck")
    assert cfg["eval"]["dataset"] == dataset
    assert cfg["output"]["output_dir"] == "/tmp/out"
    assert cfg["model"]["generation_config"]["max_new_tokens"] == 64  # as shipped
    assert cfg["eval"]["answer_method"] == "generate"  # as shipped
    if mode == "receiver":
        assert cfg["model"]["model_name"] == mec.RECEIVER
    elif mode == "sharer":
        assert cfg["model"]["model_name"] == mec.SHARER
    elif mode == "two_stage":
        assert cfg["model"]["model_name"] == "two_stage"
        assert cfg["model"]["answer_model_path"] == mec.RECEIVER
        assert cfg["model"]["context_model_path"] == mec.SHARER
        assert "background_prompt" not in cfg["model"]
    else:
        rc = cfg["model"]["rosetta_config"]
        assert cfg["model"]["model_name"] == "Rosetta"
        assert rc["checkpoints_dir"] == "/ck"
        assert rc["include_response"] is False
        assert rc["base_model"] == mec.RECEIVER and rc["teacher_model"] == mec.SHARER
    # the base dict is not mutated
    assert BASE_YAML["eval"]["dataset"] == "mmlu-redux"


def test_build_config_overrides():
    cfg = mec.build_config(BASE_YAML, "rosetta", "ceval", "/o", checkpoint="/ck", answer_method="logits",
                           include_response=True, limit=50)
    assert cfg["eval"]["answer_method"] == "logits"
    assert cfg["eval"]["limit"] == 50
    assert cfg["model"]["rosetta_config"]["include_response"] is True
    cfg2 = mec.build_config(BASE_YAML, "receiver", "ceval", "/o", limit=0)
    assert "limit" not in cfg2["eval"]


def test_build_config_rejects_bad_input():
    with pytest.raises(ValueError):
        mec.build_config(BASE_YAML, "rosetta", "ceval", "/o")  # no checkpoint
    with pytest.raises(ValueError):
        mec.build_config(BASE_YAML, "nope", "ceval", "/o")
    with pytest.raises(ValueError):
        mec.build_config(BASE_YAML, "receiver", "gsm8k", "/o")


def test_make_eval_config_cli(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(BASE_YAML))
    out = tmp_path / "cfg.yaml"
    meta = tmp_path / "meta.json"
    rc = mec.main(["--base", str(base), "--mode", "two_stage", "--dataset", "openbookqa", "--output-dir",
                   str(tmp_path / "o"), "--out", str(out), "--meta", str(meta), "--approach", "A", "--tag", ""])
    assert rc == 0
    cfg = yaml.safe_load(out.read_text())
    assert cfg["model"]["model_name"] == "two_stage"
    m = json.loads(meta.read_text())
    assert m["mode"] == "two_stage" and m["dataset"] == "openbookqa" and m["answer_method"] == "generate"
    assert m["config_path"] == str(out)


N_ITEMS = {"mmlu-redux": 3000, "openbookqa": 500, "ai2-arc": 1150, "ceval": 1346}


def _job(tmp_path: Path, approach: str, mode: str, dataset: str, acc: float, tag: str = "", seed=None, elapsed=360):
    d = tmp_path / f"{approach}-{mode}-{dataset}{'-' + tag if tag else ''}"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({
        "approach": approach, "mode": mode, "dataset": dataset, "tag": tag, "seed": seed,
        "answer_method": "generate", "include_response": False, "checkpoint": "/ck",
        "config_path": str(d / "config.yaml"), "elapsed_s": elapsed}))
    (d / f"x_{dataset}_generate_20260101_000000_summary.json").write_text(json.dumps({
        "model": mode, "dataset": dataset, "answer_method": "generate", "overall_accuracy": acc / 100.0,
        "subjects": {"s": acc / 100.0},
        "length_statistics": {"subjects": {"s": {"accuracy": acc / 100.0, "total_samples": N_ITEMS[dataset]}}}}))
    return d


def test_collect_results_approach_a(tmp_path):
    dirs = []
    for mode, cells in cr.TABLE4.items():
        for ds, v in cells.items():
            dirs.append(_job(tmp_path, "A", mode, ds, v + 0.5))  # all within tolerance
    res = tmp_path / "results.jsonl"
    rc = cr.main(["--approach", "A", *map(str, dirs), "--results", str(res), "--check", "--c2c-commit", "abc"])
    assert rc == 0
    rows = [json.loads(line) for line in res.read_text().splitlines()]
    jobs = [r for r in rows if r["mode"] in cr.TABLE4]
    gaps = [r for r in rows if r["mode"] == "gap"]
    assert len(jobs) == 16 and len(gaps) == 1
    assert all(abs(r["delta_vs_table4"] - 0.5) < 1e-6 for r in jobs)
    assert abs(gaps[0]["gap"] - cr.TABLE4_GAP) < 0.05
    assert gaps[0]["c2c_commit"] == "abc"
    assert all(r["gpu_hours"] == 0.1 for r in jobs)


def test_collect_results_table4_drift_is_warning_not_failure(tmp_path, capsys):
    """Own-run baselines are the reference; a shifted receiver only warns, the gap still decides."""
    dirs = []
    for mode, cells in cr.TABLE4.items():
        for ds, v in cells.items():
            off = -3.0 if mode == "receiver" else 0.0  # receiver 3 pts under Table 4 everywhere
            dirs.append(_job(tmp_path, "A", mode, ds, v + off))
    rc = cr.main(["--approach", "A", *map(str, dirs), "--results", str(tmp_path / "r.jsonl"), "--check"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "WARN receiver/ceval drifts from Table 4 by -3.00" in out
    rows = [json.loads(line) for line in (tmp_path / "r.jsonl").read_text().splitlines()]
    ros = {r["dataset"]: r for r in rows if r["mode"] == "rosetta"}
    # gain over receiver is measured against OUR receiver (3 pts lower), not the paper's
    assert abs(ros["ceval"]["delta_vs_receiver"] - (41.77 - 32.04 + 3.0)) < 1e-6
    assert abs(ros["ceval"]["delta_vs_two_stage"] - (41.77 - 35.88)) < 1e-6


def test_collect_results_check_fails_when_gap_outside_range(tmp_path):
    dirs = []
    for mode, cells in cr.TABLE4.items():
        for ds, v in cells.items():
            off = -4.0 if mode == "rosetta" else 0.0  # C2C avg 4 pts down -> gap 1.35
            dirs.append(_job(tmp_path, "A", mode, ds, v + off))
    rc = cr.main(["--approach", "A", *map(str, dirs), "--results", str(tmp_path / "r.jsonl"), "--check"])
    assert rc == 4


def test_standard_errors_and_resolvability(tmp_path):
    dirs = [_job(tmp_path, "A", m, d, v) for m, cells in cr.TABLE4.items() for d, v in cells.items()]
    res = tmp_path / "r.jsonl"
    assert cr.main(["--approach", "A", *map(str, dirs), "--results", str(res)]) == 0
    rows = [json.loads(line) for line in res.read_text().splitlines()]
    by = {(r["mode"], r["dataset"]): r for r in rows if r["mode"] in cr.TABLE4}
    assert by[("receiver", "openbookqa")]["n_items"] == 500
    assert abs(by[("receiver", "openbookqa")]["se_pp"] - 2.18) < 0.05   # ~2.2 pp
    assert abs(by[("receiver", "mmlu-redux")]["se_pp"] - 0.87) < 0.05   # ~0.9 pp
    ros_obqa = by[("rosetta", "openbookqa")]
    assert ros_obqa["se_delta_vs_receiver"] > 3.0
    assert ros_obqa["resolvable_vs_receiver"] is True          # 13.4 pt gain clears 2*SE even on 500 items
    assert by[("sharer", "ai2-arc")]["resolvable_vs_receiver"] is False  # +1.05 vs SE ~1.4


def test_gap_row_records_headroom_ordering(tmp_path):
    dirs = [_job(tmp_path, "A", m, d, v) for m, cells in cr.TABLE4.items() for d, v in cells.items()]
    res = tmp_path / "r.jsonl"
    assert cr.main(["--approach", "A", *map(str, dirs), "--results", str(res)]) == 0
    gap = [json.loads(line) for line in res.read_text().splitlines() if '"mode": "gap"' in line][0]
    assert gap["headroom_order"] == ["ceval", "openbookqa", "mmlu-redux", "ai2-arc"]
    assert set(gap["gain_vs_receiver"]) == set(cr.DATASETS)
    assert gap["gain_order"][0] == "ai2-arc"  # paper's own Table 4: largest gain on the smallest-headroom set
    assert gap["largest_gain_matches_largest_headroom"] is False
    # paper numbers: fused receiver beats the sharer by 12.4 on arc with 1.05 headroom
    assert abs(gap["rosetta_minus_sharer"]["ai2-arc"] - 12.43) < 1e-6
    assert abs(gap["excess_over_headroom"]["ai2-arc"] - 12.43) < 1e-6
    assert gap["excess_over_headroom_avg"] > 6


def test_c_rows_use_a_baselines_as_reference(tmp_path):
    res = tmp_path / "results.jsonl"
    a_dirs = [_job(tmp_path, "A", m, d, v) for m, cells in cr.TABLE4.items() for d, v in cells.items()]
    assert cr.main(["--approach", "A", *map(str, a_dirs), "--results", str(res)]) == 0
    c_dirs = [_job(tmp_path, "C", "rosetta", d, v + 1.0, tag="s42", seed=42) for d, v in cr.TABLE4["two_stage"].items()]
    assert cr.main(["--approach", "C", *map(str, c_dirs), "--results", str(res)]) == 0
    rows = [json.loads(line) for line in res.read_text().splitlines()]
    c = {r["dataset"]: r for r in rows if r["approach"] == "C" and r["mode"] == "rosetta"}
    assert abs(c["ceval"]["delta_vs_two_stage"] - 1.0) < 1e-6
    assert abs(c["ceval"]["delta_vs_receiver"] - (35.88 + 1.0 - 32.04)) < 1e-6
    cg = [r for r in rows if r["approach"] == "C" and r["mode"] == "gap"][0]
    assert cg["headroom_order"][0] == "ceval"


def test_collect_results_seed_mean_and_range(tmp_path):
    res = tmp_path / "results.jsonl"
    # A provides the T2T reference
    a_dirs = [_job(tmp_path, "A", m, d, v) for m, cells in cr.TABLE4.items() for d, v in cells.items()]
    assert cr.main(["--approach", "A", *map(str, a_dirs), "--results", str(res)]) == 0
    # C: two seeds of rosetta only
    c_dirs = []
    for seed, bump in ((42, 2.0), (43, 3.0)):
        for d, v in cr.TABLE4["two_stage"].items():
            c_dirs.append(_job(tmp_path, "C", "rosetta", d, v + bump, tag=f"s{seed}", seed=seed))
    rc = cr.main(["--approach", "C", *map(str, c_dirs), "--results", str(res), "--check"])
    assert rc == 0
    rows = [json.loads(line) for line in res.read_text().splitlines()]
    agg = [r for r in rows if r["mode"] == "gap-agg" and r["approach"] == "C"]
    assert len(agg) == 1
    assert agg[0]["n_seeds"] == 2 and abs(agg[0]["gap_mean"] - 2.5) < 1e-6
    assert abs(agg[0]["gap_min"] - 2.0) < 1e-6 and abs(agg[0]["gap_max"] - 3.0) < 1e-6
    # A rows survive the C write
    assert sum(1 for r in rows if r["approach"] == "A" and r["mode"] in cr.TABLE4) == 16


def test_recipes_are_fp16_single_process():
    for name in ("C2C_0.6+0.5_fp16_10pct.json", "C2C_0.6+0.5_fp16_full.json"):
        r = json.loads((C2C / "recipes" / name).read_text())
        t = r["training"]
        assert t["num_processes"] == 1
        assert t["per_device_train_batch_size"] * t["gradient_accumulation_steps"] == 256
        assert t["freeze"] == ["teacher", "base"]  # only the projector trains
        assert r["output"]["wandb_config"]["mode"] == "disabled"
        assert r["model"]["projector"]["params"]["anneal_steps"] >= 100
    ten = json.loads((C2C / "recipes" / "C2C_0.6+0.5_fp16_10pct.json").read_text())
    assert ten["data"]["kwargs"]["num_samples"] == 50000


def test_fp16_patch_mentions_no_bf16_default():
    patch = (C2C / "fp16.patch").read_text()
    assert "rosetta/utils/dtype.py" in patch
    assert "GradScaler" in patch
    assert "set_detect_anomaly(True)" in patch  # removed line appears as '-'
    assert '+torch.autograd.set_detect_anomaly(True)' not in patch


def test_eval_config_uses_the_queue_lanes_card():
    cards = "0, GPU-aaa\n1, GPU-bbb\n"
    assert mec.lane_gpu_id({}, lambda: cards) == 0                      # outside the queue: as before
    assert mec.lane_gpu_id({"GPUQ_LANE_UUID": "GPU-bbb"}, lambda: cards) == 1
    assert mec.lane_gpu_id({"GPUQ_LANE_UUID": "GPU-aaa"}, lambda: cards) == 0
    with pytest.raises(RuntimeError):
        mec.lane_gpu_id({"GPUQ_LANE_UUID": "GPU-zzz"}, lambda: cards)
