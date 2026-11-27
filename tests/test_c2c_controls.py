"""CPU tests for the Phase 0 capacity-control tooling (plan-adw-phase0-capacity-controls)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from test_c2c_tools import BASE_YAML, _job, _load, cr, mec

pc = _load("patch_controls")

WRAPPER_FIXTURE = '''import torch
from rosetta.model.projector import Projector


class RosettaModel:
    def forward(self, input_ids):
        for source_model_idx in range(1, 2):
            if isinstance(input_ids, list):
                source_prefill_input_ids = input_ids[source_model_idx]
                source_prefill_attention_mask = None
            else:
                # Backward compatibility: use same input for all models
                source_prefill_input_ids = input_ids
                source_prefill_attention_mask = None

            model = self.model_list[source_model_idx]
            return model, source_prefill_input_ids, source_prefill_attention_mask
'''


def test_patch_controls_is_idempotent(tmp_path):
    w = tmp_path / "rosetta" / "model" / "wrapper.py"
    w.parent.mkdir(parents=True)
    w.write_text(WRAPPER_FIXTURE)
    assert pc.main([str(tmp_path), "--check"]) == 3
    assert pc.main([str(tmp_path)]) == 0
    once = w.read_text()
    assert pc.MARKER in once
    assert once.count("_maybe_shuffle_source(") == 1
    lines = once.splitlines()
    i = [k for k, line in enumerate(lines) if line.strip() == pc.ANCHOR][0]
    assert lines[i - 1].strip().startswith("getattr(self.model_list[source_model_idx].config")
    assert lines[i - 4].startswith("            # Callosum controls hook")
    assert lines.index(pc.MARKER) == 2  # right after the projector import
    assert pc.main([str(tmp_path)]) == 0
    assert w.read_text() == once
    assert pc.main([str(tmp_path), "--check"]) == 0
    compile(once, "wrapper.py", "exec")


def test_patch_controls_missing_anchor_exits_5(tmp_path):
    w = tmp_path / "wrapper.py"
    w.write_text("import torch\n\nclass X:\n    pass\n")
    assert pc.main([str(w)]) == 5


def test_source_shuffle_modes(monkeypatch):
    torch = pytest.importorskip("torch")
    ss = _load("source_shuffle")
    var = ss.ENV
    monkeypatch.delenv(var, raising=False)
    ids = torch.arange(12).reshape(4, 3)
    mask = torch.ones(4, 3, dtype=torch.long)
    assert ss.mode() == "none"
    out_ids, out_mask = ss.maybe_shuffle_source(ids, mask, 0)
    assert out_ids is ids and out_mask is mask

    ss.reset()
    monkeypatch.setenv(var, "batch")
    mask2 = mask.clone()
    mask2[1, 0] = 0
    r_ids, r_mask = ss.maybe_shuffle_source(ids, mask2, 0)
    assert torch.equal(r_ids[0], ids[1]) and torch.equal(r_ids[3], ids[0])
    assert r_mask[0, 0] == 0 and r_mask[1, 0] == 1
    one_ids, _ = ss.maybe_shuffle_source(ids[:1], mask[:1], 0)
    assert torch.equal(one_ids, ids[:1])  # B == 1 is identity
    dec_ids, _ = ss.maybe_shuffle_source(ids[:, :1], mask[:, :1], 0)
    assert torch.equal(dec_ids, ids[:, :1])  # decode step passes through
    assert ss.stats() == {"calls": 3, "replaced": 1, "identity": 1, "passthrough": 1}

    ss.reset()
    monkeypatch.setenv(var, "prev")
    a = torch.tensor([[11, 12, 13, 14, 15]])
    b = torch.tensor([[21, 22, 23]])
    c = torch.tensor([[31, 32, 33, 34, 35, 36, 37]])
    a_out, _ = ss.maybe_shuffle_source(a, torch.ones_like(a), 99)
    assert torch.equal(a_out, a)  # first call: own prompt
    b_out, b_mask = ss.maybe_shuffle_source(b, torch.ones_like(b), 99)
    assert b_out.tolist() == [[13, 14, 15]]  # previous prompt truncated to the last 3 tokens
    assert b_mask.tolist() == [[1, 1, 1]]
    c_out, c_mask = ss.maybe_shuffle_source(c, torch.ones_like(c), 99)
    assert c_out.tolist() == [[99, 99, 99, 99, 21, 22, 23]]  # previous prompt left-padded
    assert c_mask.tolist() == [[0, 0, 0, 0, 1, 1, 1]]
    assert ss.stats()["replaced"] == 2 and ss.stats()["identity"] == 1

    monkeypatch.setenv(var, "bogus")
    with pytest.raises(ValueError):
        ss.mode()
    ss.reset()


def test_make_eval_config_control_flags(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(BASE_YAML))
    out, meta = tmp_path / "cfg.yaml", tmp_path / "meta.json"
    common = ["--base", str(base), "--output-dir", str(tmp_path / "o"), "--out", str(out), "--meta", str(meta)]
    # T: self two-stage
    assert mec.main([*common, "--mode", "two_stage", "--dataset", "ceval", "--approach", "T", "--sharer", "Qwen/Qwen3-0.6B"]) == 0
    cfg = yaml.safe_load(out.read_text())
    m = json.loads(meta.read_text())
    assert cfg["model"]["context_model_path"] == "Qwen/Qwen3-0.6B" and cfg["model"]["answer_model_path"] == mec.RECEIVER
    assert m["sharer"] == "Qwen/Qwen3-0.6B" and m["receiver"] == mec.RECEIVER and m["source_shuffle"] == "none"
    # S: self-fusion checkpoint
    assert mec.main([*common, "--mode", "rosetta", "--dataset", "ceval", "--approach", "S", "--sharer", "Qwen/Qwen3-0.6B",
                     "--checkpoint", "/ck/S"]) == 0
    cfg = yaml.safe_load(out.read_text())
    m = json.loads(meta.read_text())
    assert cfg["model"]["rosetta_config"]["teacher_model"] == "Qwen/Qwen3-0.6B" and m["checkpoint"] == "/ck/S"
    # L: merged LoRA receiver
    assert mec.main([*common, "--mode", "receiver", "--dataset", "ceval", "--approach", "L", "--tag", "r768-s42",
                     "--receiver", "/ck/L/final/merged-Qwen3-0.6B"]) == 0
    cfg = yaml.safe_load(out.read_text())
    m = json.loads(meta.read_text())
    assert cfg["model"]["model_name"] == "/ck/L/final/merged-Qwen3-0.6B" and m["receiver"] == cfg["model"]["model_name"]
    assert m["sharer"] is None
    # E: shuffle recorded
    assert mec.main([*common, "--mode", "rosetta", "--dataset", "ceval", "--approach", "E", "--checkpoint", "/ck",
                     "--source-shuffle", "prev"]) == 0
    assert json.loads(meta.read_text())["source_shuffle"] == "prev"


def _cjob(tmp_path, approach, mode, dataset, acc, tag="", seed=None, checkpoint="/ck", shuffle="none", sharer=None):
    d = _job(tmp_path, approach, mode, dataset, acc, tag=tag, seed=seed)
    m = json.loads((d / "meta.json").read_text())
    m.update({"checkpoint": checkpoint, "source_shuffle": shuffle, "sharer": sharer})
    (d / "meta.json").write_text(json.dumps(m))
    return d


def _seed_results(tmp_path):
    """A baselines + released fuser from Table 4; C 10 % fuser, two seeds at two_stage + 2 / + 3."""
    res = tmp_path / "results.jsonl"
    a_dirs = [_cjob(tmp_path, "A", m, d, v) for m, cells in cr.TABLE4.items() for d, v in cells.items()]
    assert cr.main(["--approach", "A", *map(str, a_dirs), "--results", str(res)]) == 0
    for seed, off in ((42, 2.0), (43, 3.0)):
        c_dirs = [_cjob(tmp_path, "C", "rosetta", d, v + off, tag=f"s{seed}", seed=seed, checkpoint=f"/ck/C-s{seed}")
                  for d, v in cr.TABLE4["two_stage"].items()]
        assert cr.main(["--approach", "C", *map(str, c_dirs), "--results", str(res)]) == 0
    return res


def _rows(res):
    return [json.loads(line) for line in res.read_text().splitlines()]


def test_control_rows_self_fusion_within_2pt_of_c(tmp_path, capsys):
    res = _seed_results(tmp_path)
    # S lands 1 pt under the C seed mean (two_stage + 2.5) on every benchmark
    for seed in (42, 43):
        dirs = [_cjob(tmp_path, "S", "rosetta", d, v + 1.5, tag=f"s{seed}", seed=seed, checkpoint=f"/ck/S-s{seed}",
                      sharer="Qwen/Qwen3-0.6B") for d, v in cr.TABLE4["two_stage"].items()]
        assert cr.main(["--approach", "S", *map(str, dirs), "--results", str(res), "--check"]) == 0
    rows = _rows(res)
    ctrl = [r for r in rows if r["approach"] == "S" and r["mode"] == "control"]
    agg = [r for r in rows if r["approach"] == "S" and r["mode"] == "control-agg"]
    assert len(ctrl) == 2 and len(agg) == 1
    c0 = ctrl[0]
    assert abs(c0["delta_vs_C"]["mmlu-redux"] - (-1.0)) < 1e-6
    assert c0["within_2pt_of_C"] == {"mmlu-redux": True, "ai2-arc": True}
    assert abs(c0["gain_vs_receiver"]["ai2-arc"] - (49.48 + 1.5 - 41.04)) < 1e-6
    assert abs(c0["delta_vs_A_rosetta"]["ceval"] - (35.88 + 1.5 - 41.77)) < 1e-6
    assert agg[0]["seeds"] == [42, 43] and agg[0]["within_2pt_of_C"]["ai2-arc"] is True
    assert agg[0]["acc_min"]["mmlu-redux"] == agg[0]["acc_max"]["mmlu-redux"]
    out = capsys.readouterr().out
    assert "[S] S-minus-receiver mmlu-redux" in out and "within 2 pt: yes" in out
    assert not [r for r in rows if r["approach"] == "S" and r["mode"] == "gap"]


def test_control_rows_lora_tags_and_check_requires_completeness(tmp_path):
    res = _seed_results(tmp_path)
    dirs = [_cjob(tmp_path, "L", "receiver", d, v + 8.0, tag="r768-s42", seed=42, checkpoint=None)
            for d, v in cr.TABLE4["receiver"].items()]
    assert cr.main(["--approach", "L", *map(str, dirs), "--results", str(res), "--check"]) == 0
    rows = _rows(res)
    ctrl = [r for r in rows if r["approach"] == "L" and r["mode"] == "control"]
    assert len(ctrl) == 1 and ctrl[0]["tag"] == "r768" and ctrl[0]["measured_mode"] == "receiver"
    # 35.53 + 8 = 43.53 vs C seed mean 41.03 + 2.5 = 43.53 -> delta 0, inside the 2-pt band
    assert abs(ctrl[0]["delta_vs_C"]["mmlu-redux"]) < 1e-6
    assert ctrl[0]["within_2pt_of_C"]["mmlu-redux"] is True
    # tagged receiver rows never replace the A receiver baseline
    a_rec = [r for r in rows if r["approach"] == "A" and r["mode"] == "receiver" and r["dataset"] == "mmlu-redux"]
    assert len(a_rec) == 1 and a_rec[0]["acc"] == 35.53
    # incomplete arm -> check fails with 4
    part = [_cjob(tmp_path, "L", "receiver", "ceval", 40.0, tag="r32-s42", seed=42, checkpoint=None)]
    assert cr.main(["--approach", "L", *map(str, part), "--results", str(res), "--check"]) == 4


def test_control_rows_eval_shuffle_and_self_two_stage(tmp_path):
    res = _seed_results(tmp_path)
    # E on the released fuser (checkpoint /ck as in the A rosetta rows): falls back to receiver + 1
    dirs = [_cjob(tmp_path, "E", "rosetta", d, cr.TABLE4["receiver"][d] + 1.0, tag="shuf", seed=None,
                  checkpoint="/ck", shuffle="prev") for d in cr.DATASETS]
    assert cr.main(["--approach", "E", *map(str, dirs), "--results", str(res), "--check"]) == 0
    e = [r for r in _rows(res) if r["approach"] == "E" and r["mode"] == "control"][0]
    assert abs(e["drop_vs_unshuffled"]["ai2-arc"] - (54.52 - 42.04)) < 1e-6
    assert abs(e["drop_fraction_of_gain"]["ai2-arc"] - round(12.48 / 13.48, 2)) < 1e-6
    assert e["source_shuffle"] == "prev"
    # T: self two-stage equal to the sharer two-stage -> delta 0
    dirs = [_cjob(tmp_path, "T", "two_stage", d, v, sharer="Qwen/Qwen3-0.6B") for d, v in cr.TABLE4["two_stage"].items()]
    assert cr.main(["--approach", "T", *map(str, dirs), "--results", str(res), "--check"]) == 0
    rows = _rows(res)
    t = [r for r in rows if r["approach"] == "T" and r["mode"] == "control"][0]
    assert t["delta_vs_A_two_stage"] == {d: 0.0 for d in cr.DATASETS}
    assert abs(t["gain_vs_receiver"]["ai2-arc"] - 8.44) < 1e-6
    a_t2t = [r for r in rows if r["approach"] == "A" and r["mode"] == "two_stage" and r["dataset"] == "ai2-arc"]
    assert len(a_t2t) == 1


def test_control_row_closes_without_ceval(tmp_path):
    """ceval is reported, not used: a control row forms from mmlu-redux + openbookqa + ai2-arc
    and only the datasets present appear in the per-dataset dicts."""
    res = _seed_results(tmp_path)
    three = [d for d in cr.DATASETS if d != "ceval"]
    dirs = [_cjob(tmp_path, "T", "two_stage", d, cr.TABLE4["two_stage"][d] + 0.5, sharer="Qwen/Qwen3-0.6B")
            for d in three]
    assert cr.main(["--approach", "T", *map(str, dirs), "--results", str(res), "--check"]) == 0
    t = [r for r in _rows(res) if r["approach"] == "T" and r["mode"] == "control"][0]
    assert t["datasets"] == three
    assert set(t["acc"]) == set(three) and "ceval" not in t["delta_vs_A_two_stage"]
    assert all(abs(v - 0.5) < 1e-6 for v in t["delta_vs_A_two_stage"].values())
    assert set(t["within_2pt_of_C"]) == set(cr.RESOLVABLE)
    # two of the three required sets is still incomplete
    part = [_cjob(tmp_path, "L", "receiver", d, 40.0, tag="r32-s42", seed=42, checkpoint=None) for d in cr.RESOLVABLE]
    assert cr.main(["--approach", "L", *map(str, part), "--results", str(res), "--check"]) == 4


def test_train_sh_refuses_batch_shuffle_at_micro_batch_1(tmp_path):
    """N s42 (2026-10-22) trained as a repeat of C: batch-mode shuffle is the identity at batch 1."""
    import subprocess
    root = Path(__file__).resolve().parents[1]
    recipe = root / "experiments/c2c/recipes/N_shuffled_0.6+0.5_fp16_10pct.json"
    assert json.loads(recipe.read_text())["training"]["per_device_train_batch_size"] == 1
    base = ["bash", str(root / "experiments/c2c/train.sh"), "--recipe", str(recipe), "--seed", "42", "--print"]
    r = subprocess.run(base + ["--source-shuffle", "batch"], capture_output=True, text=True)
    assert r.returncode == 1 and "identity at per-device batch 1" in r.stderr
    r = subprocess.run(base + ["--source-shuffle", "batch", "--per-device-batch", "2"], capture_output=True, text=True)
    assert r.returncode == 0
    r = subprocess.run(base + ["--source-shuffle", "prev"], capture_output=True, text=True)
    assert r.returncode == 0 and "source_shuffle=prev" in r.stdout
