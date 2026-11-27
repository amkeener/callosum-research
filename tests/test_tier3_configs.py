"""Tier 3 stage 1 configs, the stage file and the C8 reproduction gate (CPU, no model)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from callosum.data.tier3 import ROW_TYPES, Tier3Config, file_order
from callosum.eval.tier1_eval import TIER3_TEST_FILES
from callosum.train.config import RunConfig

REPO = Path(__file__).resolve().parents[1]
CONFIGS = sorted((REPO / "configs" / "tier3").glob("*.yaml"))
STAGES = [REPO / "experiments" / "tier3" / "stages" / f for f in ("stage1.txt", "stage1b2.txt")]  # run in order


def _gate():
    spec = importlib.util.spec_from_file_location("gate", REPO / "scripts" / "dl385" / "_tier3_c8_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_configs_load_and_match():
    files = set(file_order(Tier3Config.from_yaml(REPO / "configs" / "data" / "tier3.yaml")))
    cfgs = {p.stem: RunConfig.from_yaml(p) for p in CONFIGS}
    assert set(cfgs) == {"blank-tier3", "c2-tier3", "c2hid-tier3", "c8cont-tier3", "c3-tier3", "c3shuf-tier3", "c5-tier3", "c7-tier3-lora", "c8blip2-tier3",
                         "c8llava-tier3"}
    trained = {k: c for k, c in cfgs.items() if k not in ("c2-tier3", "c2hid-tier3", "blank-tier3")}
    train_sets = {tuple(c.train_files) for c in trained.values()}
    assert len(train_sets) == 1  # matched data
    assert {c.train.budget_gpu_hours for c in trained.values()} == {2.5}  # matched compute
    for name, c in cfgs.items():
        assert c.run == name and c.run_name(42) == f"{name}-s42"
        assert set(c.train_files) <= files and set(c.eval_files) <= files
        assert c.train.select_file in (None, *c.eval_files)
    assert cfgs["c3-tier3"].vision.kind == "gated" and cfgs["c3-tier3"].vision.force_write is None
    assert cfgs["c3shuf-tier3"].shuffle_writer and cfgs["c5-tier3"].vision.force_write == 1.0
    assert cfgs["c8llava-tier3"].vision.kind == "llava" and cfgs["c8llava-tier3"].train.lr == 1e-3
    assert cfgs["c8blip2-tier3"].vision.kind == "qformer" and cfgs["c8blip2-tier3"].train.weight_decay == 0.05
    assert cfgs["c7-tier3-lora"].target == "lora" and cfgs["c7-tier3-lora"].lora.rank == 3
    blank = cfgs["blank-tier3"].vision
    assert blank.blank == "learn" and blank.force_write == 0.0 and blank.force_hide == 0.0
    c8 = "${CALLOSUM_SCRATCH}/tier3/runs/c8llava-tier3-s{seed}/final/vision.pt"
    for k in ("c3-tier3", "c3shuf-tier3", "c5-tier3", "c2hid-tier3"):  # revised recipe (Ender 2026-10-31)
        v = cfgs[k].vision
        assert v.blank is None and v.init_projector == c8 and abs(v.hide_bias_init - 2.6467) < 1e-9
    assert cfgs["c8cont-tier3"].vision.kind == "llava" and cfgs["c8cont-tier3"].vision.init_projector == c8
    assert cfgs["c2-tier3"].train.lr == 0.0 and cfgs["c2-tier3"].train.max_steps == 1
    assert TIER3_TEST_FILES == [f"{t}_test" for t in ROW_TYPES]


def test_stage_file():
    lines = [x.split() for st in STAGES for x in st.read_text().splitlines() if x.strip() and not x.startswith("#")]
    assert all(x[0] in ("train", "eval", "model", "cmd") for x in lines)
    trained: list[str] = []
    gate_at = c3_at = None
    for i, x in enumerate(lines):
        if x[0] == "train":
            assert len(x) == 3, f"train lines take no extra args (they would go to the loop): {x}"
            cfg = RunConfig.from_yaml(REPO / x[1])
            trained.append(cfg.run_name(int(x[2])))
            if cfg.condition == "c3" and c3_at is None:
                c3_at = i
        elif x[0] == "eval":
            assert x[1] in trained, f"eval of a run not trained earlier: {x[1]}"
        elif x[0] == "cmd" and "_tier3_c8_gate.py" in x[2]:
            gate_at = i
            assert "c8llava-tier3-s42" in " ".join(x) and "c7-tier3-lora-s42" in trained
        assert "$" not in " ".join(x[1:2])  # stage lines are not shell-expanded
    assert gate_at is not None and c3_at is not None and gate_at < c3_at
    shuf = trained.index("c3shuf-tier3-s42")
    assert all(shuf < trained.index(r) for r in trained if r.startswith("c3-tier3"))
    for arm in ("c3-tier3", "c8llava-tier3"):  # narrowed (Ender 2026-10-31): two arms plus controls
        assert {f"{arm}-s{s}" for s in (42, 43, 44)} <= set(trained), arm
    for s in (43, 44):  # C3 s<seed> starts from C8 s<seed>
        assert trained.index(f"c8llava-tier3-s{s}") < trained.index(f"c3-tier3-s{s}")
    assert not any(r.startswith(("c5-", "c8blip2-", "c8cont-")) for r in trained)


def _run(tmp: Path, evals: list[tuple[int, float]], steps: int, results: list[dict]) -> tuple[Path, Path]:
    run = tmp / "c8llava-tier3-s42"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"steps_done": steps, "condition": "c8llava", "seed": 42}))
    (run / "metrics.jsonl").write_text("".join(json.dumps({"step": s, "eval": {"vqa_val": a}}) + "\n" for s, a in evals)
                                       + json.dumps({"step": 1, "loss": 1.0}) + "\n")
    res = tmp / "results.jsonl"
    res.write_text("".join(json.dumps(r) + "\n" for r in results))
    return run, res


@pytest.mark.parametrize("evals,c8,blind,rc", [
    ([(500, 0.5), (4000, 0.701), (4500, 0.703), (5000, 0.704)], 0.70, 0.45, 0),   # plateau, +25 points
    ([(500, 0.5), (4000, 0.66), (4500, 0.68), (5000, 0.70)], 0.70, 0.45, 1),      # still rising
    ([(500, 0.5), (4000, 0.701), (5000, 0.704)], 0.55, 0.45, 1),                  # plateau but only +10 points
    ([(500, 0.5), (5000, 0.70)], 0.70, 0.45, 1),                                  # one eval in the tail: unassessable
])
def test_c8_gate(tmp_path, evals, c8, blind, rc):
    results = [{"condition": "c8llava", "seed": 42, "split": "vqa_test", "accuracy": c8},
               {"condition": "c7", "seed": 42, "split": "vqa_test", "accuracy": blind}]
    run, res = _run(tmp_path, evals, 5000, results)
    assert _gate().main(["--run", str(run), "--results", str(res)]) == rc


def test_c8_gate_missing(tmp_path):
    run, res = _run(tmp_path, [(4000, 0.7), (5000, 0.7)], 5000, [])
    assert _gate().main(["--run", str(run), "--results", str(res)]) == 3


def test_attr_query_family():
    g = _gate()
    f = lambda *fns: [{"function": x} for x in fns]  # noqa: E731
    assert g.is_attr_query(f("scene", "filter_size", "filter_shape", "unique", "query_color"))
    assert not g.is_attr_query(f("scene", "filter_size", "unique", "relate", "filter_shape", "unique", "query_color"))
    assert not g.is_attr_query(f("scene", "filter_color", "count"))
    assert not g.is_attr_query([])


def test_c8_gate_attr_family(tmp_path):
    q = lambda i, fns: {"image_index": i, "question": f"q{i}", "program": [{"function": x} for x in fns]}  # noqa: E731
    attr, other = ["scene", "filter_size", "unique", "query_color"], ["scene", "count"]
    qs = [q(i, attr if i < 4 else other) for i in range(8)]
    (tmp_path / "q.json").write_text(json.dumps({"questions": qs}))
    data, preds = tmp_path / "data", tmp_path / "preds"
    data.mkdir(), preds.mkdir()
    (data / "vqa_test.jsonl").write_text("".join(json.dumps({"id": f"r{i}", "image_index": i, "question": f"q{i}"})
                                                 + "\n" for i in range(8)))
    for name, ok in (("c8llava-s42", {0, 1, 2, 3}), ("c7-s42", {0, 4, 5, 6, 7})):
        (preds / f"{name}-vqa_test.jsonl").write_text("".join(json.dumps({"id": f"r{i}", "correct": int(i in ok)})
                                                              + "\n" for i in range(8)))
    run, res = _run(tmp_path, [(1000, 0.6), (2000, 0.6), (4000, 0.7), (5000, 0.7)], 5000, [])
    args = ["--run", str(run), "--results", str(res), "--family", "attr", "--questions", str(tmp_path / "q.json"),
            "--data", str(data), "--preds", str(preds), "--plateau-mode", "means", "--plateau", "0.01", "--tail", "0.2"]
    # means: last 20 % [4000, 5000] 0.7 vs [3000, 4000) none -> unassessable
    assert _gate().main(args) == 1
    run2, _ = _run(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path,
                   [(3000, 0.7), (3500, 0.7), (4000, 0.705), (5000, 0.705)], 5000, [])
    args[1] = str(run2)
    assert _gate().main(args) == 0  # attr: c8 1.0 vs blind 0.25, plateau +0.005


def test_c8_gate_file_family_needs_the_interval(tmp_path):
    data, preds = tmp_path / "data", tmp_path / "preds"
    data.mkdir(), preds.mkdir()
    n = 40
    (data / "vqa_attr_test.jsonl").write_text("".join(json.dumps({"id": f"r{i}", "image_index": i}) + "\n"
                                                      for i in range(n)))
    run, res = _run(tmp_path, [(3000, 0.7), (3500, 0.7), (4000, 0.705), (5000, 0.705)], 5000, [])
    base = ["--run", str(run), "--results", str(res), "--family", "file", "--test-file", "vqa_attr_test",
            "--data", str(data), "--preds", str(preds), "--plateau-mode", "means", "--plateau", "0.01", "--boot", "500"]

    def write(c8_ok, blind_ok):
        for name, ok in (("c8llava-s42", c8_ok), ("c7-s42", blind_ok)):
            (preds / f"{name}-vqa_attr_test.jsonl").write_text(
                "".join(json.dumps({"id": f"r{i}", "correct": int(i in ok)}) + "\n" for i in range(n)))
    write(set(range(30)), set(range(10)))                       # +50 points, interval far from 0
    assert _gate().main(base) == 0
    write(set(range(0, 40, 2)) | {1, 3, 5}, set(range(0, 40, 2)) - {0} | {39})  # ~+10: below the margin
    assert _gate().main(base) == 1
    run2, _ = _run(tmp_path / "r" if (tmp_path / "r").mkdir() is None else tmp_path,
                   [(3000, 0.6), (3500, 0.6), (4000, 0.7), (5000, 0.7)], 5000, [])   # not plateaued
    write(set(range(30)), set(range(10)))
    base[1] = str(run2)
    assert _gate().main(base) == 1
    assert _gate().main(base + ["--plateau-report-only"]) == 0  # Ender 2026-10-31: margin + interval only
