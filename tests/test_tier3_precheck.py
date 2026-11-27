"""Tier 3 stage-2 pre-checks on CPU: the oracle crop box and report, binding items, val-fitted percentile ranks and
the confidence AUC (fake scorer), and the two scripts' guards."""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest

from callosum.eval.tier3_precheck import (TEMPLATE, binding_items, confidence_report, crop_box, oracle_crop_report,
                                          percentile_apply, percentile_fit, run_confidence, score_items)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "dl385"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_crop_box_centres_and_stays_inside():
    assert crop_box(240, 160, 480, 320, 160) == (160, 80, 320, 240)
    assert crop_box(5, 5, 480, 320, 160) == (0, 0, 160, 160)          # shifted in at the corner
    assert crop_box(479, 319, 480, 320, 160) == (320, 160, 480, 320)
    assert crop_box(100, 100, 480, 320, 400) == (0, 0, 320, 320)      # never larger than the image


def test_crop_to_target_pixels():
    Image = pytest.importorskip("PIL.Image")
    from callosum.eval.tier3_precheck import crop_to_target
    img = Image.new("RGB", (480, 320), (0, 0, 0))
    img.putpixel((300, 100), (255, 0, 0))
    c = crop_to_target(img, {"target": {"x": 300, "y": 100, "depth": 10.0}}, 64)
    assert c.size == (64, 64) and c.getpixel((32, 32)) == (255, 0, 0)


def test_oracle_crop_report():
    rows = [{"id": str(i), "answer": a} for i, a in enumerate(["red", "cube", "metal", "2"])]
    full = {"0": "red", "1": "sphere", "2": "metal", "3": "3"}
    crop = {"0": "blue", "1": "cube", "2": "metal", "3": "2"}
    r = oracle_crop_report(rows, full, crop)
    assert r == {"n": 4, "acc_full": 0.5, "acc_crop": 0.75, "fixed": 2, "broken": 1}


def _scene(*objs):
    return {"image_filename": "x.png", "objects": [{"color": c, "shape": s} for c, s in objs]}


def test_binding_items():
    rng = random.Random(0)
    items = binding_items(_scene(("red", "cube"), ("blue", "sphere")), rng, max_items=5)
    b = [i for i in items if i["kind"] == "binding"]
    # true pairs vs swaps: red sphere and blue cube are absent, so both swaps appear
    assert {tuple(i["candidates"]) for i in b} == {("a red cube", "a red sphere"), ("a blue sphere", "a blue cube")}
    a = [i for i in items if i["kind"] == "attribute"]
    assert len(a) == 1 and a[0]["candidates"][0] in ("a red object", "a blue object")
    assert a[0]["candidates"][1] not in ("a red object", "a blue object")
    assert all(i["label"] == 0 for i in items)
    assert [i for i in binding_items(_scene(("red", "cube")), rng) if i["kind"] == "binding"] == []


def test_percentiles_fit_on_val_apply_to_test():
    ref = percentile_fit([3.0, 1.0, 2.0, 4.0])
    assert ref == [1.0, 2.0, 3.0, 4.0]
    assert [percentile_apply(ref, x) for x in (0.0, 1.0, 2.5, 9.0)] == [0.0, 0.25, 0.5, 1.0]
    with pytest.raises(ValueError):
        percentile_apply([], 1.0)


def test_confidence_report_auc():
    items = [{"kind": "binding", "label": 0}] * 4
    # correct items have large margins, wrong ones small: AUC 1 on test with the val fit
    val = score_items(items, [[2.0, 0.0], [0.0, 0.5], [3.0, 0.0], [0.0, 0.2]])
    test = score_items(items, [[5.0, 0.0], [0.0, 0.1], [4.0, 1.0], [0.3, 0.0]])
    rep = confidence_report(val, test)
    assert rep["binding"]["accuracy"] == 0.75 and rep["binding"]["n_val"] == 4
    assert rep["all"]["auc"] == 1.0


def test_run_confidence_with_fake_scorer():
    rng = random.Random(1)
    colors, shapes = ["red", "blue", "green"], ["cube", "sphere", "cylinder"]
    scenes = [_scene(*[(rng.choice(colors), rng.choice(shapes)) for _ in range(4)]) for _ in range(30)]

    def scorer(scene, phrases):  # a "perfect" scorer: present pairs / colours score high
        pairs = {f"a {o['color']} {o['shape']}" for o in scene["objects"]}
        cols = {f"a {o['color']} object" for o in scene["objects"]}
        assert all(p.startswith(TEMPLATE.split("{")[0]) for p in phrases)
        return [1.0 if p[len("This is a photo of "):-1] in pairs | cols else -1.0 for p in phrases]

    rep = run_confidence(scenes[:15], scenes[15:], scorer, seed=0)
    assert rep["all"]["accuracy"] == 1.0 and rep["all"]["n_test"] > 0


def test_scripts_guard_exit_codes(tmp_path):
    crop = _script("_tier3_crop_oracle")
    assert crop.main(["--run", str(tmp_path / "nope")]) == 3
    conf = _script("_tier3_siglip_conf")
    assert conf.main(["--data", str(tmp_path), "--print"]) == 3
    (tmp_path / "vqa_val.jsonl").write_text("")
    (tmp_path / "vqa_test.jsonl").write_text("")
    assert conf.main(["--data", str(tmp_path), "--clevr-root", str(tmp_path), "--print"]) == 0
