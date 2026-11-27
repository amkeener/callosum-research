"""Tier 3 feature cache on CPU: the disk guard, cached = live within fp16 tolerance (tiny SigLIP-shaped tower and
tiny PNGs, overlay applied), an incomplete cache refused, and the script's --print / guard exit codes."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from callosum.models.encoders import CachedFeatures, LiveFeatures, TinySiglipVision

Image = pytest.importorskip("PIL.Image")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dl385" / "_tier3_cache_features.py"


def _script():
    spec = importlib.util.spec_from_file_location("_tier3_cache_features", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _images(root: Path) -> dict[str, dict]:
    (root / "images" / "valA").mkdir(parents=True)
    specs = {}
    for i in range(5):
        p = f"images/valA/CLEVR_valA_{i:06d}.png"
        Image.new("RGB", (48, 32), (40 * i, 100, 200 - 30 * i)).save(root / p)
        specs[p] = {"image": p, "overlay": None}
    specs[p + "#ovx"] = {"image": p, "overlay": {"text": "Bal Labs", "x": 2, "y": 2, "font_px": 12}}
    return specs


def test_disk_check_and_bytes():
    m = _script()
    assert m.needed_bytes(20000) == 20000 * 196 * 768 * 2  # the plan's ~6 GB
    gb = 2**30
    ok, after = m.disk_check(Path("/nonexistent/deep/dir"), 6 * gb, 20, free_fn=lambda p: 30 * gb)
    assert ok and after == 24.0
    ok, after = m.disk_check(Path("/"), 6 * gb, 20, free_fn=lambda p: 25 * gb)
    assert not ok and after == 19.0


def test_cached_equals_live(tmp_path):
    m = _script()
    specs = _images(tmp_path / "clevr")
    torch.manual_seed(0)
    enc = TinySiglipVision(image_size=32, patch_size=8, hidden_size=32).eval()
    live = LiveFeatures(enc, tmp_path / "clevr", specs, "cpu", image_px=32)
    out = tmp_path / "cache"
    n = m.write_cache(specs, live.get, out, batch=4, meta={"encoder": "tiny"}, log=lambda *_: None)
    assert n == len(specs)
    cached = CachedFeatures(out)
    keys = list(specs)[::-1]
    got = cached.get(keys)
    assert got.dtype == torch.float16 and got.shape == (len(keys), 16, 32)
    torch.testing.assert_close(got.float(), live.get(keys), rtol=1e-3, atol=2e-3)
    # the overlay is a different feature from its plain image
    assert (live.get([keys[0]]) - live.get([keys[1]])).abs().max() > 1e-3
    with pytest.raises(KeyError):
        cached.get(["images/valA/none.png"])
    idx = json.loads((out / "index.json").read_text())
    idx["complete"] = False
    (out / "index.json").write_text(json.dumps(idx))
    with pytest.raises(RuntimeError):
        CachedFeatures(out)


def test_script_print_and_guard(tmp_path, capsys):
    m = _script()
    data = tmp_path / "data"
    assert m.main(["--data", str(data), "--print"]) == 3  # no manifest yet
    data.mkdir()
    (data / "manifest.json").write_text("{}")
    rows = [{"id": "a", "image": "images/valA/x.png", "overlay": None},
            {"id": "b", "image": None, "overlay": None}]
    (data / "vqa_test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    args = ["--data", str(data), "--clevr-root", str(tmp_path), "--out", str(tmp_path / "f"), "--print"]
    assert m.main(args) == 0
    assert "1 keys" in capsys.readouterr().out
    assert m.main(args + ["--min-free-gb", "1e9"]) == 10
    assert not (tmp_path / "f").exists()
