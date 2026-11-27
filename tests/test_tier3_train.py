"""Tier 3 stage 1 end to end on a tiny random Qwen3 hub (needs transformers and the cached Qwen3 tokenizer; runs on
dl385 CPU, skipped on yoga): the generator's rows, a synthetic feature cache, the training loop for every stage 1
vision arm (C3, C3-shuf, C5, C8-LLaVA, C8-BLIP2), and tier1_eval on the trained run with the hide gate forced."""
from __future__ import annotations

import json

import pytest
import torch
import yaml

transformers = pytest.importorskip("transformers")

from callosum.data import tier3  # noqa: E402
from callosum.data.tier3 import collect_feature_specs  # noqa: E402
from callosum.eval import tier1_eval  # noqa: E402
from callosum.train.config import RunConfig  # noqa: E402
from callosum.train.loop import train  # noqa: E402

TOK = "Qwen/Qwen3-0.6B"
D_IN, N_PATCH = 24, 6


def _tiny_hub():
    torch.manual_seed(1)
    cfg = transformers.Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   max_position_embeddings=512, tie_word_embeddings=True)
    return transformers.Qwen3ForCausalLM(cfg)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    import importlib.util
    from pathlib import Path

    from test_tier3_data import _cfg, _fixture
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    root = tmp_path_factory.mktemp("t3train")
    clevr, t2 = _fixture(root)
    d = _cfg(clevr, t2)
    (root / "d.yaml").write_text(yaml.safe_dump(d))
    assert tier3.main(["--config", str(root / "d.yaml"), "--out", str(root / "data")]) == 0
    _tiny_hub().save_pretrained(root / "hub")
    tok.save_pretrained(root / "hub")
    spec = importlib.util.spec_from_file_location(
        "cache", Path(__file__).resolve().parents[1] / "scripts" / "dl385" / "_tier3_cache_features.py")
    cache = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cache)

    def featurize(keys):
        return torch.stack([torch.randn(N_PATCH, D_IN, generator=torch.Generator().manual_seed(hash(k) % 2**31))
                            for k in keys])

    cache.write_cache(collect_feature_specs(root / "data"), featurize, root / "feats", 16, {}, log=lambda *_: 0)
    return root


def _cfg_run(root, **over):
    d = {"run": "c3-tier3", "condition": "c3", "target": "vision", "models": {"hub": str(root / "hub")},
         "reader": "hub", "data_dir": str(root / "data"),
         "train_files": ["vqa_train", "irrelevant_train", "joint_train"], "eval_files": ["vqa_val"],
         "vision": {"kind": "gated", "features": str(root / "feats"), "d_in": D_IN},
         "train": {"epochs": 1, "batch": 4, "lr": 1e-2, "save_steps": 0, "eval_steps": 0, "log_steps": 1,
                   "fp16": False, "max_steps": 4}}
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k] = {**d[k], **v}
        else:
            d[k] = v
    return RunConfig.from_dict(d)


@pytest.mark.parametrize("arm", ["c3", "c3shuf", "c5", "llava", "qformer"])
def test_stage1_arms_train(env, tmp_path, arm):
    over = {"c3": {}, "c3shuf": {"shuffle_writer": True}, "c5": {"vision": {"force_write": 1.0}},
            "llava": {"vision": {"kind": "llava"}},
            "qformer": {"vision": {"kind": "qformer", "qformer": {"width": 32, "n_layers": 2, "n_queries": 4,
                                                                  "n_heads": 4}}}}[arm]
    cfg = _cfg_run(env, **over)
    s = train(cfg, 42, tmp_path / arm, device="cpu", log=lambda *_: 0)
    assert s["steps_done"] == 4 and s["nonfinite"] == 0
    assert (tmp_path / arm / "final" / "vision.pt").is_file()
    sd = torch.load(tmp_path / arm / "final" / "vision.pt")
    assert all(not k.startswith("_hub") for k in sd)  # the hub is not saved
    if arm == "c3shuf":
        assert s["shuffle_counter"]["replaced"] == 16
    m = [json.loads(x) for x in (tmp_path / arm / "metrics.jsonl").read_text().splitlines()]
    if arm in ("c3", "c5"):
        assert "write_mean" in m[-1]["gates"]
        if arm == "c5":
            assert m[-1]["gates"]["write_mean"] == 1.0


def test_eval_forced_hide_reproduces_plain_hub(env, tmp_path):
    cfg = _cfg_run(env)
    run = tmp_path / "c3"
    train(cfg, 42, run, device="cpu", log=lambda *_: 0)
    (run / "run_config.json").write_text(json.dumps(cfg.to_dict()))
    res = tmp_path / "res.jsonl"
    common = ["--device", "cpu", "--files", "irrelevant_test", "--data", str(env / "data"), "--results", str(res),
              "--preds-dir", str(tmp_path / "preds"), "--batch", "4"]
    assert tier1_eval.main(["--run", str(run), "--force-hide", "1"] + common) == 0
    assert tier1_eval.main(["--model", str(env / "hub"), "--condition", "c2"] + common) == 0
    rows = [json.loads(x) for x in res.read_text().splitlines()]
    assert rows[0]["condition"] == "c3-hide1" and rows[1]["condition"] == "c2"
    forced = [json.loads(x) for x in (tmp_path / "preds" / "c3-hide1-s42-irrelevant_test.jsonl").read_text().splitlines()]
    plain = [json.loads(x) for x in (tmp_path / "preds" / "c2-irrelevant_test.jsonl").read_text().splitlines()]
    assert [r["pred"] for r in forced] == [r["pred"] for r in plain]  # hide = 1: the image is gone exactly
