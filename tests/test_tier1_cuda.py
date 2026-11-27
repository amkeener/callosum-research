"""G0(a) on real weights (dl385 GPU): with the bus at init, B composed with A reproduces B alone.

Uses two base Qwen3-0.6B (specialist checkpoints when they exist are tested the same way in the
chain pre-flight). Logits are compared bit-exact; greedy generations token-exact.
"""
from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.cuda
transformers = pytest.importorskip("transformers")

from callosum.bridge.composed import ComposedModel  # noqa: E402
from callosum.data.adapters import load_rows  # noqa: E402
from callosum.models.specialists import freeze  # noqa: E402
from callosum.train.config import BusSpec  # noqa: E402
from callosum.train.data import collate_prompt, encode, to_device  # noqa: E402
from callosum.train.trainees import build_bus, load_tokenizer  # noqa: E402

M = "Qwen/Qwen3-0.6B"


@pytest.mark.parametrize("mode", ["narrow", "wide", "nogate"])
def test_g0a_real_qwen3(mode):
    tok = load_tokenizer(M)
    lm = transformers.AutoModelForCausalLM
    specs = {n: freeze(lm.from_pretrained(M, dtype=torch.float16).cuda()) for n in ("a", "b")}
    bus, taps = build_bus(specs, BusSpec(k=16, mode=mode))
    cm = ComposedModel(specs, taps, bus.cuda())
    rows = []
    for f in ("joint_id_test", "a_id_test", "b_id_test"):
        rows += load_rows(f"data/tier1/{f}.jsonl")[:16]
    b = to_device(collate_prompt(encode(tok, rows), tok.pad_token_id), "cuda")
    plain = {k: b["reader"][k] for k in ("input_ids", "attention_mask")}  # B alone takes no bridge keys
    with torch.no_grad():
        alone = specs["b"](**plain).logits
        composed = cm("b", b["reader"], {"a": b["writer"]})
        assert torch.equal(composed, alone)
        g1 = specs["b"].generate(**plain, max_new_tokens=8, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        g2 = cm.generate("b", b["reader"], {"a": b["writer"]}, max_new_tokens=8,
                         pad_token_id=tok.pad_token_id)
    assert torch.equal(g1, g2)
