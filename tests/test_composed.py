"""ComposedModel on tiny random Qwen3 models (needs transformers; runs on dl385 CPU)."""
from __future__ import annotations

import random

import pytest
import torch

transformers = pytest.importorskip("transformers")

from callosum.bridge.bus import Bus, BusConfig  # noqa: E402
from callosum.bridge.composed import ComposedModel, derange_writer  # noqa: E402
from callosum.models.specialists import freeze, relative_taps  # noqa: E402

V, D, L = 96, 64, 4


def _tiny(seed):
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=V, hidden_size=D, intermediate_size=128,
                                   num_hidden_layers=L, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
                                   tie_word_embeddings=True)
    return freeze(transformers.Qwen3ForCausalLM(cfg))


def _composed(mode="narrow"):
    a, b = _tiny(1), _tiny(2)
    taps = relative_taps(L, [0.25, 0.5, 0.75])
    torch.manual_seed(3)
    bus = Bus(BusConfig(d_models=[D, D], n_slots=3, k=4, d_bus=32, n_heads=4, mode=mode,
                        names=["a", "b"]))
    return ComposedModel({"a": a, "b": b}, {"a": taps, "b": taps}, bus)


def _batch(seed, b=3, t=9):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, V, (b, t), generator=g)
    mask = torch.ones_like(ids)
    mask[0, :3] = 0  # left padding
    return {"input_ids": ids, "attention_mask": mask}


def test_relative_taps():
    assert relative_taps(28, [0.25, 0.5, 0.75]) == [7, 14, 21]
    with pytest.raises(ValueError):
        relative_taps(2, [0.25, 0.3, 0.75])


@pytest.mark.parametrize("mode", ["narrow", "wide", "nogate"])
def test_g0a_bit_exact_at_init(mode):
    cm = _composed(mode)
    r, w = _batch(0), _batch(1)
    alone = cm.specialists["b"](**r).logits
    assert torch.equal(cm("b", r, {"a": w}), alone)
    gen_alone = cm.specialists["b"].generate(**r, max_new_tokens=5, do_sample=False)
    assert torch.equal(cm.generate("b", r, {"a": w}, max_new_tokens=5), gen_alone)


def test_only_bridge_trains_and_logits_move():
    cm = _composed()
    assert set(cm.state_dict()) == {f"bus.{k}" for k in cm.bus.state_dict()}
    opt = torch.optim.AdamW(cm.bus.parameters(), lr=1e-2)
    r, w = _batch(0), _batch(1)
    before = cm("b", r, {"a": w}).detach()
    for _ in range(3):
        loss = cm("b", r, {"a": w}).logsumexp(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    for m in cm.specialists.values():
        assert all(p.grad is None for p in m.parameters())
    assert not torch.equal(cm("b", r, {"a": w}).detach(), before)


def test_bus_ignores_reader_answer_tokens():
    cm = _composed()
    with torch.no_grad():
        for g in cm.bus.readers[0]["b"].gates.values():
            g.bias.fill_(0.5)
    w = _batch(1)
    r1 = _batch(0)
    r2 = {k: v.clone() for k, v in r1.items()}
    r2["input_ids"][:, -2:] = (r2["input_ids"][:, -2:] + 7) % V  # perturb the "answer" tail
    l1, l2 = cm("b", r1, {"a": w}), cm("b", r2, {"a": w})
    # positions before the perturbation are unchanged: the bus came from the writer's prompt only
    assert torch.allclose(l1[:, :-2], l2[:, :-2], atol=1e-6)


def test_writer_content_matters_once_gates_open():
    cm = _composed()
    with torch.no_grad():
        for s in range(3):
            cm.bus.readers[s]["b"].gates["a"].bias.fill_(1.0)
    r = _batch(0)
    w1 = _batch(1)
    w2, counter = derange_writer(w1, random.Random(0))
    assert counter == {"replaced": 3, "total": 3}
    assert not torch.equal(w1["input_ids"], w2["input_ids"])
    assert not torch.allclose(cm("b", r, {"a": w1}), cm("b", r, {"a": w2}))
    with pytest.raises(ValueError):
        derange_writer({k: v[:1] for k, v in w1.items()}, random.Random(0))


def test_g0a_bit_exact_at_init_interp_and_mask_required():
    """write interp (2026-10-25): identity at init; needs reader_inputs['write_mask']; decode steps
    (T = 1) get an all-False mask."""
    a, b = _tiny(1), _tiny(2)
    taps = relative_taps(L, [0.25, 0.5, 0.75])
    torch.manual_seed(3)
    bus = Bus(BusConfig(d_models=[D, D], n_slots=3, k=4, d_bus=32, n_heads=4, write="interp",
                        names=["a", "b"]))
    cm = ComposedModel({"a": a, "b": b}, {"a": taps, "b": taps}, bus)
    r, w = _batch(0), _batch(1)
    span = torch.zeros_like(r["input_ids"], dtype=torch.bool)
    span[:, 4:7] = True
    rm = {**r, "write_mask": span}
    alone = cm.specialists["b"](**r).logits
    assert torch.equal(cm("b", rm, {"a": w}), alone)
    gen_alone = cm.specialists["b"].generate(**r, max_new_tokens=5, do_sample=False)
    assert torch.equal(cm.generate("b", rm, {"a": w}, max_new_tokens=5), gen_alone)
    with pytest.raises(ValueError):
        cm("b", r, {"a": w})
    with torch.no_grad():
        for rd in bus.readers:
            rd["b"].gates["a"].bias.fill_(50.0)
    moved = cm("b", rm, {"a": w})
    assert not torch.equal(moved, alone)
    assert torch.isfinite(moved).all()
