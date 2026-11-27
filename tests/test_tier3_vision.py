"""Tier 3 stage 1 one-way bridge (plan-adw-phase3-tier3-vision step 6).

CPU without transformers: parameter counts against the reading note's numbers (Qwen3-0.6B hidden size 1024), the
derangement. With transformers (dl385; skipped on yoga): on a tiny random Qwen3 hub, gates zero = the hub reading
the question behind K placeholder slots, whatever the image; hide forced to 1 = the plain hub on the question alone
(logits and greedy generation, right and left padding); C5's write held at +1 writes the projection; only the bridge
trains and the write gate has gradient at step 0.
"""
from __future__ import annotations

from pathlib import Path
import random
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from callosum.bridge.vision import VisionBridgeConfig, VisionHub, derangement

QWEN3_06B_HIDDEN = 1024


class _StubHub(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d)


def test_param_counts_match_the_plan():
    hub = _StubHub(QWEN3_06B_HIDDEN)
    llava = VisionHub(hub, VisionBridgeConfig(kind="llava"), 0)
    c3 = VisionHub(hub, VisionBridgeConfig(kind="gated"), 0)
    blip = VisionHub(hub, VisionBridgeConfig(kind="qformer"), 0)
    assert llava.param_count() == 768 * 1024 + 1024 + 1024 * 1024 + 1024 == 1_837_056  # "~1.84M"
    assert c3.param_count() == 1_837_056 + 2 * (2 * 1024 + 1) == 1_841_154
    n = blip.param_count()
    assert 49e6 < n < 52e6, n  # "~50M": 6 x 7.09M self+FFN + 3 x 2.36M cross + queries + FC 768 -> 1024
    assert n == 50_432_512
    assert llava.n_slots(196) == c3.n_slots(196) == 196 and blip.n_slots(196) == 32
    assert list(llava.state_dict()) == [k for k in llava.state_dict() if k.startswith("projector.")]


def test_c7_lora_rank_matches_c3_count():
    """C7 = LoRA on the hub at C3's trainable count: rank 3 on Qwen3-0.6B's shapes is within the 5 % tolerance."""
    from callosum.train.lora_match import match_rank

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            with torch.device("meta"):
                self.q_proj, self.k_proj = nn.Linear(1024, 2048), nn.Linear(1024, 1024)
                self.v_proj, self.o_proj = nn.Linear(1024, 1024), nn.Linear(2048, 1024)
                self.gate_proj, self.up_proj = nn.Linear(1024, 3072), nn.Linear(1024, 3072)
                self.down_proj = nn.Linear(3072, 1024)

    fake = nn.ModuleList(Layer() for _ in range(28))
    rank, count = match_rank(fake, 1_841_154)
    assert rank == 3 and abs(count - 1_841_154) / 1_841_154 < 0.05


def test_derangement():
    rng = random.Random(0)
    for n in (2, 3, 8):
        p = derangement(n, rng)
        assert sorted(p) == list(range(n)) and all(i != x for i, x in enumerate(p))
    with pytest.raises(ValueError):
        derangement(1, rng)


def test_config_validation():
    with pytest.raises(ValueError):
        VisionBridgeConfig(kind="llava", force_write=1.0)
    with pytest.raises(ValueError):
        VisionBridgeConfig(kind="soft")


# ---------------------------------------------------------------- tiny random Qwen3 hub (needs transformers)

V, D, L, SLOT = 96, 64, 3, 5


def _hub():
    transformers = pytest.importorskip("transformers")
    from callosum.models.specialists import freeze
    torch.manual_seed(1)
    cfg = transformers.Qwen3Config(vocab_size=V, hidden_size=D, intermediate_size=128, num_hidden_layers=L,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                   max_position_embeddings=512, tie_word_embeddings=True)
    return freeze(transformers.Qwen3ForCausalLM(cfg))


def _vh(hub, **kw):
    torch.manual_seed(2)
    return VisionHub(hub, VisionBridgeConfig(d_in=24, **kw), SLOT)


def _batch(left: bool):
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(10, V, (3, 7), generator=g)
    mask = torch.ones_like(ids)
    if left:
        mask[0, :2] = 0
        mask[2, :1] = 0
    return ids, mask


def _feats(seed, b=3, n=6):
    return torch.randn(b, n, 24, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("left", [False, True])
def test_gates_zero_is_the_slotted_hub(left):
    hub = _hub()
    vh = _vh(hub)
    ids, mask = _batch(left)
    K = 6
    with torch.no_grad():
        a = vh(ids, mask, _feats(10))
        b = vh(ids, mask, _feats(11))
        torch.testing.assert_close(a, b, rtol=0, atol=0)  # image-independent at step 0
        npad = mask.int().argmax(1)
        sids = torch.stack([torch.cat([ids[i, :npad[i]], torch.full((K,), SLOT), ids[i, npad[i]:]]) for i in range(3)])
        smask = torch.stack([torch.cat([mask[i, :npad[i]], torch.ones(K, dtype=mask.dtype), mask[i, npad[i]:]])
                             for i in range(3)])
        ref = hub(input_ids=sids, attention_mask=smask).logits
        ref = torch.stack([torch.cat([ref[i, :npad[i]], ref[i, npad[i] + K:]]) for i in range(3)])
        on = mask.bool()
        torch.testing.assert_close(a[on], ref[on], rtol=1e-5, atol=1e-5)
    assert vh.last_write.abs().max() == 0 and vh.last_hide.abs().max() == 0


@pytest.mark.parametrize("left", [False, True])
def test_hide_one_is_the_plain_hub(left):
    hub = _hub()
    vh = _vh(hub, force_hide=1.0)
    ids, mask = _batch(left)
    with torch.no_grad():
        got = vh(ids, mask, _feats(10))
        ref = hub(input_ids=ids, attention_mask=mask).logits
        on = mask.bool()
        torch.testing.assert_close(got[on], ref[on], rtol=1e-5, atol=1e-5)
        gen = vh.generate(ids, mask, _feats(10), max_new_tokens=4, pad_token_id=0)
        gref = hub.generate(input_ids=ids, attention_mask=mask, max_new_tokens=4, do_sample=False, pad_token_id=0)
    assert torch.equal(gen, gref)


def test_gates_zero_generation_is_image_independent():
    hub = _hub()
    vh = _vh(hub)
    ids, mask = _batch(True)
    a = vh.generate(ids, mask, _feats(10), max_new_tokens=4, pad_token_id=0)
    b = vh.generate(ids, mask, _feats(11), max_new_tokens=4, pad_token_id=0)
    assert torch.equal(a, b) and torch.equal(a[:, :7], ids)


def test_c5_write_held_writes_the_projection():
    hub = _hub()
    vh = _vh(hub, force_write=1.0)
    ids, mask = _batch(False)
    f = _feats(10)
    e, g = vh.slots(f, ids, mask.bool())
    torch.testing.assert_close(e, vh.projector(f))
    assert g is not None and float(g.abs().max()) == 0.0
    llava = _vh(hub, kind="llava")
    e2, g2 = llava.slots(f, ids, mask.bool())
    assert g2 is None and e2.shape == (3, 6, D)


def test_only_bridge_trains_and_moves():
    from callosum.train.data import IGNORE, answer_loss
    hub = _hub()
    vh = _vh(hub)
    ids, mask = _batch(False)
    labels = torch.full_like(ids, IGNORE)
    labels[:, 5:] = ids[:, 5:]
    qmask = mask.bool() & (labels == IGNORE)
    f = _feats(10)
    loss = answer_loss(vh(ids, mask, f, qmask), labels)
    loss.backward()
    assert all(p.grad is None for p in hub.parameters())
    assert vh.write_gate.weight.grad.abs().sum() > 0  # the write gate has gradient at step 0
    assert vh.hide_gate.weight.grad.abs().sum() > 0   # clamp(tanh) passes gradient at 0
    before = vh(ids, mask, f, qmask).detach()
    opt = torch.optim.SGD(vh.parameters(), lr=1.0)
    opt.step()
    opt.zero_grad()
    after = vh(ids, mask, f, qmask).detach()
    assert (after - before).abs().max() > 1e-6
    answer_loss(vh(ids, mask, f, qmask), labels).backward()
    assert vh.projector.fc1.weight.grad.abs().sum() > 0  # once m != 0 the projector learns
    # the answer never reaches the gates: changing the target tokens leaves m unchanged
    m0 = vh.last_write.clone()
    ids2 = ids.clone()
    ids2[:, 5:] = (ids2[:, 5:] + 1) % V
    vh(ids2, mask, f, qmask)
    torch.testing.assert_close(vh.last_write, m0, rtol=0, atol=0)


def test_qformer_hub_forward_shapes():
    hub = _hub()
    vh = _vh(hub, kind="qformer", qformer={"width": 32, "n_layers": 2, "n_queries": 4, "n_heads": 4})
    ids, mask = _batch(True)
    out = vh(ids, mask, _feats(10))
    assert out.shape == (3, 7, V) and vh.n_slots(6) == 4


def test_blank_starts_at_the_slot_token_and_alone_trains():
    hub = _hub()
    ref, vb = _vh(hub), _vh(hub, blank=True)
    ids, mask = _batch(True)
    with torch.no_grad():
        torch.testing.assert_close(vb(ids, mask, _feats(10)), ref(ids, mask, _feats(10)), rtol=0, atol=0)
    vb = _vh(hub, blank=True, force_write=0.0, force_hide=0.0)
    for n, q in vb.named_parameters():
        q.requires_grad_(n == "blank")
    vb(ids, mask, _feats(10)).float().pow(2).mean().backward()
    assert vb.blank.grad.abs().sum() > 0 and vb.param_count() == D
    with pytest.raises(ValueError):
        VisionBridgeConfig(kind="llava", blank=True)


def test_hide_bias_init_starts_nearly_hidden_with_gradient():
    from callosum.train.data import IGNORE, answer_loss
    hub = _hub()
    vh = _vh(hub, hide_bias_init=2.6467)  # atanh(0.99)
    ids, mask = _batch(True)
    f = _feats(10)
    with torch.no_grad():
        got = vh(ids, mask, f)
        plain = hub(input_ids=ids, attention_mask=mask).logits
        slotted = _vh(hub)(ids, mask, f)
    on = mask.bool()
    assert torch.allclose(vh.last_hide, torch.full_like(vh.last_hide, 0.99), atol=1e-4)
    assert (got[on] - plain[on]).abs().mean() < (slotted[on] - plain[on]).abs().mean()
    labels = torch.full_like(ids, IGNORE)
    labels[:, 5:] = ids[:, 5:]
    answer_loss(vh(ids, mask, f, mask.bool() & (labels == IGNORE)), labels).backward()
    assert vh.hide_gate.weight.grad.abs().sum() > 0 and vh.write_gate.weight.grad.abs().sum() > 0


def test_projector_path_expands_env_then_seed(monkeypatch):
    from callosum.train.vision import projector_path
    monkeypatch.setenv("CALLOSUM_SCRATCH", "/scratch")
    p = projector_path("${CALLOSUM_SCRATCH}/tier3/runs/c8llava-tier3-s{seed}/final/vision.pt", 43)
    assert str(p) == "/scratch/tier3/runs/c8llava-tier3-s43/final/vision.pt"


def test_no_str_format_on_init_projector():
    """`${VAR}` in a config path breaks str.format; every use goes through projector_path (c2hid preflight, twice)."""
    src = (Path(__file__).resolve().parents[1] / "callosum" / "train" / "vision.py").read_text()
    assert "init_projector.format(" not in src
