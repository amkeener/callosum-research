"""Bus unit tests (torch only; run anywhere)."""
from __future__ import annotations

import torch

from callosum.bridge.bus import Bus, BusConfig

QWEN3_06B_PARAMS = 596_049_920  # Qwen/Qwen3-0.6B, tied embeddings (C2C v2 Table 6 "Single" 596M)


def _bus(mode="narrow", k=4, n=2, d=32):
    torch.manual_seed(0)
    return Bus(BusConfig(d_models=[d] * n, n_slots=2, k=k, d_bus=16, n_heads=2, mode=mode,
                         names=[f"m{i}" for i in range(n)]))


def _write(bus, slot, name, b=3, t=5, d=32):
    h = torch.randn(b, t, d)
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, :2] = False  # left padding on one row
    return bus.write(slot, name, h, mask)


def test_zero_init_is_identity_every_mode():
    for mode in ("narrow", "wide", "nogate"):
        bus = _bus(mode)
        lat = {"m0": _write(bus, 0, "m0")}
        h = torch.randn(3, 7, 32)
        assert torch.equal(bus.read(0, "m1", h, lat), h), mode
        assert torch.equal(bus.read(0, "m1", h.half(), lat), h.half()), mode


def test_gates_bounded_and_trainable():
    bus = _bus()
    r = bus.readers[0]["m1"]
    with torch.no_grad():
        r.gates["m0"].weight.normal_(0, 50.0)
    lat = {"m0": _write(bus, 0, "m0")}
    h = torch.randn(3, 7, 32) * 100
    out = bus.read(0, "m1", h, lat)
    g = r.last_gate["m0"]
    assert g.abs().max() <= 1.0 and not torch.equal(out, h)
    out.sum().backward()
    assert r.gates["m0"].weight.grad is not None and bus.writers[0]["m0"].proj.weight.grad is not None
    assert "s0:m1<-m0" in bus.gate_stats()


def test_residual_add_is_bounded_whatever_out_does():
    """2026-10-25: at lr 1e-3 an unbounded Out overflowed fp16 inside B. Per token |delta| <= |a| sqrt(d)."""
    bus = _bus()
    r = bus.readers[0]["m1"]
    with torch.no_grad():
        r.out.weight.mul_(1e4)
        r.out.bias.fill_(1e3)
        r.gates["m0"].weight.normal_(0, 50.0)
    lat = {"m0": _write(bus, 0, "m0")}
    h = torch.randn(3, 7, 32)
    delta = bus.read(0, "m1", h, lat) - h
    assert torch.isfinite(delta).all()
    assert delta.norm(dim=-1).max() <= r.scales["m0"].abs() * 32 ** 0.5 + 1e-4
    out16 = bus.read(0, "m1", h.half(), lat)
    assert torch.isfinite(out16).all()
    (delta.pow(2).sum()).backward()
    assert r.scales["m0"].grad is not None


def test_gradient_reaches_bus_from_zero_gate():
    bus = _bus()
    lat = {"m0": _write(bus, 0, "m0")}
    h = torch.randn(3, 7, 32)
    bus.read(0, "m1", h, lat).pow(2).sum().backward()
    gw = bus.readers[0]["m1"].gates["m0"].weight.grad
    assert gw is not None and gw.abs().sum() > 0  # zero gate still has a gradient (c != 0)


def test_n3_builds_and_reads_each_writer_separately():
    bus = _bus(n=3)
    lat = {m: _write(bus, 1, m) for m in ("m0", "m1", "m2")}
    h = torch.randn(3, 7, 32)
    assert bus.read(1, "m2", h, lat).shape == h.shape
    assert set(bus.readers[1]["m2"].gates) == {"m0", "m1"}


def test_standardize_calibrates_once_and_round_trips():
    bus = _bus()
    h = torch.randn(3, 5, 32)
    h[..., 0] += 1e4  # a massive-activation dim
    mask = torch.ones(3, 5, dtype=torch.bool)
    w = bus.writers[0]["m0"]
    assert not bool(w.std.calibrated)
    lat1, _ = bus.write(0, "m0", h, mask)
    assert bool(w.std.calibrated) and w.std.mu[0] > 1e3
    mu = w.std.mu.clone()
    bus.write(0, "m0", torch.randn(3, 5, 32), mask)  # a later forward does not recalibrate
    assert torch.equal(w.std.mu, mu)
    fresh = _bus()
    fresh.load_state_dict(bus.state_dict())  # buffers travel with the bridge
    assert bool(fresh.writers[0]["m0"].std.calibrated)
    lat2, _ = fresh.write(0, "m0", h, mask)
    assert torch.allclose(lat1, lat2)
    assert bus.param_count() == Bus(BusConfig(d_models=[32] * 2, n_slots=2, k=4, d_bus=16, n_heads=2,
                                              standardize=False)).param_count()


def test_legacy_bridge_state_loads_with_raw_path():
    """A bus.pt saved before Standardize (the decisive arms) loads and keeps its raw behaviour."""
    torch.manual_seed(0)
    old = Bus(BusConfig(d_models=[32, 32], n_slots=2, k=4, d_bus=16, n_heads=2, standardize=False))
    sd = {k: v for k, v in old.state_dict().items() if ".std." not in k}
    new = _bus()
    assert new.load_bridge_state(sd) is True
    h = torch.randn(3, 5, 32)
    h[..., 0] += 1e4
    mask = torch.ones(3, 5, dtype=torch.bool)
    assert torch.allclose(new.write(0, "m0", h, mask)[0], old.write(0, "m0", h, mask)[0])
    assert not bool(new.writers[0]["m0"].std.calibrated)
    assert _bus().load_bridge_state(_bus().state_dict()) is False


def test_massive_dim_blinds_a_raw_bus_but_not_a_standardized_one():
    """2026-10-25: Qwen3 streams carry |h| ~ 1e4 on 1-4 dims. Through the raw LayerNorm path the
    trained C3 bridge's latents had cosine 0.999 across different prompts (C3 = shuffled bridge)."""
    def latents_xcos(standardize: bool) -> float:
        torch.manual_seed(0)
        bus = Bus(BusConfig(d_models=[32, 32], n_slots=1, k=4, d_bus=16, n_heads=2,
                            standardize=standardize))
        h = torch.randn(8, 5, 32)
        h[..., 0] = 1e4 + torch.randn(8, 5)  # the same massive dim on every prompt, content elsewhere
        lat, _ = bus.write(0, "m0", h, torch.ones(8, 5, dtype=torch.bool))
        v = lat.flatten(1)
        v = v / v.norm(dim=-1, keepdim=True)
        c = v @ v.T
        return ((c.sum() - c.diag().sum()) / (8 * 7)).item()
    assert latents_xcos(False) > 0.99
    assert latents_xcos(True) < 0.9


def test_qwen3_06b_param_band_and_k_matched():
    def count(k, mode="narrow"):
        with torch.device("meta"):
            bus = Bus(BusConfig(d_models=[1024, 1024], n_slots=3, k=k, d_bus=512, n_heads=8,
                                mode=mode, names=["a", "b"]))
        return bus.param_count(), bus.param_count(reader="b")
    total, b_path = count(16)
    frac = total / (2 * QWEN3_06B_PARAMS)
    assert 0.01 <= frac <= 0.03, frac
    counts = [count(k)[0] for k in (1, 4, 16, 64)]
    assert (max(counts) - min(counts)) / total < 0.01  # k=64 adds 64 x d_bus queries per slot-writer
    assert count(16, "wide")[0] < total and b_path < total


def _interp(k=4, d=32, standardize=True):
    torch.manual_seed(0)
    return Bus(BusConfig(d_models=[d] * 2, n_slots=2, k=k, d_bus=16, n_heads=2, write="interp",
                         standardize=standardize, names=["m0", "m1"]))


def test_interp_zero_init_is_identity_and_needs_a_mask():
    """2026-10-25 (plan deviations 4-5): span-masked interpolating write. m = clamp(tanh(0)) = 0 at init."""
    bus = _interp()
    lat = {"m0": _write(bus, 0, "m0")}
    h = torch.randn(3, 7, 32)
    h[..., 0] += 1e4
    span = torch.zeros(3, 7, dtype=torch.bool)
    span[:, 2:5] = True
    assert torch.equal(bus.read(0, "m1", h, lat, span), h)
    assert torch.equal(bus.read(0, "m1", h.half(), lat, span), h.half())
    import pytest
    with pytest.raises(ValueError):
        bus.read(0, "m1", h, lat)
    with pytest.raises(ValueError):
        BusConfig(d_models=[32, 32], mode="nogate", write="interp")


def test_interp_gate_has_gradient_at_zero_and_only_the_span_changes():
    bus = _interp()
    r = bus.readers[0]["m1"]
    lat = {"m0": _write(bus, 0, "m0")}
    h = torch.randn(3, 7, 32)
    span = torch.zeros(3, 7, dtype=torch.bool)
    span[:, 2:5] = True
    out = bus.read(0, "m1", h, lat, span)
    (out - h).pow(2).sum().backward()  # zero at init, but clamp passes the gradient at 0 ...
    assert r.gates["m0"].weight.grad is not None  # ... and (c_h - h) != 0 gives the gate a direction
    with torch.no_grad():
        r.gates["m0"].bias.fill_(50.0)  # m == 1 everywhere the mask allows
    out = bus.read(0, "m1", h, lat, span)
    assert torch.equal(out[~span], h[~span])
    # on the span the state is replaced by c_h = mu + sd * a * c / rms(c): independent of h
    h2 = h.clone()
    h2[span] += 3.0
    out2 = bus.read(0, "m1", h2, lat, span)
    assert torch.allclose(out[span], out2[span], atol=1e-4)
    st = bus.gate_stats()["s0:m1<-m0"]
    assert st["span_mean"] > 0.99 and st["off_mean"] > 0.99 and abs(st["span_frac"] - 3 / 7) < 1e-6
    assert torch.isfinite(bus.read(0, "m1", h.half(), lat, span)).all()


def test_interp_param_count_matches_add():
    assert _interp().param_count() == _bus().param_count()


def test_interp_force_gate_and_write_capture():
    """Aux-only pass test: Bus.set_force_gate(1.0) writes c_h on the whole span; last_write holds the
    standardised write with grad (the dense channel target regresses on it)."""
    bus = _interp()
    lat = {"m0": _write(bus, 0, "m0")}
    h = torch.randn(3, 7, 32)
    span = torch.zeros(3, 7, dtype=torch.bool)
    span[:, 2:5] = True
    assert torch.equal(bus.read(0, "m1", h, lat, span), h)
    bus.set_force_gate(1.0)
    out = bus.read(0, "m1", h, lat, span)
    assert torch.equal(out[~span], h[~span]) and not torch.allclose(out[span], h[span])
    r = bus.readers[0]["m1"]
    c = r.last_write["m0"]
    assert c.shape == h.shape and c.requires_grad
    assert torch.allclose(c.pow(2).mean(-1).sqrt(), r.scales["m0"].abs().expand(3, 7), atol=1e-3)
    bus.set_force_gate(None)
    assert torch.equal(bus.read(0, "m1", h, lat, span), h)


def test_align_pairs_matches_the_patching_rule():
    from callosum.train.data import align_pairs
    key, one, two = [2, 3, 4, 5, 6], [3], [6, 7]  # " K" 0 7 1 4  vs  " " 7  /  " " 6 2
    assert align_pairs([key], [one], "tail") == [(6, 3)]
    assert align_pairs([key], [one], "pad") == [(6, 3), (2, 2), (3, 2), (4, 2), (5, 2)]
    assert align_pairs([key], [two], "pad") == [(5, 6), (6, 7), (2, 5), (3, 5), (4, 5)]
    assert align_pairs([key, [9, 10]], [two, [1, 2, 3]], "pad") == [(5, 6), (6, 7), (2, 5), (3, 5), (4, 5), (9, 2), (10, 3)]


def test_span_class_and_pair_classes_follow_the_pad_alignment():
    from callosum.train.data import N_CLASSES, align_pairs, pair_classes, span_class
    key = [2, 3, 4, 5, 6]
    assert align_pairs([key], [[6, 7]], "pad") == [(5, 6), (6, 7), (2, 5), (3, 5), (4, 5)]
    cls = pair_classes([key], ["62"])
    assert cls == [span_class(0, 2, 6), span_class(0, 1, 2), span_class(0, 5, None), span_class(0, 4, None),
                   span_class(0, 3, None)]
    assert len(set(cls)) == 5 and all(0 <= c < N_CLASSES for c in cls)
    one = pair_classes([key, key], ["7", "62"])
    assert one[0] == span_class(0, 1, 7) and one[5] == span_class(1, 2, 6)  # second key: index 1
    assert span_class(0, 1, 7) != span_class(1, 1, 7) != span_class(1, 2, 7)


def _codebook_bus(k=6, d=32, corr_cap=None):
    from callosum.bridge.bus import N_DIGITS, N_SLOT_IDS
    torch.manual_seed(0)
    extra = {} if corr_cap is None else {"corr_cap": corr_cap}
    bus = Bus(BusConfig(d_models=[d] * 2, n_slots=2, k=k, d_bus=16, n_heads=2, write="codebook",
                        names=["m0", "m1"], **extra))
    cb = torch.randn(2, N_SLOT_IDS * N_DIGITS, d) * 3 + 1.0
    bus.set_codebook("m1", cb)
    return bus, cb


def test_codebook_write_identity_at_init_forced_lookup_and_digit_logits():
    """Plan deviation 10 (Andrew): the write is a soft digit lookup in a fixed codebook plus a zero-init
    correction; identity at init; with m forced to 1 and a one-hot digit the span gets exactly the class mean."""
    from callosum.bridge.bus import N_DIGITS
    bus, cb = _codebook_bus()
    r = bus.readers[0]["m1"]
    lat = {"m0": _write(bus, 0, "m0")}
    h = torch.randn(3, 7, 32)
    span = torch.zeros(3, 7, dtype=torch.bool)
    span[:, 2:5] = True
    sid = torch.full((3, 7), -1, dtype=torch.long)
    sid[:, 2:5] = torch.tensor([3, 2, 1])  # key 0, offsets 3, 2, 1
    assert torch.equal(bus.read(0, "m1", h, lat, span, sid), h)
    import pytest
    with pytest.raises(ValueError):
        bus.read(0, "m1", h, lat, span)
    with torch.no_grad():  # digit 7 with certainty, m = 1
        r.digit_head["m0"].weight.zero_()
        r.digit_head["m0"].bias.zero_()
        r.digit_head["m0"].bias[7] = 50.0
    bus.set_force_gate(1.0)
    out = bus.read(0, "m1", h, lat, span, sid)
    assert torch.equal(out[~span], h[~span])
    expect = cb[0].reshape(-1, N_DIGITS, 32)[torch.tensor([3, 2, 1]), 7]  # class means, raw units
    assert torch.allclose(out[:, 2:5], expect.expand(3, -1, -1), atol=1e-3)
    assert r.last_logits["m0"].shape == (3, 7, N_DIGITS) and r.last_logits["m0"].requires_grad
    bus.set_force_gate(None)
    out.pow(2).sum().backward()
    assert r.corr["m0"].weight.grad is not None and bus.writers[0]["m0"].proj.weight.grad is not None


def test_slot_ids_follow_the_span():
    from callosum.train.data import slot_ids
    assert slot_ids(8, [[2, 3, 4, 5, 6]]) == [-1, -1, 5, 4, 3, 2, 1, -1]
    assert slot_ids(5, [[0, 1], [3, 4]]) == [2, 1, -1, 11 + 2, 11 + 1]


def test_codebook_correction_is_bounded_and_force_gate_per_slot():
    from callosum.bridge.bus import CORR_CAP
    bus, cb = _codebook_bus()
    r = bus.readers[0]["m1"]
    with torch.no_grad():
        r.corr["m0"].weight.mul_(0).add_(1e3)
        r.corr["m0"].bias.fill_(1e4)
    lat = {"m0": _write(bus, 0, "m0")}
    h = torch.randn(3, 7, 32)
    span = torch.zeros(3, 7, dtype=torch.bool)
    span[:, 2:5] = True
    sid = torch.full((3, 7), -1, dtype=torch.long)
    sid[:, 2:5] = torch.tensor([3, 2, 1])
    bus.set_force_gate(1.0)
    out = bus.read(0, "m1", h, lat, span, sid)
    z = (out[span] - r.std.mu) / r.std.sd  # the write in standardised units
    cbz = ((cb[0].reshape(-1, 11, 32) - r.std.mu) / r.std.sd)
    assert torch.isfinite(out).all() and (z.abs() <= cbz.abs().max() + CORR_CAP + 1e-3).all()
    bus.set_force_gate(1.0, slots=[1])  # slot 0 forced off, slot 1 forced on
    assert torch.equal(bus.read(0, "m1", h, lat, span, sid), h)
    assert not torch.equal(bus.read(1, "m1", h, {"m0": _write(bus, 1, "m0")}, span, sid), h)
    bus.set_force_gate(None)
    assert r.force_gate is None and bus.readers[1]["m1"].force_gate is None


def test_codebook_write_without_correction_is_the_pure_lookup():
    """Deviation 11 (2026-10-26): corr_cap 0 drops the correction; a forced write with a one-hot digit is
    exactly the codebook mean, and the correction's parameters are not counted."""
    bus, cb = _codebook_bus(corr_cap=0.0)
    full, _ = _codebook_bus()
    r = bus.readers[0]["m1"]
    assert r.corr is None and bus.param_count() < full.param_count()
    with torch.no_grad():  # a sharp digit head: logits pick class 3 everywhere
        r.digit_head["m0"].weight.zero_()
        r.digit_head["m0"].bias.zero_()
        r.digit_head["m0"].bias[3] = 1e4
    lat = {"m0": _write(bus, 0, "m0")}
    h = torch.randn(3, 7, 32)
    span = torch.zeros(3, 7, dtype=torch.bool)
    span[:, 2:5] = True
    sid = torch.full((3, 7), -1, dtype=torch.long)
    sid[:, 2:5] = torch.tensor([3, 2, 1])
    bus.set_force_gate(1.0)
    out = bus.read(0, "m1", h, lat, span, sid)
    want = cb[0].reshape(-1, 11, 32)[sid[span], 3]
    assert torch.allclose(out[span], want, atol=1e-3, rtol=1e-4)
    assert torch.equal(out[~span], h[~span])


def _aligned_bus(d=32):
    from callosum.bridge.bus import N_DIGITS, N_SLOT_IDS
    torch.manual_seed(0)
    bus = Bus(BusConfig(d_models=[d] * 2, n_slots=2, k=1, d_bus=16, n_heads=2, mode="wide", write="codebook",
                        corr_cap=0.0, read="aligned", names=["m0", "m1"]))
    cb = torch.randn(2, N_SLOT_IDS * N_DIGITS, d) * 3 + 1.0
    bus.set_codebook("m1", cb)
    return bus, cb


def _span(b=3, t=7):
    span = torch.zeros(b, t, dtype=torch.bool)
    span[:, 2:5] = True
    sid = torch.full((b, t), -1, dtype=torch.long)
    sid[:, 2:5] = torch.tensor([3, 2, 1])
    return span, sid


def test_aligned_reader_identity_at_init_and_config_guards():
    """Plan deviation 12: the aligned reader (no attention, no latents) is still the identity at step 0."""
    import pytest
    bus, _ = _aligned_bus()
    r = bus.readers[0]["m1"]
    assert r.aligned and not hasattr(r, "attn") and r.corr is None
    h = torch.randn(3, 7, 32)
    span, sid = _span()
    lat = {"m0": bus.write(0, "m0", torch.randn(3, 7, 32), torch.ones(3, 7, dtype=torch.bool))}
    assert torch.equal(bus.read(0, "m1", h, lat, span, sid), h)
    for bad in ({"mode": "narrow"}, {"write": "interp"}):
        kw = {"mode": "wide", "write": "codebook", "corr_cap": 0.0, **bad}
        with pytest.raises(ValueError):
            BusConfig(d_models=[32, 32], read="aligned", names=["a", "b"], **kw)
    # corr_cap > 0 with read aligned is the H2 wide arm (2026-10-27), allowed
    BusConfig(d_models=[32, 32], read="aligned", names=["a", "b"], mode="wide", write="codebook", corr_cap=1.0)


def test_aligned_reader_forced_one_hot_is_the_codebook_mean_and_positional():
    bus, cb = _aligned_bus()
    r = bus.readers[0]["m1"]
    with torch.no_grad():
        r.digit_head["m0"].weight.zero_()
        r.digit_head["m0"].bias.zero_()
        r.digit_head["m0"].bias[4] = 1e4
    h = torch.randn(3, 7, 32)
    span, sid = _span()
    hw = torch.randn(3, 7, 32)
    lat = {"m0": bus.write(0, "m0", hw, torch.ones(3, 7, dtype=torch.bool))}
    bus.set_force_gate(1.0)
    out = bus.read(0, "m1", h, lat, span, sid)
    want = cb[0].reshape(-1, 11, 32)[sid[span], 4]
    assert torch.allclose(out[span], want, atol=1e-3, rtol=1e-4) and torch.equal(out[~span], h[~span])
    # positional: a change in the writer's state at position 3 moves only position 3's digit logits
    with torch.no_grad():
        r.digit_head["m0"].weight.normal_()
        r.digit_head["m0"].bias.zero_()
    bus.read(0, "m1", h, lat, span, sid)
    before = r.last_logits["m0"].clone()
    hw2 = hw.clone()
    hw2[:, 3] += 5.0
    bus.read(0, "m1", h, {"m0": bus.write(0, "m0", hw2, torch.ones(3, 7, dtype=torch.bool))}, span, sid)
    after = r.last_logits["m0"]
    changed = (after - before).abs().sum(-1) > 1e-4
    assert changed[:, 3].all() and not changed[:, [0, 1, 2, 4, 5, 6]].any()
    # decode steps (T = 1 with a KV cache) pass through untouched
    h1 = torch.randn(3, 1, 32)
    assert torch.equal(bus.read(0, "m1", h1, lat, torch.zeros(3, 1, dtype=torch.bool),
                                torch.full((3, 1), -1, dtype=torch.long)), h1)


def test_aligned_reader_param_count_is_small():
    bus, _ = _aligned_bus()
    full, _ = _codebook_bus()
    assert bus.param_count(reader="m1") < full.param_count(reader="m1") / 5  # 1.6 M vs 15.8 M at full size
