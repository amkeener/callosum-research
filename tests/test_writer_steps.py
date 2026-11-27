"""Phase 1b: writer token steps in the bridge (plan-adw-phase1b-writer-steps steps 7-9).
`step_index` is pure data code; the model tests use tiny random Qwen3 models (needs transformers)."""
from __future__ import annotations

import random

import pytest
import torch

from callosum.train.data import Encoded, collate_prompt, collate_train, step_index


def _two_key_item(ident="r0"):
    # prompt of 9 tokens: key 0 at positions 1-3 (offsets 3, 2, 1), key 1 at positions 5-6 (offsets 2, 1)
    slots = [-1, 3, 2, 1, -1, 11 + 2, 11 + 1, -1, -1]
    span = [c >= 0 for c in slots]
    return Encoded(ident, list(range(10, 19)), [7, 1], span, slots=slots, key_ends=[3, 6])


def test_step_index_formula_and_collates():
    e = _two_key_item()
    n_w = 9
    si1 = step_index([e], 9, False, n_w, 1)[0].tolist()
    # offset 1 (units) -> the state after step 1; offset 2 (tens) -> the key's last token (its own decision)
    assert si1 == [-1, -1, 3, n_w + 0, -1, 6, n_w + 1, -1, -1]
    si2 = step_index([e], 9, False, n_w, 2)[0].tolist()
    # two steps: offset 1 -> step 2, offset 2 -> step 1, offset 3 -> the key's last token
    assert si2 == [-1, 3, n_w + 0, n_w + 1, -1, n_w + 2, n_w + 3, -1, -1]
    assert step_index([e], 9, False, n_w, 0).eq(-1).all()
    # train collate: right-padded, writer width = prompt width; step_index lives on the reader
    b = collate_train([e, _two_key_item("r1")], pad=0, writer_steps=2)
    assert b["writer"]["key_ends"].tolist() == [[3, 6], [3, 6]]
    assert b["reader"]["step_index"][:, :9].tolist() == [si2, si2]
    assert b["reader"]["step_index"][:, 9:].eq(-1).all()
    # prompt collate: left padding shifts both by the pad count
    short = Encoded("s", list(range(10, 15)), [7, 1], [False, True, True, False, False],
                    slots=[-1, 2, 1, -1, -1], key_ends=[2])
    p = collate_prompt([e, short], pad=0, writer_steps=1)
    assert p["writer"]["key_ends"].tolist() == [[3, 6], [4 + 2, -1]]
    assert p["reader"]["step_index"][1].tolist() == [-1] * 4 + [-1, 4 + 2, 9 + 0, -1, -1]
    # without steps the batches are exactly as before
    assert "key_ends" not in collate_train([e], 0)["writer"] and "step_index" not in collate_prompt([e], 0)["reader"]


from callosum.bridge.bus import N_DIGITS, N_SLOT_IDS, Bus, BusConfig  # noqa: E402
from callosum.bridge.composed import ComposedModel, derange_writer  # noqa: E402
from callosum.models.specialists import freeze, relative_taps  # noqa: E402

V, D, L = 96, 64, 4


def _tiny(seed):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=V, hidden_size=D, intermediate_size=128,
                                   num_hidden_layers=L, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
                                   tie_word_embeddings=True)
    return freeze(transformers.Qwen3ForCausalLM(cfg))


def _step_cm(steps=2, step_ids=(3, 4, 5, 6)):
    a, b = _tiny(1), _tiny(2)
    taps = relative_taps(L, [0.25, 0.5, 0.75])
    torch.manual_seed(3)
    bus = Bus(BusConfig(d_models=[D, D], n_slots=3, k=1, d_bus=16, n_heads=2, mode="wide", write="codebook",
                        corr_cap=0.0, read="aligned", names=["a", "b"]))
    bus.set_codebook("b", torch.randn(3, N_SLOT_IDS * N_DIGITS, D) * 3 + 1.0)
    return ComposedModel({"a": a, "b": b}, {"a": taps, "b": taps}, bus, writer_steps=steps, step_token_ids=step_ids)


def _batch(seed, b=3, t=9, steps=2):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, V, (b, t), generator=g)
    mask = torch.ones_like(ids)
    mask[0, :3] = 0  # left padding on row 0
    items = [_two_key_item(f"r{i}") for i in range(b)]
    r = {"input_ids": ids, "attention_mask": mask}
    span = torch.zeros(b, t, dtype=torch.bool)
    sid = torch.full((b, t), -1, dtype=torch.long)
    for i, e in enumerate(items):
        span[i] = torch.tensor(e.span)
        sid[i] = torch.tensor(e.slots)
    key_ends = torch.tensor([[3, 6]] * b)
    key_ends[1, 1] = -1  # row 1 has one key only
    si = step_index(items, t, False, t, steps)
    si[1, 5:7] = -1
    return {**r, "write_mask": span, "slot_ids": sid, "step_index": si}, {**r, "key_ends": key_ends}


def test_g0_identity_with_steps_and_generate():
    cm = _step_cm()
    r, w = _batch(0)
    alone = cm.specialists["b"](input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits
    assert torch.equal(cm("b", r, {"a": w}), alone)
    gen_alone = cm.specialists["b"].generate(input_ids=r["input_ids"], attention_mask=r["attention_mask"],
                                             max_new_tokens=4, do_sample=False)
    assert torch.equal(cm.generate("b", r, {"a": w}, max_new_tokens=4), gen_alone)


def test_step_states_extend_the_writer_sequence_and_are_masked_per_key():
    cm = _step_cm(steps=2)
    _, w = _batch(0)
    bus = cm.write_all({"a": w})
    lat, lmask = bus[0]["a"]
    assert lat.shape[1] == 9 + 2 * 2 and lmask.shape[1] == 9 + 4
    assert lmask[:, 9:].tolist() == [[True] * 4, [True, True, False, False], [True] * 4]
    # the step token is in the allowed vocabulary: the second key's prefix of row 0 ends at position 6
    logits = cm.specialists["a"](input_ids=w["input_ids"], attention_mask=w["attention_mask"]).logits
    states, valid = cm._step_states(cm.specialists["a"], "a", w, logits)
    # the fed token of step 1 is the writer's constrained decision at the key's last token
    allowed = cm.step_token_ids
    want = allowed[logits[torch.arange(3), w["key_ends"][:, 0]][:, allowed].argmax(-1)]
    assert torch.equal(cm.last_step_tokens[:, 0], want)
    assert len(states) == 3 and states[0].shape == (3, 4, D) and valid.equal(lmask[:, 9:])
    # steps 0 -> no extension, bit-identical to the plain prompt write
    cm0 = _step_cm(steps=0)
    lat0, _ = cm0.write_all({"a": w})[0]["a"]
    assert lat0.shape[1] == 9 and torch.equal(lat0, cm0.write_all({"a": {k: v for k, v in w.items() if k != "key_ends"}})[0]["a"][0])


def test_reader_reads_the_step_state_through_step_index():
    cm = _step_cm(steps=1)
    r, w = _batch(0, steps=1)
    rd = cm.bus.readers[0]["b"]
    with torch.no_grad():
        rd.digit_head["a"].weight.normal_()
    cm("b", r, {"a": w})
    before = rd.last_logits["a"].clone()
    # change the writer's key-1 prefix (position 5 of row 2): the step-1 state of key 1 and the key-end
    # state (position 6, which attends to 5) move, so offset 1 (position 6, reads the step) and offset 2
    # (position 5, reads the key end) change; nothing before the key, and no other row, does
    w2 = {k: v.clone() for k, v in w.items()}
    w2["input_ids"][2, 5] = (w2["input_ids"][2, 5] + 11) % V
    cm("b", r, {"a": w2})
    after = rd.last_logits["a"]
    changed = (after - before).abs().sum(-1) > 1e-5
    assert changed[2, 6] and changed[2, 5] and not changed[2, :5].any() and not changed[[0, 1]].any()


def _cont_cm(steps=1):
    a, b = _tiny(1), _tiny(2)
    taps = relative_taps(L, [0.25, 0.5, 0.75])
    torch.manual_seed(3)
    bus = Bus(BusConfig(d_models=[D, D], n_slots=3, k=1, d_bus=16, n_heads=2, mode="wide", write="codebook",
                        corr_cap=0.0, read="aligned", names=["a", "b"], step_mode="continuous"))
    bus.set_codebook("b", torch.randn(3, N_SLOT_IDS * N_DIGITS, D) * 3 + 1.0)
    return ComposedModel({"a": a, "b": b}, {"a": taps, "b": taps}, bus, writer_steps=steps)


def test_continuous_steps_identity_adapter_grad_and_param_count():
    """Plan step 13 (b): continuous (Coconut-style) steps. Step 0 reproduces B (gate zero-init); the adapter is
    identity-initialised, counted in the reader's loss path, and receives gradient through the reader's loss;
    the step layout (K x T columns, masked per key) matches the token path; no token is recorded."""
    cm = _cont_cm(steps=2)
    r, w = _batch(0)
    alone = cm.specialists["b"](input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits
    assert torch.equal(cm("b", r, {"a": w}), alone)
    ad = cm.bus.step_adapter["a"]
    assert torch.equal(ad.weight, torch.eye(D)) and cm.bus.param_count(reader="b") >= D * D + D
    bus = cm.write_all({"a": w})
    lat, lmask = bus[0]["a"]
    assert lat.shape[1] == 9 + 4 and lmask[:, 9:].tolist() == [[True] * 4, [True, True, False, False], [True] * 4]
    assert cm.last_step_tokens.eq(-1).all()
    # the thought is fed at the embedding scale (LatentMAS norm rescale), not at the post-norm state's
    emb_norm = cm.specialists["a"].get_input_embeddings().weight.float().norm(dim=1).mean().item()
    assert abs(cm.last_step_feed_norm - emb_norm) < 1e-3 * max(1.0, emb_norm)
    # gradient reaches the adapter through the reader: open the gate a little and backprop a scalar of the logits
    for rd in cm.bus.readers:
        rd["b"].gates["a"].bias.data.fill_(0.5)
    logits = cm("b", r, {"a": w})
    logits.float().pow(2).mean().backward()
    assert ad.weight.grad is not None and ad.weight.grad.abs().sum() > 0
    # the frozen writer got no gradient
    assert all(p.grad is None for p in cm.specialists["a"].parameters())
    # with the gate closed, generate equals B alone
    for rd in cm.bus.readers:
        rd["b"].gates["a"].bias.data.zero_()
    gen_alone = cm.specialists["b"].generate(input_ids=r["input_ids"], attention_mask=r["attention_mask"],
                                             max_new_tokens=3, do_sample=False)
    assert torch.equal(cm.generate("b", r, {"a": w}, max_new_tokens=3), gen_alone)


@pytest.mark.parametrize("steps", [1, 3])
def test_cached_continuous_steps_match_reference(steps):
    """The KV-cached continuous steps (2026-10-29) equal the reference path that re-runs each prefix: same step
    states and mask (left and right padding, a row lacking its second key), the same adapter gradient through the
    reader's loss, and the prompt cache restored after every key."""
    cm = _cont_cm(steps=steps)
    r, w = _batch(0, steps=steps)
    w = dict(w)
    m = w["attention_mask"].clone()
    m[2, -2:] = 0
    w["attention_mask"] = m
    with torch.no_grad():  # move the adapter off the identity so a mismatch in the fed state shows
        cm.bus.step_adapter["a"].weight.add_(0.05 * torch.randn(D, D, generator=torch.Generator().manual_seed(5)))
    for rd in cm.bus.readers:
        rd["b"].gates["a"].bias.data.fill_(0.5)
    res = {}
    for cached in (False, True):
        cm.step_kv_cache = cached
        cm.bus.step_adapter["a"].weight.grad = None
        lat, lmask = cm.write_all({"a": w})[0]["a"]
        logits = cm("b", r, {"a": w})
        logits.float().pow(2).mean().backward()
        res[cached] = (lat.detach(), lmask, logits.detach(), cm.bus.step_adapter["a"].weight.grad.clone())
    (lr_, mr, gr, dr), (lc, mc, gc, dc) = res[False], res[True]
    assert torch.equal(mr, mc)
    assert torch.allclose(lc, lr_, atol=1e-4, rtol=1e-4) and torch.allclose(gc, gr, atol=1e-4, rtol=1e-4)
    assert torch.allclose(dc, dr, atol=1e-5, rtol=1e-3) and dc.abs().sum() > 0


@pytest.mark.parametrize("steps,step_ids", [(1, (3, 4, 5, 6)), (3, (3, 4, 5, 6)), (3, None)])
def test_cached_token_steps_match_reference(steps, step_ids):
    """The KV-cached token steps (2026-10-28) equal the reference path that re-runs each prefix: same fed
    tokens, same step states (fp32 tolerance), same validity mask; with left padding (row 0), right padding
    (row 2) and a row lacking its second key (row 1); the prompt cache is restored after every key."""
    cm = _step_cm(steps=steps, step_ids=step_ids)
    _, w = _batch(0, steps=steps)
    w = dict(w)
    m = w["attention_mask"].clone()
    m[2, -2:] = 0  # right padding on row 2 (training collate)
    w["attention_mask"] = m
    a = cm.specialists["a"]
    cm.step_kv_cache = False
    logits = a(input_ids=w["input_ids"], attention_mask=m).logits
    ref, ref_valid = cm._step_states(a, "a", w, logits)
    ref_tok = cm.last_step_tokens.clone()
    o = a(input_ids=w["input_ids"], attention_mask=m, use_cache=True)
    got, got_valid = cm._step_states(a, "a", w, o.logits, None, o.past_key_values)
    assert torch.equal(got_valid, ref_valid)
    assert torch.equal(cm.last_step_tokens[ref_valid], ref_tok[ref_valid])
    for x, y in zip(got, ref):
        assert torch.allclose(x[ref_valid], y[ref_valid], atol=1e-4, rtol=1e-4)
    assert o.past_key_values.get_seq_length() == w["input_ids"].shape[1]
    # through write_all: the bus latents agree too
    cm.step_kv_cache = True
    lat_c, mask_c = cm.write_all({"a": w})[0]["a"]
    cm.step_kv_cache = False
    lat_r, mask_r = cm.write_all({"a": w})[0]["a"]
    assert torch.equal(mask_c, mask_r) and torch.allclose(lat_c, lat_r, atol=1e-4, rtol=1e-4)


def test_derange_moves_key_ends_with_the_prompt():
    _, w = _batch(0)
    w2, counter = derange_writer(w, random.Random(0))
    assert counter == {"replaced": 3, "total": 3}
    perm = [next(j for j in range(3) if torch.equal(w2["input_ids"][i], w["input_ids"][j])) for i in range(3)]
    assert torch.equal(w2["key_ends"], w["key_ends"][perm])
