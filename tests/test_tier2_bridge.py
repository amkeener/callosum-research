"""Tier 2 bridge pieces that need no model (2026-10-29): the grouped codebook lookup equals the tier 1 gather,
and the dynamic step alignment maps each span offset to the state that decided that name token."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from callosum.bridge.bus import grouped_lookup
from callosum.bridge.composed import ComposedModel


def test_grouped_lookup_equals_gather():
    torch.manual_seed(0)
    B, T, S, V, d = 3, 7, 4, 9, 5
    wts = torch.rand(B, T, V).softmax(-1)
    cb = torch.randn(S, V, d)
    slot_ids = torch.randint(-1, S, (B, T))
    got = grouped_lookup(wts, cb, slot_ids)
    ref = torch.einsum("btk,btkd->btd", wts, cb[slot_ids.clamp_min(0)])
    on = slot_ids >= 0
    torch.testing.assert_close(got[on], ref[on])
    assert (got[~on] == 0).all()


def test_dynamic_step_index():
    eos, T, n_writer = 99, 4, 10
    # row 0: A emits 2 name tokens then eos; row 1: 4 tokens, no eos; row 2: eos first (nothing)
    toks = torch.tensor([[5, 6, eos, 7], [5, 6, 7, 8], [eos, 1, 2, 3]])
    stub = SimpleNamespace(writer_steps=T, last_step_tokens=toks, step_stop_id=eos)
    # reader span = positions 2..7 (offsets 6..1 from the end), key end at writer position 7
    slot_ids = torch.full((3, 10), -1)
    slot_ids[:, 2:8] = torch.tensor([6, 5, 4, 3, 2, 1])
    key_ends = torch.full((3, 1), 7)
    idx = ComposedModel._dynamic_step_index(stub, slot_ids, key_ends, n_writer)
    # row 0, L = 2: offset 2 (pos 6) = token 1 -> key end 7; offset 1 (pos 7) = token 2 -> step col 0 = n_writer
    assert idx[0].tolist() == [-1, -1, -1, -1, -1, -1, 7, 10, -1, -1]
    # row 1, L = 4: offsets 4..1 (pos 4..7) = tokens 1..4 -> key end, cols 0, 1, 2
    assert idx[1].tolist() == [-1, -1, -1, -1, 7, 10, 11, 12, -1, -1]
    assert (idx[2] == -1).all()


def test_signed_gate_identity_and_suppression():
    from callosum.bridge.bus import BusConfig, Reader
    cfg = BusConfig(d_models=[8, 8], n_slots=1, k=1, d_bus=4, n_heads=1, mode="wide", write="codebook",
                    corr_cap=0.0, read="aligned", gate="signed", n_slot_ids=3, n_classes=5)
    rd = Reader(8, cfg, ["a"])
    torch.manual_seed(0)
    rd.codebook.copy_(torch.randn(3, 5, 8))
    rd.codebook_set.fill_(True)
    B, T = 2, 4
    h = torch.randn(B, T, 8)
    bus = {"a": (torch.randn(B, T, 4), torch.ones(B, T, dtype=torch.bool))}
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, 1:3] = True
    sid = torch.where(mask, torch.tensor(1), torch.tensor(-1))
    with torch.no_grad():
        torch.testing.assert_close(rd(h, bus, mask, sid), h)  # zero-init: identity
        rd.force_gate = -1.0
        out = rd(h, bus, mask, sid)
        c = rd.last_write["a"]
        c_h = rd.std.mu + rd.std.sd * c
        torch.testing.assert_close(out[mask], (h - (c_h - h))[mask])  # g = -1: h - (c - h)
        torch.testing.assert_close(out[~mask], h[~mask])


def test_confabulation_summary_and_auc():
    from callosum.eval.confabulation import auc, score_items, summarise
    assert auc([3.0, 2.0], [1.0]) == 1.0 and auc([1.0], [1.0]) == 0.5 and auc([], [1.0]) is None
    rows = [{"id": str(i), "answer": "Bem", "owner": "a" if i < 2 else "b"} for i in range(4)]
    preds = {"0": " Bem", "1": " Kou", "2": "", "3": " Zan"}
    scores = {"0": (5.0, 0.9), "1": (6.0, 0.95), "2": (0.1, 0.2), "3": (1.0, 0.4)}
    items = score_items(rows, preds, scores)
    assert [i["correct"] for i in items] == [True, False, False, False]
    assert [i["answered"] for i in items] == [True, True, False, True]
    s = summarise(items, ref_median=4.0)
    assert s["accuracy"] == 0.25 and s["answered"] == 0.75 and s["margin_auc"] == 0.5
    assert s["confab_rate"] == 0.25  # item 1: wrong, margin 6 >= 4


def test_writer_token_targets():
    eos, T = 99, 4
    toks = torch.tensor([[5, 6, eos, 7], [5, 6, 7, 8]])
    stub = SimpleNamespace(writer_steps=T, last_step_tokens=toks, step_stop_id=eos,
                           writer_token_classes={5: 0, 6: 1, 7: 2, 8: 3})
    slot_ids = torch.full((2, 8), -1)
    slot_ids[:, 2:7] = torch.tensor([5, 4, 3, 2, 1])
    key_ends = torch.full((2, 1), 6)
    idx = ComposedModel._dynamic_step_index(stub, slot_ids, key_ends, 8)
    td = ComposedModel._writer_token_targets(stub, slot_ids, idx)
    # row 0: L = 2 -> offsets 2, 1 carry tokens 5, 6 (classes 0, 1); offsets 5..3 leading (4)
    assert td[0].tolist() == [-1, -1, 4, 4, 4, 0, 1, -1]
    # row 1: L = 4 -> offsets 4..1 carry 5, 6, 7, 8; offset 5 leading
    assert td[1].tolist() == [-1, -1, 4, 0, 1, 2, 3, -1]
