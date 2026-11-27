"""Tier 2 step probe plumbing (scripts/dl385/_tier2_step_probe.py) on a tiny random Qwen3 (needs transformers and
the cached Qwen3 tokenizer; skipped otherwise): prefixes end at the A-hop phrase, batched left-padded steps equal
unpadded forwards, the constrained vocabulary holds, and the whole-name check reads eos correctly."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/dl385"))

from _tier2_step_probe import name_right, phrase_prefixes, step_states, targets  # noqa: E402

from callosum.train.data import prompt_text  # noqa: E402

TOK = "Qwen/Qwen3-0.6B"


def _row(q: str, phrase: str, bridge: str) -> dict:
    s = q.index(phrase)
    return {"id": q, "question": q, "answer": "x", "span": [s, s + len(phrase)], "bridge": bridge,
            "subject": phrase.split("'s")[0]}


ROWS = [_row("Who founded Varo Keltin's employer?", "Varo Keltin's employer", "Orvex Group"),
        _row("Where is Ba Feil's birthplace headquartered?", "Ba Feil's birthplace", "Laegrir"),
        _row("Name the mayor of Plom Zias's home city.", "Plom Zias's home city", "Kem")]


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   max_position_embeddings=256, tie_word_embeddings=False)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def test_prefixes_end_at_the_phrase(tok):
    ps = phrase_prefixes(tok, ROWS)
    for p, r in zip(ps, ROWS):
        full = tok(prompt_text(r), add_special_tokens=False)["input_ids"]
        assert full[: len(p.ids)] == p.ids
        assert tok.decode(p.ids).endswith(r["question"][r["span"][0]:r["span"][1]])
        assert tok.decode(p.target[:-1]) == " " + r["bridge"] and p.target[-1] == tok.eos_token_id
    t = targets(ps, 4, tok.eos_token_id)
    assert t.shape == (3, 4) and (t[2, len(ps[2].target) - 1:] == tok.eos_token_id).all()


@pytest.mark.parametrize("constrained", [True, False])
def test_batched_steps_equal_unpadded_forwards(tok, model, constrained):
    ps = phrase_prefixes(tok, ROWS)
    vocab = torch.tensor(sorted({x for p in ps for x in p.target})) if constrained else None
    feats, emitted = step_states(model, ps, [1, 3], 3, vocab, tok.pad_token_id, batch=2, device="cpu")
    assert emitted.shape == (3, 3)
    if constrained:
        assert torch.isin(emitted, vocab).all()
    with torch.no_grad():
        for n, p in enumerate(ps):
            seq = list(p.ids)
            for t in range(3):
                out = model(input_ids=torch.tensor([seq]), output_hidden_states=True)
                for L in (1, 3):
                    torch.testing.assert_close(feats[(L, t)][n], out.hidden_states[L][0, -1], atol=1e-4, rtol=1e-4)
                seq.append(int(emitted[n, t]))


def test_name_right(tok):
    ps = phrase_prefixes(tok, ROWS[2:])
    eos = tok.eos_token_id
    name = ps[0].target[:-1]
    pad = [eos] * 4
    assert name_right(torch.tensor([(name + pad)[:4]]), ps, eos).item()
    assert not name_right(torch.tensor([(name + [name[0]] + pad)[:4]]), ps, eos).item()
