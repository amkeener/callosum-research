"""Writer token steps in the phase-2 probes (scripts/dl385/_a_step_probe.py, _tf_step_pipeline.py) on a tiny
random Qwen3 (needs transformers and the cached Qwen3 tokenizer; skipped otherwise): prefixes are cut from
the full prompt's tokens, the left-padded batched step loop equals one-at-a-time unpadded forwards, and
digit-constrained steps feed digits."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/dl385"))

from _a_step_probe import digit_ids, greedy_digits, key_prefixes, step_states  # noqa: E402
from _tf_step_pipeline import c6_step_rows, decoded_values  # noqa: E402

from callosum.train.data import KEY, prompt_text  # noqa: E402

TOK = "Qwen/Qwen3-0.6B"
ROWS = [{"id": "r0", "question": "What is K0017 + K0042?", "answer": "0"},
        {"id": "r1", "question": "Compute: K0003 - (K0017 * K1999)", "answer": "0"},
        {"id": "r2", "question": "K0042", "answer": "0", "inline": True}]
VALUES = {"K0017": 42, "K0042": 7, "K0003": 90, "K1999": 15}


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


def test_prefixes_end_at_each_key(tok):
    ps = key_prefixes(tok, ROWS, VALUES)
    assert [(p.row, p.ki, p.key, p.value) for p in ps] == [
        (0, 0, "K0017", 42), (0, 1, "K0042", 7), (1, 0, "K0003", 90), (1, 1, "K0017", 42),
        (1, 2, "K1999", 15), (2, 0, "K0042", 7)]
    for p in ps:
        full = tok(prompt_text(ROWS[p.row]), add_special_tokens=False)["input_ids"]
        assert full[: len(p.ids)] == p.ids
        assert tok.decode(p.ids).endswith(p.key)


@pytest.mark.parametrize("vocab", ["digits", "free"])
def test_batched_steps_equal_unpadded_forwards(tok, model, vocab):
    ps = key_prefixes(tok, ROWS, VALUES)
    dig = digit_ids(tok)
    so = step_states(model, ps, [1, 3], 2, vocab, dig, tok.pad_token_id, batch=4, device="cpu")
    assert so.free.shape == (len(ps), 3) and so.fed.shape == (len(ps), 2)
    if vocab == "digits":
        assert torch.isin(so.fed, dig).all()
    else:
        assert torch.equal(so.fed, so.free[:, :2])
    with torch.no_grad():
        for n, p in enumerate(ps):
            seq = list(p.ids)
            for t in range(3):
                out = model(input_ids=torch.tensor([seq]), output_hidden_states=True)
                for L in (1, 3):
                    torch.testing.assert_close(so.feats[(L, t)][n], out.hidden_states[L][0, -1], atol=1e-4, rtol=1e-4)
                assert int(out.logits[0, -1].argmax()) == int(so.free[n, t])
                if t < 2:
                    seq.append(int(so.fed[n, t]))


def test_greedy_digits_and_decoded_values(tok):
    dig = digit_ids(tok).tolist()
    assert greedy_digits([dig[4], dig[2], 0], dig) == "42"
    assert greedy_digits([dig[7], 0, dig[1]], dig) == "7"
    assert greedy_digits([0, dig[1]], dig) == ""
    ps = key_prefixes(tok, ROWS, VALUES)
    tens = torch.tensor([4, 0, 9, 4, 1, 0])
    units = torch.tensor([2, 7, 0, 2, 5, 7])
    dv = decoded_values(ps, tens, units)
    assert dv[(1, 2)] == 15 and dv[(0, 1)] == 7 and len(dv) == len(ps)


def test_c6_step_substitutes_per_occurrence(tok):
    ps = key_prefixes(tok, ROWS, VALUES)
    texts = {(p.row, p.ki): s for p, s in zip(ps, ["42", "7", "", "41", "15", "7"])}
    out, empty = c6_step_rows(ROWS, texts)
    assert out[0]["question"] == "What is 42 + 7?"
    assert out[1]["question"] == "Compute: 0 - (41 * 15)"  # empty run -> "0" (as c6s); per occurrence
    assert empty == 1 and not KEY.search(out[2]["question"])
