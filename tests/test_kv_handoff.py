"""(c) LatentMAS KV handoff: the plumbing is lossless for a model reading its own cache (Theorem 3.3)."""
from __future__ import annotations

import pytest
import torch

from callosum.eval.kv_handoff import crop_last, handoff_generate, realign, realign_matrix, writer_cache

V, D, L = 96, 64, 4


def _tiny(seed):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=V, hidden_size=D, intermediate_size=128, num_hidden_layers=L,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                   max_position_embeddings=64, tie_word_embeddings=True)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def test_self_handoff_is_lossless_and_latent_steps_extend_the_cache():
    m = _tiny(1)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1, V, (2, 7), generator=g)
    mask = torch.ones_like(ids)
    mask[0, :2] = 0  # left padding on row 0
    w_a, tn = realign_matrix(m)
    # tied embeddings: W_a ~= I (up to the 1e-5 ridge), the realigned vector has the mean embedding norm
    assert torch.allclose(w_a, torch.eye(D), atol=2e-2)  # tiny 96 x 64 W: ~0.999 I; the 151936 x 1024 Qwen3 W is closer
    h = torch.randn(2, D) * 5
    assert torch.allclose(realign(h, w_a, tn).norm(dim=-1), tn.expand(2), atol=1e-3)
    # m latent steps add m positions to every layer
    cache, cmask = writer_cache(m, ids, mask, 2, w_a, tn)
    assert cache.get_seq_length() == 9 and cmask.shape[1] == 9
    assert crop_last(cache, 2).get_seq_length() == 2
    # lossless self-check: B generating after its own prompt cache (m = 0) == B generating from the text
    with torch.no_grad():
        alone = m.generate(input_ids=ids, attention_mask=mask, max_new_tokens=3, do_sample=False, pad_token_id=0)
    gen = handoff_generate(m, m, ids, mask, 0, "all", w_a, tn, pad_id=0, max_new_tokens=3)
    assert torch.equal(gen, alone[:, ids.shape[1]:])
