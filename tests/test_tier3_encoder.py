"""Tier 3 encoder side (plan-adw-phase3-tier3-vision step 7, written first): pass 2 = pass 1 at step 0.

A zero prompt embedding is not inert in SigLIP (it passes the pre-LN, becomes a key every patch attends to), so the
prompts appended after the 196 patch embeddings enter through an attention-logit bias on their keys that starts
closed (masked), and outputs are read from the patch positions only. These tests use a tiny random SigLIP-shaped
tower in plain torch (`TinySiglipVision`; transformers is absent on yoga); the same checks on transformers'
`SiglipVisionModel` are importorskip'd and run where transformers exists (dl385).
"""
from __future__ import annotations

import pytest
import torch

from callosum.models.encoders import (TinySiglipVision, encode_patches, encode_with_prompts, prompt_key_mask,
                                      vision_tower)


def _tower(seed: int = 0) -> TinySiglipVision:
    torch.manual_seed(seed)
    return TinySiglipVision(image_size=32, patch_size=8, hidden_size=32, n_layers=2, n_heads=4,
                            intermediate_size=64).eval()


def _pix(b: int = 3, size: int = 32, seed: int = 1) -> torch.Tensor:
    return torch.randn(b, 3, size, size, generator=torch.Generator().manual_seed(seed))


def test_pass2_equals_pass1_with_closed_prompt_bias():
    vt = _tower()
    pix = _pix()
    with torch.no_grad():
        p1 = encode_patches(vt, pix)
        assert p1.shape == (3, 16, 32)
        for prompts in (torch.zeros(3, 4, 32), 10 * torch.randn(3, 4, 32)):  # whatever the generator writes
            p2 = encode_with_prompts(vt, pix, prompts)  # bias None = closed
            assert p2.shape == p1.shape
            torch.testing.assert_close(p2, p1, rtol=0, atol=1e-6)


def test_open_prompts_change_the_patches():
    """The reason for the bias: an open zero prompt is not the identity."""
    vt = _tower()
    pix = _pix()
    with torch.no_grad():
        p1 = encode_patches(vt, pix)
        p2 = encode_with_prompts(vt, pix, torch.zeros(3, 4, 32), prompt_bias=torch.zeros(3, 4))
    assert (p2 - p1).abs().max() > 1e-4


def test_minus_inf_bias_is_closed_and_mask_layout():
    vt = _tower()
    pix = _pix()
    prompts = torch.randn(3, 2, 32)
    with torch.no_grad():
        closed = encode_with_prompts(vt, pix, prompts)
        neg_inf = encode_with_prompts(vt, pix, prompts, prompt_bias=torch.full((3, 2), float("-inf")))
    torch.testing.assert_close(neg_inf, closed, rtol=0, atol=0)
    m = prompt_key_mask(2, 5, 3, torch.float16, "cpu")
    assert m.shape == (2, 1, 8, 8) and m.dtype == torch.float16
    assert (m[..., :5] == 0).all() and (m[..., 5:] == torch.finfo(torch.float16).min).all()
    assert torch.isfinite(m).all()  # fp16-safe: no -inf arithmetic in the mask
    b = torch.tensor([[0.0, -1.0, float("-inf")]] * 2)
    m = prompt_key_mask(2, 5, 3, torch.float32, "cpu", b)
    assert m[0, 0, 0, 5:].tolist() == [0.0, -1.0, torch.finfo(torch.float32).min]


def test_no_prompts_is_pass1():
    vt = _tower()
    pix = _pix()
    with torch.no_grad():
        torch.testing.assert_close(encode_with_prompts(vt, pix, None), encode_patches(vt, pix), rtol=0, atol=0)
        torch.testing.assert_close(encode_patches(vt, pix), vt(pix).last_hidden_state, rtol=0, atol=0)


def test_preprocess_matches_siglip_normalisation():
    Image = pytest.importorskip("PIL.Image")  # not in the dl385 venv yet (requirements.txt lists it)

    from callosum.models.encoders import preprocess
    img = Image.new("RGB", (48, 32), (255, 0, 128))
    x = preprocess(img, 16)
    assert x.shape == (3, 16, 16)
    torch.testing.assert_close(x[:, 8, 8], torch.tensor([1.0, -1.0, 128 / 255 * 2 - 1]), rtol=0, atol=1e-6)


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_hf_siglip_pass2_equals_pass1(attn):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                          num_attention_heads=4, image_size=32, patch_size=8)
    cfg._attn_implementation = attn
    model = transformers.SiglipVisionModel(cfg).eval()
    pix = _pix()
    with torch.no_grad():
        p1 = encode_patches(model, pix)
        torch.testing.assert_close(p1, model(pixel_values=pix).last_hidden_state, rtol=0, atol=1e-6)
        p2 = encode_with_prompts(model, pix, 5 * torch.randn(3, 4, 32))
        torch.testing.assert_close(p2, p1, rtol=0, atol=1e-5)
        opened = encode_with_prompts(model, pix, torch.zeros(3, 4, 32), prompt_bias=torch.zeros(3, 4))
    assert (opened - p1).abs().max() > 1e-4
    assert vision_tower(model) is getattr(model, "vision_model", model)  # flat in transformers 5.x
