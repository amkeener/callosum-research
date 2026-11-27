"""Frozen SigLIP image tower for tier 3 (plan-adw-phase3-tier3-vision; research/2026-10-30-tier3-reading.md s3-4).

Pass 1 (`encode_patches`): embeddings -> encoder -> post_layernorm, i.e. `SiglipVisionModel(...).last_hidden_state`,
196 x 768 at 224 px for google/siglip-base-patch16-224 (no CLS; the MAP head is not used). Cached once on dl385.

Pass 2 (`encode_with_prompts`, stage 2's mechanism; only what the step-0 test needs is built): k prompt embeddings
are appended after the patch embeddings (after the position embedding, so they carry none: VPT shallow), the frozen
encoder runs on the concatenated sequence with a 4D additive mask whose prompt-key columns hold `prompt_bias`
(None = closed: finfo.min, written with masked values rather than -1e4 arithmetic so fp16 stays finite), and the
output is read from the patch positions only. Patches never see a closed prompt key, and LayerNorm / MLP are per
token, so pass 2 = pass 1 at step 0 whatever the prompts hold (tests/test_tier3_encoder.py). The generator and the
encoder-side gate that would open the bias are stage 2 and are not built here.

`TinySiglipVision` is a plain-torch stand-in with transformers' attribute names (embeddings / encoder /
post_layernorm; the encoder takes `inputs_embeds` and an additive 4D `attention_mask`), for CPU tests on yoga.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)


def preprocess(img, size: int = 224) -> torch.Tensor:
    """PIL image -> (3, size, size) float32 as SiglipImageProcessor does it: RGB, bicubic resize to size x size,
    rescale 1/255, normalise with mean = std = 0.5 (so pixels land in [-1, 1])."""
    import numpy as np
    from PIL import Image

    x = np.asarray(img.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
    t = torch.from_numpy(x).permute(2, 0, 1)
    mean = torch.tensor(SIGLIP_MEAN).view(3, 1, 1)
    std = torch.tensor(SIGLIP_STD).view(3, 1, 1)
    return (t - mean) / std


def vision_tower(model: nn.Module) -> nn.Module:
    """The module holding embeddings / encoder / post_layernorm: SiglipVisionModel itself in transformers 5.x,
    `.vision_model` in 4.x and in SiglipModel."""
    return getattr(model, "vision_model", model)


def _run_encoder(vt: nn.Module, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    out = vt.encoder(inputs_embeds=x, attention_mask=mask)
    h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return vt.post_layernorm(h)


def encode_patches(model: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
    """Pass 1: (B, 3, H, W) -> (B, N, d) post-LN patch features."""
    vt = vision_tower(model)
    return _run_encoder(vt, vt.embeddings(pixel_values), None)


def prompt_key_mask(batch: int, n_patch: int, k: int, dtype: torch.dtype, device,
                    prompt_bias: torch.Tensor | None = None) -> torch.Tensor:
    """(B, 1, N + k, N + k) additive mask: 0 on patch keys; on the k prompt keys `prompt_bias` (B, k), or finfo.min
    when None (closed). -inf in the bias is written as finfo.min; nothing is added to finfo.min, so fp16 stays finite."""
    t = n_patch + k
    neg = torch.finfo(dtype).min
    m = torch.zeros(batch, 1, t, t, dtype=dtype, device=device)
    if k == 0:
        return m
    if prompt_bias is None:
        m[..., n_patch:] = neg
        return m
    b = prompt_bias.to(device=device, dtype=torch.float32).clamp(min=neg, max=0.0).to(dtype)
    m[..., n_patch:] = b[:, None, None, :]
    return m


def encode_with_prompts(model: nn.Module, pixel_values: torch.Tensor, prompts: torch.Tensor | None,
                        prompt_bias: torch.Tensor | None = None) -> torch.Tensor:
    """Pass 2: patch features with `prompts` (B, k, d) appended at the encoder input behind a key bias (None =
    closed). Returns (B, N, d), the patch positions only; prompts=None (or k = 0) is pass 1."""
    vt = vision_tower(model)
    x = vt.embeddings(pixel_values)
    if prompts is None or prompts.shape[1] == 0:
        return _run_encoder(vt, x, None)
    n = x.shape[1]
    x = torch.cat([x, prompts.to(x.dtype)], 1)
    mask = prompt_key_mask(x.shape[0], n, prompts.shape[1], x.dtype, x.device, prompt_bias)
    return _run_encoder(vt, x, mask)[:, :n]


# ---------------------------------------------------------------- feature sources (cached pass 1, or live)

FEATURES_FILE = "features.npy"
INDEX_FILE = "index.json"


class CachedFeatures:
    """Pass-1 features written by scripts/dl385/_tier3_cache_features.py: `features.npy` (N, n_patch, d) fp16, read
    memory-mapped, and `index.json` {"keys": [...], ...} (row i of the array = keys[i])."""

    def __init__(self, cache_dir: str | Path):
        import json

        import numpy as np
        d = Path(cache_dir)
        self.meta = json.loads((d / INDEX_FILE).read_text())
        if not self.meta.get("complete", False):
            raise RuntimeError(f"{d}: feature cache incomplete (index.json complete = false)")
        self.index = {k: i for i, k in enumerate(self.meta["keys"])}
        self.arr = np.load(d / FEATURES_FILE, mmap_mode="r")

    def get(self, keys: list[str]) -> torch.Tensor:
        import numpy as np
        missing = [k for k in keys if k not in self.index]
        if missing:
            raise KeyError(f"{len(missing)} feature keys not in the cache, e.g. {missing[0]}")
        return torch.from_numpy(np.stack([self.arr[self.index[k]] for k in keys]))


class LiveFeatures:
    """Pass 1 run on the fly: image (+ overlay) -> preprocess -> frozen encoder. `specs` maps key -> {image, overlay}
    (callosum.data.tier3.collect_feature_specs)."""

    def __init__(self, encoder: nn.Module, clevr_root: str | Path, specs: dict[str, dict], device,
                 dtype: torch.dtype = torch.float32, image_px: int = 224):
        self.encoder, self.root, self.specs = encoder, Path(clevr_root), specs
        self.device, self.dtype, self.px = device, dtype, image_px

    def pixels(self, keys: list[str]) -> torch.Tensor:
        from callosum.data.tier3 import load_image
        return torch.stack([preprocess(load_image(self.root, self.specs[k]), self.px) for k in keys])

    @torch.no_grad()
    def get(self, keys: list[str]) -> torch.Tensor:
        pix = self.pixels(keys).to(self.device, self.dtype)
        return encode_patches(self.encoder, pix)


def load_siglip_vision(name: str, dtype: torch.dtype, device) -> nn.Module:
    from transformers import SiglipVisionModel
    m = SiglipVisionModel.from_pretrained(name, dtype=dtype).to(device)
    m.requires_grad_(False)
    return m.eval()


# ---------------------------------------------------------------- tiny stand-in for CPU tests


class _TinyAttention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        b, t, d = x.shape

        def split(z):
            return z.view(b, t, self.h, self.dh).transpose(1, 2)

        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        s = q @ k.transpose(-1, -2) * self.dh ** -0.5
        if mask is not None:
            s = s + mask
        o = s.softmax(-1) @ v
        return self.out_proj(o.transpose(1, 2).reshape(b, t, d))


class _TinyLayer(nn.Module):
    def __init__(self, d: int, heads: int, inter: int):
        super().__init__()
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = _TinyAttention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, inter), nn.GELU(approximate="tanh"), nn.Linear(inter, d))

    def forward(self, x, mask):
        x = x + self.self_attn(self.layer_norm1(x), mask)
        return x + self.mlp(self.layer_norm2(x))


class _TinyEncoder(nn.Module):
    def __init__(self, d, heads, inter, n_layers):
        super().__init__()
        self.layers = nn.ModuleList(_TinyLayer(d, heads, inter) for _ in range(n_layers))

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None = None):
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h, attention_mask)
        return SimpleNamespace(last_hidden_state=h)


class _TinyEmbeddings(nn.Module):
    def __init__(self, image_size, patch_size, d):
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, d, patch_size, stride=patch_size)
        self.num_patches = (image_size // patch_size) ** 2
        self.position_embedding = nn.Embedding(self.num_patches, d)

    def forward(self, pixel_values):
        x = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        return x + self.position_embedding.weight[None]


class TinySiglipVision(nn.Module):
    """A random SigLIP-shaped vision tower (pre-LN blocks, tanh-GELU MLP, post-LN, no CLS) for CPU tests."""

    def __init__(self, image_size: int = 32, patch_size: int = 8, hidden_size: int = 32, n_layers: int = 2,
                 n_heads: int = 4, intermediate_size: int = 64):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, image_size=image_size, patch_size=patch_size)
        self.embeddings = _TinyEmbeddings(image_size, patch_size, hidden_size)
        self.encoder = _TinyEncoder(hidden_size, n_heads, intermediate_size, n_layers)
        self.post_layernorm = nn.LayerNorm(hidden_size)

    def forward(self, pixel_values: torch.Tensor):
        return SimpleNamespace(last_hidden_state=_run_encoder(self, self.embeddings(pixel_values), None))
