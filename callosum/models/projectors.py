"""Image-feature projectors into the hub's input embeddings (tier 3 stage 1; research/2026-10-30-tier3-reading.md s2).

- `LlavaProjector` (C8-LLaVA, and C3's content path): LLaVA-1.5's `mlp2x_gelu`, Linear(d_in, H) -> GELU ->
  Linear(H, H) on every patch token (196 slots). H = the hub's hidden size (1024 for Qwen3-0.6B): 1,837,056 params.
- `QFormerProjector` (C8-BLIP2): a randomly initialised Q-Former, width 768, 32 learned queries, 6 blocks of
  self-attention + FFN with cross-attention to the image features in every other block (blocks 0, 2, 4: BLIP-2's
  cross_attention_freq 2), a final LayerNorm and Linear(768, H). ~50.4M params. Stated deviations from BLIP-2: random
  init instead of BERT-base, 6 layers instead of 12, pre-LN blocks (stabler from scratch) instead of BERT's post-LN,
  trained on the LM loss directly (no ITC / ITM / ITG stage).
"""
from __future__ import annotations

import torch
from torch import nn


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class LlavaProjector(nn.Module):
    def __init__(self, d_in: int, d_hub: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hub)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_hub, d_hub)

    def n_slots(self, n_in: int) -> int:
        return n_in

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """(B, N, d_in) -> (B, N, d_hub)."""
        return self.fc2(self.act(self.fc1(feats)))


class _QFormerBlock(nn.Module):
    def __init__(self, width: int, n_heads: int, d_in: int, cross: bool, ffn_mult: int = 4):
        super().__init__()
        self.ln_self = nn.LayerNorm(width)
        self.self_attn = nn.MultiheadAttention(width, n_heads, batch_first=True)
        self.cross = cross
        if cross:
            self.ln_cross = nn.LayerNorm(width)
            self.cross_attn = nn.MultiheadAttention(width, n_heads, kdim=d_in, vdim=d_in, batch_first=True)
        self.ln_ffn = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, ffn_mult * width), nn.GELU(), nn.Linear(ffn_mult * width, width))

    def forward(self, q: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        x = self.ln_self(q)
        q = q + self.self_attn(x, x, x, need_weights=False)[0]
        if self.cross:
            q = q + self.cross_attn(self.ln_cross(q), feats, feats, need_weights=False)[0]
        return q + self.ffn(self.ln_ffn(q))


class QFormerProjector(nn.Module):
    def __init__(self, d_in: int, d_hub: int, width: int = 768, n_layers: int = 6, n_queries: int = 32,
                 n_heads: int = 12, cross_every: int = 2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_queries, width) * 0.02)
        self.blocks = nn.ModuleList(_QFormerBlock(width, n_heads, d_in, cross=(i % cross_every == 0))
                                    for i in range(n_layers))
        self.ln_out = nn.LayerNorm(width)
        self.fc = nn.Linear(width, d_hub)

    def n_slots(self, n_in: int) -> int:
        return self.queries.shape[0]

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """(B, N, d_in) -> (B, n_queries, d_hub)."""
        q = self.queries.unsqueeze(0).expand(feats.shape[0], -1, -1)
        for blk in self.blocks:
            q = blk(q, feats)
        return self.fc(self.ln_out(q))
