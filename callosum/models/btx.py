"""C8: a BTX-style merge of two specialists (plan deviation 8; plan-adw-phase1-closure-g1 step 8).

Branch-Train-MiX (Sukhbaatar et al., 2024) turns separately trained copies of one base model into a
mixture of experts: each layer's MLPs become the experts, the rest of the layer (attention, norms,
embeddings) is averaged, and a token-level router per layer is trained on the mixed data while the
experts stay frozen. Here the experts are specialist A's and B's MLPs, in that order, and only the
routers train. `shared="avg"` averages the non-MLP weights (BTX); `shared="b"` keeps B's, so that a
router saturated on expert 1 reproduces B exactly (the test).

The merge is a post-G1 baseline: one network, no bridge, no frozen reader, sees the joint data only
through its router (~2 d per layer). Held-out keys are informative because the router reaches A's
knowledge only through A's MLPs.
"""
from __future__ import annotations

import copy

import torch
from torch import nn

from callosum.models.specialists import decoder_layers

SHARED = ("avg", "b")


class MoEMLP(nn.Module):
    """Soft mixture of the experts' outputs, weights = softmax(router(x)); router zero-init -> uniform."""

    def __init__(self, experts: list[nn.Module], d_model: int):
        super().__init__()
        self.experts = nn.ModuleList(experts)
        self.router = nn.Linear(d_model, len(experts))
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        self.last_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.router(x.float()).softmax(-1)              # (B, T, E) in fp32
        self.last_weights = w.detach()
        out = torch.zeros_like(x, dtype=torch.float32)
        for i, e in enumerate(self.experts):
            out = out + w[..., i:i + 1] * e(x).float()
        return out.to(x.dtype)


def build_btx(a: nn.Module, b: nn.Module, shared: str = "avg") -> nn.Module:
    """Merged model with B's structure: per layer MLP -> MoEMLP([A.mlp, B.mlp]); non-MLP weights averaged
    (`avg`) or B's (`b`). Everything is frozen except the routers. A and B are left untouched."""
    if shared not in SHARED:
        raise ValueError(f"shared {shared!r} not in {SHARED}")
    merged = copy.deepcopy(b)
    if shared == "avg":
        pa = dict(a.named_parameters())
        with torch.no_grad():
            for n, p in merged.named_parameters():
                if ".mlp." not in n:
                    p.copy_(((pa[n].float() + p.float()) / 2).to(p.dtype))
    d = merged.config.hidden_size
    for la, lm in zip(decoder_layers(a), decoder_layers(merged)):
        dev = next(lm.mlp.parameters()).device  # the fresh router must live where the experts do
        lm.mlp = MoEMLP([copy.deepcopy(la.mlp), lm.mlp], d).to(dev)
    merged.requires_grad_(False)
    for m in merged.modules():
        if isinstance(m, MoEMLP):
            m.router.weight.requires_grad_(True)
            m.router.bias.requires_grad_(True)
    return merged


def routers(model: nn.Module) -> list[nn.Module]:
    return [m.router for m in model.modules() if isinstance(m, MoEMLP)]


def router_state(model: nn.Module) -> dict:
    return {f"router.{i}.{k}": v for i, r in enumerate(routers(model)) for k, v in r.state_dict().items()}


def load_router_state(model: nn.Module, sd: dict) -> None:
    for i, r in enumerate(routers(model)):
        r.load_state_dict({k.split(".", 2)[2]: v for k, v in sd.items() if k.startswith(f"router.{i}.")})


@torch.no_grad()
def router_stats(model: nn.Module) -> dict:
    """Mean weight on expert 0 (A) per layer from the last forward, and the fraction of tokens routed > 0.5 to A."""
    out = {}
    for i, m in enumerate(mm for mm in model.modules() if isinstance(mm, MoEMLP)):
        if m.last_weights is not None:
            w = m.last_weights[..., 0]
            out[f"l{i}"] = {"a_mean": round(w.mean().item(), 3), "a_frac": round((w > 0.5).float().mean().item(), 3)}
    return out
