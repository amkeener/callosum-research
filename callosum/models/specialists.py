"""Frozen specialists and tap hooks on their decoder blocks.

A specialist is a HF causal LM whose decoder blocks (`model.model.layers[i]`) return the hidden
state tensor (transformers >= 5). Taps sit at matched relative depth; `TapHooks` either captures a
block's output or replaces it with `fn(slot, h)`.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class SpecialistSpec:
    name: str
    path: str  # HF id or local checkpoint dir
    tap_fracs: list[float] = field(default_factory=lambda: [0.25, 0.5, 0.75])


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    return model.model.layers


def relative_taps(n_layers: int, fracs: Sequence[float]) -> list[int]:
    """Block indices at relative depths, e.g. 28 layers x (0.25, 0.5, 0.75) -> [7, 14, 21]."""
    taps = [min(n_layers - 1, max(0, round(f * n_layers))) for f in fracs]
    if len(set(taps)) != len(taps):
        raise ValueError(f"taps collide for {n_layers} layers at {list(fracs)}: {taps}")
    return taps


def freeze(model: nn.Module) -> nn.Module:
    model.requires_grad_(False)
    return model.eval()


def load_specialist(spec: SpecialistSpec, dtype: torch.dtype, device: str | torch.device):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(spec.path, dtype=dtype).to(device)
    return freeze(model)


class TapHooks:
    """Context manager over the blocks `layers` (one per bus slot).

    capture: `self.captured[slot]` holds each tapped block's output.
    inject:  each tapped block's output is replaced by `fn(slot, h)`.
    """

    def __init__(self, model: nn.Module, layers: Sequence[int],
                 fn: Callable[[int, torch.Tensor], torch.Tensor] | None = None, final_norm: bool = False):
        """`final_norm` (capture only): `captured[len(layers)]` also holds the final norm's output (the
        post-norm last-layer state the LM head reads)."""
        self.model, self.layers, self.fn, self.final_norm = model, list(layers), fn, final_norm
        self.captured: dict[int, torch.Tensor] = {}
        self._handles: list = []

    def _hook(self, slot: int):
        def hook(module, args, output):
            if self.fn is None:
                self.captured[slot] = output
                return None
            return self.fn(slot, output)
        return hook

    def __enter__(self) -> TapHooks:
        blocks = decoder_layers(self.model)
        for slot, idx in enumerate(self.layers):  # -1 = the input embeddings' output (the embedding write site)
            mod = self.model.model.embed_tokens if idx == -1 else blocks[idx]
            self._handles.append(mod.register_forward_hook(self._hook(slot)))
        if self.final_norm:
            self._handles.append(self.model.model.norm.register_forward_hook(self._hook(len(self.layers))))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
