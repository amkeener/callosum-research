"""Pick the LoRA rank whose trainable count matches a bridge's (condition C7)."""
from __future__ import annotations

from collections.abc import Sequence

from torch import nn

QWEN3_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def lora_params_per_rank(model: nn.Module, targets: Sequence[str] = QWEN3_TARGETS) -> int:
    """sum over targeted Linear layers of (in + out): LoRA adds r * (in + out) per layer."""
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in targets:
            n += mod.in_features + mod.out_features
    if n == 0:
        raise ValueError(f"no Linear named {list(targets)} in the model")
    return n


def match_rank(model: nn.Module, target_count: int, targets: Sequence[str] = QWEN3_TARGETS,
               tolerance: float = 0.05) -> tuple[int, int]:
    """(rank, lora param count) nearest `target_count`; ValueError if off by more than tolerance."""
    per = lora_params_per_rank(model, targets)
    rank = max(1, round(target_count / per))
    count = rank * per
    if abs(count - target_count) / target_count > tolerance:
        raise ValueError(f"rank {rank} gives {count} params vs target {target_count} "
                         f"(> {tolerance:.0%}); per-rank granularity is {per}")
    return rank, count
