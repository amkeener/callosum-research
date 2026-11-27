"""Shuffled-sharer control for the C2C harness (Phase 0 capacity controls).

Copied by setup_venv.sh into the clone as ``rosetta/utils/source_shuffle.py`` and called from
``RosettaModel.forward`` just before the sharer (source) prefill. A no-op unless the environment
variable ``C2C_SOURCE_SHUFFLE`` is set:

  none   (default) pass the receiver's tokens to the sharer, as upstream does
  batch  training: roll the sharer's input_ids and attention_mask by one along the batch dim,
         so item i's projector input is item i+1's cache (B == 1 is identity and is counted)
  prev   eval (batch 1): the sharer sees the PREVIOUS item's prompt, left-padded with pad_id /
         mask 0 or truncated to the current length (the fuse point slices the last L positions
         of the source cache, so lengths must match). The first call sees its own prompt.

Only prompt prefills (seq_len > 1) are touched; single-token decode steps pass through.
Counters are printed at exit so a log proves the hook was live.
"""
from __future__ import annotations

import atexit
import os
from typing import Any, Dict, Optional, Tuple

MODES = ("none", "batch", "prev")
ENV = "C2C_SOURCE_SHUFFLE"

_stats: Dict[str, Any] = {"calls": 0, "replaced": 0, "identity": 0, "passthrough": 0}
_prev: Dict[str, Any] = {"ids": None, "mask": None}


def mode() -> str:
    m = os.environ.get(ENV, "none").strip().lower() or "none"
    if m not in MODES:
        raise ValueError(f"{ENV} must be one of {MODES}, got {m!r}")
    return m


def stats() -> Dict[str, Any]:
    return dict(_stats)


def reset() -> None:
    for k in _stats:
        _stats[k] = 0
    _prev["ids"] = None
    _prev["mask"] = None


def roll_batch(ids, mask):
    """Roll along dim 0 so row i receives row i+1 (last row receives row 0)."""
    import torch

    if ids.shape[0] == 1:
        _stats["identity"] += 1
        return ids, mask
    _stats["replaced"] += 1
    rolled_ids = torch.roll(ids, shifts=-1, dims=0)
    rolled_mask = torch.roll(mask, shifts=-1, dims=0) if mask is not None else None
    return rolled_ids, rolled_mask


def fit_length(ids, mask, length: int, pad_id: int):
    """Left-pad (pad_id, mask 0) or truncate to the last `length` tokens along dim 1."""
    import torch

    cur = ids.shape[1]
    if cur == length:
        return ids, mask
    if cur > length:
        return ids[:, -length:], (mask[:, -length:] if mask is not None else None)
    n = length - cur
    pad_ids = torch.full((ids.shape[0], n), int(pad_id), dtype=ids.dtype, device=ids.device)
    out_ids = torch.cat([pad_ids, ids], dim=1)
    out_mask = None
    if mask is not None:
        pad_mask = torch.zeros((mask.shape[0], n), dtype=mask.dtype, device=mask.device)
        out_mask = torch.cat([pad_mask, mask], dim=1)
    return out_ids, out_mask


def previous_item(ids, mask, pad_id: int):
    """Return the previous call's prompt fitted to this prompt's length; remember this prompt."""
    import torch

    if mask is None:
        mask = torch.ones_like(ids)
    prev_ids, prev_mask = _prev["ids"], _prev["mask"]
    _prev["ids"], _prev["mask"] = ids.detach().clone(), mask.detach().clone()
    if prev_ids is None:
        _stats["identity"] += 1
        return ids, mask
    _stats["replaced"] += 1
    return fit_length(prev_ids.to(ids.device), prev_mask.to(mask.device), ids.shape[1], pad_id)


def maybe_shuffle_source(ids, mask, pad_id: Optional[int] = None) -> Tuple[Any, Any]:
    """Entry point used by the wrapper hook. Returns (ids, mask) for the sharer prefill."""
    m = mode()
    if m == "none" or ids is None:
        return ids, mask
    _stats["calls"] += 1
    if ids.dim() != 2 or ids.shape[1] <= 1:
        _stats["passthrough"] += 1
        return ids, mask
    pid = 0 if pad_id is None else int(pad_id)
    if m == "batch":
        return roll_batch(ids, mask)
    return previous_item(ids, mask, pid)


def _report() -> None:
    m = os.environ.get(ENV, "none").strip().lower() or "none"
    if m != "none":
        print(f"source_shuffle: mode={m} calls={_stats['calls']} replaced={_stats['replaced']} "
              f"identity={_stats['identity']} passthrough={_stats['passthrough']}", flush=True)


atexit.register(_report)
