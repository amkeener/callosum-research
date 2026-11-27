"""offload_adam.py - AdamW whose state and update live on the CPU (copied into the C2C clone
as rosetta/utils/offload_adam.py by patch_perf.py).

Why: the C2C projector has 478M trainable fp32 parameters. Its Adam state is 3.8 GB of the
24 GB card while the run makes only ~195 optimizer steps; dl385 has 188 GB of RAM and 24 cores
idling. Moving the update to the CPU costs about a second per step and frees the GPU memory
that the allocator was thrashing against.

Contract: `param_groups` still reference the GPU parameters, so `GradScaler.unscale_`,
`clip_grad_norm_` and the LR scheduler work unchanged. `step()` copies the (already unscaled,
clipped) GPU gradients to pinned host buffers, runs torch's AdamW on CPU mirrors, and copies the
updated parameters back. The update is bit-for-bit AdamW; only the device changes.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import torch


class OffloadAdamW(torch.optim.Optimizer):
    """AdamW with CPU-resident mirrors, moments and update; GPU params stay the public ones."""

    def __init__(self, params: Iterable, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 1e-2, pin_memory: Optional[bool] = None):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self._mirrors: List[List[torch.Tensor]] = []
        self._grad_bufs: List[List[torch.Tensor]] = []
        pin = torch.cuda.is_available() if pin_memory is None else pin_memory
        cpu_groups = []
        for group in self.param_groups:
            mirrors, bufs = [], []
            for p in group["params"]:
                m = p.detach().to("cpu", copy=True).float()
                g = torch.empty_like(m)
                if pin:
                    m = m.pin_memory()
                    g = g.pin_memory()
                mirrors.append(m)
                bufs.append(g)
            self._mirrors.append(mirrors)
            self._grad_bufs.append(bufs)
            cpu_groups.append({"params": mirrors, "lr": group["lr"], "betas": group["betas"],
                               "eps": group["eps"], "weight_decay": group["weight_decay"]})
        self.inner = torch.optim.AdamW(cpu_groups, foreach=True)

    @torch.no_grad()
    def step(self, closure=None):  # noqa: D401 - torch signature
        loss = closure() if closure is not None else None
        for group, igroup, mirrors, bufs in zip(self.param_groups, self.inner.param_groups,
                                                self._mirrors, self._grad_bufs):
            igroup["lr"] = group["lr"]  # the scheduler edits the public groups
            igroup["weight_decay"] = group["weight_decay"]
            for p, m, g in zip(group["params"], mirrors, bufs):
                if p.grad is None:
                    m.grad = None
                    continue
                g.copy_(p.grad.detach(), non_blocking=False)
                m.grad = g
        self.inner.step()
        for group, mirrors in zip(self.param_groups, self._mirrors):
            for p, m in zip(group["params"], mirrors):
                if m.grad is not None:
                    p.copy_(m, non_blocking=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return loss

    def state_dict(self) -> Dict[str, Any]:
        return self.inner.state_dict()

    @torch.no_grad()
    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.inner.load_state_dict(state_dict)
        for group, mirrors in zip(self.param_groups, self._mirrors):
            for p, m in zip(group["params"], mirrors):
                p.copy_(m)

    def gpu_bytes_saved(self) -> int:
        """Adam state bytes (exp_avg + exp_avg_sq, fp32) kept off the GPU."""
        return sum(2 * m.numel() * 4 for ms in self._mirrors for m in ms)
