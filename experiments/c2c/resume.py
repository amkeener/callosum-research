"""resume.py - checkpoint resume and cooperative preemption for the C2C trainer.

Copied into the clone as rosetta/utils/resume.py by patch_resume.py; SFT_train.py imports it.

* SkipAheadSampler: a seeded permutation of the training set (seed + epoch), so a resumed run
  sees exactly the samples the interrupted run had not reached. Its length is always the full
  dataset so the trainer's last-batch test and progress bar are unchanged; only the first epoch
  after a resume starts `skip` samples in. Used only when C2C_RESUMABLE=1: the stock trainer's
  shuffle=True draws its order from the global RNG, which a resume cannot reproduce cheaply.
* extra_state / load_resume: GradScaler, fp16 counters, epoch loss and RNG states go into
  training_state.pt beside the optimizer and scheduler the trainer already saved; load_resume
  restores them plus the trainable weights (LoRA adapter, full baseline state dict, or projectors).
* preempt_requested: True when the file named by C2C_PREEMPT_FILE exists. The trainer then saves
  a checkpoint at the end of the current optimizer step and exits 75 (EX_TEMPFAIL).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import torch
from torch.utils.data import Sampler

PREEMPT_EXIT = 75


class SkipAheadSampler(Sampler):
    def __init__(self, n: int, seed: int) -> None:
        self.n = n
        self.seed = seed
        self.epoch = 0
        self.skip = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def order(self) -> list:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        return torch.randperm(self.n, generator=g).tolist()

    def __iter__(self) -> Iterator[int]:
        skip, self.skip = self.skip, 0  # the skip applies to one pass only
        return iter(self.order()[skip:])

    def __len__(self) -> int:
        return self.n


def resumable() -> bool:
    return os.environ.get("C2C_RESUMABLE", "0") == "1"


def preempt_requested() -> bool:
    path = os.environ.get("C2C_PREEMPT_FILE", "")
    return bool(path) and Path(path).exists()


def extra_state(scaler: Any, fp16_stats: Dict[str, Any], epoch_loss: float) -> Dict[str, Any]:
    state = {
        "scaler_state_dict": scaler.state_dict(),
        "fp16_stats": dict(fp16_stats),
        "epoch_loss": float(epoch_loss),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def latest_checkpoint(run_dir: Path) -> Optional[Path]:
    """Newest checkpoint-<step> under run_dir that holds a complete training_state.pt."""
    best: Tuple[int, Optional[Path]] = (-1, None)
    for d in Path(run_dir).glob("checkpoint-*"):
        try:
            step = int(d.name.split("-", 1)[1])
        except ValueError:
            continue
        if (d / "training_state.pt").exists() and step > best[0]:
            best = (step, d)
    return best[1]


def _load_weights(ckpt: Path, model: Any, training_mode: str) -> str:
    base = model.module if hasattr(model, "module") else model
    if training_mode == "rosetta":
        for i, proj in enumerate(base.projector_list):
            proj.load_state_dict(torch.load(ckpt / f"projector_{i}.pt", map_location="cpu"))
        return f"projectors={len(base.projector_list)}"
    adapter = ckpt / "adapter_model.safetensors"
    if adapter.exists():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        res = set_peft_model_state_dict(base, load_file(str(adapter)))
        unexpected = list(getattr(res, "unexpected_keys", []) or [])
        if unexpected:
            raise RuntimeError(f"resume: adapter has unexpected keys {unexpected[:3]}")
        return "lora adapter"
    base.load_state_dict(torch.load(ckpt / "model.pt", map_location="cpu"))
    return "full state dict"


def load_resume(ckpt: Any, model: Any, optimizer: Any, scheduler: Any, scaler: Any,
                fp16_stats: Dict[str, Any], training_mode: str, samples_per_update: int,
                updates_per_epoch: int) -> Dict[str, Any]:
    """Restore everything a checkpoint holds; return step/epoch/skip for the training loop."""
    ckpt = Path(ckpt)
    st = torch.load(ckpt / "training_state.pt", map_location="cpu", weights_only=False)
    if "scaler_state_dict" not in st:
        raise RuntimeError(f"resume: {ckpt} predates the resume patch (no scaler state); not resumable")
    what = _load_weights(ckpt, model, training_mode)
    optimizer.load_state_dict(st["optimizer_state_dict"])
    scheduler.load_state_dict(st["scheduler_state_dict"])
    scaler.load_state_dict(st["scaler_state_dict"])
    fp16_stats.update(st["fp16_stats"])
    torch.set_rng_state(st["torch_rng_state"])
    if "cuda_rng_state_all" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda_rng_state_all"])
    step = int(st["step"])
    epoch = int(st["epoch"])
    in_epoch = step - epoch * updates_per_epoch
    return {
        "step": step,
        "epoch": epoch,
        "updates_in_epoch": in_epoch,
        "skip_samples": in_epoch * samples_per_update,
        "epoch_loss": float(st.get("epoch_loss", 0.0)),
        "weights": what,
    }
