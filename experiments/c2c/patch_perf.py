#!/usr/bin/env python3
"""patch_perf.py - throughput patches for the C2C trainer (launch/allocator-bound at batch 1).

Edits, each idempotent on its own (applied when its replacement text is present, applied if its
exact anchor is present, otherwise the clone has drifted and nothing is written):

1. projector.py: skip the per-layer "analysis capture" (`.cpu()` / `.item()`, 112 host syncs
   per sample) while `self.training`. Eval is unchanged.
2. SFT_train.py: accumulate loss / non-finite count on the device, read once per optimizer step
   instead of `loss.item()` every micro-step.
3. SFT_train.py: optional CPU-offloaded AdamW for the projector (`C2C_CPU_ADAM=1`; file
   rosetta/utils/offload_adam.py copied from experiments/c2c/offload_adam.py). Frees the 3.8 GB
   Adam state from the card; update is bit-for-bit AdamW.
4. SFT_train.py: `[fp16] step` line also reports `alloc_retries` and `reserved_gb` from
   `torch.cuda.memory_stats()` so allocator thrash is visible.
5. SFT_train.py: the checkpoint's training_state.pt recorded `true_loss_value`, which edit 2
   removed; it now records the window loss. (Missing in v2: S s42/s43 died at step 100, the first
   save, with NameError after 6.5 GPU-h each. Every name an edit removes is listed in
   REMOVED_NAMES and must be absent from the patched file.)

Measured 2026-10-20: edits 1-2 alone did not change the step time (234 vs 225 s); profile
showed the main thread blocked inside output-allocating ops with the GPU 78 % idle at 21.8 of
23.5 GB, hence 3-4.

    python3 patch_perf.py ./scratch/C2C [--check | --print]
"""
from __future__ import annotations

import argparse
import difflib
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

HERE = Path(__file__).resolve().parent
MARKER = "Callosum perf patch"

# --- 1. projector capture -------------------------------------------------------------------
PROJ_ANCHOR = "        # Expose capture attributes for downstream analysis scripts\n        try:\n"
PROJ_NEW = (
    "        # Expose capture attributes for downstream analysis scripts\n"
    f"        if self.training:  # {MARKER}: 4 host syncs per layer per forward stall the launch queue\n"
    "            return output_key, output_value\n"
    "        try:\n"
)

# --- 2. per-step loss sync --------------------------------------------------------------------
TRAIN_INIT_ANCHOR = "        accum_true_loss = 0.0\n        micro_in_window = 0\n\n        for batch_idx, batch in enumerate(train_loader):\n"
TRAIN_INIT_NEW = (
    "        accum_true_loss = 0.0\n        micro_in_window = 0\n"
    f"        # {MARKER}: device-side loss / non-finite accumulators, read once per optimizer step\n"
    "        perf_loss_acc = torch.zeros((), device=device, dtype=torch.float32)\n"
    "        perf_nonfinite_acc = torch.zeros((), device=device, dtype=torch.int64)\n\n"
    "        for batch_idx, batch in enumerate(train_loader):\n"
)
TRAIN_MICRO_ANCHOR = (
    "                true_loss_value = loss.detach().item()\n"
    "                fp16_stats[\"micro_steps\"] += 1\n"
    "                if not math.isfinite(true_loss_value):\n"
    "                    fp16_stats[\"nonfinite\"] += 1\n"
    "                scaled_loss = loss / grad_accum_steps  # Gradient accumulation\n"
    "                scaler.scale(scaled_loss).backward()\n"
    "\n"
    "            # accumulate true (unscaled) loss for averaging/printing\n"
    "            epoch_loss += true_loss_value\n"
    "            accum_true_loss += true_loss_value\n"
    "            micro_in_window += 1\n"
)
TRAIN_MICRO_NEW = (
    f"                _ld = loss.detach().float()  # {MARKER}: no host sync per micro-step\n"
    "                _finite = torch.isfinite(_ld)\n"
    "                perf_loss_acc += torch.where(_finite, _ld, torch.zeros_like(_ld))\n"
    "                perf_nonfinite_acc += (~_finite).to(torch.int64)\n"
    "                fp16_stats[\"micro_steps\"] += 1\n"
    "                scaled_loss = loss / grad_accum_steps  # Gradient accumulation\n"
    "                scaler.scale(scaled_loss).backward()\n"
    "\n"
    "            micro_in_window += 1\n"
)
TRAIN_STEP_ANCHOR = "            if did_step:\n                scaler.unscale_(optimizer)\n"
TRAIN_STEP_NEW = (
    "            if did_step:\n"
    f"                # {MARKER}: flush the window accumulators (one sync per optimizer step)\n"
    "                _window_loss = float(perf_loss_acc.item())\n"
    "                _window_nonfinite = int(perf_nonfinite_acc.item())\n"
    "                perf_loss_acc.zero_()\n"
    "                perf_nonfinite_acc.zero_()\n"
    "                fp16_stats[\"nonfinite\"] += _window_nonfinite\n"
    "                epoch_loss += _window_loss\n"
    "                accum_true_loss += _window_loss\n"
    "                scaler.unscale_(optimizer)\n"
)

# --- 3. CPU-offloaded AdamW -------------------------------------------------------------------
ADAM_ANCHOR = (
    "            ], weight_decay=training_config[\"weight_decay\"])\n"
    "\n"
    "    scheduler = get_scheduler(\n"
)
ADAM_NEW = (
    "            ], weight_decay=training_config[\"weight_decay\"])\n"
    f"        if os.environ.get(\"C2C_CPU_ADAM\", \"0\") == \"1\":  # {MARKER}: Adam state + update on the CPU\n"
    "            from rosetta.utils.offload_adam import OffloadAdamW\n"
    "            optimizer = OffloadAdamW([{\"params\": g[\"params\"], \"lr\": g[\"lr\"]} for g in optimizer.param_groups],\n"
    "                                     lr=lr, weight_decay=training_config[\"weight_decay\"])\n"
    "            print(f\"[perf] cpu_adam=1 gpu_bytes_saved={optimizer.gpu_bytes_saved() / 1e9:.2f}GB\", flush=True)\n"
    "\n"
    "    scheduler = get_scheduler(\n"
)

# --- 4. allocator visibility ------------------------------------------------------------------
STATS_ANCHOR = (
    "print(f\"[fp16] step {global_step} loss_scale={cur_scale:g} "
    "peak_mem_gb={torch.cuda.max_memory_allocated() / 1e9:.2f}\", flush=True)\n"
)
STATS_NEW = (
    "_ms = torch.cuda.memory_stats()  # " + MARKER + ": allocator visibility\n"
    "                        print(f\"[fp16] step {global_step} loss_scale={cur_scale:g} "
    "peak_mem_gb={torch.cuda.max_memory_allocated() / 1e9:.2f} "
    "reserved_gb={_ms.get('reserved_bytes.all.current', 0) / 1e9:.2f} "
    "alloc_retries={_ms.get('num_alloc_retries', 0)}\", flush=True)\n"
)

# --- 5. checkpoint state used the removed per-micro-step loss ------------------------------------
SAVE_ANCHOR = '                            "loss": true_loss_value,  # true loss for this batch window\n'
SAVE_NEW = ('                            "loss": _window_loss / max(1, grad_accum_steps),  # ' + MARKER
            + ': window mean (true_loss_value removed by edit 2)\n')

Edit = Tuple[str, str]
PROJ_EDITS: List[Edit] = [(PROJ_ANCHOR, PROJ_NEW)]
TRAIN_EDITS: List[Edit] = [(TRAIN_INIT_ANCHOR, TRAIN_INIT_NEW), (TRAIN_MICRO_ANCHOR, TRAIN_MICRO_NEW),
                           (TRAIN_STEP_ANCHOR, TRAIN_STEP_NEW), (ADAM_ANCHOR, ADAM_NEW), (STATS_ANCHOR, STATS_NEW),
                           (SAVE_ANCHOR, SAVE_NEW)]
# names whose definition an edit deletes: any surviving use is a NameError at run time
REMOVED_NAMES = {Path("script") / "train" / "SFT_train.py": ["true_loss_value"]}


def apply_edits(text: str, edits: List[Edit]) -> Optional[str]:
    """Apply each edit once; skip edits already present; None if any anchor is missing."""
    for anchor, new in edits:
        if new in text:
            continue
        if text.count(anchor) != 1:
            return None
        text = text.replace(anchor, new, 1)
    return text


def is_applied(text: str, edits: List[Edit]) -> bool:
    return all(new in text for _, new in edits)


def dangling_names(text: str, names: List[str]) -> List[str]:
    """Removed names still referenced outside the patch's own comment text."""
    code = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    return [n for n in names if n in code]


def patch_projector(text: str) -> Optional[str]:
    return apply_edits(text, PROJ_EDITS)


def patch_trainer(text: str) -> Optional[str]:
    return apply_edits(text, TRAIN_EDITS)


TARGETS = (
    (Path("rosetta") / "model" / "projector.py", PROJ_EDITS),
    (Path("script") / "train" / "SFT_train.py", TRAIN_EDITS),
)
HELPER_SRC = HERE / "offload_adam.py"
HELPER_DST = Path("rosetta") / "utils" / "offload_adam.py"


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clone", help="C2C clone directory")
    ap.add_argument("--check", action="store_true", help="report only: 0 all applied, 3 not applied")
    ap.add_argument("--print", action="store_true", help="show what would change, write nothing")
    a = ap.parse_args(argv)
    root = Path(a.clone)
    rc = 0
    for rel, edits in TARGETS:
        target = root / rel
        if not target.exists():
            print(f"patch_perf: {target} not found", file=sys.stderr)
            return 1
        text = target.read_text()
        done = is_applied(text, edits)
        if a.check:
            bad = dangling_names(text, REMOVED_NAMES.get(rel, [])) if done else []
            print(f"patch_perf: {'applied' if done else 'not applied'} ({target})" + (f" DANGLING {bad}" if bad else ""))
            rc = rc or (0 if done and not bad else 3)
            continue
        if done:
            print(f"patch_perf: already applied ({target})")
            continue
        new = apply_edits(text, edits)
        if new is None:
            print(f"patch_perf: anchor not found in {target}; clone drifted, nothing written", file=sys.stderr)
            return 3
        bad = dangling_names(new, REMOVED_NAMES.get(rel, []))
        if bad:
            print(f"patch_perf: {target} still uses removed name(s) {bad}; nothing written", file=sys.stderr)
            return 3
        if a.print:
            sys.stdout.writelines(difflib.unified_diff(text.splitlines(True), new.splitlines(True),
                                                       str(target), str(target) + " (patched)"))
            continue
        target.write_text(new)
        print(f"patch_perf: applied ({target})")
    helper = root / HELPER_DST
    if a.check:
        ok = helper.exists() and helper.read_text() == HELPER_SRC.read_text()
        print(f"patch_perf: helper {'current' if ok else 'missing or stale'} ({helper})")
        rc = rc or (0 if ok else 3)
    elif not a.print:
        helper.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HELPER_SRC, helper)
        print(f"patch_perf: helper copied ({helper})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
