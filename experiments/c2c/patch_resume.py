#!/usr/bin/env python3
"""patch_resume.py - checkpoint resume and cooperative preemption for the C2C trainer.

Why (2026-10-24): L32 at full data is ~72 GPU-h and must yield the card to phase 1 jobs. The
trainer already saved the trainable weights, optimizer and scheduler every save_steps but had no
way to load them back. Edits to script/train/SFT_train.py, each idempotent (skipped when its
replacement is present, applied when its exact anchor is present, otherwise nothing is written):

1. `--resume_from <checkpoint dir>`.
2. With C2C_RESUMABLE=1 the training loader uses SkipAheadSampler (seeded permutation) instead of
   shuffle=True, so a resumed run can skip exactly the samples already seen. Off by default:
   runs without the flag keep the stock order (all phase 0 seeds were trained that way).
3. After the GradScaler exists: load_resume restores weights, optimizer, scheduler, scaler, fp16
   counters and RNG state, and sets the step, epoch and sampler skip.
4. Epoch loop: epochs before the resume epoch are skipped; the resume epoch starts its batch
   index, progress bar and epoch loss where the checkpoint left them.
5. Preemption: if the file named by C2C_PREEMPT_FILE exists at an optimizer step, that step saves
   a checkpoint and the process exits 75.
6. training_state.pt also records scaler state, fp16 counters, epoch loss and RNG states.

Helper experiments/c2c/resume.py is copied to rosetta/utils/resume.py.

    python3 patch_resume.py ./scratch/C2C [--check | --print | --revert]
"""
from __future__ import annotations

import argparse
import difflib
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

HERE = Path(__file__).resolve().parent
MARKER = "Callosum resume patch"

ARG_ANCHOR = '    parser.add_argument("--max_steps", type=int, default=None, help="Stop after N optimizer steps (memory probe)")\n'
ARG_NEW = ARG_ANCHOR + (
    f'    parser.add_argument("--resume_from", type=str, default=None, help="checkpoint dir to resume from ({MARKER})")\n'
)

LOADER_ANCHOR = "    train_loader = DataLoader(\n        train_dataset,\n"
LOADER_NEW = (
    f"    # {MARKER}: seeded, skippable order when C2C_RESUMABLE=1 (stock shuffle=True otherwise)\n"
    "    from rosetta.utils.resume import SkipAheadSampler, resumable, preempt_requested, extra_state, load_resume, PREEMPT_EXIT\n"
    "    resume_sampler = None\n"
    "    if resumable():\n"
    "        if distributed:\n"
    "            raise SystemExit(\"C2C_RESUMABLE=1 is single-process only\")\n"
    "        resume_sampler = SkipAheadSampler(len(train_dataset), training_config[\"seed\"])\n"
    "        train_sampler = resume_sampler\n"
    + LOADER_ANCHOR
)

LOAD_ANCHOR = '    print(f"fp16 patch: model_dtype={model_dtype()} projector_dtype={projector_dtype()} grad_scaler={use_scaler}")\n'
LOAD_NEW = LOAD_ANCHOR + (
    f"    resume_info = None  # {MARKER}\n"
    "    if args.resume_from:\n"
    "        if resume_sampler is None:\n"
    "            raise SystemExit(\"--resume_from needs C2C_RESUMABLE=1 (the interrupted run's sample order must be reproducible)\")\n"
    "        resume_info = load_resume(args.resume_from, model, optimizer, scheduler, scaler, fp16_stats, training_mode,\n"
    "                                  grad_accum_steps * per_device_batch_size, updates_per_epoch)\n"
    "        global_step = resume_info[\"step\"]\n"
    "        print(f\"[resume] from {args.resume_from}: step={global_step} epoch={resume_info['epoch']} \"\n"
    "              f\"skip_samples={resume_info['skip_samples']} weights={resume_info['weights']} \"\n"
    "              f\"loss_scale={float(scaler.get_scale()):g}\", flush=True)\n"
)

EPOCH_ANCHOR = '    for epoch in range(training_config["num_epochs"]):\n'
EPOCH_NEW = EPOCH_ANCHOR + (
    f"        if resume_info is not None and epoch < resume_info[\"epoch\"]:  # {MARKER}\n"
    "            continue\n"
    "        if resume_sampler is not None:\n"
    "            resume_sampler.set_epoch(epoch)\n"
)

# anchors chosen outside patch_perf.py's replacement texts, so its --check and re-apply still hold
BATCH_ANCHOR = "        macro_step_in_epoch = 0\n"
BATCH_NEW = BATCH_ANCHOR + (
    f"        _start_batch = 0  # {MARKER}: resume mid-epoch\n"
    "        if resume_info is not None and epoch == resume_info[\"epoch\"]:\n"
    "            _start_batch = resume_info[\"updates_in_epoch\"] * grad_accum_steps\n"
    "            resume_sampler.skip = resume_info[\"skip_samples\"]\n"
    "            macro_step_in_epoch = resume_info[\"updates_in_epoch\"]\n"
    "            epoch_loss = resume_info[\"epoch_loss\"]\n"
    "            progress_bar.update(macro_step_in_epoch)\n"
)

OFFSET_ANCHOR = "            # Forward/backward with gradient accumulation and DDP no_sync for micro-steps\n"
OFFSET_NEW = f"            batch_idx += _start_batch  # {MARKER}: index in the full epoch\n" + OFFSET_ANCHOR

SAVE_ANCHOR = '                want_save = (global_step % output_config["save_steps"] == 0)\n'
SAVE_NEW = (
    f"                _preempt = preempt_requested()  # {MARKER}\n"
    '                want_save = (global_step % output_config["save_steps"] == 0) or _preempt\n'
)

STATE_ANCHOR = '                            "scheduler_state_dict": scheduler.state_dict(),\n'
STATE_NEW = STATE_ANCHOR + f"                            **extra_state(scaler, fp16_stats, epoch_loss),  # {MARKER}\n"

EXIT_ANCHOR = '                        print(f"\\nCheckpoint saved at step {global_step}")\n'
EXIT_NEW = EXIT_ANCHOR + (
    f"                    if _preempt:  # {MARKER}\n"
    "                        print(f\"[resume] preempted at step {global_step}; resume from \"\n"
    "                              f\"{os.path.join(timestamped_output_dir, f'checkpoint-{global_step}')}\", flush=True)\n"
    "                        sys.exit(PREEMPT_EXIT)\n"
)

Edit = Tuple[str, str]
TRAIN_EDITS: List[Edit] = [(ARG_ANCHOR, ARG_NEW), (LOADER_ANCHOR, LOADER_NEW), (LOAD_ANCHOR, LOAD_NEW),
                           (EPOCH_ANCHOR, EPOCH_NEW), (BATCH_ANCHOR, BATCH_NEW), (OFFSET_ANCHOR, OFFSET_NEW),
                           (SAVE_ANCHOR, SAVE_NEW),
                           (STATE_ANCHOR, STATE_NEW), (EXIT_ANCHOR, EXIT_NEW)]
# v1 (commit effbc1b, applied to the dl385 clone once) rewrote the `for batch_idx` line, which is
# inside patch_perf.py's edit-2 text and broke its --check; kept so --revert can undo it.
OLD_EDITS: List[Edit] = [(
    "        perf_nonfinite_acc = torch.zeros((), device=device, dtype=torch.int64)\n\n"
    "        for batch_idx, batch in enumerate(train_loader):\n",
    "        perf_nonfinite_acc = torch.zeros((), device=device, dtype=torch.int64)\n"
    f"        _start_batch = 0  # {MARKER}: resume mid-epoch\n"
    "        if resume_info is not None and epoch == resume_info[\"epoch\"]:\n"
    "            _start_batch = resume_info[\"updates_in_epoch\"] * grad_accum_steps\n"
    "            resume_sampler.skip = resume_info[\"skip_samples\"]\n"
    "            macro_step_in_epoch = resume_info[\"updates_in_epoch\"]\n"
    "            epoch_loss = resume_info[\"epoch_loss\"]\n"
    "            progress_bar.update(macro_step_in_epoch)\n\n"
    "        for batch_idx, batch in enumerate(train_loader, start=_start_batch):\n",
)]
TARGET = Path("script") / "train" / "SFT_train.py"
HELPER_SRC = HERE / "resume.py"
HELPER_DST = Path("rosetta") / "utils" / "resume.py"


def apply_edits(text: str, edits: List[Edit]) -> Optional[str]:
    """Apply each edit once; skip edits already present; None if any anchor is missing."""
    for anchor, new in edits:
        if new in text:
            continue
        if text.count(anchor) != 1:
            return None
        text = text.replace(anchor, new, 1)
    return text


def revert_edits(text: str, edits: List[Edit]) -> str:
    """Undo applied edits (newest first); edits not present are left alone."""
    for anchor, new in reversed(edits):
        if text.count(new) == 1:
            text = text.replace(new, anchor, 1)
    return text


def is_applied(text: str, edits: List[Edit]) -> bool:
    return all(new in text for _, new in edits)


def patch_trainer(text: str) -> Optional[str]:
    return apply_edits(text, TRAIN_EDITS)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clone", help="C2C clone directory")
    ap.add_argument("--check", action="store_true", help="report only: 0 all applied, 3 not applied")
    ap.add_argument("--print", action="store_true", help="show what would change, write nothing")
    ap.add_argument("--revert", action="store_true", help="undo the edits (also those of earlier versions listed in OLD_EDITS)")
    a = ap.parse_args(argv)
    root = Path(a.clone)
    target = root / TARGET
    if not target.exists():
        print(f"patch_resume: {target} not found", file=sys.stderr)
        return 1
    text = target.read_text()
    if a.revert:
        new = revert_edits(revert_edits(text, OLD_EDITS), TRAIN_EDITS)
        if MARKER in new:
            print(f"patch_resume: {target} still holds '{MARKER}' after revert; nothing written", file=sys.stderr)
            return 3
        target.write_text(new)
        print(f"patch_resume: reverted ({target})")
        return 0
    done = is_applied(text, TRAIN_EDITS)
    helper = root / HELPER_DST
    if a.check:
        ok = helper.exists() and helper.read_text() == HELPER_SRC.read_text()
        print(f"patch_resume: {'applied' if done else 'not applied'} ({target}); helper {'current' if ok else 'missing or stale'}")
        return 0 if done and ok else 3
    if not done:
        new = patch_trainer(text)
        if new is None:
            print(f"patch_resume: anchor not found in {target}; clone drifted, nothing written", file=sys.stderr)
            return 3
        if a.print:
            sys.stdout.writelines(difflib.unified_diff(text.splitlines(True), new.splitlines(True),
                                                       str(target), str(target) + " (patched)"))
            return 0
        target.write_text(new)
        print(f"patch_resume: applied ({target})")
    else:
        print(f"patch_resume: already applied ({target})")
    if not a.print:
        helper.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HELPER_SRC, helper)
        print(f"patch_resume: helper copied ({helper})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
