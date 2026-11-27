"""CPU tests for resume.py and patch_resume.py (checkpoint resume + preemption for the C2C trainer)."""
from __future__ import annotations

from pathlib import Path

import torch

from test_c2c_tools import _load

rs = _load("resume")
pr = _load("patch_resume")


def test_sampler_is_seeded_and_skips_once():
    a, b = rs.SkipAheadSampler(10, 42), rs.SkipAheadSampler(10, 42)
    full = list(a)
    assert full == list(b) and sorted(full) == list(range(10))
    b.skip = 4
    assert list(b) == full[4:]
    assert list(b) == full  # skip applies to one pass only
    assert len(b) == 10
    b.set_epoch(1)
    assert list(b) != full and sorted(b) == list(range(10))


def test_preempt_requested(tmp_path, monkeypatch):
    f = tmp_path / "PREEMPT"
    monkeypatch.setenv("C2C_PREEMPT_FILE", str(f))
    assert not rs.preempt_requested()
    f.touch()
    assert rs.preempt_requested()
    monkeypatch.delenv("C2C_PREEMPT_FILE")
    assert not rs.preempt_requested()


def test_latest_checkpoint_needs_training_state(tmp_path):
    for step, complete in ((100, True), (200, True), (300, False)):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        if complete:
            (d / "training_state.pt").touch()
    (tmp_path / "final").mkdir()
    assert rs.latest_checkpoint(tmp_path) == tmp_path / "checkpoint-200"
    assert rs.latest_checkpoint(tmp_path / "final") is None


def _setup(seed: int = 0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.3), torch.nn.Linear(8, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + s))
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return model, opt, sched, scaler


def _train(model, opt, sched, sampler, data, accum, start_batch=0, stop_after=None):
    """The trainer's loop shape: micro-batches of 1, an optimizer step every `accum`."""
    step = start_batch // accum
    for batch_idx, i in enumerate(sampler, start=start_batch):
        x, y = data[i]
        (torch.nn.functional.mse_loss(model(x), y) / accum).backward()
        if (batch_idx + 1) % accum == 0:
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if stop_after is not None and step == stop_after:
                return step
    return step


def test_interrupted_run_matches_uninterrupted(tmp_path):
    g = torch.Generator().manual_seed(1)
    data = [(torch.randn(1, 4, generator=g), torch.randn(1, 1, generator=g)) for _ in range(24)]
    accum, n_updates = 3, 8

    ref, ro, rsch, _ = _setup()
    _train(ref, ro, rsch, rs.SkipAheadSampler(len(data), 42), data, accum)

    model, opt, sched, scaler = _setup()
    sampler = rs.SkipAheadSampler(len(data), 42)
    step = _train(model, opt, sched, sampler, data, accum, stop_after=3)
    ck = tmp_path / f"checkpoint-{step}"
    ck.mkdir()
    torch.save(model.state_dict(), ck / "model.pt")
    stats = {"nonfinite": 0, "micro_steps": step * accum}
    torch.save({"step": step, "epoch": 0, "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(), **rs.extra_state(scaler, stats, 1.5)},
               ck / "training_state.pt")

    m2, o2, s2, sc2 = _setup(seed=99)  # different init: everything must come from the checkpoint
    fp16 = {"nonfinite": 0, "micro_steps": 0}
    info = rs.load_resume(ck, m2, o2, s2, sc2, fp16, "baseline", accum, n_updates)
    assert info["step"] == 3 and info["skip_samples"] == 9 and info["epoch_loss"] == 1.5
    assert fp16["micro_steps"] == 9 and info["weights"] == "full state dict"
    sampler2 = rs.SkipAheadSampler(len(data), 42)
    sampler2.skip = info["skip_samples"]
    _train(m2, o2, s2, sampler2, data, accum, start_batch=info["updates_in_epoch"] * accum)

    for p, q in zip(ref.parameters(), m2.parameters()):
        assert torch.allclose(p, q, atol=1e-6)


def test_checkpoint_without_scaler_state_is_refused(tmp_path):
    model, opt, sched, scaler = _setup()
    torch.save(model.state_dict(), tmp_path / "model.pt")
    torch.save({"step": 1, "epoch": 0, "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict()}, tmp_path / "training_state.pt")
    try:
        rs.load_resume(tmp_path, model, opt, sched, scaler, {}, "baseline", 1, 1)
    except RuntimeError as e:
        assert "predates the resume patch" in str(e)
    else:
        raise AssertionError("old checkpoint accepted")


def _fixture() -> str:
    """A trainer skeleton holding every anchor once, in file order."""
    return "".join(anchor + "    pass\n" for anchor, _ in pr.TRAIN_EDITS)


def test_patch_is_idempotent_and_refuses_drift():
    text = _fixture()
    once = pr.patch_trainer(text)
    assert once is not None and pr.is_applied(once, pr.TRAIN_EDITS)
    assert pr.patch_trainer(once) == once
    assert pr.patch_trainer(text.replace("macro_step_in_epoch = 0", "macro_step = 0")) is None


def test_patch_cli_on_clone(tmp_path):
    train = tmp_path / pr.TARGET
    train.parent.mkdir(parents=True)
    train.write_text(_fixture())
    assert pr.main([str(tmp_path), "--check"]) == 3
    assert pr.main([str(tmp_path)]) == 0
    assert pr.main([str(tmp_path), "--check"]) == 0
    assert (tmp_path / pr.HELPER_DST).read_text() == Path(pr.HELPER_SRC).read_text()


def test_resume_edits_stay_outside_perf_replacements():
    """v1 rewrote a line inside patch_perf's edit-2 text, so patch_perf --check failed afterwards."""
    pp = _load("patch_perf")
    for anchor, _ in pr.TRAIN_EDITS:
        for _, perf_new in pp.TRAIN_EDITS:
            assert anchor not in perf_new, anchor


def test_revert_restores_original_including_v1():
    text = _fixture()
    assert pr.revert_edits(pr.patch_trainer(text), pr.TRAIN_EDITS) == text
    old_anchor, old_new = pr.OLD_EDITS[0]
    assert pr.revert_edits(old_new, pr.OLD_EDITS) == old_anchor
