"""CPU tests for patch_perf.py and offload_adam.py (throughput patches for the C2C trainer)."""
from __future__ import annotations

import pytest
import torch

from test_c2c_tools import _load

pp = _load("patch_perf")
oa = _load("offload_adam")

PROJ_FIXTURE = '''class C2CProjector:
    def forward(self, a, b):
        output_key = a
        output_value = b

        # Expose capture attributes for downstream analysis scripts
        try:
            self.last_key_gate_logit = float(self.key_gate_logit.detach().cpu().item())
        except Exception:
            pass

        return output_key, output_value
'''

TRAIN_FIXTURE = '''def main():
    if training_mode == "baseline":
        optimizer = AdamW(params, lr=lr)
    else:
        optimizer = AdamW([
            {"params": gate_params, "lr": lr},
            ], weight_decay=training_config["weight_decay"])

    scheduler = get_scheduler(
        "linear",
    )
    for epoch in range(1):
        epoch_loss = 0.0
        accum_true_loss = 0.0
        micro_in_window = 0

        for batch_idx, batch in enumerate(train_loader):
            is_accum_step = ((batch_idx + 1) % grad_accum_steps) != 0
            with sync_ctx:
                loss = train_step(model, batch)
                true_loss_value = loss.detach().item()
                fp16_stats["micro_steps"] += 1
                if not math.isfinite(true_loss_value):
                    fp16_stats["nonfinite"] += 1
                scaled_loss = loss / grad_accum_steps  # Gradient accumulation
                scaler.scale(scaled_loss).backward()

            # accumulate true (unscaled) loss for averaging/printing
            epoch_loss += true_loss_value
            accum_true_loss += true_loss_value
            micro_in_window += 1

            did_step = (not is_accum_step)
            if did_step:
                scaler.unscale_(optimizer)
                step()
                if use_scaler:
                    cur_scale = float(scaler.get_scale())
                    if global_step % 10 == 0 and is_main_process:
                        print(f"[fp16] step {global_step} loss_scale={cur_scale:g} peak_mem_gb={torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)
                if want_save:
                    if is_main_process:
                        torch.save({
                            "step": global_step,
                            "loss": true_loss_value,  # true loss for this batch window
                        }, os.path.join(checkpoint_dir, "training_state.pt"))
'''


def test_projector_patch_guards_capture_in_training_only():
    out = pp.patch_projector(PROJ_FIXTURE)
    assert out is not None and pp.is_applied(out, pp.PROJ_EDITS)
    i_ret = out.index("return output_key, output_value")
    assert out.index("if self.training:") < i_ret < out.index("        try:")
    compile(out, "projector.py", "exec")
    assert pp.patch_projector(out) == out  # idempotent


def test_trainer_patch_applies_all_edits_and_is_idempotent():
    out = pp.patch_trainer(TRAIN_FIXTURE)
    assert out is not None and pp.is_applied(out, pp.TRAIN_EDITS)
    assert "loss.detach().item()" not in out
    assert out.index("_window_loss = float(perf_loss_acc.item())") < out.index("scaler.unscale_(optimizer)")
    assert "epoch_loss += _window_loss" in out and "accum_true_loss += _window_loss" in out
    assert out.count("micro_in_window += 1") == 1
    assert 'os.environ.get("C2C_CPU_ADAM", "0") == "1"' in out
    assert out.index("OffloadAdamW(") < out.index("scheduler = get_scheduler(")
    assert "alloc_retries=" in out and "reserved_gb=" in out
    assert '"loss": _window_loss / max(1, grad_accum_steps)' in out
    assert pp.dangling_names(out, ["true_loss_value"]) == []  # the v2 NameError at the first save
    compile(out, "SFT_train.py", "exec")
    assert pp.patch_trainer(out) == out  # idempotent


def test_dangling_names_ignores_comments_only():
    assert pp.dangling_names("x = 1  # true_loss_value gone\n", ["true_loss_value"]) == []
    assert pp.dangling_names('d = {"loss": true_loss_value}\n', ["true_loss_value"]) == ["true_loss_value"]


def test_main_refuses_a_patch_that_leaves_a_removed_name(tmp_path, monkeypatch):
    (tmp_path / "rosetta" / "model").mkdir(parents=True)
    (tmp_path / "script" / "train").mkdir(parents=True)
    (tmp_path / "rosetta" / "model" / "projector.py").write_text(PROJ_FIXTURE)
    extra_use = TRAIN_FIXTURE + "    print(true_loss_value)\n"
    (tmp_path / "script" / "train" / "SFT_train.py").write_text(extra_use)
    assert pp.main([str(tmp_path)]) == 3
    assert "true_loss_value" in (tmp_path / "script" / "train" / "SFT_train.py").read_text()
    assert not pp.is_applied((tmp_path / "script" / "train" / "SFT_train.py").read_text(), pp.TRAIN_EDITS)


def test_partially_applied_file_gets_only_the_missing_edits():
    partial = pp.apply_edits(TRAIN_FIXTURE, pp.TRAIN_EDITS[:3])  # edits 1-2 of the first version
    assert partial is not None and not pp.is_applied(partial, pp.TRAIN_EDITS)
    out = pp.patch_trainer(partial)
    assert out is not None and pp.is_applied(out, pp.TRAIN_EDITS)
    assert out.count("Callosum perf patch: flush") == 1


def test_missing_anchor_returns_none():
    assert pp.patch_projector("def forward(self):\n    return 1\n") is None
    assert pp.patch_trainer("def main():\n    pass\n") is None


def test_offload_adamw_matches_plain_adamw_bitwise():
    torch.manual_seed(0)
    ref = [torch.randn(64, 32), torch.randn(16)]
    gpu_side = [p.clone().requires_grad_(True) for p in ref]
    plain = [p.clone().requires_grad_(True) for p in ref]
    opt_o = oa.OffloadAdamW([{"params": gpu_side, "lr": 1e-3}], lr=1e-3, weight_decay=0.01, pin_memory=False)
    opt_p = torch.optim.AdamW(plain, lr=1e-3, weight_decay=0.01, foreach=True)
    for step in range(3):
        grads = [torch.randn_like(p) for p in ref]
        for ps in (gpu_side, plain):
            for p, g in zip(ps, grads):
                p.grad = g.clone()
        # the scheduler edits the public groups; the mirror must follow
        for o in (opt_o, opt_p):
            for grp in o.param_groups:
                grp["lr"] = 1e-3 * (0.5 ** step)
        opt_o.step()
        opt_p.step()
        for a, b in zip(gpu_side, plain):
            assert torch.equal(a, b)
    assert opt_o.gpu_bytes_saved() == 2 * 4 * sum(p.numel() for p in ref)


def test_offload_adamw_skips_params_without_grad():
    p = torch.ones(4, requires_grad=True)
    q = torch.ones(4, requires_grad=True)
    opt = oa.OffloadAdamW([p, q], lr=0.1, pin_memory=False)
    p.grad = torch.ones(4)
    opt.step()
    assert not torch.equal(p, torch.ones(4))
    assert torch.equal(q, torch.ones(4))


def test_offload_adamw_state_dict_round_trip():
    p = torch.ones(8, requires_grad=True)
    opt = oa.OffloadAdamW([p], lr=0.1, pin_memory=False)
    p.grad = torch.full((8,), 0.5)
    opt.step()
    sd = opt.state_dict()
    assert "state" in sd and "param_groups" in sd
    p2 = torch.ones(8, requires_grad=True)
    opt2 = oa.OffloadAdamW([p2], lr=0.1, pin_memory=False)
    opt2.load_state_dict(sd)
    assert pytest.approx(opt2.inner.state_dict()["state"][0]["step"].item()) == 1.0
