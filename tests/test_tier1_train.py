"""Trainer, LoRA matcher and eval on tiny random Qwen3 models (needs transformers + peft and the
cached Qwen3 tokenizer; runs on dl385 CPU)."""
from __future__ import annotations

import json
import re

import pytest
import torch
import yaml

transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from callosum.data import tier1  # noqa: E402
from callosum.eval import tier1_eval  # noqa: E402
from callosum.train.config import RunConfig  # noqa: E402
from callosum.train.lora_match import lora_params_per_rank, match_rank  # noqa: E402
from callosum.train.loop import train  # noqa: E402
from test_tier1_data import small_config_dict  # noqa: E402

TOK = "Qwen/Qwen3-0.6B"


def _tiny(seed):
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=4, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
                                   tie_word_embeddings=True)
    return transformers.Qwen3ForCausalLM(cfg)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    root = tmp_path_factory.mktemp("t1train")
    d = small_config_dict()
    tier1.write(tier1.Tier1Config.from_dict(d), yaml.safe_dump(d), root / "data")
    for name, seed in (("a", 1), ("b", 2)):
        _tiny(seed).save_pretrained(root / name)
        tok.save_pretrained(root / name)
    return root


def _cfg(env, target="bridge", **train):
    models = {"a": str(env / "a"), "b": str(env / "b")} if target == "bridge" else \
        {"b": str(env / "b")}
    base = {"epochs": 1, "batch": 4, "lr": 1e-3, "save_steps": 0, "eval_steps": 0, "log_steps": 1,
            "fp16": False}
    base.update(train)
    return RunConfig.from_dict({
        "run": f"t-{target}", "condition": "c3" if target == "bridge" else "c7", "target": target,
        "models": models, "data_dir": str(env / "data"), "train_files": ["joint_train"],
        "eval_files": ["joint_id_test"], "bus": {"k": 2, "d_bus": 16, "n_heads": 2},
        "lora": {"rank": 2}, "train": base})


@pytest.mark.parametrize("target", ["bridge", "lora", "full"])
def test_each_target_trains_and_saves(env, tmp_path, target):
    s = train(_cfg(env, target), 42, tmp_path / target, device="cpu", max_steps=3, log=lambda *_: 0)
    assert s["steps_done"] == 3 and s["nonfinite"] == 0
    assert (tmp_path / target / "final").is_dir()
    assert json.loads((tmp_path / target / "summary.json").read_text())["trainable_params"] > 0


def test_full_finetune_loss_decreases(env, tmp_path):
    cfg = _cfg(env, "full", lr=3e-3)
    cfg.train_files = ["b_id_test"]
    train(cfg, 0, tmp_path / "f", device="cpu", max_steps=25, log=lambda *_: 0)
    losses = [json.loads(x)["loss"] for x in (tmp_path / "f/metrics.jsonl").read_text().splitlines()]
    assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5


def test_resume_matches_uninterrupted(env, tmp_path):
    ref = tmp_path / "ref"
    train(_cfg(env, save_steps=3), 7, ref, device="cpu", max_steps=6, log=lambda *_: 0)
    part = tmp_path / "part"

    class Killed(Exception):
        pass

    def kill_at_step_4(msg):
        if str(msg).startswith("step 4/"):
            raise Killed  # same schedule as ref (total 6); checkpoint-3 is already on disk
    with pytest.raises(Killed):
        train(_cfg(env, save_steps=3), 7, part, device="cpu", max_steps=6, log=kill_at_step_4)
    assert not (part / "final").exists() and (part / "checkpoint-3/state.pt").is_file()
    s = train(_cfg(env, save_steps=3), 7, part, device="cpu", max_steps=6, resume_from="auto",
              log=lambda *_: 0)
    assert s["steps_done"] == 6
    a = torch.load(ref / "final/bus.pt")
    b = torch.load(part / "final/bus.pt")
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-6), k


def test_shuffled_bridge_counts_replacements(env, tmp_path):
    cfg = _cfg(env)
    cfg.shuffle_writer = True
    s = train(cfg, 1, tmp_path / "sh", device="cpu", max_steps=2, log=lambda *_: 0)
    assert s["shuffle_counter"] == {"replaced": 8, "total": 8}


def test_lora_match_rank():
    m = _tiny(0)
    per = lora_params_per_rank(m)
    # per layer (in + out): q 32+32, k 32+16, v 32+16, o 32+32, gate/up 32+64, down 64+32
    assert per == 4 * (64 + 48 + 48 + 64 + 96 + 96 + 96)
    rank, count = match_rank(m, 10 * per + 3)
    assert rank == 10 and count == 10 * per
    with pytest.raises(ValueError):
        match_rank(m, per // 3, tolerance=0.05)


def test_eval_cli_on_trained_runs(env, tmp_path):
    for target in ("bridge", "lora", "full"):
        run = tmp_path / target
        train(_cfg(env, target), 3, run, device="cpu", max_steps=1, log=lambda *_: 0)
        res = tmp_path / "results.jsonl"
        rc = tier1_eval.main(["--run", str(run), "--device", "cpu", "--limit", "8",
                              "--data", str(env / "data"), "--files", "joint_id_test",
                              "--results", str(res), "--preds-dir", str(tmp_path / "preds")])
        assert rc == 0
    rows = [json.loads(x) for x in res.read_text().splitlines()]
    assert [r["condition"] for r in rows] == ["c3", "c7", "c7"] and all(r["n"] == 8 for r in rows)
    rc = tier1_eval.main(["--run", str(tmp_path / "bridge"), "--device", "cpu", "--limit", "8",
                          "--data", str(env / "data"), "--files", "joint_id_test",
                          "--results", str(res), "--eval-shuffle",
                          "--preds-dir", str(tmp_path / "preds")])
    assert rc == 0 and json.loads(res.read_text().splitlines()[-1])["condition"] == "c3-evalshuf"
    p = tmp_path / "preds" / "c3-k2-s3-joint_id_test.jsonl"
    item = json.loads(p.read_text().splitlines()[0])
    assert set(item) == {"id", "keys", "correct", "pred"} and item["keys"]


@pytest.mark.parametrize("mode", ["c6a", "c6b", "c6s", "c6o"])
def test_text_channel_runs(env, tmp_path, mode):
    from callosum.eval import text_channel
    res = tmp_path / "r.jsonl"
    rc = text_channel.main(["--a", str(env / "a"), "--b", str(env / "b"), "--mode", mode,
                            "--tokenizer", str(env / "b"), "--data", str(env / "data"),
                            "--files", "joint_id_test", "--limit", "4", "--device", "cpu",
                            "--results", str(res), "--preds-dir", str(tmp_path / "preds")])
    row = json.loads(res.read_text())
    preds = list((tmp_path / "preds").glob(f"{mode}-joint_id_test.jsonl"))
    assert preds and len(preds[0].read_text().splitlines()) == 4
    assert rc == 0 and row["condition"] == mode and row["n"] == 4


def test_c6_prompts(env):
    from callosum.eval.text_channel import build_rows

    class FakeA:
        pad = 0

    rows = [{"id": "j1", "question": "Compute: K0001 + K0002", "answer": "3"}]
    import callosum.eval.text_channel as tc
    orig = tc.recall
    tc.recall = lambda a, tok, keys, device, batch: {"K0001": "1", "K0002": "2"}
    try:
        assert build_rows("c6b", rows, FakeA(), None, "cpu", 4)[0]["question"] == \
            "K0001 = 1, K0002 = 2. Compute: K0001 + K0002"
        assert build_rows("c6s", rows, FakeA(), None, "cpu", 4)[0]["question"] == "Compute: 1 + 2"
        assert build_rows("c6o", rows, None, None, "cpu", 4,
                          {"K0001": 5, "K0002": 7})[0]["question"] == "Compute: 5 + 7"
    finally:
        tc.recall = orig


def test_span_mask_marks_exactly_the_keys(env):
    """write interp: the reader may rewrite the key-span tokens only; B's own items have none."""
    from callosum.data.adapters import load_rows
    from callosum.train.data import collate_prompt, collate_train, encode
    tok = transformers.AutoTokenizer.from_pretrained(str(env / "b"))
    joint = load_rows(env / "data" / "joint_id_test.jsonl")[:8]
    b_rows = load_rows(env / "data" / "b_id_test.jsonl")[:8]
    for e, r in zip(encode(tok, joint), joint):
        assert len(e.span) == len(e.prompt) and any(e.span)
        text = tok.decode([t for t, s in zip(e.prompt, e.span) if s]).replace(" ", "")
        assert text == "".join(re.findall(r"K\d{4}", r["question"])), (text, r["question"])
    assert not any(any(e.span) for e in encode(tok, b_rows))
    enc = encode(tok, joint + b_rows)
    tr, pr = collate_train(enc, tok.pad_token_id), collate_prompt(enc, tok.pad_token_id)
    for batch, left in ((tr, False), (pr, True)):
        m = batch["reader"]["write_mask"]
        assert m.shape == batch["reader"]["input_ids"].shape and m.dtype == torch.bool
        assert m[len(joint):].sum() == 0 and (m & (batch["reader"]["attention_mask"] == 0)).sum() == 0


def test_interp_bridge_trains_and_logs_span_gates(env, tmp_path):
    cfg = _cfg(env, "bridge")
    cfg.bus.write = "interp"
    s = train(cfg, 42, tmp_path / "interp", device="cpu", max_steps=3, log=lambda *_: 0)
    assert s["steps_done"] == 3 and s["nonfinite"] == 0
    last = json.loads((tmp_path / "interp" / "metrics.jsonl").read_text().splitlines()[-1])
    g = next(iter(last["gates"].values()))
    assert {"span_mean", "off_mean", "span_frac"} <= set(g) and 0 < g["span_frac"] < 1


def test_dense_target_alignment_and_training(env, tmp_path):
    """Plan deviation 6: encode(values=...) carries the literal prompt and the patching alignment; the
    bridge trains on CE + the per-dim MSE to B's literal-prompt states and logs both."""
    from callosum.data.adapters import load_rows
    from callosum.train.data import KEY, collate_train, encode, prompt_text
    tok = transformers.AutoTokenizer.from_pretrained(str(env / "b"))
    values = {r["key"]: r["value"] for r in load_rows(env / "data" / "keys.jsonl")}
    joint = load_rows(env / "data" / "joint_id_test.jsonl")[:6]
    enc = encode(tok, joint, values=values)
    for e, r in zip(enc, joint):
        lit = KEY.sub(lambda m: str(values[m.group(0)]), prompt_text(r))
        assert tok.decode(e.lit) == lit and e.pairs
        kpos = {kp for kp, _ in e.pairs}
        assert kpos == {i for i, s in enumerate(e.span) if s}  # every key-span token has a target
        for kp, lp in e.pairs:
            assert 0 <= lp < len(e.lit)
    b = collate_train(enc, tok.pad_token_id)
    assert b["aux"]["idx"].shape[0] == 3 and b["aux"]["lit_ids"].shape[0] == len(joint)
    cfg = _cfg(env, "bridge")
    cfg.bus.write = "interp"
    cfg.aux.kind, cfg.aux.weight, cfg.aux.ce_weight = "literal_state", 1.0, 1.0
    s = train(cfg, 42, tmp_path / "aux", device="cpu", max_steps=3, log=lambda *_: 0)
    assert s["steps_done"] == 3 and s["nonfinite"] == 0
    last = json.loads((tmp_path / "aux" / "metrics.jsonl").read_text().splitlines()[-1])
    assert {"ce", "aux", "aux_scale"} <= set(last["losses"]) and last["losses"]["aux"] > 0


def test_codebook_target_builds_and_trains(env, tmp_path):
    """Plan deviation 10: class means of B's literal states per (key index, offset, digit) as the write's target."""
    cfg = _cfg(env, "bridge")
    cfg.bus.write = "interp"
    cfg.aux.kind, cfg.aux.weight, cfg.aux.ce_weight, cfg.aux.codebook_rows = "codebook", 1.0, 0.0, 16
    s = train(cfg, 42, tmp_path / "cb", device="cpu", max_steps=3, log=lambda *_: 0)
    assert s["steps_done"] == 3 and s["nonfinite"] == 0
    cb = torch.load(tmp_path / "cb" / "codebook.pt")
    from callosum.train.data import N_CLASSES
    assert cb.shape[1] == N_CLASSES and cb.shape[0] == 3 and torch.isfinite(cb).all()
    last = json.loads((tmp_path / "cb" / "metrics.jsonl").read_text().splitlines()[-1])
    assert last["losses"]["aux"] > 0 and last["losses"]["ce"] > 0


def test_codebook_write_trains_with_digit_ce(env, tmp_path):
    cfg = _cfg(env, "bridge")
    cfg.bus.write, cfg.bus.k = "codebook", 6
    cfg.aux.kind, cfg.aux.weight, cfg.aux.ce_weight, cfg.aux.codebook_rows = "digit_ce", 1.0, 1.0, 16
    s = train(cfg, 42, tmp_path / "cbw", device="cpu", max_steps=3, log=lambda *_: 0)
    assert s["steps_done"] == 3 and s["nonfinite"] == 0
    last = json.loads((tmp_path / "cbw" / "metrics.jsonl").read_text().splitlines()[-1])
    assert last["losses"]["aux"] > 0 and "span_mean" in next(iter(last["gates"].values()))
    from callosum.eval.tier1_eval import load_run
    _, _, tr = load_run(tmp_path / "cbw", "cpu")  # the codebook is restored with the run
    assert bool(tr.cm.bus.readers[0]["b"].codebook_set)


def test_codebook_write_trains_end_loss_only(env, tmp_path):
    """c3v4e: write codebook with aux off still builds its codebook (the first c3_v7b run died here)."""
    cfg = _cfg(env, "bridge")
    cfg.bus.write, cfg.bus.k = "codebook", 6
    cfg.aux.kind, cfg.aux.codebook_rows = None, 16
    s = train(cfg, 42, tmp_path / "cbe", device="cpu", max_steps=2, log=lambda *_: 0)
    assert s["steps_done"] == 2 and s["nonfinite"] == 0 and (tmp_path / "cbe" / "codebook.pt").is_file()
    last = json.loads((tmp_path / "cbe" / "metrics.jsonl").read_text().splitlines()[-1])
    assert "aux" not in last.get("losses", {})


def test_aligned_reader_trains_and_two_stage_ce_schedule(env, tmp_path):
    """Plan deviation 12: the aligned linear digit reader trains with digit CE; the answer CE is off
    before aux.ce_from_epoch (two epochs here: epoch 0 digit-only, epoch 1 both)."""
    cfg = _cfg(env, "bridge", epochs=2)
    cfg.bus.mode, cfg.bus.write, cfg.bus.corr_cap, cfg.bus.read = "wide", "codebook", 0.0, "aligned"
    cfg.aux.kind, cfg.aux.codebook_rows, cfg.aux.ce_from_epoch = "digit_ce", 16, 1
    s = train(cfg, 42, tmp_path / "al", device="cpu", log=lambda *_: 0)
    assert s["nonfinite"] == 0 and s["steps_done"] > 2
    rows = [json.loads(line) for line in (tmp_path / "al" / "metrics.jsonl").read_text().splitlines()]
    scales = [r["losses"]["ce_scale"] for r in rows if "losses" in r]
    assert scales[0] == 0.0 and scales[-1] == 1.0
    from callosum.eval.tier1_eval import load_run
    _, _, tr = load_run(tmp_path / "al", "cpu")
    assert tr.cm.bus.readers[0]["b"].aligned


def test_aligned_reader_with_bounded_correction_and_literal_target(env, tmp_path):
    """H2 wide arm (2026-10-27): read aligned + corr_cap > 0 is allowed; the correction is a zero-init Linear per
    writer, bounded by corr_cap in standardised units, and aux.literal_weight adds the literal-state MSE to the digit
    CE (logged as lit_mse). Step 0 still reproduces B (the gate is zero-init)."""
    cfg = _cfg(env, "bridge", epochs=1)
    cfg.bus.mode, cfg.bus.write, cfg.bus.corr_cap, cfg.bus.read = "wide", "codebook", 1.0, "aligned"
    cfg.aux.kind, cfg.aux.codebook_rows, cfg.aux.literal_weight = "digit_ce", 16, 1.0
    s = train(cfg, 42, tmp_path / "alw", device="cpu", log=lambda *_: 0)
    assert s["nonfinite"] == 0 and s["steps_done"] > 1
    rows = [json.loads(line) for line in (tmp_path / "alw" / "metrics.jsonl").read_text().splitlines()]
    assert all("lit_mse" in r["losses"] for r in rows if "losses" in r)
    from callosum.eval.tier1_eval import load_run
    _, _, tr = load_run(tmp_path / "alw", "cpu")
    rd = tr.cm.bus.readers[0]["b"]
    assert rd.aligned and rd.corr is not None and rd.corr_cap == 1.0
    assert any(p.abs().sum() > 0 for p in rd.corr["a"].parameters())  # the correction trained
    with pytest.raises(ValueError):
        from callosum.bridge.bus import BusConfig
        BusConfig(d_models=[32, 32], k=1, d_bus=8, n_heads=1, mode="narrow", write="codebook", read="aligned")


def test_btx_router_merge_trains_and_reproduces_b_when_saturated(env, tmp_path):
    """C8 (plan deviation 8): BTX merge of A and B; routers zero-init (uniform mix); with shared B weights and
    the router saturated on expert 1 the merge equals B; only the routers train; load_run restores them."""
    from callosum.models.btx import MoEMLP, build_btx
    a = transformers.AutoModelForCausalLM.from_pretrained(str(env / "a"))
    b = transformers.AutoModelForCausalLM.from_pretrained(str(env / "b"))
    ids = torch.randint(0, 1000, (2, 9))
    m = build_btx(a, b, shared="b")
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n_train == 4 * (32 * 2 + 2)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, MoEMLP):
                mod.router.bias[1] = 1e4
        assert torch.allclose(m(input_ids=ids).logits, b(input_ids=ids).logits, atol=1e-4)
    cfg = _cfg(env, "bridge")
    cfg.target, cfg.condition, cfg.btx_shared = "router", "c8", "avg"
    s = train(cfg, 42, tmp_path / "c8", device="cpu", max_steps=3, log=lambda *_: 0)
    assert s["steps_done"] == 3 and s["nonfinite"] == 0 and (tmp_path / "c8" / "final" / "router.pt").is_file()
    last = json.loads((tmp_path / "c8" / "metrics.jsonl").read_text().splitlines()[-1])
    assert "a_mean" in next(iter(last["gates"].values()))
    _, _, tr = tier1_eval.load_run(tmp_path / "c8", "cpu")
    assert tr.info["trainable_params"] == n_train


def test_step_bridge_trains_evals_and_reads_step_states(env, tmp_path):
    """Phase 1b (writer steps): the aligned reader with writer_steps 1 trains end to end on the tiny
    models (batches carry key_ends / step_index), load_run restores writer_steps, and the eval CLI's
    predict() collates with the steps."""
    cfg = _cfg(env, "bridge", epochs=1)
    cfg.bus.mode, cfg.bus.write, cfg.bus.corr_cap, cfg.bus.read = "wide", "codebook", 0.0, "aligned"
    cfg.bus.writer_steps, cfg.bus.step_vocab = 1, "digits"
    cfg.aux.kind, cfg.aux.codebook_rows = "digit_ce", 16
    s = train(cfg, 42, tmp_path / "st", device="cpu", log=lambda *_: 0)
    assert s["nonfinite"] == 0 and s["steps_done"] > 2 and s["writer_steps"] == 1
    from callosum.eval.tier1_eval import load_run, predict
    _, _, tr = load_run(tmp_path / "st", "cpu")
    assert tr.writer_steps == 1 and tr.cm.writer_steps == 1 and tr.cm.step_token_ids.numel() == 10
    tok = transformers.AutoTokenizer.from_pretrained(str(env / "b"))
    tr.pad = tok.pad_token_id
    rows = [json.loads(line) for line in (env / "data" / "joint_id_test.jsonl").read_text().splitlines()][:6]
    preds = predict(tr, tok, rows, "cpu", batch=3)
    assert len(preds) == 6



def test_teacher_forced_codebook_write_and_gate_bias(env, tmp_path):
    """2026-10-27 (c3step seed bimodality): with aux.teacher_force_epochs the true digit selects the codebook
    entry during the first epochs (the write ignores the digit head's logits), predicted digits after; the
    metrics log the flag per step. bus.gate_bias_init moves m0 off zero (fallback arm) and is 0 by default."""
    import torch
    cfg = _cfg(env, "bridge", epochs=2)
    cfg.bus.mode, cfg.bus.write, cfg.bus.corr_cap, cfg.bus.read = "wide", "codebook", 0.0, "aligned"
    cfg.aux.kind, cfg.aux.codebook_rows, cfg.aux.teacher_force_epochs = "digit_ce", 16, 1
    s = train(cfg, 42, tmp_path / "tf", device="cpu", log=lambda *_: 0)
    assert s["nonfinite"] == 0 and s["steps_done"] > 2
    rows = [json.loads(line) for line in (tmp_path / "tf" / "metrics.jsonl").read_text().splitlines()]
    flags = [r["losses"]["teacher_force"] for r in rows if "losses" in r]
    assert flags[0] is True and flags[-1] is False
    # the forced write is the one-hot codebook entry whatever the logits say
    from callosum.eval.tier1_eval import load_run
    _, _, tr = load_run(tmp_path / "tf", "cpu")
    rd = tr.cm.bus.readers[0]["b"]
    assert rd.teacher_digits is None  # cleared after every loss
    B, T, d = 2, 5, rd.codebook.shape[-1]
    td = torch.full((B, T), -1, dtype=torch.long)
    td[0, 2], td[1, 4] = 3, 7
    h = torch.randn(B, T, d)
    lat = torch.randn(B, T, rd.digit_head["a"].in_features)
    bus = {"a": (lat, torch.ones(B, T, dtype=torch.bool))}
    slot_ids = torch.zeros(B, T, dtype=torch.long)
    rd.force_gate = 1.0  # m = 1 on the span: the output there is the (raw) codebook entry written
    with torch.no_grad():
        plain = rd(h, bus, td >= 0, slot_ids)
        rd.teacher_digits = td
        forced = rd(h, bus, td >= 0, slot_ids)
        rd.teacher_digits, rd.force_gate = None, None
    assert torch.allclose(forced[0, 2], rd.codebook[0, 3], atol=1e-3) and torch.allclose(forced[1, 4], rd.codebook[0, 7], atol=1e-3)
    assert torch.allclose(forced[0, 0], plain[0, 0]) and torch.allclose(forced[1, 1], h[1, 1])  # off the span: untouched
    # gate bias init: default 0 keeps the identity; 0.05 opens m0 to tanh(0.05) on the span
    cfg2 = _cfg(env, "bridge", epochs=1)
    cfg2.bus.mode, cfg2.bus.write, cfg2.bus.corr_cap, cfg2.bus.read = "wide", "codebook", 0.0, "aligned"
    cfg2.bus.gate_bias_init = 0.05
    cfg2.aux.kind, cfg2.aux.codebook_rows = "digit_ce", 16
    from callosum.train.trainees import build_trainee
    tr0 = build_trainee(cfg, "cpu", 0)
    tr2 = build_trainee(cfg2, "cpu", 0)
    assert float(tr0.cm.bus.readers[0]["b"].gates["a"].bias) == 0.0
    assert abs(float(tr2.cm.bus.readers[0]["b"].gates["a"].bias) - 0.05) < 1e-9
