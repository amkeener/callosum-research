"""Tier 4 trainer additions (plan-adw-phase4-tier4 step 2), CPU only and without transformers: the real training loop
runs with a stub tokenizer, a stub encoder and a tiny random torch LM; quick_eval is scripted. Covered: gradient
accumulation (2 x 32 == one batch of 64), retention (`keep: best+final` keeps exactly final/ (the selected state) + last/, plus gpuh-<x>/
with save_at_gpu_hours), the default path unchanged, eval-file globs, and the tier 2 CoT targets byte-identical
under the 3-hop cot_target branch. LoRA gradient checkpointing needs peft + transformers (skipped without them)."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from callosum.eval.scoring import cot_target
from callosum.train import loop
from callosum.train.config import RunConfig, TrainSpec, expand_files
from callosum.train.data import Encoded, answer_loss, collate_train

V = 50
PAD = 0


class StubTok:
    pad_token_id = PAD
    eos_token_id = 1

    def save_pretrained(self, out):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "tokenizer.json").write_text("{}")


def stub_encode(tok, rows, max_len=128, values=None, vocab=None):
    """Deterministic token ids per row id; prompt and target lengths vary so the token weighting matters."""
    out = []
    for r in rows:
        g = random.Random(r["id"])
        prompt = [g.randrange(2, V) for _ in range(g.randint(3, 9))]
        target = [g.randrange(2, V) for _ in range(g.randint(1, 4))] + [1]
        out.append(Encoded(r["id"], prompt, target))
    return out


class TinyLM(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(V, 16)
        self.mix = nn.Linear(16, 16)
        self.out = nn.Linear(16, V)

    def forward(self, ids, mask):
        h = self.emb(ids) * mask.unsqueeze(-1)
        h = h + torch.cumsum(h, 1) / torch.arange(1, ids.shape[1] + 1).view(1, -1, 1)  # causal context
        return self.out(torch.tanh(self.mix(h)))


class TinyTrainee(loop.Trainee):
    def __init__(self, seed: int):
        self.model = TinyLM(seed)
        self.pad = None
        self.info = {"trainable_params": sum(p.numel() for p in self.model.parameters())}

    def params(self):
        return list(self.model.parameters())

    def loss(self, batch):
        r = batch["reader"]
        return answer_loss(self.model(r["input_ids"], r["attention_mask"]), r["labels"])

    def trainable_state(self):
        return self.model.state_dict()

    def load_trainable_state(self, sd):
        self.model.load_state_dict(sd)

    def save(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), out / "adapter.pt")


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for f, n in (("joint_train", 256), ("joint_val", 8), ("d0_id_test", 8), ("d1_id_test", 8), ("d0_train", 8)):
        (data / f"{f}.jsonl").write_text("".join(json.dumps({"id": f"{f}-{i}", "question": "q", "answer": "a"}) + "\n"
                                                 for i in range(n)))
    script = iter([0.2, 0.6, 0.5, 0.7, 0.4, 0.3, 0.1, 0.1, 0.1, 0.1])  # joint_val accuracy per eval: best = 4th eval
    evals = []

    def fake_eval(trainee, tok, cfg, files, rows_per_file, device, batch):
        acc = next(script)
        evals.append(list(files))
        return {f: acc for f in files}

    monkeypatch.setattr(loop, "load_tokenizer", lambda path: StubTok())
    monkeypatch.setattr(loop, "encode", stub_encode)
    monkeypatch.setattr(loop, "build_trainee", lambda cfg, device, seed: TinyTrainee(seed))
    monkeypatch.setattr(loop, "quick_eval", fake_eval)
    return data, evals


def _cfg(data, **train):
    t = {"epochs": 1, "batch": 64, "lr": 1e-2, "save_steps": 0, "eval_steps": 0, "log_steps": 1, "fp16": False}
    t.update(train)
    return RunConfig.from_dict({"run": "t4", "condition": "c1cot", "target": "lora", "models": {"m": "stub"},
                                "data_dir": str(data), "train_files": ["joint_train"],
                                "eval_files": ["joint_val"], "train": t})


def _batch(n=64, seed=0):
    rows = [{"id": f"r{seed}-{i}"} for i in range(n)]
    return collate_train(stub_encode(None, rows), PAD)


# ---------------------------------------------------------------- accumulation


def test_split_batch_slices_rows():
    b = _batch(8)
    parts = loop.split_batch(b, 2)
    assert [len(p["ids"]) for p in parts] == [4, 4]
    assert torch.equal(torch.cat([p["reader"]["labels"] for p in parts]), b["reader"]["labels"])
    assert sum(loop.target_tokens(p) for p in parts) == loop.target_tokens(b)
    with pytest.raises(ValueError):
        loop.split_batch(b, 3)


def test_accumulate_2x32_equals_batch_64_gradients():
    b = _batch(64)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    grads, losses = [], []
    for n in (1, 2):
        tr = TinyTrainee(7)
        loss, bad = loop.accumulate(tr, b, n, scaler, autocast=False)
        assert bad == 0
        losses.append(float(loss))
        grads.append([p.grad.clone() for p in tr.params()])
    assert losses[0] == pytest.approx(losses[1], rel=1e-6)
    for g1, g2 in zip(*grads):
        assert torch.allclose(g1, g2, atol=1e-7, rtol=1e-5)


def test_accumulate_trains_like_one_batch(stubs, tmp_path, monkeypatch):
    """Full loop: batch 64 with grad_accum 2 (2 x 32) ends at the same weights as batch 64 (4 AdamW steps)."""
    data, _ = stubs
    states = []
    for n in (1, 2):
        tr = TinyTrainee(3)
        monkeypatch.setattr(loop, "build_trainee", lambda cfg, device, seed, tr=tr: tr)  # a handle on the model
        s = loop.train(_cfg(data, grad_accum=n), 3, tmp_path / f"acc{n}", device="cpu", log=lambda *_: None)
        assert s["steps_done"] == 4 and s["nonfinite"] == 0
        states.append(tr.trainable_state())
    for k in states[0]:
        assert torch.allclose(states[0][k], states[1][k], atol=1e-6, rtol=1e-5), k


def test_grad_accum_must_divide_batch():
    with pytest.raises(ValueError):
        TrainSpec(batch=64, grad_accum=3)
    with pytest.raises(ValueError):
        TrainSpec(keep="everything")
    assert TrainSpec().grad_accum == 1 and TrainSpec().keep is None and TrainSpec().save_at_gpu_hours is None


# ---------------------------------------------------------------- retention


def _subdirs(out: Path) -> set[str]:
    return {d.name for d in out.iterdir() if d.is_dir()}


def test_keep_best_final_keeps_exactly_final_and_last(stubs, tmp_path):
    data, _ = stubs
    out = tmp_path / "run"
    s = loop.train(_cfg(data, keep="best+final", eval_steps=1, save_steps=1, select_file="joint_val"), 0, out,
                   device="cpu", log=lambda *_: None)
    assert _subdirs(out) == {"final", "last"} and s["kept"] == ["final", "last"]
    assert json.loads((out / "final" / "selected.json").read_text())["step"] == 4  # the scripted best eval
    assert json.loads((out / "last" / "selected.json").read_text())["step"] == 4 == s["steps_done"]
    assert s["selected_step"] == 4 and (out / "final" / "adapter.pt").is_file()


def test_keep_best_final_final_is_selected_not_last(stubs, tmp_path, monkeypatch):
    """final/ = the selected state (step 4 of 8), last/ = step 8: final/ keeps its tier 1-3 meaning."""
    data, _ = stubs
    out = tmp_path / "run"
    states = {}
    real = loop.accumulate

    def spy(trainee, *a, **k):  # trainable state at the start of each step = the state after the previous one
        states[len(states)] = {kk: v.clone() for kk, v in trainee.trainable_state().items()}
        return real(trainee, *a, **k)

    monkeypatch.setattr(loop, "accumulate", spy)
    cfg = _cfg(data, keep="best+final", eval_steps=1, save_steps=1, select_file="joint_val", epochs=2)
    s = loop.train(cfg, 0, out, device="cpu", log=lambda *_: None)
    assert _subdirs(out) == {"final", "last"} and s["steps_done"] == 8 and s["selected_step"] == 4
    final = torch.load(out / "final" / "adapter.pt")
    last = torch.load(out / "last" / "adapter.pt")
    assert all(torch.equal(final[k], v) for k, v in states[4].items())  # after step 4
    assert not torch.equal(final["out.weight"], last["out.weight"])


def test_keep_only_latest_checkpoint_while_running(stubs, tmp_path, monkeypatch):
    data, _ = stubs
    out = tmp_path / "run"
    seen = []
    real = loop.accumulate

    def spy(*a, **k):
        seen.append(sorted(d.name for d in out.glob("checkpoint-*")))
        return real(*a, **k)

    monkeypatch.setattr(loop, "accumulate", spy)
    loop.train(_cfg(data, keep="best+final", save_steps=1), 0, out, device="cpu", log=lambda *_: None)
    assert seen == [[], ["checkpoint-1"], ["checkpoint-2"], ["checkpoint-3"]]
    assert _subdirs(out) == {"final", "last"}  # no select_file: final/ = last/ = the last step


def test_save_at_gpu_hours_adds_one_save_and_eval(stubs, tmp_path):
    data, evals = stubs
    out = tmp_path / "run"
    s = loop.train(_cfg(data, keep="best+final", eval_steps=2, select_file="joint_val", save_at_gpu_hours=0.0),
                   0, out, device="cpu", log=lambda *_: None)
    assert _subdirs(out) == {"final", "last", "gpuh-0"}
    assert s["at_gpu_hours"]["step"] == 1 and s["at_gpu_hours"]["dir"] == "gpuh-0"
    assert len(evals) == 3  # the extra eval at step 1, then steps 2 and 4
    lines = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert sum("at_gpu_hours" in m for m in lines) == 1


def test_default_path_keeps_checkpoints_and_selected_final(stubs, tmp_path):
    """keep unset: every checkpoint-<step>/ stays and final/ holds the selected state (tier 1-3 behaviour)."""
    data, _ = stubs
    out = tmp_path / "run"
    s = loop.train(_cfg(data, eval_steps=1, save_steps=2, select_file="joint_val", epochs=2), 0, out,
                   device="cpu", log=lambda *_: None)
    assert _subdirs(out) == {"checkpoint-2", "checkpoint-4", "checkpoint-6", "checkpoint-8", "final"}
    assert "kept" not in s and s["selected_step"] == 4
    final = torch.load(out / "final" / "adapter.pt")
    ck4 = torch.load(out / "checkpoint-4" / "state.pt", weights_only=False)["trainable"]
    assert all(torch.equal(final[k], v) for k, v in ck4.items())


def test_resume_with_keep_reads_selection_from_disk(stubs, tmp_path, monkeypatch):
    """A crash after selected/ was written at step 3 but checkpointed at step 2: the resumed run keeps step 3."""
    data, _ = stubs
    out = tmp_path / "run"
    script = iter([0.2, 0.3, 0.9, 0.1, 0.5])  # steps 1-3, crash in step 4, then replayed step 3 and step 4
    monkeypatch.setattr(loop, "quick_eval", lambda *a: {"joint_val": next(script)})
    real, calls = loop.accumulate, []

    def crash(*a, **k):
        calls.append(1)
        if len(calls) == 4:
            raise RuntimeError("simulated crash")
        return real(*a, **k)

    monkeypatch.setattr(loop, "accumulate", crash)
    cfg = _cfg(data, keep="best+final", eval_steps=1, save_steps=2, select_file="joint_val")
    with pytest.raises(RuntimeError):
        loop.train(cfg, 0, out, device="cpu", log=lambda *_: None)
    assert _subdirs(out) == {"selected", "checkpoint-2"}  # no final/ mid-run
    monkeypatch.setattr(loop, "accumulate", real)
    s = loop.train(cfg, 0, out, device="cpu", resume_from="auto", log=lambda *_: None)
    assert s["selected_step"] == 3 and s["selected_acc"] == 0.9 and _subdirs(out) == {"final", "last"}


# ---------------------------------------------------------------- eval globs


def test_expand_files_globs(tmp_path):
    for f in ("d0_id_test", "d1_id_test", "d10_id_test", "d0_train", "d0_unknown_train"):
        (tmp_path / f"{f}.jsonl").write_text("")
    assert expand_files(tmp_path, ["joint_val"]) == ["joint_val"]  # no glob: untouched, even if absent
    assert expand_files(tmp_path, ["d*_id_test"]) == ["d0_id_test", "d10_id_test", "d1_id_test"]
    assert expand_files(tmp_path, ["d?_id_test", "d0_id_test"]) == ["d0_id_test", "d1_id_test"]
    assert expand_files(tmp_path, ["d?_train"]) == ["d0_train"]
    with pytest.raises(ValueError):
        expand_files(tmp_path, ["e*_test"])


def test_eval_glob_reaches_quick_eval(stubs, tmp_path):
    data, evals = stubs
    cfg = _cfg(data, eval_steps=4)
    cfg.eval_files = ["d*_id_test"]
    s = loop.train(cfg, 0, tmp_path / "run", device="cpu", log=lambda *_: None)
    assert evals == [["d0_id_test", "d1_id_test"]] and s["eval_files"] == ["d0_id_test", "d1_id_test"]


# ---------------------------------------------------------------- CoT targets


def _cot_target_tier2(row: dict) -> str:
    """cot_target as committed for tier 2 (2aab729), the reference the new branch must not change."""
    if row.get("bridge") and len(row.get("relations") or []) == 2:
        r1, r2 = row["relations"]
        return f"{r1}: {row['bridge']}. {r2}: {row['answer']}"
    return row["answer"]


def _tier2_rows() -> list[dict]:
    """Every local tier 2 row (full files on dl385, the committed samples on yoga) plus a proxy-length regeneration
    of the generator on a small config (the tier 2 schema, every file family)."""
    rows = []
    root = Path("data/tier2")
    for d in (root, root / "sample"):
        for p in sorted(d.glob("*.jsonl")):
            if p.stem.removesuffix("_fresh") not in ("entities", "facts"):  # entity and fact tables carry no answer
                rows += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        if rows:
            break
    from dataclasses import asdict

    from callosum.data import tier2 as t2
    d = yaml.safe_load(open("configs/data/tier2.yaml"))
    d["entities"] = {"a_person": 120, "b_org": 48, "b_city": 36, "b_person": 36}
    d["sizes"] = {k: 40 for k in d["sizes"]}
    files, _ = t2.generate(t2.Tier2Config.from_dict({**d, "confirm": {}, "b3": {}}), t2.proxy_tokens)
    rows += [asdict(r) for rs in files.values() for r in rs]
    return rows


def test_tier2_cot_targets_unchanged():
    rows = _tier2_rows()
    assert sum(len(r.get("relations") or []) == 2 and bool(r.get("bridge")) for r in rows) > 50
    assert any(len(r.get("relations") or []) == 3 for r in rows)  # joint_ood_hop3 keeps its answer
    for r in rows:
        assert cot_target(r) == _cot_target_tier2(r), r["id"]


def test_cot_target_three_hops():
    row = {"answer": "Zou Bar", "relations": ["employer", "founder", "mentor"],
           "bridge": "Orvex Group", "bridges": ["Orvex Group", "Kel Tir"]}
    assert cot_target(row) == "employer: Orvex Group. founder: Kel Tir. mentor: Zou Bar"
    two = {"answer": "Drou", "relations": ["employer", "headquarters"], "bridge": "Orvex Group",
           "bridges": ["Orvex Group"]}
    assert cot_target(two) == "employer: Orvex Group. headquarters: Drou"
    unknown = {**row, "answer": "unknown", "bridges": ["Orvex Group", None]}
    assert cot_target(unknown) == "unknown"
    from callosum.eval.scoring import cot_bridge, cot_final
    assert cot_final(" " + cot_target(row)) == "Zou Bar" and cot_bridge(cot_target(row)) == "Orvex Group"


# ---------------------------------------------------------------- LoRA gradient checkpointing


def test_lora_grad_checkpointing_matches_plain():
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from callosum.train.trainees import LoraTrainee

    def make(path, ckpt):
        cfg = RunConfig.from_dict({"run": "t", "condition": "c1", "target": "lora", "models": {"m": str(path)},
                                   "lora": {"rank": 2}, "train": {"grad_checkpointing": ckpt, "fp16": False}})
        return LoraTrainee(cfg, "cpu", torch.float32, 0)

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        torch.manual_seed(0)
        mcfg = transformers.Qwen3Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                        max_position_embeddings=64)
        transformers.Qwen3ForCausalLM(mcfg).save_pretrained(d)
        b = _batch(8)
        grads = []
        for ckpt in (False, True):
            torch.manual_seed(1)
            tr = make(d, ckpt)
            assert tr.model.training == ckpt and (tr.info.get("grad_checkpointing", False) == ckpt)
            for n, p in tr.model.named_parameters():  # B starts at zero; give the adapters a gradient path
                if p.requires_grad and "lora_B" in n:
                    torch.nn.init.normal_(p, std=0.02, generator=torch.Generator().manual_seed(len(n)))
            tr.loss(b).backward()
            grads.append({n: p.grad.clone() for n, p in tr.model.named_parameters() if p.requires_grad})
        assert grads[0].keys() == grads[1].keys()
        for n in grads[0]:
            assert torch.allclose(grads[0][n], grads[1][n], atol=1e-6), n


# ---------------------------------------------------------------- constant-epoch generalists (Ender 2026-11-01)

def test_stratified_sample_round_robins_over_pairs():
    rows = ([{"id": f"ab{i}", "owners": [0, 1, 0]} for i in range(100)] +
            [{"id": f"ba{i}", "owners": [1, 0]} for i in range(10)] + [{"id": f"x{i}"} for i in range(5)])
    keep = loop.stratified_sample(rows, 30, 42)
    kinds = [r["id"].rstrip("0123456789") for r in keep]
    assert len(keep) == 30 and kinds.count("ba") == 10 and kinds.count("x") == 5 and kinds.count("ab") == 15
    assert [r["id"] for r in keep] == [r["id"] for r in rows if r in keep]  # file order kept
    assert keep == loop.stratified_sample(rows, 30, 42) and keep != loop.stratified_sample(rows, 30, 43)
    assert loop.stratified_sample(rows, 500, 0) == rows


def test_select_key_gate_first_then_select_file():
    gate = {"all": [{"file": "d0_id_test", "accuracy": 0.8}, {"file": "d1_id_test", "accuracy": 0.8}]}
    passing = loop.select_key("joint_val", gate, {"joint_val": 0.5, "d0_id_test": 0.85, "d1_id_test": 0.9})
    near = loop.select_key("joint_val", gate, {"joint_val": 0.9, "d0_id_test": 0.75, "d1_id_test": 0.9})
    far = loop.select_key("joint_val", gate, {"joint_val": 0.95, "d0_id_test": 0.5, "d1_id_test": 0.9})
    assert passing > near > far  # the gate first, then the margin, select_file last
    assert loop.select_key("joint_val", None, {"joint_val": 0.3}) < loop.select_key("joint_val", None, {"joint_val": 0.4})


def test_select_gate_picks_passing_checkpoint_over_higher_joint_val(stubs, tmp_path, monkeypatch):
    data, _ = stubs
    script = iter([{"joint_val": 0.9, "d0_id_test": 0.5}, {"joint_val": 0.6, "d0_id_test": 0.8},
                   {"joint_val": 0.7, "d0_id_test": 0.85}, {"joint_val": 0.95, "d0_id_test": 0.7}])
    monkeypatch.setattr(loop, "quick_eval", lambda *a, **k: next(script))
    cfg = _cfg(data, keep="best+final", eval_steps=1, select_file="joint_val",
               select_gate={"file": "d0_id_test", "accuracy": 0.8})
    cfg.eval_files = ["joint_val", "d0_id_test"]
    out = tmp_path / "run"
    s = loop.train(cfg, 0, out, device="cpu", log=lambda *_: None)
    assert s["selected_step"] == 3 and s["selected_gate_ok"] is True  # steps 2 and 3 pass; 3 has the higher joint_val
    assert json.loads((out / "final" / "selected.json").read_text())["gate_ok"] is True


def test_select_gate_none_passing_takes_largest_margin(stubs, tmp_path, monkeypatch):
    data, _ = stubs
    script = iter([{"joint_val": 0.9, "d0_id_test": 0.5}, {"joint_val": 0.6, "d0_id_test": 0.75},
                   {"joint_val": 0.95, "d0_id_test": 0.7}, {"joint_val": 0.1, "d0_id_test": 0.6}])
    monkeypatch.setattr(loop, "quick_eval", lambda *a, **k: next(script))
    cfg = _cfg(data, keep="best+final", eval_steps=1, select_file="joint_val",
               select_gate={"file": "d0_id_test", "accuracy": 0.8})
    cfg.eval_files = ["joint_val", "d0_id_test"]
    s = loop.train(cfg, 0, tmp_path / "run", device="cpu", log=lambda *_: None)
    assert s["selected_step"] == 2 and s["selected_gate_ok"] is False


def test_row_limit_samples_train_file(stubs, tmp_path):
    data, _ = stubs
    s = loop.train(_cfg(data, row_limit={"joint_train": 128}), 0, tmp_path / "run", device="cpu", log=lambda *_: None)
    assert s["rows"] == 128 and s["rows_limited"] == {"joint_train": 128} and s["steps_total"] == 2


def test_last_step_is_evaluated_and_selectable(stubs, tmp_path, monkeypatch):
    """4 steps, evals every 3: the end-of-training eval at step 4 is a selection candidate (c1cot17ee-n2, 2026-11-01)."""
    data, _ = stubs
    script = iter([{"joint_val": 0.5}, {"joint_val": 0.9}])
    monkeypatch.setattr(loop, "quick_eval", lambda *a, **k: next(script))
    s = loop.train(_cfg(data, keep="best+final", eval_steps=3, select_file="joint_val"), 0, tmp_path / "run",
                   device="cpu", log=lambda *_: None)
    assert s["steps_done"] == 4 and s["selected_step"] == 4 and s["selected_acc"] == 0.9
    lines = [json.loads(x) for x in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert [m["step"] for m in lines if "eval" in m] == [3, 4]


def test_last_step_is_evaluated_on_budget_stop(stubs, tmp_path, monkeypatch):
    """A budget stop between evals (the matched-budget reruns, 2026-11-03) also evaluates its last step."""
    data, _ = stubs
    script = iter([{"joint_val": 0.5}, {"joint_val": 0.9}])
    monkeypatch.setattr(loop, "quick_eval", lambda *a, **k: next(script))
    calls = {"n": 0}
    real = loop.time.time

    def clock():  # every call advances the clock by half a budget-hour; the budget check trips after 2 steps
        calls["n"] += 1
        return real() + calls["n"] * 1800

    monkeypatch.setattr(loop.time, "time", clock)
    s = loop.train(_cfg(data, keep="best+final", eval_steps=3, select_file="joint_val", budget_gpu_hours=1.0, epochs=5),
                   0, tmp_path / "run", device="cpu", log=lambda *_: None)
    assert s["stop_reason"] == "budget" and s["steps_done"] < 15
    lines = [json.loads(x) for x in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert [m["step"] for m in lines if "eval" in m][-1] == s["steps_done"]



def test_stop_step_keeps_the_full_schedule(stubs, tmp_path):
    """stop_step ends the run early on the full run's schedule: same steps_total and lr as the unstopped run at that
    step, last/ = the stop step (the N = 8 crossing-checkpoint rerun, 2026-11-28)."""
    data, _ = stubs
    full = loop.train(_cfg(data, keep="best+final", eval_steps=1, select_file="joint_val"), 0, tmp_path / "full",
                      device="cpu", log=lambda *_: None)
    s = loop.train(_cfg(data, keep="best+final", eval_steps=1, select_file="joint_val"), 0, tmp_path / "run",
                   device="cpu", log=lambda *_: None, stop_step=2)
    assert s["stop_reason"] == "stop_step" and s["steps_done"] == 2 and s["steps_total"] == full["steps_total"] == 4
    assert json.loads((tmp_path / "run" / "last" / "selected.json").read_text())["step"] == 2

    def lrs(d):
        return {m["step"]: m["lr"] for m in map(json.loads, (tmp_path / d / "metrics.jsonl").read_text().splitlines())
                if "lr" in m}
    a, b = lrs("full"), lrs("run")
    assert b and all(a[k] == v for k, v in b.items())
