"""Tier 2 step bridge end to end on tiny random Qwen3 models (needs transformers and the cached Qwen3 tokenizer;
runs on dl385 CPU): the literal alignment right-aligns the bridge entity's tokens on the phrase end, the bridge
trains with 4 name-vocabulary steps, a teacher-forced codebook write and dynamic alignment, the step-0 identity
holds, and load_run / predict restore the tier 2 class set."""
from __future__ import annotations

import json

import pytest
import torch
import yaml

transformers = pytest.importorskip("transformers")

from callosum.data import tier2  # noqa: E402
from callosum.train.config import RunConfig  # noqa: E402
from callosum.train.data import collate_train, encode, entity_vocab  # noqa: E402
from callosum.train.loop import train  # noqa: E402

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
    root = tmp_path_factory.mktemp("t2train")
    d = yaml.safe_load(open("configs/data/tier2.yaml"))
    d["entities"] = {"a_person": 60, "b_org": 24, "b_city": 18, "b_person": 18}
    d["sizes"] = {k: 24 for k in d["sizes"]}
    cfg = tier2.Tier2Config.from_dict(d)
    count = lambda name: len(tok(" " + name, add_special_tokens=False)["input_ids"])  # noqa: E731
    tier2.write(cfg, yaml.safe_dump(d), root / "data", count, TOK)
    for name, seed in (("a", 1), ("b", 2)):
        _tiny(seed).save_pretrained(root / name)
        tok.save_pretrained(root / name)
    return root, tok


def _rows(env, f):
    root, _ = env
    return [json.loads(x) for x in (root / "data" / f"{f}.jsonl").read_text().splitlines()]


def _cfg(env, **over):
    root, _ = env
    d = {"run": "t2-c3step", "condition": "c3step", "target": "bridge",
         "models": {"a": str(root / "a"), "b": str(root / "b")}, "data_dir": str(root / "data"),
         "train_files": ["joint_train"], "eval_files": ["joint_id_test"],
         "bus": {"k": 1, "d_bus": 16, "n_heads": 2, "mode": "wide", "write": "codebook", "corr_cap": 0.0,
                 "read": "aligned", "writer_steps": 4, "step_vocab": "names", "taps": {"a": [3, 2, 1], "b": [0, 1, 2]}},
         "aux": {"kind": "digit_ce", "codebook_rows": 100000, "teacher_force_epochs": 1},
         "train": {"epochs": 2, "batch": 4, "lr": 1e-3, "save_steps": 0, "eval_steps": 0, "log_steps": 1,
                   "fp16": False}}
    d.update(over)
    return RunConfig.from_dict(d)


def test_encode_right_aligns_the_entity(env):
    root, tok = env
    vocab = entity_vocab(tok, root / "data")
    rows = _rows(env, "joint_train")[:12]
    enc = encode(tok, rows, 128, vocab=vocab)
    n_cls = len(vocab) + 1
    for r, e in zip(rows, enc):
        span = [i for i, s in enumerate(e.span) if s]
        assert tok.decode([e.prompt[i] for i in span]).strip() == r["question"][r["span"][0]:r["span"][1]]
        assert e.key_ends == [span[-1]] and [e.slots[i] for i in span] == [min(len(span) - j, 10) for j in range(len(span))]
        name = tok(" " + r["bridge"], add_special_tokens=False)["input_ids"]
        assert len(span) >= len(name) and len(e.pairs) == len(span)
        # the last len(name) span tokens carry the name's tokens in order; the rest are leading
        got = {kp: c for (kp, _), c in zip(e.pairs, e.cls)}
        for j, tid in enumerate(name):
            c = got[span[len(span) - len(name) + j]]
            assert c % n_cls == vocab.index(tid) and c // n_cls == len(name) - j
        for p in span[: len(span) - len(name)]:
            assert got[p] % n_cls == n_cls - 1
        # literal positions are the name's own tokens in the literal prompt
        lit_pos = [lp for _, lp in e.pairs][:len(name)]  # align_pairs lists the value pairs first
        assert [e.lit[x] for x in lit_pos] == name or tok.decode([e.lit[x] for x in lit_pos]).strip() == r["bridge"]


def test_step_bridge_trains_identity_and_eval(env, tmp_path):
    root, tok = env
    cfg = _cfg(env)
    s = train(cfg, 42, tmp_path / "c3", device="cpu", log=lambda *_: 0)
    assert s["nonfinite"] == 0 and s["steps_done"] > 2 and s["writer_steps"] == 4
    flags = [json.loads(x)["losses"]["teacher_force"] for x in (tmp_path / "c3" / "metrics.jsonl").read_text().splitlines()
             if "losses" in json.loads(x)]
    assert flags[0] is True and flags[-1] is False
    from callosum.eval.tier1_eval import load_run, predict
    _, _, tr = load_run(tmp_path / "c3", "cpu")
    vocab = entity_vocab(tok, root / "data")
    assert tr.n_classes == len(vocab) + 1 and tr.cm.step_stop_id == tok.eos_token_id
    assert tr.cm.step_token_ids.numel() == len(vocab) + 1
    tr.pad = tok.pad_token_id
    rows = _rows(env, "joint_ood_key")[:6]
    assert len(predict(tr, tok, rows, "cpu", batch=3)) == 6
    # writer step tokens stay inside the name vocabulary + eos
    assert torch.isin(tr.cm.last_step_tokens, tr.cm.step_token_ids).all()


def test_step0_identity(env):
    """Gates at zero: the composed reader's logits equal B alone, with 4 dynamic-aligned steps."""
    root, tok = env
    from callosum.train.trainees import build_trainee
    cfg = _cfg(env)
    tr = build_trainee(cfg, "cpu", 0)
    vocab = entity_vocab(tok, root / "data")
    enc = encode(tok, _rows(env, "joint_train")[:4], 128, vocab=vocab)
    tr.build_codebook([collate_train(enc, tok.pad_token_id, 4)])
    b = collate_train(enc, tok.pad_token_id, 4)
    r = b["reader"]
    with torch.no_grad():
        got = tr.cm("b", {k: r[k] for k in ("input_ids", "attention_mask", "write_mask", "slot_ids")},
                    {"a": b["writer"]})
        ref = tr.cm.specialists["b"](input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits
    torch.testing.assert_close(got, ref)


def test_confabulation_and_text_channel_cli(env, tmp_path):
    root, _ = env
    from callosum.eval import confabulation, text_channel
    res = tmp_path / "confab.jsonl"
    rc = confabulation.main(["--model", str(root / "b"), "--condition", "b", "--tokenizer", str(root / "b"),
                             "--data", str(root / "data"), "--files", "confab_test", "--ref-file", "b_id_test",
                             "--device", "cpu", "--batch", "8", "--results", str(res),
                             "--items-dir", str(tmp_path / "items")])
    assert rc == 0
    rows = [json.loads(x) for x in res.read_text().splitlines()]
    assert {r["split"] for r in rows} == {"confab_test", "confab_test:a", "confab_test:b"}
    for mode in ("c6o", "c6s"):
        out = tmp_path / f"{mode}.jsonl"
        rc = text_channel.main(["--a", str(root / "a"), "--b", str(root / "b"), "--mode", mode,
                                "--tokenizer", str(root / "b"), "--data", str(root / "data"),
                                "--files", "joint_ood_key", "--device", "cpu", "--batch", "8",
                                "--results", str(out), "--preds-dir", str(tmp_path / "p"),
                                "--a-text", str(tmp_path / "a_text.jsonl")])
        assert rc == 0 and json.loads(out.read_text())["condition"] == mode
    assert (tmp_path / "a_text.jsonl").read_text().count("\n") == len(_rows(env, "joint_ood_key"))


def test_select_file_keeps_the_best_state(env, tmp_path):
    cfg = _cfg(env)
    cfg.train.eval_steps, cfg.train.eval_rows, cfg.train.select_file = 3, 8, "joint_val_key"
    cfg.eval_files = ["joint_val_key"]
    s = train(cfg, 1, tmp_path / "sel", device="cpu", log=lambda *_: 0)
    evals = [json.loads(x) for x in (tmp_path / "sel" / "metrics.jsonl").read_text().splitlines() if '"eval"' in x]
    best = max(evals, key=lambda e: e["eval"]["joint_val_key"])  # first maximum wins (strict >)
    assert s["selected_step"] == best["step"] and s["selected_acc"] == best["eval"]["joint_val_key"]


def test_training_free_pipeline_script(env, tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/dl385"))
    import _tier2_pipeline
    cfg = _cfg(env)
    p = tmp_path / "c.yaml"
    d = cfg.to_dict()
    d["tokenizer"] = cfg.models["b"]
    p.write_text(yaml.safe_dump(d))
    res = tmp_path / "r.jsonl"
    assert _tier2_pipeline.main(["--config", str(p), "--files", "joint_ood_key", "--device", "cpu", "--batch", "8",
                                 "--results", str(res), "--preds-dir", str(tmp_path / "p"), "--slots", "0"]) == 0
    assert json.loads(res.read_text())["condition"] == "pipeline-slots0"


def test_latent_probe_script(env, tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/dl385"))
    import _tier2_latent_probe
    cfg = _cfg(env)
    cfg.train.epochs = 1
    train(cfg, 3, tmp_path / "run", device="cpu", log=lambda *_: 0)
    out = tmp_path / "lp.json"
    assert _tier2_latent_probe.main([str(tmp_path / "run"), "--fit-rows", "16", "--limit", "12", "--device", "cpu",
                                     "--batch", "8", "--json", str(out)]) == 0
    res = json.loads(out.read_text())
    assert {"auc_bus", "auc_head", "auc_b", "verdict"} <= set(res)


def test_continuous_steps_fixed_alignment(env, tmp_path):
    """Continuous name steps (c3ctf): no token is emitted, so the alignment is fixed at L = T (offset o reads the
    state after step T - o), the adapter trains, and the step-0 identity holds."""
    root, tok = env
    bus = dict(_cfg(env).bus.__dict__, step_mode="continuous")
    cfg = _cfg(env, run="t2-c3ctf", condition="c3ctf", bus=bus)
    s = train(cfg, 42, tmp_path / "ctf", device="cpu", log=lambda *_: 0)
    assert s["nonfinite"] == 0 and s["steps_done"] > 2
    from callosum.train.trainees import build_trainee
    tr = build_trainee(cfg, "cpu", 0)
    assert tr.cm.step_token_ids is None and tr.cm.bus.step_adapter is not None
    vocab = entity_vocab(tok, root / "data")
    enc = encode(tok, _rows(env, "joint_train")[:4], 128, vocab=vocab)
    b = collate_train(enc, tok.pad_token_id, 4)
    tr.build_codebook([b])
    r = b["reader"]
    with torch.no_grad():
        got = tr.cm("b", {k: r[k] for k in ("input_ids", "attention_mask", "write_mask", "slot_ids")},
                    {"a": b["writer"]})
        ref = tr.cm.specialists["b"](input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits
    torch.testing.assert_close(got, ref)
    assert (tr.cm.last_step_tokens == -1).all()
    n_writer = b["writer"]["input_ids"].shape[1]
    idx = tr.cm._dynamic_step_index(r["slot_ids"], b["writer"]["key_ends"], n_writer)
    o = r["slot_ids"] % 11
    on = (r["slot_ids"] >= 0) & (o >= 1) & (o <= 4)
    # j = 5 - o: offset 4 reads the span's last prompt token, offsets 1-3 the states after steps 3-1
    assert (idx[on & (o == 4)] == b["writer"]["key_ends"][:, :1].expand_as(o)[on & (o == 4)]).all()
    assert (idx[on & (o < 4)] == (n_writer + 3 - o)[on & (o < 4)]).all()
    assert (idx[(r["slot_ids"] >= 0) & (o > 4)] == -1).all()


def test_c5_force_gate_and_gate_readout(env, tmp_path):
    """C5 (bus.force_gate 1.0) trains on joint + distractor rows with m held at +1 on the span (restored by
    load_run); the gate readout and the eval-time --force-gate readout run on the trained bridge."""
    root, tok = env
    bus = dict(_cfg(env).bus.__dict__, gate="signed", force_gate=1.0)
    cfg = _cfg(env, run="t2-c5dis", condition="c5dis", bus=bus, train_files=["joint_train", "dis_train"])
    s = train(cfg, 42, tmp_path / "c5", device="cpu", log=lambda *_: 0)
    assert s["nonfinite"] == 0 and s["steps_done"] > 2
    import importlib.util
    spec = importlib.util.spec_from_file_location("gr", "scripts/dl385/_tier2_gate_readout.py")
    gr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gr)
    out = tmp_path / "gates.jsonl"
    assert gr.main([str(tmp_path / "c5"), "--files", "dis_test_matched", "--device", "cpu", "--batch", "4",
                    "--limit", "6", "--json", str(out)]) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 3 and all(r["frac_open"] == 1.0 and r["n_tokens"] > 0 for r in rows)
    from callosum.eval import tier1_eval
    res = tmp_path / "res.jsonl"
    assert tier1_eval.main(["--run", str(tmp_path / "c5"), "--files", "dis_test_mismatched", "--device", "cpu",
                            "--force-gate", "1.0", "--results", str(res), "--preds-dir", str(tmp_path / "p"),
                            "--limit", "4"]) == 0
    assert json.loads(res.read_text())["condition"] == "c5dis-forced"


def test_a_unembed_head_starts_as_the_writers_decisions(env, tmp_path):
    """Fix arm (2026-10-29): the reader head is A's own LM head over the name tokens (+ eos = leading) on A's
    post-norm decision states. At step 0 its top class at every aligned span token is the token A emitted there,
    unaligned span tokens are leading, the gates still give B alone, and the writers' projections are not counted;
    the argmax write trains and reloads."""
    root, tok = env
    from callosum.train.trainees import build_trainee
    cfg = _cfg(env, bus={**_cfg(env).bus.__dict__, "head": "a_unembed"})
    tr = build_trainee(cfg, "cpu", 0)
    vocab = entity_vocab(tok, root / "data")
    enc = encode(tok, _rows(env, "joint_train")[:6], 128, vocab=vocab)
    b = collate_train(enc, tok.pad_token_id, 4)
    tr.build_codebook([b])
    r = b["reader"]
    inp = {k: r[k] for k in ("input_ids", "attention_mask", "write_mask", "slot_ids")}
    with torch.no_grad():
        got = tr.cm("b", inp, {"a": b["writer"]})
        ref = tr.cm.specialists["b"](input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits
    torch.testing.assert_close(got, ref)
    idx = tr.cm._dynamic_step_index(r["slot_ids"], b["writer"]["key_ends"], b["writer"]["input_ids"].shape[1])
    tr.cm.writer_token_classes = {t: i for i, t in enumerate(vocab)}
    want = tr.cm._writer_token_targets(r["slot_ids"], idx)
    tr.cm.writer_token_classes = None
    span = r["slot_ids"] >= 0
    assert (idx[span] >= 0).any() and (idx[span] < 0).any()
    for s in range(3):
        pred = tr.cm.bus.readers[s]["b"].last_logits["a"].argmax(-1)
        assert torch.equal(pred[span], want[span])
    assert tr.cm.bus.param_count(reader="b") == sum(
        p.numel() for s in range(3) for p in tr.cm.bus.readers[s]["b"].parameters())
    cfg = _cfg(env, bus={**_cfg(env).bus.__dict__, "head": "a_unembed", "head_write": "argmax"},
               aux={"kind": "digit_ce", "codebook_rows": 100000, "teacher_force_epochs": 0})
    s = train(cfg, 42, tmp_path / "c3a", device="cpu", log=lambda *_: 0)
    assert s["nonfinite"] == 0 and s["steps_done"] > 2
    from callosum.eval.tier1_eval import load_run, predict
    _, _, tr2 = load_run(tmp_path / "c3a", "cpu")
    assert tr2.cm.bus.cfg.head == "a_unembed" and tr2.cm.bus.readers[0]["b"].argmax_write
    tr2.pad = tok.pad_token_id
    assert len(predict(tr2, tok, _rows(env, "joint_ood_key")[:4], "cpu", batch=2)) == 4


def _emb_cfg(env, **bus):
    base = {**_cfg(env).bus.__dict__, "tap_fracs": [0.5], "taps": {"a": [3], "b": [-1]}, "head": "a_unembed",
            "codebook": "embed", "hide": "lead", "gate_ctx": True, **bus}
    return _cfg(env, bus=base, aux={"kind": "digit_ce", "codebook_rows": 100000, "teacher_force_epochs": 0})


def test_embedding_site_soft_write_and_hide_gate(env, tmp_path):
    """Fix arm (Andrew 2026-10-29): write at B's input embeddings (tap -1), codebook = B's own token embeddings,
    A's head, gated hide bias on the pre-name span tokens. Gates at zero: B alone. Write forced open with argmax:
    each aligned name position carries exactly B's embedding of A's emitted token. Hide forced to 1 with the write
    shut: the pre-name tokens leave B's attention and the positions close up (= the ladder's "drop")."""
    root, tok = env
    from callosum.train.trainees import build_trainee
    tr = build_trainee(_emb_cfg(env), "cpu", 0)
    vocab = entity_vocab(tok, root / "data")
    enc = encode(tok, _rows(env, "joint_train")[:6], 128, vocab=vocab)
    b = collate_train(enc, tok.pad_token_id, 4)
    tr.build_codebook([b])
    r = b["reader"]
    inp = {k: r[k] for k in ("input_ids", "attention_mask", "write_mask", "slot_ids")}
    model_b = tr.cm.specialists["b"]
    with torch.no_grad():
        ref = model_b(input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits
        torch.testing.assert_close(tr.cm("b", inp, {"a": b["writer"]}), ref)
        idx = tr.cm._dynamic_step_index(r["slot_ids"], b["writer"]["key_ends"], b["writer"]["input_ids"].shape[1])
        lead = r["write_mask"] & (idx < 0)
        assert lead.any()
        # hide only: the pre-name tokens are masked out (bias log 1e-4 ~ a hard mask)
        tr.cm.bus.set_force_gate(0.0)
        tr.cm.bus.set_hide(1.0)
        got = tr.cm("b", inp, {"a": b["writer"]})
        am = r["attention_mask"].clone()
        am[lead] = 0
        pos = torch.arange(am.shape[1]).unsqueeze(0).expand_as(am) - lead.long().cumsum(1)
        want = model_b(input_ids=r["input_ids"], attention_mask=am, position_ids=pos).logits
        keep = r["attention_mask"].bool() & ~lead
        torch.testing.assert_close(got[keep], want[keep], atol=2e-3, rtol=1e-3)
        # argmax write forced open: the embedding-tap output at aligned positions = B's embedding of A's token
        tr.cm.bus.set_hide(None)
        tr.cm.bus.set_force_gate(1.0)
        for mod in tr.cm.bus.readers[0].values():
            mod.argmax_write = True
        seen = {}
        hk = model_b.model.layers[0].register_forward_pre_hook(lambda m, a: seen.setdefault("h", a[0].detach()))
        tr.cm("b", inp, {"a": b["writer"]})
        hk.remove()
        tr.cm.writer_token_classes = {t: i for i, t in enumerate(vocab)}
        want_cls = tr.cm._writer_token_targets(r["slot_ids"], idx)
        tr.cm.writer_token_classes = None
        al = r["write_mask"] & (idx >= 0)
        E = model_b.get_input_embeddings().weight
        ids = torch.tensor(vocab)[want_cls[al]]
        torch.testing.assert_close(seen["h"][al].float(), E[ids].float(), atol=1e-4, rtol=1e-4)
    # trains with every new piece on, reloads, and the eval flags apply
    s = train(_emb_cfg(env), 42, tmp_path / "emb", device="cpu", log=lambda *_: 0)
    assert s["nonfinite"] == 0 and s["steps_done"] > 2
    from callosum.eval.tier1_eval import load_run, main, predict
    _, _, tr2 = load_run(tmp_path / "emb", "cpu")
    assert tr2.cm.taps["b"] == [-1] and tr2.cm.bus.readers[0]["b"].hide == "lead"
    tr2.pad = tok.pad_token_id
    assert len(predict(tr2, tok, _rows(env, "joint_ood_key")[:4], "cpu", batch=2)) == 4
    rc = main(["--run", str(tmp_path / "emb"), "--files", "joint_ood_key", "--limit", "4", "--device", "cpu",
               "--force-gate", "0", "--force-hide", "1", "--hide-span", "--head-temp", "2",
               "--results", str(tmp_path / "r.jsonl"), "--preds-dir", str(tmp_path / "p")])
    assert rc == 0
    row = json.loads((tmp_path / "r.jsonl").read_text().splitlines()[0])
    assert row["condition"] == "c3step-forced-hide1span-t2"


def test_training_free_run_dir(env, tmp_path):
    """epochs 0 with the gates held (c3soft / c3argmax): train() saves the untrained bridge as a run dir that load_run
    restores with its forced write and hide."""
    root, tok = env
    cfg = _emb_cfg(env, force_gate=1.0, force_hide=1.0)
    cfg.train.epochs = 0
    s = train(cfg, 0, tmp_path / "tf", device="cpu", log=lambda *_: 0)
    assert s["steps_done"] == 0
    from callosum.eval.tier1_eval import load_run, predict
    _, _, tr = load_run(tmp_path / "tf", "cpu")
    rd = tr.cm.bus.readers[0]["b"]
    assert rd.force_gate == 1.0 and rd.force_hide == 1.0
    tr.pad = tok.pad_token_id
    assert len(predict(tr, tok, _rows(env, "joint_ood_key")[:4], "cpu", batch=2)) == 4


def test_continuous_steps_on_the_embedding_site(env, tmp_path):
    """Rebuilt continuous arm (Andrew 2026-10-29): A's latent step states -> A's head -> softmax -> mixture of B's
    embeddings. A's implicit token per decision (its head over names + eos) sets the emitted length (dynamic
    alignment); the head's top class at every aligned position is that implicit token; gates at zero give B alone;
    the adapter trains through the soft write."""
    root, tok = env
    from callosum.train.trainees import build_trainee
    cfg = _emb_cfg(env, step_mode="continuous")
    tr = build_trainee(cfg, "cpu", 0)
    vocab = entity_vocab(tok, root / "data")
    enc = encode(tok, _rows(env, "joint_train")[:6], 128, vocab=vocab)
    b = collate_train(enc, tok.pad_token_id, 4)
    tr.build_codebook([b])
    r = b["reader"]
    inp = {k: r[k] for k in ("input_ids", "attention_mask", "write_mask", "slot_ids")}
    with torch.no_grad():
        got = tr.cm("b", inp, {"a": b["writer"]})
        ref = tr.cm.specialists["b"](input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits
    torch.testing.assert_close(got, ref)
    toks = tr.cm.last_step_tokens
    assert (toks[:, :4] >= 0).all() and torch.isin(toks, tr.cm.step_token_ids).all()
    idx = tr.cm._dynamic_step_index(r["slot_ids"], b["writer"]["key_ends"], b["writer"]["input_ids"].shape[1])
    tr.cm.writer_token_classes = {t: i for i, t in enumerate(vocab)}
    want = tr.cm._writer_token_targets(r["slot_ids"], idx)
    tr.cm.writer_token_classes = None
    span = r["slot_ids"] >= 0
    pred = tr.cm.bus.readers[0]["b"].last_logits["a"].argmax(-1)
    assert torch.equal(pred[span], want[span])
    s = train(cfg, 42, tmp_path / "ctfe", device="cpu", log=lambda *_: 0)
    assert s["nonfinite"] == 0 and s["steps_done"] > 2
    from callosum.eval.tier1_eval import load_run
    _, _, tr2 = load_run(tmp_path / "ctfe", "cpu")
    moved = tr2.cm.bus.step_adapter["a"].weight.detach() - torch.eye(32)
    assert moved.abs().max() > 0
