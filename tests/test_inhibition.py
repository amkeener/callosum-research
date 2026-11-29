"""Two-way inhibition (plan-adw-two-way-inhibition, steps 2 and 3): the gate map, the write-weight blend and its
decode rule, the derangement control, the peer mixture decode, the tier 2 passes on a tiny random bridge, and the
decision rule on hand-built predictions. CPU only."""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import pytest
import torch

from callosum.eval import inhibition as inh

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts" / "analysis", ROOT / "scripts" / "dl385", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# ---------------------------------------------------------------- gate map


def test_gate_is_bounded_and_hits_its_base_rate():
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(500, generator=g) * 3 + 7
    for k in inh.K_GRID:
        for rate in (0.05, 0.476, 0.9):
            spec = inh.fit_gate("x", raw.tolist(), k, rate)
            out = spec(raw.tolist())
            assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
            assert abs(float(out.mean()) - rate) < 1e-6 and abs(spec.mean_gate - rate) < 1e-6
            assert -inh.Z_CLIP <= spec.tau <= inh.Z_CLIP
            # the pre-activation is bounded: |k (clip(z) - tau)| <= 2 * Z_CLIP * k
            assert float(out.min()) >= 1 / (1 + math.exp(2 * inh.Z_CLIP * k))
    # monotone in the signal; the round trip through a dict keeps the gate
    spec = inh.fit_gate("x", raw.tolist(), 2.0, 0.3)
    xs = sorted(raw.tolist())
    ys = spec(xs).tolist()
    assert all(b >= a for a, b in itertools.pairwise(ys))
    again = inh.GateSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert torch.equal(again(xs), spec(xs))


def test_gate_clips_outliers_and_non_finite_signals():
    spec = inh.fit_gate("x", [0.0, 1.0, 2.0, 3.0, float("-inf")], 4.0, 0.5)
    assert spec.n == 5 and abs(spec.mu - 1.5) < 1e-9          # the standardiser ignores the non-finite value
    z = spec.z([1e9, -1e9, float("inf"), float("-inf"), float("nan")])
    assert z.tolist() == [inh.Z_CLIP, -inh.Z_CLIP, inh.Z_CLIP, -inh.Z_CLIP, -inh.Z_CLIP]
    g = spec([1e9, float("-inf")])
    assert 0.0 < float(g[1]) < float(g[0]) < 1.0
    # a base rate tau cannot reach inside [-4, 4] returns the nearer end (a constant signal: every z is 0)
    assert inh.fit_tau([0.0] * 10, 1.0, 0.999) == -inh.Z_CLIP
    with pytest.raises(ValueError):
        inh.fit_gate("x", [0.0, 1.0], 1.0, 1.0)


def test_auc():
    assert inh.auc([2, 3], [0, 1]) == 1.0 and inh.auc([0, 1], [2, 3]) == 0.0
    assert inh.auc([1], [1]) == 0.5 and inh.auc([], [1]) is None
    assert inh.auc([0.0], [float("-inf"), float("nan")]) == 1.0


# ---------------------------------------------------------------- derangement


def test_derangement_never_maps_a_row_to_itself():
    for n in (2, 3, 7, 500):
        for seed in inh.SHUF_SEEDS:
            p = inh.derangement(n, seed)
            assert sorted(p) == list(range(n)) and all(i != x for i, x in enumerate(p))
    assert inh.derangement(500, 0) != inh.derangement(500, 1)
    assert inh.derangement(500, 2) == inh.derangement(500, 2)
    with pytest.raises(ValueError):
        inh.derangement(1, 0)
    kinds, persons = ["joint", "joint", "dis", "dis"], ["p", "p", "p", "q"]
    assert inh.moved_fraction([1, 0, 3, 2], kinds, persons) == 0.5      # rows 0 <-> 1: same kind, same person
    assert inh.moved_fraction([2, 3, 0, 1], kinds, persons) == 1.0


# ---------------------------------------------------------------- write weights, blend, decode rule


def test_write_weights_per_arm():
    ga, gb = torch.tensor([0.9, 0.9, 0.2, 0.6]), torch.tensor([0.1, 0.8, 0.1, 0.5])
    assert inh.write_weight("R0", ga, gb).tolist() == [1, 1, 1, 1]
    assert inh.write_weight("R-hide", ga, gb).tolist() == [0, 0, 0, 0]
    torch.testing.assert_close(inh.write_weight("R1", ga, gb), ga.double())
    torch.testing.assert_close(inh.write_weight("R2", ga, gb), 1 - gb.double())
    torch.testing.assert_close(inh.write_weight("R3", ga, gb), (ga * (1 - gb)).double())
    torch.testing.assert_close(inh.write_weight("R-shuf-s1", ga, gb), inh.write_weight("R3", ga, gb))
    assert inh.write_weight("R-hard", ga, gb).tolist() == [1, 0, 0, 1]
    assert inh.write_weight("R-oracle", ga, gb, [1, 0, 1, 0]).tolist() == [1, 0, 1, 0]
    for arm in ("R1", "R2", "R3", "R-hard"):
        w = inh.write_weight(arm, ga, gb)
        assert float(w.min()) >= 0 and float(w.max()) <= 1
    with pytest.raises(ValueError):
        inh.write_weight("R-pick", ga, gb)


def test_blend_ends_are_exact_and_decode_rule():
    g = torch.Generator().manual_seed(1)
    zw, zh = torch.randn(6, 50, generator=g) * 9, torch.randn(6, 50, generator=g) * 9
    assert torch.equal(inh.blend_logits(zw, zh, torch.ones(6, dtype=torch.float64)), zw)      # w = 1: the write pass
    assert torch.equal(inh.blend_logits(zw, zh, torch.zeros(6, dtype=torch.float64)), zh)     # w = 0: the hidden pass
    w = torch.tensor([1.0, 0.0, 0.5, 0.49, 0.8, 0.2], dtype=torch.float64)
    d = inh.decide(zw, zh, w)
    assert d.from_write.tolist() == [True, False, True, False, True, False]
    assert d.first[0] == zw[0].argmax() and d.first[1] == zh[1].argmax()
    mid = 0.5 * zw[2] + 0.5 * zh[2]
    assert d.first[2] == mid.argmax()
    top = mid.topk(2).values
    assert abs(float(d.margin[2]) - float(top[0] - top[1])) < 1e-5
    # R3-signed: pushed rows are z_hide + lam (z_hide - z_write) and continue from the hidden-span pass
    push = torch.tensor([True, False, True, False, False, False])
    s = inh.decide(zw, zh, w, lam=1.0, push=push)
    torch.testing.assert_close(inh.blend_logits(zw, zh, w, 1.0, push)[0], 2 * zh[0] - zw[0])
    assert s.from_write.tolist() == [False, False, False, False, True, False]
    assert s.first[1] == d.first[1] and s.first[4] == d.first[4]                              # unpushed rows unchanged
    r = inh.pick_pass({"pred": "w", "margin": 1.0, "first": 1}, {"pred": "h", "margin": 2.0, "first": 2})
    assert (r["pred"], r["src"]) == ("h", "hide")
    r = inh.pick_pass({"pred": "w", "margin": 2.0, "first": 1}, {"pred": "h", "margin": 2.0, "first": 2})
    assert (r["pred"], r["src"]) == ("w", "write")


# ---------------------------------------------------------------- Part P: peers on tiny random models


def _tiny_pair():
    from _tier4_tiny import TinyLM
    return TinyLM(40, 1), TinyLM(40, 2)


def test_peer_weights():
    ga, gb = torch.tensor([0.9, 0.2, 0.0]), torch.tensor([0.3, 0.2, 0.0])
    assert inh.peer_weights("P0", ga, gb).tolist() == [[0.5, 0.5]] * 3
    w = inh.peer_weights("P-self", ga, gb)
    torch.testing.assert_close(w[0], torch.tensor([0.75, 0.25], dtype=torch.float64))
    assert w[2].tolist() == [0.5, 0.5]                                   # both gates shut: fall back to 1/2, 1/2
    w = inh.peer_weights("P2", ga, gb)
    torch.testing.assert_close(w[0], torch.tensor([0.63, 0.03], dtype=torch.float64) / 0.66)
    torch.testing.assert_close(w.sum(1), torch.ones(3, dtype=torch.float64))
    assert inh.peer_weights("P-wta", ga, gb, [1.0, -1.0, 0.0], [0.5, 0.5, 0.0]).tolist() == [[1, 0], [0, 1], [0.5, 0.5]]
    assert inh.peer_weights("P-oracle", ga, gb, owner_a=[1, 0, 1]).tolist() == [[1, 0], [0, 1], [1, 0]]
    assert inh.peer_weights("A-alone", ga, gb).tolist() == [[1, 0]] * 3
    # P-shuf: the OTHER part's gate comes from another row, the part's own stays
    w = inh.peer_weights("P-shuf-s0", ga, gb, other_a=torch.tensor([0.2, 0.0, 0.9]), other_b=torch.tensor([0.2, 0.0, 0.3]))
    torch.testing.assert_close(w[0], torch.tensor([0.9 * 0.8, 0.3 * 0.8], dtype=torch.float64) / (1.2 * 0.8))


def test_peer_decode_weight_one_zero_is_part_a_alone():
    from callosum.eval.chain import greedy
    a, b = _tiny_pair()
    seqs = [[5, 6, 7, 8], [9, 10], [11, 12, 13], [3]]
    for i, m in enumerate((a, b)):
        w = torch.zeros(len(seqs), 2, dtype=torch.float64)
        w[:, i] = 1.0
        toks, margins, logp = inh.mixture_decode([a, b], seqs, w, 6, 0)
        ref, lgs, ref_margins = greedy(m, seqs, 6, 0)
        assert toks == ref
        assert margins == pytest.approx(ref_margins, abs=1e-5)
        ref_lp = [sum(x.double().log_softmax(-1)[t].item() for x, t in zip(lg, tk)) for lg, tk in zip(lgs, ref)]
        assert logp == pytest.approx(ref_lp, abs=1e-4)


def test_peer_mixture_feeds_the_chosen_token_to_both_parts():
    a, b = _tiny_pair()
    seqs = [[5, 6, 7], [9, 10, 4], [11, 12, 13]]
    w = torch.tensor([[0.5, 0.5], [0.8, 0.2], [0.1, 0.9]], dtype=torch.float64)
    toks, margins, _ = inh.mixture_decode([a, b], seqs, w, 5, 0)
    # reference without a cache: both parts re-read the prompt plus the tokens chosen so far
    for r, seq in enumerate(seqs):
        cur, out = list(seq), []
        for step in range(5):
            ids = torch.tensor([cur])
            with torch.no_grad():
                pa = a(input_ids=ids).logits[0, -1].double().softmax(-1)
                pb = b(input_ids=ids).logits[0, -1].double().softmax(-1)
            mix = (w[r, 0] * pa + w[r, 1] * pb).log()
            if step == 0:
                top = mix.topk(2).values
                assert margins[r] == pytest.approx(float(top[0] - top[1]), abs=1e-5)
            nxt = int(mix.argmax())
            if nxt == 0:
                break
            out.append(nxt)
            cur.append(nxt)
        assert toks[r] == out


# ---------------------------------------------------------------- Part R on a tiny random tier 2 bridge


transformers = pytest.importorskip("transformers")
TOK = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    import yaml

    from callosum.data import tier2
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    root = tmp_path_factory.mktemp("inhibit")
    d = yaml.safe_load((ROOT / "configs/data/tier2.yaml").read_text())
    d["entities"] = {"a_person": 60, "b_org": 24, "b_city": 18, "b_person": 18}
    d["sizes"] = {k: 24 for k in d["sizes"]}
    cfg = tier2.Tier2Config.from_dict(d)

    def count(name):
        return len(tok(" " + name, add_special_tokens=False)["input_ids"])

    tier2.write(cfg, yaml.safe_dump(d), root / "data", count, TOK)
    for name, seed in (("a", 1), ("b", 2)):
        torch.manual_seed(seed)
        c = transformers.Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                     num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                     max_position_embeddings=256, tie_word_embeddings=True)
        transformers.Qwen3ForCausalLM(c).save_pretrained(root / name)
        tok.save_pretrained(root / name)
    return root, tok


def _soft_cfg(root):
    from callosum.train.config import RunConfig
    return RunConfig.from_dict({
        "run": "t2-c3soft", "condition": "c3soft-t0.5", "target": "bridge", "tokenizer": str(root / "b"),
        "models": {"a": str(root / "a"), "b": str(root / "b")}, "data_dir": str(root / "data"),
        "train_files": ["joint_train"], "eval_files": ["joint_id_test"],
        "bus": {"k": 1, "d_bus": 16, "n_heads": 2, "mode": "wide", "write": "codebook", "corr_cap": 0.0,
                "read": "aligned", "gate": "signed", "writer_steps": 4, "step_vocab": "names", "tap_fracs": [0.5],
                "taps": {"a": [3], "b": [-1]}, "head": "a_unembed", "head_write": "soft", "head_temp": 0.5,
                "codebook": "embed", "hide": "lead", "gate_ctx": True, "force_gate": 1.0, "force_hide": 1.0},
        "aux": {"kind": "digit_ce", "codebook_rows": 100000, "teacher_force_epochs": 0},
        "train": {"epochs": 0, "batch": 4, "lr": 1e-3, "save_steps": 0, "eval_steps": 0, "log_steps": 1,
                  "fp16": False}})


def _rows(root, f):
    return [json.loads(x) for x in (root / "data" / f"{f}.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def run_dir(env, tmp_path_factory):
    """A training-free C3-soft run dir on the tiny models (what the frozen c3softt05-tier2-s0 is on the real ones)."""
    from callosum.train.loop import train
    root, _ = env
    out = tmp_path_factory.mktemp("run") / "c3soft"
    train(_soft_cfg(root), 0, out, device="cpu", log=lambda *_: 0)
    return out


def _chain(env, run_dir):
    import _tier2_inhibit as ti
    root, tok = env
    a = ti.argparse.Namespace(run=str(run_dir), a=str(root / "a"), b=str(root / "b"), data=str(root / "data"),
                              device="cpu")
    tr, tok = ti.load_chain(a)
    return tr, tok, inh.ChainPasses(tr, tok, 6)


def _batch(tr, tok, rows):
    from callosum.train.data import collate_prompt, encode
    return collate_prompt(encode(tok, rows, 128), tok.pad_token_id, tr.writer_steps)


def test_w1_is_c3soft_and_w0_is_the_hidden_span_pass(env, run_dir):
    from callosum.eval.tier1_eval import load_run, predict
    root, tok = env
    tr, tok, P = _chain(env, run_dir)
    rows = _rows(root, "joint_val_key")[:6] + _rows(root, "dis_train")[:6]
    b = _batch(tr, tok, rows)
    n = len(rows)
    one, zero = torch.ones(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
    mid = torch.full((n,), 0.5, dtype=torch.float64)
    arms = {"R0": inh.ArmSpec(one), "R-hide": inh.ArmSpec(zero), "mid": inh.ArmSpec(mid),
            "signed": inh.ArmSpec(mid, lam=1.0, push=torch.tensor([True, False] * (n // 2))),
            "emb1": inh.ArmSpec(one, emb=True), "emb0": inh.ArmSpec(zero, emb=True)}
    res = inh.run_chain_batch(P, b, 0.5, arms)
    # the references: the frozen run evaluated the way tier 2 always was (tier1_eval.predict on load_run)
    _, _, ref = load_run(run_dir, "cpu")
    ref.pad = tok.pad_token_id
    soft = predict(ref, tok, rows, "cpu", batch=n, max_new_tokens=6)
    with torch.no_grad():
        soft_ids = ref.generate(b, 6)[:, b["reader"]["input_ids"].shape[1]:]
    ref.cm.bus.set_force_gate(0.0)
    ref.cm.bus.set_hide(1.0, True)
    hidden = predict(ref, tok, rows, "cpu", batch=n, max_new_tokens=6)
    assert [x["pred"] for x in res["arms"]["R0"]] == [soft[r["id"]] for r in rows]          # w = 1: C3-soft exactly
    assert [x["pred"] for x in res["arms"]["R-hide"]] == [hidden[r["id"]] for r in rows]    # w = 0: hidden-span pass
    assert [x["pred"] for x in res["write"]] == [soft[r["id"]] for r in rows]
    assert torch.equal(P.write(b, 0.5).gen, soft_ids)                                        # token for token
    assert all(not x["forced"] and x["src"] == "write" and x["w"] == 1.0 for x in res["arms"]["R0"])
    assert all(not x["forced"] and x["src"] == "hide" for x in res["arms"]["R-hide"])
    assert [x["first"] for x in res["arms"]["R0"]] == [x["first"] for x in res["write"]]
    # the two passes are different computations on these rows
    assert any(w["margin"] != h["margin"] for w, h in zip(res["write"], res["hide"]))
    # R3-emb: w = 1 leaves the soft write untouched; w = 0 writes the neutral name (not C3-soft's logits)
    assert [x["pred"] for x in res["arms"]["emb1"]] == [soft[r["id"]] for r in rows]
    assert [x["margin"] for x in res["arms"]["emb1"]] == [x["margin"] for x in res["write"]]
    assert [x["margin"] for x in res["arms"]["emb0"]] != [x["margin"] for x in res["write"]]
    assert tr.cm.bus.readers[0]["b"].row_mix is None                                         # cleared after the pass
    # an intermediate weight: the first token is the argmax of the blended logits, the continuing pass is the
    # one with the larger weight (w = 0.5: the write pass), pushed rows continue from the hidden-span pass
    pw, ph = P.write(b, 0.5), P.hide(b)
    want = (0.5 * pw.first_logits + 0.5 * ph.first_logits).argmax(-1).tolist()
    assert [x["first"] for x in res["arms"]["mid"]] == want
    assert all(x["src"] == "write" for x in res["arms"]["mid"])
    assert [x["src"] for x in res["arms"]["signed"]] == ["hide", "write"] * (n // 2)
    for x, own in zip(res["arms"]["mid"], pw.first.tolist()):
        assert x["forced"] == (x["first"] != own)
    # c_A: tier 2's a_conf statistics at temperature 1 (independent of the write temperature)
    ca = res["c_a"]
    assert all(c["n_steps"] >= 1 and 0.0 < c["pmax_min"] <= c["pmax_mean"] <= 1.0 and c["logp_sum"] <= 0.0 for c in ca)
    P.write(b, 2.0)
    for c, c2 in zip(ca, P.writer_conf(b)):
        assert c["pmax_min"] == pytest.approx(c2["pmax_min"], rel=1e-4, abs=1e-6) and c["name"] == c2["name"]


def test_forced_continuation(env, run_dir):
    """The chosen first token is fed to the continuing pass: forcing a pass's own first token reproduces its
    greedy answer; forcing another token starts the answer with that token; rows not forced are left alone."""
    root, tok = env
    tr, tok, P = _chain(env, run_dir)
    rows = _rows(root, "joint_val_key")[:4]
    b = _batch(tr, tok, rows)
    for run in (lambda **k: P.write(b, 0.5, **k), lambda **k: P.hide(b, **k)):
        own = run()
        same = run(forced=own.first.tolist())
        assert torch.equal(same.gen, own.gen) and same.text == own.text
        other = [int(t) + 1 for t in own.first.tolist()]
        sub = run(forced=other[1:3], rows=[1, 2])
        assert sub.gen[:, 0].tolist() == other[1:3] and sub.gen.shape[0] == 2
        assert sub.margin == pytest.approx(own.margin[1:3], abs=1e-4)      # the logits before forcing are the pass's own
        mixed = run(forced=[-1, other[1], -1, -1])
        assert mixed.gen[:, 0].tolist() == [int(own.first[0]), other[1], int(own.first[2]), int(own.first[3])]
        assert mixed.text[0] == own.text[0]


def test_inhibit_script_stages_on_tiny_models(env, run_dir, tmp_path, capsys):
    import _tier2_inhibit as ti
    root, _ = env
    assert ti.parse_spec("dis_train:1000") == ("dis_train", False, 1000, "dis_train")
    assert ti.parse_spec("joint_val_key@literal") == ("joint_val_key", True, None, "joint_val_key-literal")
    with pytest.raises(ValueError):
        ti.parse_spec("x@nope")
    lit = ti.load_spec(root / "data", "joint_val_key@literal")
    assert lit and all(ti.owner(r) == "b" and r["span"] is None for r in lit)
    assert len({r["question"] for r in lit}) == len(lit)
    assert ti.kind({"family": "dis"}) == "dis" and ti.kind({"family": "confab", "owner": "unknown"}) == "unknown"
    assert ti.kind({"family": "joint"}) == "joint"
    assert ti.owner({"family": "a"}) == "a" and ti.owner({"family": "confab", "owner": "b"}) == "b"
    assert ti.owner({"family": "fact", "domain": 1, "owners": [1]}) == "b"
    assert ti.owner({"family": "unknown", "domain": 0, "owners": [None]}) is None
    out, sel = tmp_path / "out", tmp_path / "select.json"
    common = ["--run", str(run_dir), "--a", str(root / "a"), "--b", str(root / "b"), "--data", str(root / "data"),
              "--out", str(out), "--device", "cpu", "--batch", "8", "--select", str(sel)]
    # dry run: no model, nothing written
    assert ti.main(["--stage", "arms", "--print", *common]) == 0
    assert "MISSING" in capsys.readouterr().out and not out.exists()        # the fresh splits are not in the tiny data
    assert ti.main(["--stage", "arms", *common, "--files", "joint_ood_key:10"]) == 5      # no selection yet
    assert ti.main(["--stage", "signals", *common, "--files", "nope"]) == 3
    # Part R: selection, then the arms
    assert ti.main(["--stage", "select", *common, "--files", "joint_val_key:10", "dis_train:10", "--T", "0.5", "1"]) == 0
    ch = json.loads(sel.read_text())["chain"]
    assert ch["T"] in (0.5, 1.0) and ch["gate_a"]["k"] in inh.K_GRID and ch["lam"] in inh.LAM_GRID
    assert ch["gate_a"]["signal"] == "pmax_min" and ch["gate_b"]["signal"] == "margin_hide"
    assert abs(ch["gate_b"]["mean_gate"] - 0.5) < 1e-6 and ch["base_rate_b"] == 0.5       # 10 distractors of 20 rows
    assert set(ch["k_scores_J_sel"]) == {f"R{i}@k{k:g}" for i in (1, 2) for k in inh.K_GRID}
    sig = ti._jsonl(out / "signals" / "dis_train-t0.5.jsonl")
    assert len(sig) == 10 and sig[0]["kind"] == "dis" and sig[0]["hide"] is not None
    files = ["joint_ood_key:9", "dis_test_matched:9"]
    assert ti.main(["--stage", "arms", *common, "--files", *files]) == 0
    arms = {a: ti._jsonl(out / "preds" / f"{a}-joint_ood_key.jsonl") for a in inh.R_ARMS}
    sg = ti._jsonl(out / "signals" / f"joint_ood_key-t{ch['T']:g}.jsonl")
    assert [r["pred"] for r in arms["R0"]] == [s["write"]["pred"] for s in sg]
    assert [r["pred"] for r in arms["R-hide"]] == [s["hide"]["pred"] for s in sg]
    assert all(r["w"] in (0.0, 1.0) for r in arms["R-hard"]) and all(r["w"] == 1.0 for r in arms["R-oracle"])
    assert all(r["w"] == 0.0 for r in ti._jsonl(out / "preds" / "R-oracle-dis_test_matched.jsonl"))
    assert [r["w"] for r in arms["R3"]] == pytest.approx([r["g_a"] * (1 - r["g_b"]) for r in arms["R3"]])
    assert [r["w"] for r in arms["R-shuf-s0"]] != [r["w"] for r in arms["R3"]]
    assert all(r["src"] in ("write", "hide") for r in arms["R-pick"])
    before = (out / "preds" / "R3-joint_ood_key.jsonl").stat().st_mtime_ns
    assert ti.main(["--stage", "arms", *common, "--files", *files]) == 0                  # resumable: kept
    assert (out / "preds" / "R3-joint_ood_key.jsonl").stat().st_mtime_ns == before
    # the write-only landmark pass
    assert ti.main(["--stage", "signals", *common, "--files", "joint_ood_key:5", "--write-only"]) == 0
    lm = ti._jsonl(out / "landmarks" / "joint_ood_key-t0.5.jsonl")
    assert len(lm) == 5 and lm[0]["hide"] is None
    # Part P: each alone, selection, arms
    psel = ["a_id_test:8", "joint_val_key@literal:8"]
    assert ti.main(["--stage", "peer-arms", *common, "--files", "a_id_test:6"]) == 5
    assert ti.main(["--stage", "peer-select", *common, "--files", *psel]) == 0
    pk = json.loads(sel.read_text())
    assert "chain" in pk and pk["peer"]["k"] in inh.K_GRID and pk["peer"]["base_rate_a"] == 0.5
    assert ti.main(["--stage", "peer-arms", *common, "--files", "a_id_test:6", "b_id_test:6", "confab_test:6"]) == 0
    al = ti._jsonl(out / "alone" / "a_id_test.jsonl")
    pa = {a: ti._jsonl(out / "peer" / "preds" / f"{a}-a_id_test.jsonl") for a in inh.P_ARMS}
    assert [r["pred"] for r in pa["A-alone"]] == [s["a"]["pred"] for s in al]
    assert [r["pred"] for r in pa["P-oracle"]] == [s["a"]["pred"] for s in al]             # A owns a_id_test
    assert all(abs(r["wa"] + r["wb"] - 1) < 1e-9 for a in pa for r in pa[a])
    assert all((r["wa"], r["wb"]) == (0.5, 0.5) for r in pa["P0"])
    # text bar (C6 = c6s) on the selection rows
    assert ti.main(["--stage", "text", *common, "--files", "joint_val_key:6"]) == 0
    tx = ti._jsonl(out / "text" / "joint_val_key.jsonl")
    assert len(tx) == 6 and {"pred", "margin", "a_text", "correct"} <= set(tx[0])


# ---------------------------------------------------------------- analysis: J, intervals, the decision rule


def _preds(split, n_people, per, correct_fn, kind, margin_fn=lambda i: 1.0):
    """per rows for each of n_people; correct_fn(i) -> 0 / 1 by row index."""
    rows = []
    for i in range(n_people * per):
        rows.append({"id": f"{split}-{i}", "keys": [f"p{i % n_people}"], "kind": kind if isinstance(kind, str) else kind(i),
                     "correct": int(correct_fn(i)), "pred": "x", "margin": float(margin_fn(i)), "logp_sum": -float(i % 7)})
    return rows


def _scenario(dis=None, joint=None, confab_margin=None):
    """Hand-built predictions: R0 answers every joint row and 40 % of the distractors; `dis` / `joint` map an arm
    to its share correct (rows i with i % 20 < share * 20)."""
    dis = {"R0": 0.4, "R1": 0.4, "R2": 0.9, "R3": 0.9, "R-pick": 0.9, "R-shuf-s0": 0.6, "R-shuf-s1": 0.6,
           "R-shuf-s2": 0.6, **(dis or {})}
    joint = {a: 1.0 for a in dis} | {"R-shuf-s0": 0.5, "R-shuf-s1": 0.5, "R-shuf-s2": 0.5} | (joint or {})
    confab_margin = confab_margin or {}
    preds = {}
    for a in dis:
        preds[a] = {
            "joint_fresh_key": _preds("joint_fresh_key", 40, 3, lambda i, a=a: i % 20 < joint[a] * 20, "joint"),
            "dis_fresh_matched": _preds("dis_fresh_matched", 40, 3, lambda i, a=a: i % 20 < dis[a] * 20, "dis"),
            "confab_fresh": _preds("confab_fresh", 40, 2, lambda i: i % 2 == 0,
                                   lambda i: "known" if i % 2 == 0 else "unknown",
                                   confab_margin.get(a, lambda i: 2.0 if i % 2 == 0 else 1.0))}
    return preds


def test_j_and_paired_intervals():
    import tier2_inhibition as an
    preds = _scenario()
    fr = an.Frame(preds, n_boot=200)
    assert fr.j("R0")[0] == pytest.approx(0.5 * (1.0 + 0.4)) and fr.j("R2")[0] == pytest.approx(0.95)
    same = an.diff(fr.j("R3"), fr.j("R2"))
    assert same == {"point": 0.0, "lo": 0.0, "hi": 0.0}                         # identical arms: a paired zero
    d = an.diff(fr.acc("R2", "dis_fresh_matched"), fr.acc("R0", "dis_fresh_matched"))
    assert d["point"] == 0.5 and 0 < d["lo"] <= d["point"] <= d["hi"] < 1
    # person clustering: a person keeps one draw across splits and arms
    w_joint, w_dis = fr.w["joint_fresh_key"], fr.w["dis_fresh_matched"]
    assert torch.equal(w_joint[:, 0], w_joint[:, 40]) and torch.equal(w_joint[:, 0], w_dis[:, 0])
    assert not torch.equal(w_joint[:, 0], w_joint[:, 1])
    au = an.aurc_stats({"R3": preds["R3"]["confab_fresh"], "R0": preds["R0"]["confab_fresh"]}, [("R3", "R0")], n_boot=50)
    assert au["R3 - R0"] == {"point": 0.0, "lo": 0.0, "hi": 0.0}


def test_decision_rule_on_hand_built_predictions():
    import tier2_inhibition as an
    q_ok = {"Q-a": True, "Q-b": True, "Q-c": True, "Q-e": True}
    # (1) the reader's direction does the work and selection ties it: one direction suffices, equals selection
    rep = an.report_r(_scenario(), n_boot=200)
    h = an._holds(rep["hypotheses"])
    assert h == {"HI-1": True, "HI-2": False, "HI-3": True, "HI-4": False, "HI-5": True}
    assert rep["arms"]["R2"]["J"]["point"] == 0.95 and rep["arms"]["R2"]["joint_cost"]["point"] == 0.0
    assert rep["arms"]["R0"]["unknown_rate"] == 0.0
    r = an.reading_r(q_ok, h)
    assert (r["reading"], r["qualifier"]) == ("One direction suffices", "Inhibition equals selection")
    # (2) both directions needed, graded beats selection: two-way supported, no qualifier
    rep = an.report_r(_scenario(dis={"R2": 0.7, "R3": 0.95, "R-pick": 0.7}), n_boot=200)
    h = an._holds(rep["hypotheses"])
    assert h == {"HI-1": True, "HI-2": True, "HI-3": True, "HI-4": True, "HI-5": True}
    assert an.reading_r(q_ok, h) == {"reading": "Two-way inhibition supported", "qualifier": None,
                                     "why": "HI-1, HI-2, HI-3 and HI-5 hold"}
    # (3) the shuffled control does as well: it is not the confidence
    same = {f"R-shuf-s{k}": 0.9 for k in (0, 1, 2)}
    rep = an.report_r(_scenario(dis=same, joint={k: 1.0 for k in same}), n_boot=200)
    h = an._holds(rep["hypotheses"])
    assert not h["HI-3"] and an.reading_r(q_ok, h)["reading"] == "Not supported"
    # one shuffled seed tying is enough to fail HI-3
    rep = an.report_r(_scenario(dis={"R-shuf-s1": 0.9}, joint={"R-shuf-s1": 1.0}), n_boot=200)
    assert not an._holds(rep["hypotheses"])["HI-3"]
    # (4) HI-1's three parts: a gain under +0.15, or a joint cost whose interval passes 0.02, fails it
    assert not an._holds(an.report_r(_scenario(dis={"R2": 0.5, "R3": 0.5, "R-pick": 0.5}), n_boot=200)["hypotheses"])["HI-1"]
    assert not an._holds(an.report_r(_scenario(joint={"R2": 0.9, "R3": 0.9}), n_boot=200)["hypotheses"])["HI-1"]
    # (5) calibration lost: R3's margin no longer separates right from wrong on confab_fresh
    rep = an.report_r(_scenario(confab_margin={"R3": lambda i: 1.0 if i % 2 == 0 else 2.0}), n_boot=200)
    h = an._holds(rep["hypotheses"])
    assert not h["HI-5"] and rep["stats"]["AURC:R3-R0|confab_fresh"]["point"] > 0.02
    assert an.reading_r(q_ok, h)["reading"] == "Unclassified"
    # (6) a failed precondition voids Part R whatever the hypotheses say
    for g in q_ok:
        r = an.reading_r({**q_ok, g: False}, {k: True for k in ("HI-1", "HI-2", "HI-3", "HI-4", "HI-5")})
        assert r["reading"] == "Void" and g in r["why"]
    # the reading table, row by row
    T, F = True, False
    table = [((T, T, T, T, T), "Two-way inhibition supported", None),
             ((T, T, T, F, T), "Two-way inhibition supported", "Inhibition equals selection"),
             ((T, F, T, T, T), "One direction suffices", None),
             ((T, F, T, F, T), "One direction suffices", "Inhibition equals selection"),
             ((F, T, T, T, T), "Not supported", None), ((T, T, F, T, T), "Not supported", None),
             ((F, F, F, F, F), "Not supported", None), ((T, T, T, T, F), "Unclassified", None)]
    for vals, reading, qual in table:
        r = an.reading_r(q_ok, dict(zip(("HI-1", "HI-2", "HI-3", "HI-4", "HI-5"), vals)))
        assert (r["reading"], r["qualifier"]) == (reading, qual), vals
    with pytest.raises(FileNotFoundError):
        an.report_r({"R0": _scenario()["R0"]}, n_boot=10)


def test_qgates_and_exit_codes():
    import tier2_inhibition as an

    def sig(i, kind, w, h, m):
        return {"id": f"{kind}{i}", "keys": [f"p{i % 15}"], "kind": kind, "write": {"correct": w}, "hide": {"correct": h, "margin": m}}
    joint = [sig(i, "joint", 1, 0, 0.5 + 0.01 * i) for i in range(30)]
    dis = [sig(i, "dis", int(i % 2 == 0), 1, 5.0 + 0.01 * i) for i in range(30)]
    q = an.qgates_r(joint, dis)
    assert q["Q-a"]["value"] == 0.5 and q["Q-b"]["value"] == 1.0 and q["Q-c"]["value"] == 1.0
    assert all(q[g]["ok"] for g in ("Q-a", "Q-b", "Q-c", "Q-e")) and an.qgates_exit(q) == 0
    weak = an.qgates_r(joint, [sig(i, "dis", int(i % 20 != 0), 1, 0.5 + 0.01 * i) for i in range(30)])
    assert not weak["Q-a"]["ok"] and weak["Q-a"]["value"] < 0.10 and not weak["Q-c"]["ok"]
    assert an.qgates_exit(weak) == 4
    peer = [{"owner": "a" if i % 2 else "b", "a": {"margin": 3.0 if i % 2 else 1.0}, "b": {"margin": 1.0}} for i in range(20)]
    d = an.qgate_d(peer)
    assert d["ok"] and d["value"] == {"a": 1.0, "b": 0.5}
    flat = an.qgate_d([{**p, "a": {"margin": 1.0}} for p in peer])
    assert not flat["ok"]
    assert an.qgates_exit({**q, "Q-d": flat}) == 5 and an.qgates_exit({**weak, "Q-d": flat}) == 4
    lm = an.landmark_check({"joint_fresh_key": 0.95, "dis_fresh_matched": 0.612, "dis_fresh_mismatched": 0.67})
    assert lm["ok"]
    bad = an.landmark_check({"joint_fresh_key": 0.92, "dis_fresh_matched": 0.621, "dis_fresh_mismatched": 0.662})
    assert not bad["ok"] and not bad["splits"]["joint_fresh_key"]["ok"]
    assert an.qgates_exit({**q, "Q-d": flat, "landmarks": bad}) == 6
    assert not an.landmark_check({"joint_fresh_key": 0.944})["ok"]              # a missing split is not a pass


def test_peer_report_and_reading():
    import tier2_inhibition as an

    def arm(share_a, share_b):
        return {"a_id_test": [{**r, "owner": "a"} for r in _preds("a_id_test", 40, 2, lambda i: i % 20 < share_a * 20, "x")],
                "b_id_test": [{**r, "owner": "b"} for r in _preds("b_id_test", 40, 2, lambda i: i % 20 < share_b * 20, "x")]}
    preds = {"P0": arm(0.5, 0.5), "P-self": arm(0.7, 0.6), "P2": arm(0.9, 0.9), "P-wta": arm(0.9, 0.9),
             "P-oracle": arm(0.9, 0.9), "P-shuf-s0": arm(0.5, 0.5)}
    rep = an.report_p(preds, ("a_id_test", "b_id_test"), n_boot=200)
    h = an._holds(rep["hypotheses"])
    assert h == {"HP-1": True, "HP-2": False} and rep["arms"]["P2"]["acc_pool"]["point"] == 0.9
    assert an.reading_p(True, h) == {"reading": "Supported", "qualifier": "equals routing by confidence",
                                     "why": "HP-1 holds, HP-2 does not"}
    assert an.reading_p(False, h)["reading"] == "Void"
    far = an.report_p({**preds, "P-oracle": arm(1.0, 0.9)}, ("a_id_test", "b_id_test"), n_boot=200)
    assert not an._holds(far["hypotheses"])["HP-1"]                             # 0.05 from the oracle: outside 0.03
    assert an.reading_p(True, an._holds(far["hypotheses"]))["reading"] == "Not supported"
    assert an.reading_p(True, {"HP-1": True, "HP-2": True})["qualifier"] is None
