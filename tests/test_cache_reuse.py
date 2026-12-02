"""Cache reuse between same-base specialists (callosum.eval.cache_reuse; plan-adw-channel-options E3) on tiny random
Qwen3 models, CPU, fp32, with a synthetic passage source (no network):
- the "own" arm through the cache path equals plain full-prompt greedy decoding (no cache, unpadded, one row at a
  time): the same tokens, and first-step logits within 1e-5 (fp32; the two paths differ only in matmul shapes);
- writer-all with writer == reader equals own exactly (the same tensors);
- the lower / upper split is at n_layers // 2 exactly (lower layers are the source's tensors, upper the reader's);
- the shuffled control never maps a row to itself;
- every passage has exactly L tokens; the same row gets the same passage in every arm and run.
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest
import torch
from _tier4_tiny import WordTok, chain_row

from callosum.data import tier4 as t4
from callosum.eval import cache_reuse as cr
from callosum.eval import chain as ch

transformers = pytest.importorskip("transformers")

V = 200
WORDS = ["the", "river", "ran", "past", "an", "old", "mill", "and", "the", "town", "grew", "along", "its", "banks",
         "while", "traders", "came", "from", "the", "north", "in", "spring", "and", "left", "before", "the",
         "first", "snow"]
PARAS = [" ".join(WORDS[i % 7:i % 7 + 3 + 2 * (i % 5)]) for i in range(24)]   # 3 to 11 words each
CHAINS = [
    chain_row("j0", "Stim Plaex", ("hometown", "mayor"), ("Geth", "Pu Ponmei"), (0, 1), phr=1),
    chain_row("j1", "Kou Zan", ("hometown", "mayor"), ("Vrim", "Bem Tal"), (0, 1), phr=0),
    chain_row("j2", "Dar Holt", ("employer", "headquarters"), ("Zoustol Trust", "Geth"), (1, 0), phr=2),
    chain_row("j3", "Mira Sol", ("hometown", "mayor"), ("Nengriar", "Pu Ponmei"), (0, 1), phr=2),
    chain_row("j4", "Kou Zan", ("employer", "headquarters"), ("Zoustol Trust", "Vrim"), (1, 0), phr=1),
]


def onehop(rid: str, subject: str, q: str, answer: str, k: int) -> dict:
    return {"id": rid, "family": "fact", "question": q, "answer": answer, "subject": subject, "hops": 1,
            "owners": [k], "domain": k, "relations": ["hometown"], "bridges": None, "unknown_hop": None}


ONE = [onehop("f0", "Stim Plaex", "In which city did Stim Plaex grow up?", "Geth", 0),
       onehop("f1", "Kou Zan", "In which city did Kou Zan grow up?", "Vrim", 0),
       onehop("f2", "Dar Holt", "In which city did Dar Holt grow up?", "Geth", 0),
       onehop("f3", "Mira Sol", "In which city did Mira Sol grow up?", "Nengriar", 1),
       onehop("f4", "Qel Var", "In which city did Qel Var grow up?", "Orphy", 1)]
ROWS = ONE + CHAINS
ENTITIES = ["Stim Plaex", "Kou Zan", "Dar Holt", "Mira Sol", "Geth", "Vrim", "Nengriar", "Zoustol Trust",
            "Pu Ponmei", "Bem Tal", "Qel Var", "Orphy"]


@pytest.fixture(scope="module")
def tok():
    texts = [r["question"] + "\nAnswer:" for r in ROWS] + [" " + e for e in ENTITIES] + ["\n\n", "'s"]
    texts += WORDS + [" " + w for w in WORDS]
    texts += [x for r in CHAINS for x in r["literals"]]
    texts += [f"{e}'s {t4.RELATIONS[r][2]}" for e in ENTITIES for r in t4.RELATIONS]
    return WordTok(texts, V)


def tiny(seed: int, layers: int = 4):
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                   max_position_embeddings=512, tie_word_embeddings=True, eos_token_id=0,
                                   pad_token_id=0, bos_token_id=0)
    return transformers.Qwen3ForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def models():
    return {"s0": tiny(1), "s1": tiny(2), "base": tiny(3)}


@pytest.fixture(scope="module")
def src(tok):
    return cr.PassageSource(tok, PARAS)


@pytest.fixture(scope="module")
def ex(models, tok):
    return cr.CacheReuse([models["s0"], models["s1"]], models["base"], tok, ch.name_vocab(tok, [{"name": e}
                                                                                              for e in ENTITIES]))


@pytest.fixture(scope="module")
def recs(ex, src):
    return ex.run(ROWS, src, length=24, seed=0, arms=cr.ALL_ARMS, batch=3)


# ---------------------------------------------------------------- passages


def test_paragraphs_drop_headings_and_blank_lines():
    lines = [" = Valkyria = \n", " \n", " The game began development in 2010 . \n", " = = Plot = = \n", " It is . \n"]
    assert cr.paragraphs_from_lines(lines) == ["The game began development in 2010 .", "It is ."]


@pytest.mark.parametrize("length", [1, 5, 37, 120])
def test_passages_have_exactly_L_tokens(src, length):
    for r in ROWS:
        for seed in (0, 1, 2):
            ids = src.ids(r["id"], seed, length)
            assert len(ids) == length
            # the cut is a prefix of the joined paragraphs' tokens
            assert ids == src.by_start(src.start(r["id"], seed), length + 3)[:length]


def test_passage_needs_enough_text(tok):
    with pytest.raises(ValueError):
        cr.PassageSource(tok, ["the river"]).by_start(0, 50)


def test_passage_choice_is_a_seeded_hash_of_the_row_id(tok, src):
    fresh = cr.PassageSource(tok, PARAS)
    for r in ROWS:
        assert fresh.start(r["id"], 1) == src.start(r["id"], 1) == cr.passage_index(r["id"], 1, len(PARAS))
    starts = {s: [src.start(r["id"], s) for r in ROWS] for s in (0, 1, 2)}
    assert starts[0] != starts[1] or starts[1] != starts[2]


def test_same_row_same_passage_across_arms_and_runs(ex, src, recs):
    a = ex.run(ROWS, src, length=24, seed=0, arms=("own",), batch=2)
    b = ex.run(ROWS, src, length=24, seed=0, arms=("base-lower", "shuffled"), batch=5)
    for x, y, z in zip(recs, a, b):
        assert x["id"] == y["id"] == z["id"]
        assert x["passage_start"] == y["passage_start"] == z["passage_start"]
        assert x["ctx_sha"] == y["ctx_sha"] == z["ctx_sha"] == cr.ctx_sha(src.ids(x["id"], 0, 24))
        assert y["arms"]["own"] == x["arms"]["own"]   # batching does not change the answer
    assert set(recs[0]["arms"]) == set(cr.ALL_ARMS)


# ---------------------------------------------------------------- own = plain full-prompt decoding


def _plain_greedy(model, ids: list[int], steps: int, eos: int = 0) -> tuple[list[int], torch.Tensor]:
    """No cache, no padding: the whole sequence through the model at every step."""
    out, first = [], None
    seq = list(ids)
    with torch.no_grad():
        for _ in range(steps):
            lg = model(input_ids=torch.tensor([seq])).logits[0, -1]
            if first is None:
                first = lg.clone()
            x = int(lg.argmax())
            if x == eos:
                break
            out.append(x)
            seq.append(x)
    return out, first


def test_own_arm_equals_full_prompt_greedy(ex, src, recs, models, tok):
    for r, rec in zip(ROWS, recs):
        k = rec["reader"]
        prompt = cr.reader_prompt(r, rec["name"], cr.SEP)
        full = src.ids(r["id"], 0, 24) + cr._ids(tok, prompt)
        want, first = _plain_greedy(ex.specs[k], full, ex.max_new)
        assert rec["arms"]["own"]["pred"] == tok.decode(want, skip_special_tokens=True), r["id"]
        top = first.topk(2).values
        assert rec["arms"]["own"]["margin"] == pytest.approx((top[0] - top[1]).item(), abs=1e-5)
    # first-step logits through the cache path, batched with left padding inside the question segment
    rows = ONE[:3]
    ctx = torch.tensor([src.ids(r["id"], 0, 24) for r in rows])
    own = cr.encode_context(models["s0"], ctx)
    seqs = [cr._ids(tok, cr.reader_prompt(r, None, cr.SEP)) for r in rows]
    q, mask, pos = cr._segment(seqs, 0, 24, "cpu")
    with torch.no_grad():
        got = models["s0"](input_ids=q, attention_mask=mask, position_ids=pos,
                           past_key_values=cr.build_cache(own.kv), use_cache=True).logits[:, -1]
    for b, (r, s) in enumerate(zip(rows, seqs)):
        _, first = _plain_greedy(models["s0"], src.ids(r["id"], 0, 24) + s, 1)
        assert torch.allclose(got[b], first, atol=1e-5)
    assert pos[0, -1].item() == 24 + len(seqs[0]) - 1   # RoPE continues after the cache


def test_joint_writer_reads_the_passage_on_its_own_cache(ex, src, recs, tok):
    for r, rec in zip(ROWS, recs):
        if rec["kind"] != "joint":
            assert rec["name"] is None and rec["writer"] == (rec["reader"] + 1) % 2
            continue
        assert (rec["writer"], rec["reader"]) == tuple(r["owners"])
        full = src.ids(r["id"], 0, 24) + cr._ids(tok, cr.writer_prompt(r, cr.SEP))
        toks, _, _ = cr.greedy_on_cache(ex.specs[rec["writer"]], None, [full], ex.steps, 0, ex.allowed)
        assert rec["name"] == ch.name_text(tok.decode(toks[0], skip_special_tokens=True))


# ---------------------------------------------------------------- arms


def test_writer_all_with_writer_equal_reader_is_own(models, tok, src):
    m = models["s0"]
    same = cr.CacheReuse([m, m], models["base"], tok, ch.name_vocab(tok, [{"name": e} for e in ENTITIES]))
    out = same.run(ROWS, src, length=24, seed=0, arms=("own", "writer-all", "writer-lower", "writer-lower-splice"),
                   batch=4)
    for rec in out:
        own = rec["arms"]["own"]
        assert rec["arms"]["writer-all"] == own                         # identical tensors: exact
        assert rec["arms"]["writer-lower-splice"] == own
        lo = rec["arms"]["writer-lower"]                                 # the same ops split in two: fp32 equal
        assert lo["pred"] == own["pred"] and lo["margin"] == pytest.approx(own["margin"], abs=1e-5)


@pytest.mark.parametrize("layers", [4, 5, 6])
def test_lower_upper_split_is_at_half_the_layers(layers, src):
    rd, wr = tiny(11, layers), tiny(12, layers)
    assert cr.split_layer(rd) == layers // 2 == cr.n_layers(rd) // 2
    ctx = torch.tensor([src.ids("f0", 0, 16), src.ids("f1", 0, 16)])
    own, w = cr.encode_context(rd, ctx), cr.encode_context(wr, ctx)
    s = layers // 2
    assert own.split == w.split == s and w.resid.shape == (2, 16, 64)
    lower = cr.arm_kv("writer-lower", own, w, None, rd)
    splice = cr.arm_kv("writer-lower-splice", own, w, None, rd)
    assert len(lower) == len(splice) == layers
    for i in range(layers):
        if i < s:
            assert lower[i][0] is w.kv[i][0] and splice[i][1] is w.kv[i][1]
            assert not torch.allclose(lower[i][0], own.kv[i][0])
        else:
            assert splice[i][0] is own.kv[i][0]
            assert not torch.allclose(lower[i][0], w.kv[i][0])
            assert not torch.allclose(lower[i][0], own.kv[i][0])   # the reader's layers on a foreign residual
    # the reader's upper layers on its own residual reproduce its own upper K/V
    up = cr.upper_from(rd, own.resid, s)
    assert len(up) == layers - s
    for i in range(s, layers):
        assert torch.allclose(up[i - s][0], own.kv[i][0], atol=1e-6)
        assert torch.allclose(up[i - s][1], own.kv[i][1], atol=1e-6)
    # the module is restored after the split pass
    assert len(cr.decoder(rd).layers) == layers and not isinstance(cr.decoder(rd).norm, torch.nn.Identity)
    with pytest.raises(ValueError):
        cr.compose(w.kv, up[:-1], s)


def test_shuffled_never_maps_a_row_to_itself(recs):
    for rec in recs:
        assert rec["shuffled_from"] is not None and rec["shuffled_from"] != rec["id"]
    by_id = {r["id"]: r for r in recs}
    for rec in recs:   # the donor shares the reader (one reader batch)
        assert by_id[rec["shuffled_from"]]["reader"] == rec["reader"]
        assert by_id[rec["shuffled_from"]]["kind"] == rec["kind"]
    for n in range(2, 9):
        for seed in range(30):
            p = cr.derangement(n, random.Random(seed))
            assert sorted(p) == list(range(n)) and all(a != b for a, b in enumerate(p))
    assert cr.derangement(1, random.Random(0)) is None


def test_singleton_groups_are_pooled_for_the_shuffle(ex, src, tok):
    rows = [ROWS[0], ONE[3], CHAINS[2]]   # each alone in its (kind, writer, reader) group
    out = ex.run(rows, src, length=12, seed=0, arms=("own", "shuffled"), batch=4)
    ids = [r["id"] for r in rows]
    assert sorted(r["shuffled_from"] for r in out) == sorted(ids)            # a derangement of the singletons
    for r, rec in zip(rows, out):
        assert rec["shuffled_from"] not in (None, rec["id"])
        # the row's own reader encoding the donor's passage, then the row's own question
        reader = ex.specs[rec["reader"]]
        kv = cr.encode_context(reader, torch.tensor([src.ids(rec["shuffled_from"], 0, 12)])).kv
        assert rec["arms"]["shuffled"] == ex._answer(rec["reader"], [r], [rec["name"]], kv)[0]
    two = ex.run([ROWS[0], CHAINS[2]], src, length=12, seed=0, arms=("own", "shuffled"), batch=4)
    assert [r["shuffled_from"] for r in two] == ["j2", "f0"]
    one = ex.run([CHAINS[2]], src, length=12, seed=0, arms=("own", "shuffled"))   # no possible donor
    assert one[0]["shuffled_from"] is None and one[0]["arms"]["shuffled"] == one[0]["arms"]["own"]
    # one singleton beside a full group: its donor is drawn from the other rows of the call
    mixed = ex.run(ONE[:3] + [CHAINS[2]], src, length=12, seed=0, arms=("own", "shuffled"), batch=4)
    assert mixed[3]["shuffled_from"] in {"f0", "f1", "f2"}


def test_shuffled_cache_is_another_rows_own(models, src):
    ctx = torch.tensor([src.ids(r, 0, 16) for r in ("f0", "f1", "f2")])
    own = cr.encode_context(models["s0"], ctx)
    perm = cr.derangement(3, random.Random(5))
    kv = cr.arm_kv("shuffled", own, None, None, models["s0"], perm)
    for b, d in enumerate(perm):
        assert torch.equal(kv[0][0][b], own.kv[0][0][d])


def test_chunks_never_leave_one_row():
    assert cr.chunks([0, 1, 2, 3, 4], 2) == [[0, 1], [2, 3, 4]]
    assert cr.chunks([7], 4) == [[7]]
    assert cr.chunks(list(range(6)), 1) == [[0, 1], [2, 3], [4, 5]]
    assert cr.batch_for(2000, 12000) == 6 and cr.batch_for(200, 12000) == 60 and cr.batch_for(9000, 12000) == 2


def test_roles():
    assert cr.roles(ONE[0], 8) == (1, 0) and cr.roles(ONE[3], 2) == (0, 1)
    assert cr.roles(onehop("x", "a", "q", "a", 7), 8) == (0, 7)
    assert cr.roles(CHAINS[2], 8) == (1, 0)
    with pytest.raises(ValueError):
        cr.roles({**CHAINS[0], "owners": [0, None]}, 8)


def test_nocontext_and_arm_validation(ex, src):
    nc = ex.run_nocontext(ROWS, batch=4)
    assert [r["id"] for r in nc] == [r["id"] for r in ROWS]
    assert all(set(r["arms"]) == {"nocontext"} and r["L"] == 0 for r in nc)
    with pytest.raises(ValueError):
        ex.run(ROWS, src, length=8, seed=0, arms=("own", "writer-middle"))


# ---------------------------------------------------------------- timing


def test_time_prefill_cpu_path(models, src, tok):
    rd = models["s0"]
    ctx = torch.tensor([src.ids("f0", 0, 32)])
    seqs = [cr._ids(tok, cr.reader_prompt(ONE[0], None, cr.SEP))]
    sources = {"writer": cr.encode_context(models["s1"], ctx), "base": cr.encode_context(models["base"], ctx)}
    t = cr.time_prefill(rd, ctx, seqs, sources, pad=0, repeats=3)
    assert set(t) == {"full", "writer-all", "writer-lower", "base-all", "base-lower"}
    assert all(v > 0 for v in t.values())
    s = cr.savings({"full": 2.0, "writer-all": 0.5, "writer-lower": 1.5})
    assert s == {"writer-all": 0.75, "writer-lower": 0.25}
    assert cr.timed(lambda: None, "cpu") >= 0


# ---------------------------------------------------------------- analysis (scripts/analysis/tier4_cache_reuse.py)


def _analysis():
    p = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "tier4_cache_reuse.py"
    spec = importlib.util.spec_from_file_location("tier4_cache_reuse", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_analysis_states_and_combinations():
    an = _analysis()
    assert an.at_most({"ci": [0.0, 0.02]}, 0.02) == "holds"
    assert an.at_most({"ci": [0.021, 0.05]}, 0.02) == "fails"
    assert an.at_most({"ci": [-0.01, 0.03]}, 0.02) == "inconclusive"
    assert an.more_than({"ci": [0.051, 0.2]}, 0.05) == "holds"
    assert an.more_than({"ci": [0.0, 0.05]}, 0.05) == "fails"
    assert an.combine_all(["holds", "holds"]) == "holds" and an.combine_all(["holds", "fails"]) == "fails"
    assert an.combine_all(["holds", "inconclusive"]) == "inconclusive"
    assert an.combine_any(["fails", "holds"]) == "holds" and an.combine_any(["fails", "fails"]) == "fails"
    assert an.combine_any(["void", "void"]) == "void"
    tim = {800: {"batch1": {"saving": {"base-lower": {"median": 0.2}}}},
           2000: {"batch1": {"saving": {"base-lower": {"median": 0.35}}}}}
    k2 = an.h_k2(tim, "base-lower")
    assert k2["state"] == "fails" and k2["only_at_2000"]
    assert an.h_k2(tim, "writer-lower")["state"] == "untestable"
    q = an.quartiles([1.0, 2.0, 3.0, 4.0, 5.0])
    assert q["median"] == 3.0 and q["q1"] == 2.0 and q["q3"] == 4.0


def test_analysis_end_to_end_on_synthetic_preds(tmp_path):
    an = _analysis()
    rng = random.Random(0)

    def rec(i, kind, arm_correct):
        arms = {"own": {"correct": 1}, **{a: {"correct": c} for a, c in arm_correct.items()}}
        return {"id": f"{kind}{i}", "kind": kind, "keys": [f"s{i // 2}"], "arms": arms, "shuffled_from": "x",
                "name_ok": 1 if kind == "joint" else None}

    def dump(name, recs):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in recs))

    for kind in an.KINDS:
        dump(f"nocontext-{kind}.jsonl", [{"id": f"{kind}{i}", "keys": [f"s{i // 2}"],
                                          "arms": {"nocontext": {"correct": 1}}} for i in range(200)])
        for L in (200, 800, 2000):
            for s in (0, 1, 2):
                dump(f"cache-{kind}-L{L}-s{s}.jsonl", [
                    rec(i, kind, {"writer-lower": 1, "base-lower": 1, "shuffled": 1,
                                  "writer-all": int(rng.random() > 0.3), "base-all": int(rng.random() > 0.3)})
                    for i in range(200)])
    for L, sv in ((200, 0.1), (800, 0.35), (2000, 0.45)):
        t = {"full": 1.0, "writer-all": 0.2, "base-all": 0.2, "writer-lower": 1 - sv, "base-lower": 1 - sv}
        dump(f"timing-L{L}.jsonl", [{"batch_size": 1, "batch": 1, "seconds": t, "saving": cr.savings(t)}] * 8)
    rep = an.analyse(tmp_path, n_boot=200)
    v = rep["verdicts"]
    assert v["H-K1"]["state"] == "holds" and v["H-K1"]["per_arm"] == {"writer-lower": "holds", "base-lower": "holds"}
    assert v["H-K3"]["state"] == "holds"
    assert v["H-K2"]["state"] == "holds" and v["H-K2"]["with_h_k1"] == ["writer-lower", "base-lower"]
    assert rep["precondition"]["joint"][800]["holds"] and rep["precondition"]["joint"][800]["joint_writer_acc"] == 1
    assert rep["accuracy"]["onehop"][800]["own"] == {"mean": 1.0, "range": [1.0, 1.0],
                                                     "per_seed": {0: 1.0, 1: 1.0, 2: 1.0}}
    assert rep["timing"][800]["batch1"]["saving"]["base-lower"]["median"] == pytest.approx(0.35)
    # a precondition failure voids the accuracy hypotheses at that L
    dump("nocontext-joint.jsonl", [{"id": f"joint{i}", "keys": [f"s{i // 2}"], "arms": {"nocontext": {"correct": 1}}}
                                   for i in range(200)])
    for s in (0, 1, 2):
        dump(f"cache-joint-L800-s{s}.jsonl", [rec(i, "joint", {"writer-lower": 0, "base-lower": 0, "shuffled": 0,
                                                               "writer-all": 0, "base-all": 0}) for i in range(200)])
        recs = [json.loads(x) for x in (tmp_path / f"cache-joint-L800-s{s}.jsonl").read_text().splitlines()]
        for r in recs:
            r["arms"]["own"]["correct"] = int(int(r["id"][5:]) < 50)   # own 0.25 against no-context 1.0
        dump(f"cache-joint-L800-s{s}.jsonl", recs)
    rep = an.analyse(tmp_path, n_boot=200)
    assert rep["precondition"]["joint"][800]["holds"] is False
    assert rep["verdicts"]["H-K1"]["detail"]["base-lower"]["joint"]["state"] == "void"


def test_analysis_drops_unshuffled_rows():
    an = _analysis()

    def r(i, own, sh, donor):
        return {"id": f"x{i}", "keys": [f"s{i}"], "shuffled_from": donor,
                "arms": {"own": {"correct": own}, "shuffled": {"correct": sh}}}

    by_seed = {0: [r(0, 1, 1, "x1"), r(1, 1, 1, "x0"), r(2, 1, 0, None)]}
    c = an.cost(by_seed, "shuffled", n_boot=50)
    assert c["excluded_unshuffled"] == 1 and c["n"] == 2 and c["point"] == 0.0
    assert an.cost(by_seed, "own", n_boot=50)["n"] == 3


# ---------------------------------------------------------------- the confidence-gated arm


def _grec(i, kind, own, arm_c, margin):
    return {"id": f"{kind}{i}", "kind": kind, "keys": [f"s{i}"], "shuffled_from": "z",
            "arms": {"own": {"correct": own, "margin": 1.0},
                     **{a: {"correct": arm_c, "margin": margin} for a in ("writer-lower", "base-lower",
                                                                          "writer-all", "base-all")}}}


def test_gated_arm_and_tau_rule():
    an = _analysis()
    rec = _grec(0, "onehop", 1, 0, 0.5)
    assert an.gated_correct(rec, "base-all", 0.6) == 1 and an.gated_correct(rec, "base-all", 0.5) == 0
    # calibration: confident reuse rows are right, unsure ones wrong; own always right
    cal = {k: [_grec(i, k, 1, int(i >= 50), i / 10) for i in range(100)] for k in an.KINDS}
    pt = an.pick_tau(cal, "base-lower")
    # the smallest tau with gated accuracy >= 1 - 0.02: two of the 50 wrong rows may pass the gate
    assert pt["tau"] == pytest.approx(4.8) and pt["cal_coverage"] == pytest.approx(0.52)
    assert all(v >= 0.98 for v in pt["cal_acc"].values())
    # a reuse arm that is always wrong keeps at most the 0.02 tolerance's worth of rows; with no slack, none
    bad = {k: [_grec(i, k, 1, 0, i / 10) for i in range(100)] for k in an.KINDS}
    assert an.pick_tau(bad, "writer-all")["cal_coverage"] <= 0.02
    assert an.pick_tau(bad, "writer-all", tol=0.0)["tau"] == float("inf")
    assert an.coverage(bad["joint"], "writer-all", float("inf")) == 0.0
    # fallback rows pay the reuse prefill and own's full prefill
    assert an.gated_saving(0.2, 1.0, 1.0) == pytest.approx(0.8)
    assert an.gated_saving(0.2, 1.0, 0.5) == pytest.approx(0.3)
    assert an.gated_saving(0.5, 1.0, 0.0) == pytest.approx(-0.5)


def test_gated_arm_end_to_end_and_h_k4(tmp_path):
    an = _analysis()

    def dump(name, recs):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in recs))

    for kind in an.KINDS:
        dump(f"nocontext-{kind}.jsonl", [{"id": f"{kind}{i}", "keys": [f"s{i}"], "arms": {"nocontext": {"correct": 1}}}
                                         for i in range(100)])
        dump(f"cal-{kind}-L800-s0.jsonl", [_grec(i, kind, 1, int(i >= 50), i / 10) for i in range(100)])
        for s in (0, 1, 2):
            dump(f"cache-{kind}-L800-s{s}.jsonl", [_grec(i, kind, 1, int(i >= 50), i / 10) for i in range(100)])
    t = {"full": 1.0, "writer-all": 0.1, "base-all": 0.1, "writer-lower": 0.55, "base-lower": 0.55}
    dump("timing-L800.jsonl", [{"batch_size": 1, "batch": 1, "seconds": t, "saving": cr.savings(t)}] * 4)
    rep = an.analyse(tmp_path, n_boot=100)
    g = rep["gated"][800]["base-all"]
    assert g["tau"] == pytest.approx(4.8) and g["coverage"] == pytest.approx(0.52)
    assert g["test"]["joint"]["cost"]["point"] == pytest.approx(0.02)
    assert g["saving_batch1"] == pytest.approx(1 - (0.1 + 0.48))           # 0.42
    k4 = rep["verdicts"]["H-K4"]
    assert k4["per_arm"]["base-all"]["state"] == "holds"
    assert k4["per_arm"]["base-lower"]["state"] == "fails"                  # 1 - (0.55 + 0.48) < 0.30
    assert k4["state"] == "holds"


# ---------------------------------------------------------------- the runner (scripts/dl385/_tier4_cache_reuse.py)


def _runner():
    p = Path(__file__).resolve().parents[1] / "scripts" / "dl385" / "_tier4_cache_reuse.py"
    spec = importlib.util.spec_from_file_location("_tier4_cache_reuse", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod   # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


def test_runner_done_checks_the_arm_set(tmp_path):
    rn = _runner()
    u = rn.Unit("cache-onehop-L800-s0", "cache", "onehop", 800, 0, expect=2, arms=["own", "shuffled"])
    p = tmp_path / f"{u.name}.jsonl"
    assert not rn.done(u, tmp_path)
    p.write_text("".join(json.dumps({"id": i, "arms": {"own": {}}}) + "\n" for i in "ab"))
    assert not rn.done(u, tmp_path)                                         # an arm is missing
    p.write_text("".join(json.dumps({"id": i, "arms": {"own": {}, "shuffled": {}}}) + "\n" for i in "ab"))
    assert rn.done(u, tmp_path)
    p.write_text(json.dumps({"id": "a", "arms": {"own": {}, "shuffled": {}}}) + "\n")
    assert not rn.done(u, tmp_path)                                         # a row is missing
    t = rn.Unit("timing-L800", "timing", "onehop", 800, 0, expect=1)
    (tmp_path / "timing-L800.jsonl").write_text(json.dumps({"seconds": {}}) + "\n")
    assert rn.done(t, tmp_path)


def test_runner_rows_limit_per_domain_and_calibration_is_disjoint(tmp_path):
    rn = _runner()
    for k in range(3):
        (tmp_path / f"d{k}_id_test.jsonl").write_text("".join(
            json.dumps({"id": f"d{k}-{i}", "owners": [k], "hops": 1}) + "\n" for i in range(40)))
    (tmp_path / "n3_joint_test2.jsonl").write_text("".join(
        json.dumps({"id": f"j{i}", "owners": [i % 3, (i + 1) % 3], "hops": 2, "unknown_hop": None}) + "\n"
        for i in range(60)))
    rows, cal = rn.select_rows(tmp_path, 3, per_domain=10, joint_rows=20, cal_per_domain=5, cal_joint=8)
    assert len(rows["onehop"]) == 30 and len(rows["joint"]) == 20 and len(cal["onehop"]) == 15 and len(cal["joint"]) == 8
    for f in ("onehop", "joint"):
        assert not {r["id"] for r in rows[f]} & {r["id"] for r in cal[f]}
    lim, lcal = rn.select_rows(tmp_path, 3, 10, 20, 5, 8, limit=3)
    from collections import Counter
    assert Counter(r["owners"][0] for r in lim["onehop"]) == {0: 3, 1: 3, 2: 3}   # every domain, not just d0
    assert len(lim["joint"]) == 3 and Counter(r["owners"][0] for r in lcal["onehop"]) == {0: 3, 1: 3, 2: 3}
    assert [r["id"] for r in lim["onehop"] if r["owners"][0] == 1] == [r["id"] for r in rows["onehop"]
                                                                       if r["owners"][0] == 1][:3]
    units = rn.plan_units(lim, [800], [0, 1], [], [1], ["own", "shuffled"], lcal)
    names = [u.name for u in units]
    assert names[:4] == ["nocontext-onehop", "nocontext-joint", "cal-onehop-L800-s0", "cal-joint-L800-s0"]
    assert all(u.arms == ["own", "shuffled"] for u in units if u.kind == "cache")
    assert {u.split for u in units if u.name.startswith("cal")} == {"cal"}
