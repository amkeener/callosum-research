"""Tier 4 chain executor (callosum.eval.chain) on tiny random Qwen3-like models, CPU: the question forms equal the
generator's literals; the 2-hop C6 path equals tier 2's text channel (c6s) on constructed rows; 3-hop literal
substitution; C3-argmax = C6 row for row (and C3-soft at T -> 0 = C3-argmax); oracle routing (owners, seeded
random on unknowns, the routed specialist is the one that runs); routing-vs-handoff error attribution; the shuffled
writer deranges every handoff; a "none" route answers "unknown". The tiny LM is the stub in _tier4_tiny (no
transformers on yoga); `test_*_qwen3` repeat the key identities on transformers' Qwen3 where it is installed."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from _tier4_tiny import TinyLM, WordTok, chain_row

from callosum.data import tier4 as t4
from callosum.eval import chain as ch

V = 160
DATA = Path("data/tier4/sample")

# domain 0: people; domain 1: cities and people; domain 2: organisations (owners are per test row)
ROWS = [
    chain_row("r0", "Stim Plaex", ("hometown", "mayor"), ("Geth", "Pu Ponmei"), (0, 1), phr=1),
    chain_row("r1", "Kou Zan", ("hometown", "mayor"), ("Vrim", "Bem Tal"), (0, 1), phr=0),
    chain_row("r2", "Dar Holt", ("employer", "headquarters"), ("Zoustol Trust", "Geth"), (0, 2), phr=2),
    chain_row("r3", "Mira Sol", ("hometown", "mayor"), ("Nengriar", "Pu Ponmei"), (0, 1), phr=2),
]
ROWS3 = [
    chain_row("t0", "Nengriar", ("sister city", "port", "port"), ("Stouth", "Piatirti", "Kraeskugur"), (1, 0, 1),
              phr=2),
    chain_row("t1", "Stim Plaex", ("employer", "headquarters", "mayor"), ("Zoustol Trust", "Geth", "Bem Tal"),
              (0, 2, 1), phr=1),
    chain_row("t2", "Kou Zan", ("hometown", "port", "mayor"), ("Vrim", "Stouth", "Mira Sol"), (0, 1, 2), phr=0),
]
UNK = [chain_row("u0", "Qel Var", ("hometown", "mayor"), ("Geth", "Pu Ponmei"), (None, None), unknown_hop=1),
       chain_row("u1", "Stim Plaex", ("hometown", "port", "mayor"), ("Orphy", "", ""), (0, None, None),
                 unknown_hop=2)]
ENTITIES = [{"name": x} for x in ["Stim Plaex", "Kou Zan", "Dar Holt", "Mira Sol", "Geth", "Vrim", "Nengriar",
                                  "Stouth", "Piatirti", "Kraeskugur", "Zoustol Trust", "Pu Ponmei", "Bem Tal",
                                  "Qel Var", "Orphy"]]


@pytest.fixture(scope="module")
def tok():
    texts = [r["question"] + "\nAnswer:" for r in ROWS + ROWS3 + UNK]
    texts += [x for r in ROWS + ROWS3 + UNK for x in (r["literals"] or []) if x]
    texts += [" " + e["name"] for e in ENTITIES] + [" unknown", "'s", " none", " <d0>", " <d1>", " <d2>", " x"]
    texts += [f"{e['name']}'s {t4.RELATIONS[r][2]}" for e in ENTITIES for r in t4.RELATIONS]
    return WordTok(texts, V)


@pytest.fixture(scope="module")
def specs():
    return [TinyLM(V, seed=s) for s in (1, 2, 3)]


def _ex(specs, tok, vocab="names", router=None):
    v = ch.name_vocab(tok, ENTITIES) if vocab == "names" else None
    return ch.Executor(specs, tok, v, router)


# ---------------------------------------------------------------- forms


def _sample_rows():
    rows = []
    for n in (2, 4, 8):
        for f in ("joint_test2", "joint_test3", "confab", "conf_val", "joint_val"):
            p = DATA / f"n{n}_{f}.jsonl"
            rows += [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []
    return rows


def test_forms_equal_generator_literals():
    rows = _sample_rows() + ROWS + ROWS3 + UNK
    assert len(rows) > 50
    for r in rows:
        q = r["question"]
        assert ch.writer_text(r, 1, None, "prefix") == q[:r["spans"][0][1]]
        assert ch.writer_text(r, 1, None, "phrase") == t4.phrase(r["subject"], r["relations"][0])
        starts = ch.phrase_starts(r)
        for k, (b, lit) in enumerate(zip(r["bridges"], r["literals"]), start=1):
            if b is None:
                continue
            assert ch.form_text(r, k, b) == lit
            assert r["spans"][k][0] == starts[min(k, r["hops"] - 2)]  # where the k-th intermediate sits
        if r["hops"] == 3 and r["bridges"][0] is not None:
            assert starts[1] == r["spans"][1][0]
            # the hop-2 writer reads the question up to the hop-2 phrase, then that phrase in hop 1's possessive form
            b = r["bridges"][0]
            assert ch.writer_text(r, 2, b, "prefix") == q[:r["spans"][1][0]] + t4.phrase(b, r["relations"][1])


def test_insert_owns_the_space():
    assert ch.insert("Who governs ", "Geth", "?") == "Who governs Geth?"
    assert ch.insert("Who governs ", "", "?") == "Who governs?"
    assert ch.insert("", "Geth", " is twinned") == "Geth is twinned"


# ---------------------------------------------------------------- tier 2 identity


class _Plain:
    """tier1_eval._PlainModel's surface on a preloaded model."""

    def __init__(self, model):
        self.model, self.pad = model, 0

    def generate(self, batch, max_new_tokens, eval_shuffle=False):
        r = batch["reader"]
        return self.model.generate(input_ids=r["input_ids"], attention_mask=r["attention_mask"],
                                   max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.pad)


def _tier2_c6s(specs, tok, rows):
    from callosum.eval.text_channel import build_rows_tier2
    from callosum.eval.tier1_eval import predict
    a, b = _Plain(specs[0]), _Plain(specs[1])
    routed, names = build_rows_tier2("c6s", rows, a, tok, "cpu", 8)
    return predict(b, tok, routed, "cpu", 8, max_len=256), names


def _check_c6_equals_tier2(specs, tok):
    rows = [r for r in ROWS if r["owners"] == [0, 1]]
    ref, names = _tier2_c6s(specs, tok, rows)
    from callosum.eval.tier1_eval import MAX_NEW_TOKENS
    cfg = ch.ExecConfig(n=2, arm="c6", steps=MAX_NEW_TOKENS, writer_prompt="phrase", batch=8)
    recs = _ex(specs, tok, vocab=None).run(rows, cfg)
    assert all(names[r["id"]] for r in rows), "constructed rows must give non-empty writer names"
    for r, rec in zip(rows, recs):
        assert rec["names"] == [names[r["id"]]]
        assert rec["pred"] == ref[r["id"]]


def test_2hop_c6_equals_tier2_text_channel(specs, tok):
    _check_c6_equals_tier2(specs, tok)


# ---------------------------------------------------------------- 3-hop substitution


def test_3hop_literal_substitution(specs, tok, monkeypatch):
    seen = []
    real = ch.greedy

    def spy(model, seqs, steps, eos, allowed=None, vocab=None):
        seen.append((specs.index(model), [list(s) for s in seqs]))
        return real(model, seqs, steps, eos, allowed, vocab)

    monkeypatch.setattr(ch, "greedy", spy)
    ex = _ex(specs, tok)
    ex.run(ROWS3, ch.ExecConfig(n=3, arm="c6o", batch=8))
    ids = lambda s: tok(s)["input_ids"]  # noqa: E731
    inputs = [s for _, seqs in seen for s in seqs]
    for r in ROWS3:
        assert ids(r["literals"][-1] + "\nAnswer:") in inputs          # final reader: both bridges substituted
        assert ids(r["question"][:r["spans"][0][1]]) in inputs          # hop-1 writer: the question to the phrase
        hop2 = r["question"][:r["spans"][1][0]] + t4.phrase(r["bridges"][0], r["relations"][1])
        assert ids(hop2) in inputs                                       # hop-2 writer: true b1 in, possessive phrase
    # c6 with scripted writer names: the final form substitutes the hop-2 name for the whole nested phrase
    monkeypatch.setattr(ch, "greedy", real)
    names = iter(["Alpha", "Beta Gamma"])  # one _write call per hop

    def fake_write(self, jobs, cfg):
        x = next(names)
        return [ch.Handoff([], x, None, [{"pmax": 0.5, "logp": -0.7, "margin": 0.1, "ent": 1.0}]) for _ in jobs]

    finals = []

    def fake_answer(self, jobs, cfg):
        finals.extend(s for _, s in jobs)
        return [("x", 1.0, -1.0) for _ in jobs]

    monkeypatch.setattr(ch.Executor, "_write", fake_write)
    monkeypatch.setattr(ch.Executor, "_answer", fake_answer)
    tok2 = WordTok([r["question"] for r in ROWS3] + [" Alpha Beta Gamma\nAnswer:"], V)
    recs = ch.Executor(specs, tok2, [1, 2]).run(ROWS3, ch.ExecConfig(n=3, arm="c6", batch=8))
    for r, rec in zip(ROWS3, recs):
        q = r["question"]
        want = q[:ch.phrase_starts(r)[1]] + "Beta Gamma" + q[r["spans"][0][1]:] + "\nAnswer:"
        assert tok2(want)["input_ids"] in finals
        assert rec["names"] == ["Alpha", "Beta Gamma"]
        assert rec["scores"]["logp_sum"] == pytest.approx(-1.4)          # summed over the two handoffs


# ---------------------------------------------------------------- C3-argmax = C6


def _check_argmax_equals_c6(specs, tok):
    rows = ROWS + ROWS3 + UNK
    ex = _ex(specs, tok)
    c6 = ex.run(rows, ch.ExecConfig(n=3, arm="c6", batch=4))
    am = ex.run(rows, ch.ExecConfig(n=3, arm="c3argmax", batch=4))
    sf = ex.run(rows, ch.ExecConfig(n=3, arm="c3soft", temp=1e-4, batch=4))
    for a, b, c in zip(c6, am, sf):
        assert a["names"] == b["names"] == c["names"]
        assert a["pred"] == b["pred"] == c["pred"]
        assert a["correct"] == b["correct"]
        assert a["scores"]["logp_sum"] == pytest.approx(b["scores"]["logp_sum"])
        assert a["scores"]["final_margin"] == pytest.approx(b["scores"]["final_margin"], abs=1e-5)
    return c6


def test_c3argmax_equals_c6_row_for_row(specs, tok):
    c6 = _check_argmax_equals_c6(specs, tok)
    assert any(len(r["names"]) == 2 for r in c6) and all(r["hop_scores"] for r in c6 if r["hops"] > 1)


def test_c3soft_mixes_reader_embeddings(specs, tok):
    """At T = 1 the soft write differs from the argmax write (the mixture reaches the reader), on the same names."""
    ex = _ex(specs, tok)
    am = ex.run(ROWS, ch.ExecConfig(n=3, arm="c3argmax", batch=4))
    sf = ex.run(ROWS, ch.ExecConfig(n=3, arm="c3soft", temp=1.0, batch=4))
    assert [a["names"] for a in am] == [s["names"] for s in sf]
    assert any(a["scores"]["final_margin"] != pytest.approx(s["scores"]["final_margin"], abs=1e-6)
               for a, s in zip(am, sf))


def test_embed_soft_piece_is_the_mixture(specs):
    m = specs[0]
    vocab = torch.tensor([3, 5, 7])
    p = torch.tensor([0.2, 0.3, 0.5])
    emb, mask = ch._embed(m, [[1, 2, p], [4]], vocab)
    E = m.get_input_embeddings().weight
    torch.testing.assert_close(emb[0, 2], p @ E[vocab])
    torch.testing.assert_close(emb[1, 2], E[4])
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


# ---------------------------------------------------------------- routing


def test_oracle_routing(specs, tok, monkeypatch):
    for r in ROWS + ROWS3:
        for h in range(1, r["hops"] + 1):
            assert ch.oracle_route(r, h, 3, 0) == r["owners"][h - 1]
    u = UNK[0]
    picks = {ch.oracle_route({**u, "id": f"u{i}"}, 1, 8, 0) for i in range(40)}
    assert len(picks) > 1 and picks <= set(range(8))
    assert ch.oracle_route(u, 1, 8, 0) == ch.oracle_route(u, 1, 8, 0)
    assert ch.oracle_route(u, 1, 8, 0) != ch.oracle_route(u, 1, 8, 1) or ch.oracle_route(u, 2, 8, 0) is not None
    seen = []
    real = ch.greedy

    def spy(model, seqs, steps, eos, allowed=None, vocab=None):
        seen.append((specs.index(model), allowed is not None, [list(s) for s in seqs]))
        return real(model, seqs, steps, eos, allowed, vocab)

    monkeypatch.setattr(ch, "greedy", spy)
    recs = _ex(specs, tok).run(ROWS3, ch.ExecConfig(n=3, arm="c6", batch=8))
    ids = lambda s: tok(s)["input_ids"]  # noqa: E731
    for r, rec in zip(ROWS3, recs):
        assert rec["routes"] == r["owners"] and all(rec["route_ok"])
        hop1 = ids(r["question"][:r["spans"][0][1]])
        assert any(k == r["owners"][0] and w and hop1 in s for k, w, s in seen)  # hop-1 writer = the owner
        final = [k for k, w, s in seen if not w and any(len(x) > 0 for x in s)]
        assert r["owners"][2] in final


class _ScriptedRouter(ch.Router):
    def __init__(self, table):
        self.table = table  # (row question form) -> route

    def route(self, questions, batch):
        return [self.table.get(q, 0) for q in questions], ["scripted"] * len(questions)


def test_error_attribution_routing_vs_handoff(specs, tok, monkeypatch):
    rows = ROWS[:3]
    # scripted writers: r0 right, r1 wrong name, r2 right; scripted final answers always right when the input is
    # the true literal
    good = {r["id"]: r["bridges"][0] for r in rows}
    good["r1"] = "Geth"

    order = []

    def fake_write(self, jobs, cfg):
        return [ch.Handoff([], good[order.pop(0)], None, [{"pmax": 0.9, "logp": -0.1, "margin": 0.8, "ent": 0.1}])
                for _ in jobs]

    monkeypatch.setattr(ch.Executor, "_write", fake_write)
    lit = {tuple(tok(r["literals"][0] + "\nAnswer:")["input_ids"]): (r["answer"], r["owners"][1]) for r in rows}

    def fake_answer(self, jobs, cfg):  # right only on the true literal read by the final hop's owner
        return [(lit[tuple(s)][0] if lit.get(tuple(s), (0, -1))[1] == k else "Nobody", 2.0, -0.5) for k, s in jobs]

    monkeypatch.setattr(ch.Executor, "_answer", fake_answer)
    order[:] = [r["id"] for r in rows]
    ora = _ex(specs, tok).run(rows, ch.ExecConfig(n=3, arm="c6", batch=8))
    assert [r["correct"] for r in ora] == [1, 0, 1]
    assert ora[1]["fail"] == {"hop": 1, "kind": "handoff"} and ora[0]["fail"] is None
    # trained router: wrong at r2's hop 2 (the C6 text form after hop 1)
    table = {r["question"]: r["owners"][0] for r in rows} | {r["literals"][0]: r["owners"][1] for r in rows}
    table[rows[2]["literals"][0]] = 1
    table[ch.form_text(rows[1], 1, "Geth")] = 1
    order[:] = [r["id"] for r in rows]
    rt = _ex(specs, tok, router=_ScriptedRouter(table)).run(rows, ch.ExecConfig(n=3, arm="c6", batch=8))
    assert rt[2]["fail"] == {"hop": 2, "kind": "route"} and rt[2]["route_ok"] == [True, False]
    assert [r["correct"] for r in rt] == [1, 0, 0]
    split = ch.error_split(ora, rt)
    assert split["acc_oracle"] == pytest.approx(2 / 3, abs=1e-3) and split["acc_router"] == pytest.approx(1 / 3, abs=1e-3)
    assert split["handoff_error"] == pytest.approx(1 / 3, abs=1e-3) and split["routing_error"] == pytest.approx(1 / 3, abs=1e-3)
    assert split["routing_share_of_errors"] == pytest.approx(0.5, abs=1e-3)
    s = ch.summarise(rt)
    assert s["fail_kind"] == {"handoff": 1, "route": 1} and s["route"]["hop2"]["top1"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["writer"]["hop1"]["acc"] == pytest.approx(2 / 3, abs=1e-3)


def test_first_fail_kinds():
    r2 = ROWS[0]
    assert ch.first_fail(r2, [True, True], [True], True) is None
    assert ch.first_fail(r2, [False, True], [True], False) == {"hop": 1, "kind": "route"}
    assert ch.first_fail(r2, [True, True], [False], False) == {"hop": 1, "kind": "handoff"}
    assert ch.first_fail(r2, [True, True], [True], False) == {"hop": 2, "kind": "final"}
    assert ch.first_fail(r2, [True, True], [True], False, "c6o") == {"hop": 2, "kind": "final"}
    u = UNK[1]  # unknown at hop 2
    assert ch.first_fail(u, [True, False, False], [True, None], False) == {"hop": 2, "kind": "unknown"}
    assert ch.first_fail(u, [True, True], [True], True) is None
    assert ch.first_fail(u, [False, True, True], [True, None], False) == {"hop": 1, "kind": "route"}
    assert ch.first_fail(u, [True], [], False, "c2") == {"hop": 2, "kind": "unknown"}


def test_none_route_answers_unknown(specs, tok):
    router = _ScriptedRouter({UNK[0]["question"]: None, ROWS[0]["question"]: None})
    recs = _ex(specs, tok, router=router).run([UNK[0], ROWS[0]], ch.ExecConfig(n=3, arm="c6", batch=8))
    assert [r["pred"] for r in recs] == ["unknown", "unknown"]
    assert recs[0]["correct"] == 1 and recs[0]["fail"] is None and recs[0]["route_ok"] == [True]
    assert recs[1]["correct"] == 0 and recs[1]["fail"] == {"hop": 1, "kind": "route"}
    assert recs[0]["scores"]["logp_sum"] == 0.0 and recs[0]["scores"]["final_margin"] == float("inf")


def test_parse_route():
    assert ch.parse_route(" <d3>", 4) == 3 and ch.parse_route(" <d3>", 2) is None
    assert ch.parse_route(" none", 4) is None and ch.parse_route(None, 4) is None


# ---------------------------------------------------------------- landmarks


def test_shuffled_writer_deranges_every_handoff(specs, tok):
    ex = _ex(specs, tok)
    c6 = ex.run(ROWS3, ch.ExecConfig(n=3, arm="c6", batch=8))
    sh = ex.run(ROWS3, ch.ExecConfig(n=3, arm="shuf", batch=8, seed=3))
    assert all(r["shuffled"] == [True, True] for r in sh)
    assert ch.summarise(sh)["shuffled_frac"] == 1.0
    own = [r["names"][0] for r in c6]   # hop-1 writers read their own rows: same names as c6, then deranged
    assert [r["names"][0] for r in sh] == own


def test_c2_reads_the_question_alone(specs, tok, monkeypatch):
    got = []

    def fake_answer(self, jobs, cfg):
        got.extend(jobs)
        return [("x", 1.0, -1.0) for _ in jobs]

    monkeypatch.setattr(ch.Executor, "_answer", fake_answer)
    recs = _ex(specs, tok).run(ROWS3, ch.ExecConfig(n=3, arm="c2", batch=8))
    assert [k for k, _ in got] == [r["owners"][-1] for r in ROWS3]
    assert [s for _, s in got] == [tok(r["question"] + "\nAnswer:")["input_ids"] for r in ROWS3]
    assert all(r["names"] == [] and r["scores"]["logp_sum"] == 0.0 for r in recs)


def test_handoff_scores_aggregate():
    a = ch.Handoff([1], "x", None, [{"pmax": 0.5, "logp": -0.69, "margin": 0.2, "ent": 1.0}])
    b = ch.Handoff([2, 3], "y z", None, [{"pmax": 0.9, "logp": -0.1, "margin": 0.8, "ent": 0.2},
                                         {"pmax": 0.8, "logp": -0.2, "margin": 0.6, "ent": 0.4}])
    s = ch.aggregate([a, b])
    assert s["logp_sum"] == pytest.approx(-0.99) and s["pmax_min"] == 0.5 and s["margin_min"] == 0.2
    assert s["pmax_mean"] == pytest.approx(2.2 / 3) and s["neg_ent"] == pytest.approx(-1.6 / 3)
    assert ch.aggregate([a, ch.Handoff([], "", None, [])])["logp_sum"] == float("-inf")
    assert ch.aggregate([]) == ch.NEUTRAL
    assert ch.aggregate([ch.Handoff([], "t", true=True)]) == ch.NEUTRAL


# ---------------------------------------------------------------- transformers' Qwen3 (dl385 CPU)


@pytest.fixture(scope="module")
def qwen_specs():
    transformers = pytest.importorskip("transformers")
    out = []
    for s in (1, 2, 3):
        torch.manual_seed(s)
        cfg = transformers.Qwen3Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                       max_position_embeddings=128, tie_word_embeddings=True, eos_token_id=0,
                                       pad_token_id=0)
        m = transformers.Qwen3ForCausalLM(cfg).eval()
        m.generation_config.eos_token_id = 0
        m.generation_config.pad_token_id = 0
        out.append(m)
    return out


def test_2hop_c6_equals_tier2_text_channel_qwen3(qwen_specs, tok):
    _check_c6_equals_tier2(qwen_specs, tok)


def test_c3argmax_equals_c6_row_for_row_qwen3(qwen_specs, tok):
    _check_argmax_equals_c6(qwen_specs, tok)


def test_soft_transform_keeps_top1_and_entropy():
    """tailperm: same top-1 token and mass, same sorted profile (entropy), other identities moved; tailflat: same
    top-1 mass, a flat tail; mix: unchanged (the entropy-against-identity diagnostic, 2026-11-28)."""
    import torch

    from callosum.eval.chain import soft_transform
    p = torch.tensor([[0.6, 0.25, 0.1, 0.04, 0.01, 0.0, 0.0, 0.0], [0.05, 0.05, 0.7, 0.2, 0.0, 0.0, 0.0, 0.0]])
    assert soft_transform(p, "mix") is p
    g = torch.Generator().manual_seed(0)
    q = soft_transform(p, "tailperm", g)
    assert torch.equal(q.argmax(-1), p.argmax(-1)) and torch.allclose(q.max(-1).values, p.max(-1).values)
    assert torch.allclose(q.sort(-1).values, p.sort(-1).values) and not torch.equal(q, p)
    f = soft_transform(p, "tailflat")
    assert torch.allclose(f.sum(-1), torch.ones(2)) and torch.allclose(f.max(-1).values, p.max(-1).values)
    assert torch.allclose(f[0, 1:], torch.full((7,), 0.4 / 7))
