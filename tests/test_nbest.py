"""N-best whole candidates (callosum.eval.nbest; plan-adw-channel-options E1) on tiny random models, CPU: the beam
against exhaustive enumeration; candidate 1 = the greedy name; k = 1 equals c3argmax exactly; the marginal's weights
sum to one and its decode is the greedy decode of the sequence mixture; the blended span's left alignment; the text
wording; the shuffled-alternatives derangement; n-best on the last handoff only; records in the compose row format."""
from __future__ import annotations

import importlib.util
import itertools
import math
from pathlib import Path

import pytest
import torch
from _tier4_tiny import TinyLM, WordTok, chain_row

from callosum.data import tier4 as t4
from callosum.eval import chain as ch
from callosum.eval import nbest as nb

V = 200
ROWS = [
    chain_row("r0", "Stim Plaex", ("hometown", "mayor"), ("Geth", "Pu Ponmei"), (0, 1), phr=1),
    chain_row("r1", "Kou Zan", ("hometown", "mayor"), ("Vrim", "Bem Tal"), (0, 1), phr=0),
    chain_row("r2", "Dar Holt", ("employer", "headquarters"), ("Zoustol Trust", "Geth"), (0, 2), phr=2),
    chain_row("r3", "Mira Sol", ("hometown", "mayor"), ("Nengriar", "Pu Ponmei"), (0, 1), phr=2),
    chain_row("r4", "Dar Holt", ("hometown", "mayor"), ("Geth", "Pu Ponmei"), (0, 1), phr=0),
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
ALL = ROWS + ROWS3 + UNK
ENTITIES = [{"name": x} for x in ["Stim Plaex", "Kou Zan", "Dar Holt", "Mira Sol", "Geth", "Vrim", "Nengriar",
                                  "Stouth", "Piatirti", "Kraeskugur", "Zoustol Trust", "Pu Ponmei", "Bem Tal",
                                  "Qel Var", "Orphy"]]


@pytest.fixture(scope="module")
def tok():
    texts = [r["question"] + "\nAnswer:" for r in ALL]
    texts += [x for r in ALL for x in (r["literals"] or []) if x]
    texts += [" " + e["name"] for e in ENTITIES] + [" unknown", "'s", " none", " <d0>", " <d1>", " <d2>", " x"]
    texts += [f"{e['name']}'s {t4.RELATIONS[r][2]}" for e in ENTITIES for r in t4.RELATIONS]
    texts += [" (0.1.2.3.4.5.6.7.8.9)", " or"]   # the nbest-text wording: digits split by maximal munch
    return WordTok(texts, V)


@pytest.fixture(scope="module")
def specs():
    return [TinyLM(V, seed=s) for s in (1, 2, 3)]


@pytest.fixture(scope="module")
def ex(specs, tok):
    return nb.NBestExecutor(specs, tok, ch.name_vocab(tok, ENTITIES))


@pytest.fixture(scope="module")
def runs(ex):
    arms = nb.arm_set(ks=(2, 3), shuffle_seeds=(0, 1, 2))
    return ex.run_arms(ALL, ch.ExecConfig(n=3, arm="c3argmax", batch=64), arms)   # one chunk: two reader calls


def _cfg(batch=4):
    return ch.ExecConfig(n=3, arm="c3argmax", batch=batch)


# ---------------------------------------------------------------- arms and weights


def test_arm_tags_and_validation():
    assert nb.Arm("k1").tag == "nbest-k1"
    assert nb.Arm("marginal", 3).tag == "nbest-marginal-k3"
    assert nb.Arm("embed", 2, 1).tag == "nbest-embed-k2-shufalt1"
    assert nb.preds_stem(nb.Arm("text", 2), 8, "oracle") == "nbest-text-k2-oracle-n8"
    for bad in (("marginal", 1, None), ("k1", 2, None), ("k1", 1, 0), ("soft", 2, None)):
        with pytest.raises(ValueError):
            nb.Arm(*bad)
    tags = [a.tag for a in nb.arm_set((2, 3), (0, 1, 2))]
    assert len(tags) == len(set(tags)) == 1 + 6 + 18


def test_weights_renormalise_over_the_k():
    w = nb.weights([math.log(0.6), math.log(0.2), math.log(0.05)])
    assert sum(w) == pytest.approx(1.0)
    assert w == pytest.approx([0.6 / 0.85, 0.2 / 0.85, 0.05 / 0.85])
    assert nb.weights([-3.0]) == [1.0] and nb.weights([]) == []


def test_nbest_text_wording():
    assert nb.nbest_text(["Geth"], [1.0]) == "Geth"
    assert nb.nbest_text(["Geth", "Vrim"], [0.824, 0.176]) == "Geth (0.82) or Vrim (0.18)"
    assert nb.nbest_text(["Geth", "Vrim", "Bem Tal"], [0.7, 0.2, 0.1]) == "Geth (0.70) or Vrim (0.20) or Bem Tal (0.10)"


# ---------------------------------------------------------------- beam


def _brute(model, seq, allowed, eos, steps):
    """Every complete hypothesis and its restricted log-probability, by enumeration."""
    al = allowed.tolist()
    out = {}

    def lp_after(prefix):
        ids = torch.tensor([list(seq) + list(prefix)])
        lg = model(input_ids=ids).logits[0, -1][allowed].float()
        return lg.log_softmax(-1)

    names = [t for t in al if t != eos]
    for n in range(steps + 1):
        for path in itertools.product(names, repeat=n):
            score = 0.0
            for i in range(n):
                score += lp_after(path[:i])[al.index(path[i])].item()
            if n < steps:
                score += lp_after(path)[al.index(eos)].item()
            out[path] = score
    return out


def test_beam_matches_exhaustive_search(specs):
    m, eos = specs[0], 0
    allowed = torch.tensor([5, 9, 11, eos])
    seq = [3, 4, 7]
    with torch.no_grad():
        ref = _brute(m, seq, allowed, eos, steps=2)
    g_toks, _, _ = ch.greedy(m, [seq], 2, eos, allowed)
    hyps = nb.beam(m, [seq], g_toks, 2, eos, allowed, width=len(ref))[0]
    assert len(hyps) == len(ref) == 1 + 3 + 9
    for h in hyps:
        assert h.done and h.logp == pytest.approx(ref[tuple(h.ids)], abs=1e-5)
    assert [h.logp for h in hyps] == sorted((h.logp for h in hyps), reverse=True)
    # every complete hypothesis: the probabilities sum to one
    assert sum(math.exp(h.logp) for h in hyps) == pytest.approx(1.0, abs=1e-5)
    forced = [h for h in hyps if h.forced]
    assert len(forced) == 1 and forced[0].ids == g_toks[0]
    # width 4: a subset of the true hypotheses with their true scores, the best one first
    top = nb.beam(m, [seq], g_toks, 2, eos, allowed, width=4)[0]
    assert 1 <= len(top) <= 5
    assert all(h.logp == pytest.approx(ref[tuple(h.ids)], abs=1e-5) for h in top)


def test_beam_keeps_the_greedy_path_when_it_would_be_pruned(specs):
    m, eos = specs[1], 0
    allowed = torch.tensor([5, 9, 11, 13, 17, eos])
    seqs = [[3, 4, 7], [8, 2]]
    forced = [[17, 5], [13]]   # arbitrary "greedy" paths: kept whatever their score
    for width in (1, 2):
        out = nb.beam(m, seqs, forced, 2, eos, allowed, width=width)
        for hyps, f in zip(out, forced):
            assert [h.ids for h in hyps if h.forced] == [f]
            assert len(hyps) <= width + 1


def test_beam_batches_rows_independently(specs):
    m, eos = specs[2], 0
    allowed = torch.tensor([5, 9, 11, 13, eos])
    seqs = [[3, 4, 7, 6], [8, 2], [12, 14, 15]]
    g, _, _ = ch.greedy(m, seqs, 3, eos, allowed)
    both = nb.beam(m, seqs, g, 3, eos, allowed)
    for i, s in enumerate(seqs):
        one = nb.beam(m, [s], [g[i]], 3, eos, allowed)[0]
        assert [h.ids for h in one] == [h.ids for h in both[i]]
        assert [h.logp for h in one] == pytest.approx([h.logp for h in both[i]], abs=1e-4)


# ---------------------------------------------------------------- k = 1 equals c3argmax


def _strip(rec):
    r = {k: v for k, v in rec.items() if k != "nbest"}
    r["scores"] = {k: v for k, v in rec["scores"].items() if k != "nbest_w1"}
    return r


@pytest.mark.parametrize("batch", [4, 3, 64])
def test_k1_equals_c3argmax_exactly(specs, tok, ex, batch):
    base = ch.Executor(specs, tok, ch.name_vocab(tok, ENTITIES)).run(ALL, _cfg(batch))
    for arms in ([nb.Arm("k1")], nb.arm_set((2, 3), (0,))):
        k1 = ex.run_arms(ALL, _cfg(batch), arms)["nbest-k1"]
        assert [_strip(r) for r in k1] == base   # bit for bit: preds, margins, log-probs, writer scores
    assert all(r["nbest"]["used"] == [r["names"][-1]] and r["nbest"]["w"] == [1.0] for r in k1)


def test_plain_run_is_unchanged(specs, tok, ex):
    base = ch.Executor(specs, tok, ch.name_vocab(tok, ENTITIES))
    for arm in ("c6", "c3argmax", "c3soft"):
        cfg = ch.ExecConfig(n=3, arm=arm, batch=4)
        assert ex.run(ALL, cfg) == base.run(ALL, cfg)


def test_run_arms_rejects_other_chains(ex):
    with pytest.raises(ValueError):
        ex.run_arms(ROWS, ch.ExecConfig(n=3, arm="c6", batch=4), [nb.Arm("k1")])
    with pytest.raises(ValueError):
        ex.run_arms(ROWS, ch.ExecConfig(n=3, arm="c3argmax", shuffle=True, batch=4), [nb.Arm("k1")])


# ---------------------------------------------------------------- candidates


def test_candidates_greedy_first_distinct_and_ranked(runs):
    recs = runs["nbest-marginal-k3"]
    assert all(r["nbest"] is not None for r in recs)
    for r in recs:
        c = r["nbest"]["cands"]
        assert c[0]["name"] == r["names"][-1]            # candidate 1 = the greedy writer's name
        assert len(c) == 3                               # the tiny writers always have alternatives
        names = [x["name"] for x in c]
        assert len(set(names)) == len(names) and all(names[1:])
        assert c[1]["logp"] >= c[2]["logp"]
        assert all(1 <= x["n_tokens"] <= 4 for x in c[1:])
        assert sum(r["nbest"]["w"]) == pytest.approx(1.0)
        assert r["scores"]["nbest_w1"] == pytest.approx(r["nbest"]["w"][0])
        assert r["nbest"]["w"] == pytest.approx(nb.weights([x["logp"] for x in c]))
    k2 = runs["nbest-marginal-k2"]
    for a, b in zip(k2, recs):
        assert a["nbest"]["used"] == b["nbest"]["used"][:2]
        assert sum(a["nbest"]["w"]) == pytest.approx(1.0) and len(a["nbest"]["w"]) == 2


def test_gold_rank(ex, tok):
    rows = [dict(r) for r in ROWS]
    recs = ex.run_arms(rows, _cfg(), [nb.Arm("marginal", 3)])["nbest-marginal-k3"]
    for r, rec in zip(rows, recs):
        assert rec["nbest"]["gold"] == r["bridges"][0]
        names = [c["name"] for c in rec["nbest"]["cands"]]
        assert rec["nbest"]["gold_rank"] == (names.index(r["bridges"][0]) if r["bridges"][0] in names else None)
        assert (rec["nbest"]["gold_rank"] == 0) == bool(rec["name_ok"][-1])
    # a row whose bridge is the writer's second candidate has gold_rank 1
    second = recs[0]["nbest"]["cands"][1]["name"]
    rows[0] = {**rows[0], "bridges": [second]}
    rec = ex.run_arms(rows, _cfg(), [nb.Arm("marginal", 3)])["nbest-marginal-k3"][0]
    assert rec["nbest"]["gold_rank"] == 1 and rec["name_ok"] == [False]


def test_last_handoff_only(specs, tok, runs):
    base = ch.Executor(specs, tok, ch.name_vocab(tok, ENTITIES)).run(ALL, _cfg(64))
    for tag, recs in runs.items():
        for b, r in zip(base, recs):
            # the chain up to the final hop is c3argmax's: routes, every writer's name, the writer confidence
            for key in ("routes", "route_ok", "names", "name_ok", "hop_scores", "stopped"):
                assert r[key] == b[key], (tag, key)
            for s in ch.SCORES:
                assert r["scores"][s] == b["scores"][s]
            assert r["nbest"]["used"][0] == b["names"][-1]
    three = [r for r in runs["nbest-marginal-k3"] if r["hops"] == 3]
    assert three and all(len(r["names"]) == 2 for r in three)


# ---------------------------------------------------------------- the marginal


def test_mixture_logprobs_is_a_distribution():
    torch.manual_seed(0)
    lps = torch.randn(5, 3, 11).log_softmax(-1)
    w = torch.rand(5, 3)
    w[1, 2] = 0.0   # an absent slot
    w = w / w.sum(-1, keepdim=True)
    mix = nb.mixture_logprobs(lps, w.log())
    torch.testing.assert_close(mix.exp().sum(-1), torch.ones(5), atol=1e-6, rtol=0)
    torch.testing.assert_close(mix.exp(), (lps.exp() * w[:, :, None]).sum(1), atol=1e-6, rtol=0)


def test_mixture_decode_one_stream_is_greedy(specs):
    m, eos = specs[0], 0
    seqs = [[3, 4, 7, 6], [8, 2], [12, 14, 15]]
    toks, lgs, margins = ch.greedy(m, seqs, 6, eos)
    lp = [sum(x.log_softmax(-1)[t].item() for x, t in zip(lg, tk)) for lg, tk in zip(lgs, toks)]
    mt, mm, ml, post = nb.mixture_decode(m, [seqs], torch.zeros(3, 1), 6, eos)
    assert mt == toks
    assert mm == pytest.approx(margins, abs=1e-4) and ml == pytest.approx(lp, abs=1e-4)
    assert post == [[1.0]] * 3
    # a zero-weight second stream changes nothing
    logw = torch.tensor([[0.0, float("-inf")]] * 3)
    mt2, mm2, ml2, post2 = nb.mixture_decode(m, [seqs, [[9, 9]] * 3], logw, 6, eos)
    assert mt2 == toks and mm2 == pytest.approx(mm, abs=1e-5) and ml2 == pytest.approx(ml, abs=1e-5)
    assert all(p == pytest.approx([1.0, 0.0]) for p in post2)


def _seq_logp(model, seq, toks):
    """log p(toks | seq) by teacher forcing, full vocabulary."""
    lp, ids = 0.0, list(seq)
    for t in toks:
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([ids])).logits[0, -1].float()
        lp += lg.log_softmax(-1)[t].item()
        ids.append(t)
    return lp


def test_marginal_is_the_weighted_mixture_of_k_passes(ex, tok, specs, runs):
    for k in (2, 3):
        recs = runs[f"nbest-marginal-k{k}"]
        checked = 0
        for row, rec in zip(ALL, recs):
            used, w = rec["nbest"]["used"], rec["nbest"]["w"]
            assert len(used) == k and sum(w) == pytest.approx(1.0)
            model = specs[rec["routes"][-1]]
            seqs = [ex._span(row, ch._ids(tok, " " + name)) for name in used]
            with torch.no_grad():
                ps = [model(input_ids=torch.tensor([s])).logits[0, -1].float().softmax(-1) for s in seqs]
            mix = sum(x * p for x, p in zip(w, ps))
            top = mix.topk(2)
            # the first answer token is the argmax of the probability-weighted mixture; the margin is its log margin
            assert rec["scores"]["final_margin"] == pytest.approx((top.values[0].log() - top.values[1].log()).item(),
                                                                  abs=1e-4)
            ans = ch._ids(tok, rec["pred"]) if rec["pred"] else []
            first = ans[0] if ans else ex.eos
            assert first == int(top.indices[0])
            # the emitted answer's log-probability under the sequence mixture: log sum_c w_c p_c(answer)
            if ans and tok.decode(ans) == rec["pred"]:
                ref = math.log(sum(x * math.exp(_seq_logp(model, s, ans)) for x, s in zip(w, seqs)))
                assert rec["scores"]["final_logp"] == pytest.approx(ref, abs=1e-4)
                post = [x * math.exp(_seq_logp(model, s, ans)) for x, s in zip(w, seqs)]
                assert rec["nbest"]["post"] == pytest.approx([p / sum(post) for p in post], abs=1e-4)
                checked += 1
        assert checked >= len(ALL) // 2


def test_marginal_differs_from_argmax_somewhere(runs):
    k1, m3 = runs["nbest-k1"], runs["nbest-marginal-k3"]
    assert any(a["scores"]["final_margin"] != pytest.approx(b["scores"]["final_margin"], abs=1e-6)
               for a, b in zip(k1, m3))


# ---------------------------------------------------------------- the blended span


def test_blend_left_aligned_and_renormalised(ex, specs):
    vocab = ex.vocab.tolist()
    a, b, c, d = vocab[0], vocab[1], vocab[2], vocab[3]
    used = [nb.Candidate([a, b, c], "x", 0.0), nb.Candidate([a, d], "y", 0.0), nb.Candidate([d], "z", 0.0)]
    w = [0.5, 0.3, 0.2]
    pieces = ex._blend(used, w)
    assert len(pieces) == 3                                   # positions where the candidates present hold >= 0.5
    p0 = torch.zeros(len(vocab))
    p0[0], p0[3] = 0.8, 0.2                                   # position 0: a (0.5 + 0.3), d (0.2)
    torch.testing.assert_close(pieces[0], p0)
    p1 = torch.zeros(len(vocab))
    p1[1], p1[3] = 0.5 / 0.8, 0.3 / 0.8                       # position 1: the third candidate has ended
    torch.testing.assert_close(pieces[1], p1)
    assert pieces[2] == c                                     # position 2: one candidate left (weight 0.5), its token
    assert all(float(p.sum()) == pytest.approx(1.0) for p in pieces[:2])
    # the reader's embedding at the span is the weighted sum of the candidates' token embeddings
    E = specs[0].get_input_embeddings().weight
    emb, _ = ch._embed(specs[0], [pieces], ex.vocab)
    torch.testing.assert_close(emb[0, 0], 0.8 * E[a] + 0.2 * E[d], atol=1e-6, rtol=0)
    torch.testing.assert_close(emb[0, 1], (0.5 * E[b] + 0.3 * E[d]) / 0.8, atol=1e-6, rtol=0)
    torch.testing.assert_close(emb[0, 2], E[c])
    assert ex._blend(used[:1], [1.0]) == [a, b, c]            # one candidate: its tokens


def test_blend_span_is_the_weighted_majority_length(ex):
    vocab = ex.vocab.tolist()
    a, b, c, d = vocab[0], vocab[1], vocab[2], vocab[3]
    short = nb.Candidate([a], "x", 0.0)
    long = nb.Candidate([a, b, c], "y", 0.0)
    # a short top candidate with most of the weight: a light longer alternative does not own the tail
    assert ex._blend([short, long], [0.99, 0.01]) == [a]
    # a long top candidate keeps its length; the short alternative only blends where it has a token
    pieces = ex._blend([long, nb.Candidate([d], "z", 0.0)], [0.7, 0.3])
    assert len(pieces) == 3 and pieces[1:] == [b, c]
    assert float(pieces[0][0]) == pytest.approx(0.7) and float(pieces[0][3]) == pytest.approx(0.3)
    # the tail needs half of the weight: 0.4 + 0.2 on two longer alternatives is enough, 0.4 alone is not
    two = ex._blend([short, long, nb.Candidate([d, b], "z", 0.0)], [0.4, 0.4, 0.2])
    assert len(two) == 2 and two[1] == b
    assert len(ex._blend([short, long], [0.6, 0.4])) == 1
    assert len(ex._blend([short, long], [0.5, 0.5])) == 3     # a tie keeps the position


def test_embed_and_text_arms_are_one_pass_on_the_stated_input(ex, tok, specs, runs):
    for row, e, t in zip(ALL, runs["nbest-embed-k2"], runs["nbest-text-k2"]):
        model = specs[e["routes"][-1]]
        used = [nb.Candidate(ch._ids(tok, " " + n), n, 0.0) for n in e["nbest"]["used"]]
        seq = ex._span(row, ex._blend(used, e["nbest"]["w"]))
        txt, margin, _ = ch.Executor._answer(ex, [(e["routes"][-1], seq)], _cfg())[0]
        assert txt == e["pred"] and margin == pytest.approx(e["scores"]["final_margin"], abs=1e-3)
        text = nb.nbest_text(t["nbest"]["used"], t["nbest"]["w"])
        assert " or " in text and text.count("(") == 2
        seq = ch._ids(tok, ch.form_text(row, row["hops"] - 1, text) + ch.ANSWER_SUFFIX)
        txt, margin, _ = ch.Executor._answer(ex, [(t["routes"][-1], seq)], _cfg())[0]
        assert txt == t["pred"] and margin == pytest.approx(t["scores"]["final_margin"], abs=1e-3)
        assert model is specs[t["routes"][-1]]


# ---------------------------------------------------------------- shuffled alternatives


def test_shuffled_alternatives_keep_top_and_weights(runs):
    for mode in nb.MODES:
        for k in (2, 3):
            own = runs[f"nbest-{mode}-k{k}"]
            by_alt: dict = {}
            for r in own:
                by_alt.setdefault(tuple(r["nbest"]["used"][1:]), []).append(r["id"])
            perms = []
            for seed in (0, 1, 2):
                shuf = runs[f"nbest-{mode}-k{k}-shufalt{seed}"]
                donors = []
                for a, s in zip(own, shuf):
                    assert s["nbest"]["used"][0] == a["nbest"]["used"][0]       # the row's own candidate 1
                    assert s["nbest"]["w"] == a["nbest"]["w"]                   # its own weights
                    assert s["nbest"]["cands"] == a["nbest"]["cands"]
                    if s["nbest"]["shuffled"]:
                        donor = [d for d in by_alt[tuple(s["nbest"]["used"][1:])] if d != s["id"]]
                        assert donor                                            # another row's alternatives
                        donors.append(donor[0])
                    else:
                        assert s["nbest"]["used"] == a["nbest"]["used"]
                assert all(s["nbest"]["shuffled"] for s in shuf)
                perms.append(tuple(donors))
            assert len(set(perms)) > 1                                          # the seeds give other donors
    assert all(r["nbest"]["shuffled"] is None for r in runs["nbest-marginal-k2"])


def test_shuffle_is_seeded_and_single_row_calls_stay_unshuffled(ex):
    arms = [nb.Arm("marginal", 2, 0)]
    a = ex.run_arms(ALL, _cfg(), arms)["nbest-marginal-k2-shufalt0"]
    b = ex.run_arms(ALL, _cfg(), arms)["nbest-marginal-k2-shufalt0"]
    assert a == b
    # two rows of different hop counts: each final-hop call has one row, so nothing can be deranged
    lone = ex.run_arms([ROWS[0], ROWS3[0]], _cfg(), arms)["nbest-marginal-k2-shufalt0"]
    own = ex.run_arms([ROWS[0], ROWS3[0]], _cfg(), [nb.Arm("marginal", 2)])["nbest-marginal-k2"]
    assert [r["nbest"]["shuffled"] for r in lone] == [False, False]
    assert [r["pred"] for r in lone] == [r["pred"] for r in own]


# ---------------------------------------------------------------- records


class _NoneRouter(ch.Router):
    def __init__(self):
        pass

    def route(self, questions, batch):
        return [None] * len(questions), ["none"] * len(questions)


def test_none_route_has_no_nbest(specs, tok):
    ex = nb.NBestExecutor(specs, tok, ch.name_vocab(tok, ENTITIES), _NoneRouter())
    out = ex.run_arms(ROWS, _cfg(), nb.arm_set((2,), (0,)))
    for recs in out.values():
        assert all(r["pred"] == "unknown" and r["nbest"] is None and r["stopped"] == "route-none@1" for r in recs)


def test_records_feed_the_risk_coverage_helpers(runs):
    spec = importlib.util.spec_from_file_location(
        "rc4", Path(__file__).resolve().parents[1] / "scripts/dl385/_tier4_risk_coverage.py")
    rc4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc4)
    base_keys = {"id", "keys", "hops", "answer", "pred", "correct", "owners", "unknown_hop", "unknown_kind",
                 "routes", "route_raw", "route_ok", "names", "name_ok", "hop_scores", "scores", "stopped",
                 "shuffled", "fail"}
    for tag, recs in runs.items():
        assert all(set(r) == base_keys | {"nbest"} for r in recs)
        by = {r["id"]: r for r in recs}
        cv = rc4.curves_for(by, sorted(by), tag)
        for s in ("final_margin", "logp_sum", "final_logp"):
            sc, c = cv[f"{tag}/{s}"]
            assert len(sc) == len(c) == len(recs) and not any(math.isnan(x) for x in sc)
        assert ch.summarise(recs)["n"] == len(recs)


def test_used_is_a_derangement_among_rows_with_k_candidates(ex):
    pay = [nb._Job({"id": f"x{i}"}, None, []) for i in range(7)]
    cands = [[nb.Candidate([i], f"top{i}", -0.1), nb.Candidate([i], f"alt{i}a", -1.0),
              nb.Candidate([i], f"alt{i}b", -2.0)][:n] for i, n in enumerate([3, 3, 2, 3, 1, 3, 2])]
    for seed in range(20):
        for k in (2, 3):
            used, flags = ex._used(pay, cands, nb.Arm("marginal", k, seed))
            for i, (u, f) in enumerate(zip(used, flags)):
                assert u[0].text == f"top{i}"
                if len(cands[i]) < k:               # too few candidates: its own, unshuffled
                    assert not f and u == cands[i][:k]
                    continue
                assert f and len(u) == k
                donor = {c.text[3] for c in u[1:]}
                assert len(donor) == 1 and donor != {str(i)}          # one donor, never the row itself
                assert [c.text[4] for c in u[1:]] == ["a", "b"][:k - 1]   # rank for rank
    assert ex._used(pay, cands, nb.Arm("marginal", 2))[1] == [None] * 7
