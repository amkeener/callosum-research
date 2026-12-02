"""One vector per entity (callosum.eval.entity_vector; plan-adw-channel-options E2) on tiny random models, CPU: ridge
recovers a planted linear map; snap returns real token embeddings; the splice with the true name embeddings is the
argmax splice and the text path exactly; the shuffled-state control never maps a row to itself; the probe and fit
splits are disjoint by person; the writer pass is chain.greedy's; the runner and the decision rule end to end."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from callosum.eval import entity_vector as ev

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts" / "analysis", ROOT / "scripts" / "dl385", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# ---------------------------------------------------------------- fits on planted data


def _planted(n=900, d_in=12, T=3, d_out=5, noise=1e-3, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d_in, generator=g) * 3 + 1
    W = torch.randn(T, d_in, d_out, generator=g)
    b = torch.randn(T, d_out, generator=g)
    Wl = torch.randn(d_in, T, generator=g) * 2
    L = (X @ Wl).argmax(-1) + 1
    M = torch.arange(T)[None] < L[:, None]
    Y = torch.einsum("nd,tde->nte", X, W) + b[None] + noise * torch.randn(n, T, d_out, generator=g)
    Y = Y * M[..., None]
    rows = [{"subject": f"p{i // 3}"} for i in range(n)]
    return X, Y, M, L, rows


def test_ridge_recovers_a_planted_linear_map():
    X, Y, M, L, rows = _planted()
    tr, va = ev.person_split(rows, 0.2, 0)
    m = ev.fit_ridge(X, Y, M, L, tr, va, lams=(1e-3, 1e-1, 10.0, 1e3))
    P, Lh = m.predict(X[va])
    Mv = M[va]
    rel = ((P - Y[va]).norm(dim=-1)[Mv] / Y[va].norm(dim=-1)[Mv]).max().item()
    assert rel < 1e-2                                       # the map, through the standardisation
    assert len(m.lam) == 3 and all(lam <= 1e-1 for lam in m.lam)
    assert all(m.val["mse_per_slot"][str(i)][m.lam[i]] == min(m.val["mse_per_slot"][str(i)].values()) for i in range(3))
    assert (Lh == L[va]).float().mean().item() > 0.85      # a linear length rule, read by a ridge classifier
    # the fitted slot maps reproduce the planted ones once the standardisation is folded back in
    W_raw = m.W / m.sx[None, :, None]
    Xc = X[va] - m.mx
    assert torch.allclose(torch.einsum("nd,tde->nte", Xc, W_raw) + m.b[None], P, atol=1e-3)
    # an absent slot never enters its fit: wrecking the targets there changes nothing
    Y2 = Y.clone()
    Y2[~M] = 1e6
    m2 = ev.fit_ridge(X, Y2, M, L, tr, va, lams=(1e-3, 1e-1, 10.0, 1e3))
    assert torch.allclose(m2.W, m.W) and torch.allclose(m2.b, m.b)


def test_ridge_lambda_is_chosen_per_slot():
    """Slot 0 carries a clean linear signal, slot 1 pure noise: their lambdas differ (amendment 1)."""
    X, Y, M, L, rows = _planted(n=900, T=2)
    g = torch.Generator().manual_seed(5)
    Y[:, 1] = torch.randn(Y[:, 1].shape, generator=g) * 3 * M[:, 1, None]
    tr, va = ev.person_split(rows, 0.2, 0)
    lams = (1e-3, 1e-1, 10.0, 1e3, 1e5, 1e7)
    m = ev.fit_ridge(X, Y, M, L, tr, va, lams=lams)
    assert m.lam[0] <= 1e-1 and m.lam[1] >= 1e3 and m.lam[0] != m.lam[1]
    P, _ = m.predict(X[va])
    Mv = M[va]
    assert ((P[:, 0] - Y[va, 0]).norm(dim=-1)[Mv[:, 0]] / Y[va, 0].norm(dim=-1)[Mv[:, 0]]).max() < 1e-2


def test_logistic_probe_recovers_planted_classes_and_counts_unseen():
    g = torch.Generator().manual_seed(0)
    K, d = 12, 16
    mu = torch.randn(K, d, generator=g) * 3
    lab = [f"e{i % K}" for i in range(600)]
    X = mu[torch.tensor([i % K for i in range(600)])] + torch.randn(600, d, generator=g)
    lab[-30:] = ["unseen"] * 30                       # an entity that never occurs on the fit-train rows
    rows = [{"subject": f"p{i // 4}"} for i in range(600)]
    tr, va = ev.person_split(rows[:570], 0.2, 0)
    pr = ev.fit_logistic(X, lab, tr, va, lams=(1e-4, 1e-2))
    assert "unseen" not in pr.classes and len(pr.classes) == K
    test = list(range(570, 600)) + list(range(0, 570, 37))
    sc = ev.scored([lab[i] for i in test], pr.classes)
    assert len(test) - len(sc) == 30                  # the unseen rows are counted, not scored
    got = pr.predict(X[[test[i] for i in sc]])
    assert sum(gg == lab[test[i]] for gg, i in zip(got, sc)) / len(sc) > 0.95
    pr2 = ev.fit_logistic(X, lab, tr, va, lams=(1e-4, 1e-2))
    assert torch.equal(pr.W, pr2.W) and pr.lam == pr2.lam                       # deterministic
    assert pr.val["n_val_scored"] == len(va) and set(pr.val["acc"]) == {1e-4, 1e-2}
    back = ev.LogisticProbe.from_state(pr.state_dict())
    assert back.predict(X[:5]) == pr.predict(X[:5])


def test_ridge_ties_go_to_the_larger_lambda():
    assert ev._best({0.1: 0.5, 10.0: 0.5, 1.0: 0.4}, higher=True) == 10.0
    assert ev._best({0.1: 0.2, 10.0: 0.2, 1.0: 0.3}, higher=False) == 10.0


def test_mlp_fit_learns_the_planted_map_and_is_seeded():
    X, Y, M, L, rows = _planted(n=600, noise=1e-2)
    tr, va = ev.person_split(rows, 0.2, 0)
    cfg = ev.MLPConfig(hidden=64, max_epochs=15, patience=5, batch=64, dropout=0.0)
    m = ev.fit_mlp(X, Y, M, L, tr, va, seed=1, cfg=cfg)
    hist = m.val["val_per_output"]
    assert len(m.parts) == 4 and len(hist[0]) == 4     # 3 slots + the length, each with its own best epoch
    assert all(m.val["best"][i] < 0.5 * hist[0][i] and m.val["best"][i] < 0.5 for i in range(3))   # well below the mean
    assert all(m.val["best"][i] == min(h[i] for h in hist) for i in range(4))
    P, Lh = m.predict(X[va])
    assert P.shape == (len(va), 3, 5) and Lh.min() >= 1 and Lh.max() <= 3
    m2 = ev.fit_mlp(X, Y, M, L, tr, va, seed=1, cfg=cfg)
    assert torch.equal(m2.predict(X[va])[0], P)                                             # seeded
    back = ev.MLPMap.from_state(m.state_dict())
    assert torch.equal(back.predict(X[va])[0], P)


def test_slot_targets():
    E = torch.arange(40.0).view(10, 4)
    Y, M, L = ev.slot_targets(E, [[3], [1, 2, 9]], T=3)
    assert L.tolist() == [1, 3] and M.tolist() == [[True, False, False], [True, True, True]]
    assert torch.equal(Y[1, 2], E[9]) and torch.equal(Y[0, 1], torch.zeros(4))
    with pytest.raises(ValueError):
        ev.slot_targets(E, [[1, 2, 3, 4]], T=3)


# ---------------------------------------------------------------- snap, codes, shuffle, splits


def test_snap_returns_real_token_embeddings():
    g = torch.Generator().manual_seed(0)
    E = torch.randn(50, 8, generator=g)
    vocab = [3, 7, 11, 20, 42]
    want = torch.tensor([[7, 42], [3, 3]])
    P = E[want] + 1e-3 * torch.randn(2, 2, 8, generator=g)
    assert torch.equal(ev.snap(P, E, vocab), want)                        # near a token -> that token
    R = torch.randn(6, 4, 8, generator=g) * 5
    ids = ev.snap(R, E, vocab)
    assert set(ids.flatten().tolist()) <= set(vocab)                       # only step-vocabulary tokens
    assert all(torch.equal(E[i], E[vocab][vocab.index(i)]) for i in ids.flatten().tolist())
    d = torch.cdist(R.view(-1, 8), E[vocab])                               # and the nearest of them
    assert torch.equal(torch.tensor(vocab)[d.argmin(-1)].view(6, 4), ids)


class _CharTok:
    """name -> ids by character code (a space-led name: ' ' + name), enough for EntityCodes."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) - 64 for c in text.strip()]}


def test_entity_codes_decode_the_exact_codes():
    g = torch.Generator().manual_seed(0)
    E = torch.randn(64, 6, generator=g)
    names = ["AB", "C", "DEF", "BA", "Q"]
    codes = ev.EntityCodes(_CharTok(), E, names, T=4)
    Y, M, L = ev.slot_targets(E, [[ord(c) - 64 for c in n] for n in names], T=4)
    assert codes.decode(Y) == names
    # not gated on a predicted length: a 3-token name is found whatever a length head would say; the slots a
    # candidate lacks do not count against it
    noisy = Y + 0.05 * torch.randn(Y.shape, generator=g)
    noisy[:, 3:] = torch.randn(noisy[:, 3:].shape, generator=g) * 10      # garbage in a slot no candidate has
    assert codes.decode(noisy) == names


def test_shuffled_control_never_maps_a_row_to_itself():
    for n in range(2, 40):
        for seed in (0, 1, 2):
            p = ev.shuf_perm(n, seed, f"row-{n}")
            assert sorted(p) == list(range(n)) and all(i != x for i, x in enumerate(p))
            assert p == ev.shuf_perm(n, seed, f"row-{n}")                    # seeded
    assert ev.shuf_perm(1, 0, "x") == [0]
    assert ev.shuf_perm(30, 0, "a") != ev.shuf_perm(30, 1, "a")


def test_person_split_and_disjointness():
    rows = [{"subject": f"p{i % 37}"} for i in range(300)]
    for seed in (0, 1, 2):
        tr, va = ev.person_split(rows, 0.15, seed)
        assert sorted(tr + va) == list(range(300))
        assert not ev.people(rows, tr) & ev.people(rows, va)                  # every row of a person on one side
        assert len(ev.people(rows, va)) == round(0.15 * 37)
    assert ev.person_split(rows, 0.15, 0) != ev.person_split(rows, 0.15, 1)
    ev.check_disjoint(a={"x"}, b={"y"}, c={"z"})
    with pytest.raises(ValueError, match="b and c share"):
        ev.check_disjoint(a={"x"}, b={"y", "w"}, c={"w"})
    assert ev.overlaps(a={"x"}, b={"y", "w"}, c={"w"}) == {"a&b": 0, "a&c": 0, "b&c": 1}


def test_cache_keys_change_with_what_the_outputs_depend_on(monkeypatch):
    k = ev.states_key(4, "/a", [3, 1, 2])
    assert k == ev.states_key(4, "/a", [1, 2, 3]) and k != ev.states_key(3, "/a", [1, 2, 3])
    assert k != ev.states_key(4, "/b", [1, 2, 3])
    monkeypatch.setattr(ev, "WRITER_RULE", "another prefix rule")
    assert ev.states_key(4, "/a", [1, 2, 3]) != k
    f = ev.fits_key(k, 0)
    assert f != ev.fits_key(k, 1) and f != ev.fits_key("other", 0)
    monkeypatch.setattr(ev, "LAMS", (1.0, 10.0))
    assert ev.fits_key(k, 0) != f


def test_one_row_shuffle_is_pooled_marked_and_left_out_of_the_s_gate():
    import _tier2_entity_vector as rv
    import tier2_entity_vector as an
    assert rv.chunks(257, 128) == [(0, 128), (128, 257)]        # a trailing one-row call joins the one before
    assert rv.chunks(258, 128) == [(0, 128), (128, 256), (256, 258)]
    assert rv.chunks(1, 128) == [(0, 1)] and rv.chunks(256, 128) == [(0, 128), (128, 256)]
    assert ev.shuf_perm(1, 0, "x") == [0]
    # the S gate is computed on the shuffled rows only, with the same draws as everything else
    keys = [[f"p{i}"] for i in range(8)]
    arm = [1.0] * 8
    shuf = [0.0] * 6 + [1.0, 1.0]            # the last two rows were not shuffled (their own state)
    mask = [1.0] * 6 + [0.0, 0.0]
    r = an.boot(keys, {"a": (arm, mask), "s": (shuf, mask), "a_all": arm, "s_all": shuf}, {},
                {"S": [(1, "a"), (-1, "s")], "all": [(1, "a_all"), (-1, "s_all")]}, {}, n_boot=50)
    assert r["acc_diff"]["S"]["point"] == pytest.approx(1.0) and r["acc_diff"]["all"]["point"] == pytest.approx(0.75)


# ---------------------------------------------------------------- tiny tier 2 models (Qwen3 tokenizer, random weights)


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
    root = tmp_path_factory.mktemp("entvec")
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


def _rows(root, f):
    return [json.loads(x) for x in (root / "data" / f"{f}.jsonl").read_text().splitlines()]


def _model(root, name):
    m = transformers.AutoModelForCausalLM.from_pretrained(root / name, dtype=torch.float32).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_splice_with_true_embeddings_is_argmax_and_text_exactly(env):
    root, tok = env
    B = _model(root, "b")
    E = B.get_input_embeddings().weight
    rows = [r for r in _rows(root, "joint_val_key") if r.get("span")][:10]
    stop = ev.stop_ids(B, tok)
    ids = [ev.name_ids(tok, r["bridge"]) for r in rows]
    as_ids = [ev.splice(tok, r, x) for r, x in zip(rows, ids)]
    as_vec = [ev.splice(tok, r, [E[i].detach().clone() for i in x]) for r, x in zip(rows, ids)]
    as_text = [ev.text_input(tok, r, r["bridge"]) for r in rows]
    assert as_ids == as_text                                     # the splice is the re-tokenised text
    assert as_ids == [ev._ids(tok, r["literal"] + ev.ANSWER_SUFFIX) for r in rows]   # = the row's c6o literal
    outs = [ev.reader_greedy(B, s, 6, stop) for s in (as_ids, as_vec, as_text)]
    for o in outs[1:]:
        assert o.toks == outs[0].toks and o.margin == outs[0].margin and o.logp == outs[0].logp
    # a perturbed vector is a different input
    bent = [ev.splice(tok, r, [E[i].detach().clone() + 0.5 for i in x]) for r, x in zip(rows, ids)]
    assert ev.reader_greedy(B, bent, 6, stop).margin != outs[0].margin
    # batch-invariance of the left-padded splice (row by row = the batch, up to fp32 rounding)
    one = ev.reader_greedy(B, as_vec[:1], 6, stop)
    assert one.toks[0] == outs[1].toks[0] and one.margin[0] == pytest.approx(outs[1].margin[0], abs=1e-4)


def test_writer_pass_is_chain_greedy_and_its_state(env):
    from callosum.eval.chain import greedy
    from callosum.train.data import entity_vocab
    root, tok = env
    A = _model(root, "a")
    rows = [r for r in _rows(root, "joint_train") if r.get("span")][:8]
    seqs = [ev.writer_prefix(tok, r) for r in rows]
    for r, s in zip(rows, seqs):   # the prefix ends on the phrase's last token
        assert tok.decode(s).endswith(r["question"][:r["span"][1]].split()[-1])
    vocab = entity_vocab(tok, root / "data")
    eos = tok.eos_token_id
    allowed = torch.tensor(sorted(set(vocab) | {eos}))
    w = ev.writer_pass(A, seqs, 4, eos, allowed)
    toks, lgs, _ = greedy(A, seqs, 4, eos, allowed)
    assert w.toks == toks
    assert all(len(st) == len(t) for st, t in zip(w.stats, w.toks))
    sc = w.scores()
    assert all(s["logp_sum"] <= 0 and 0 < s["pmax_min"] <= 1 for s, t in zip(sc, w.toks) if t)
    with torch.no_grad():
        h = A.model(input_ids=torch.tensor([seqs[0]])).last_hidden_state[0, -1]
    assert torch.allclose(w.state[0], h, atol=1e-5)
    assert torch.equal(ev.writer_pass(A, seqs, 1, eos, allowed).state, w.state)   # one pass carries the state
    full = ev.writer_pass(A, seqs, 4, eos, allowed, full=True)
    assert full.toks == w.toks


def _b_names(root):
    return [json.loads(x)["name"] for x in (root / "data" / "entities.jsonl").read_text().splitlines()
            if json.loads(x)["kind"] != "a_person"]


class _Planted:
    """A map that returns given slot vectors and a length head that always says 1 (amendment 2 tests)."""

    def __init__(self, P):
        self.P = P

    def predict(self, X):
        return self.P[:X.shape[0]], torch.ones(X.shape[0], dtype=torch.long)


def test_splice_length_follows_the_decoded_entity(env):
    """Amendment 2: with the true names' embeddings in the slots and a length head that is wrong, every vec arm
    splices the true length; snap and unsnapped arms get the same length; the head's length is only recorded."""
    from callosum.train.data import entity_vocab
    root, tok = env
    B = _model(root, "b")
    E = B.get_input_embeddings().weight
    rows = [r for r in _rows(root, "joint_val_key") if r.get("span")][:12]
    ids = [ev.name_ids(tok, r["bridge"]) for r in rows]
    assert any(len(x) > 1 for x in ids)                              # the head (always 1) is wrong on these
    P = torch.zeros(len(rows), 4, E.shape[1])
    g = torch.Generator().manual_seed(0)
    for i, x in enumerate(ids):
        P[i, :len(x)] = E[torch.tensor(x)].detach()
        P[i, len(x):] = torch.randn(4 - len(x), E.shape[1], generator=g)   # junk past the name
    m = _Planted(P)
    maps = ev.Maps(m, m)
    codes = ev.EntityCodes(tok, E, _b_names(root), 4)
    vocab = entity_vocab(tok, root / "data")
    w = ev.WriterOut(torch.zeros(len(rows), 8), [[] for _ in rows], [[] for _ in rows])
    true_len = [len(x) for x in ids]
    got = {}
    for arm in ("vec-ridge", "vec-mlp", "vec-ridge-snap"):
        seqs, extra = ev.arm_inputs(arm, tok, rows, w, maps, E, vocab, codes=codes)
        got[arm] = [x["L_hat"] for x in extra]
        assert got[arm] == true_len
        assert all(x["pred_len_head"] == 1 and x["len_decode_ok"] and x["len_head_ok"] == (n == 1)
                   for x, n in zip(extra, true_len))
        assert [x["decoded_name"] for x in extra] == [r["bridge"] for r in rows]
        if arm == "vec-ridge-snap":
            assert seqs == [ev.splice(tok, r, x) for r, x in zip(rows, ids)]          # the true tokens
        else:
            n_vec = [sum(isinstance(x, torch.Tensor) for x in s) for s in seqs]
            assert n_vec == true_len
            assert all(torch.equal(v, P[i, k]) for i, s in enumerate(seqs)
                       for k, v in enumerate([x for x in s if isinstance(x, torch.Tensor)]))   # unsnapped
    assert got["vec-ridge"] == got["vec-ridge-snap"] == got["vec-mlp"]


def test_arm_inputs_and_shuffled_donors(env):
    from callosum.train.data import entity_vocab
    root, tok = env
    A, B = _model(root, "a"), _model(root, "b")
    E = B.get_input_embeddings().weight
    fit = [r for r in _rows(root, "joint_train") if r.get("span")]
    test = [r for r in _rows(root, "joint_val_key") if r.get("span")][:9]
    vocab = entity_vocab(tok, root / "data")
    eos = tok.eos_token_id
    allowed = torch.tensor(sorted(set(vocab) | {eos}))
    wf = ev.writer_pass(A, [ev.writer_prefix(tok, r) for r in fit], 4, eos, allowed)
    Y, M, L = ev.slot_targets(E, [ev.name_ids(tok, r["bridge"]) for r in fit])
    tr, va = ev.person_split(fit, 0.3, 0)
    maps = ev.Maps(ev.fit_ridge(wf.state, Y, M, L, tr, va),
                   ev.fit_mlp(wf.state, Y, M, L, tr, va, 0, ev.MLPConfig(hidden=16, max_epochs=3)))
    w = ev.writer_pass(A, [ev.writer_prefix(tok, r) for r in test], 4, eos, allowed)
    codes = ev.EntityCodes(tok, E, _b_names(root), 4)
    with pytest.raises(ValueError, match="entity codes"):
        ev.arm_inputs("vec-ridge", tok, test, w, maps, E, vocab)
    for arm in ev.ARMS:
        if arm == "c3soft":
            continue
        seqs, extra = ev.arm_inputs(arm, tok, test, w, maps, E, vocab, seed=1, codes=codes)
        assert len(seqs) == len(test) == len(extra)
        if arm.startswith("vec"):
            n_vec = [sum(isinstance(x, torch.Tensor) for x in s) for s in seqs]
            assert all(x["L_hat"] == x["pred_len_decode"] == codes.lens[codes.names.index(x["decoded_name"])]
                       for x in extra)                                  # the splice length is the decoded entity's
            if arm in ("vec-ridge", "vec-mlp", "vec-ridge-shuf", "vec-mlp-shuf"):
                assert n_vec == [x["L_hat"] for x in extra]
            else:
                assert n_vec == [0] * len(test)
        if arm.endswith("-shuf"):
            assert all(x["donor"] != r["id"] and x["shuffled"] for x, r in zip(extra, test))
    t1, _ = ev.arm_inputs("text-1step", tok, test, w, maps, E, vocab)
    tx, _ = ev.arm_inputs("text", tok, test, w, maps, E, vocab)
    assert any(a != b for a, b in zip(t1, tx)) or all(len(t) <= 1 for t in w.toks)
    # the shuffled arm is the map on the deranged states
    seqs, extra = ev.arm_inputs("vec-ridge-shuf", tok, test, w, maps, E, vocab, seed=1, codes=codes)
    perm = ev.shuf_perm(len(test), 1, test[0]["id"])
    P, Lh = maps.ridge.predict(w.state[perm])
    assert [x["pred_len_head"] for x in extra] == Lh.tolist()
    assert [x["L_hat"] for x in extra] == codes.decode_len(P)[1]
    # one-row reader call: no derangement exists; the row keeps its own state and is marked unshuffled
    seqs1, extra1 = ev.arm_inputs("vec-ridge-shuf", tok, test[:1], ev.WriterOut(w.state[:1], w.toks[:1], w.stats[:1]),
                                  maps, E, vocab, seed=1, codes=codes)
    assert extra1[0]["donor"] == test[0]["id"] and extra1[0]["shuffled"] is False
    # the timed writer is writer_pass's computation without the bookkeeping; the map on the device is the map
    seqs_w = [ev.writer_prefix(tok, r) for r in test]
    h, picks = ev.writer_lean(A, seqs_w, 4, eos, allowed)
    full = ev.writer_pass(A, seqs_w, 4, eos, allowed, full=True)
    assert [[x for x in row if x != eos] for row in picks.tolist()] == full.toks
    assert torch.allclose(h.float(), full.state, atol=1e-5)
    for m in (maps.ridge, maps.mlp):
        P0, L0 = m.predict(w.state)
        P1, L1 = ev.device_map(m, "cpu", torch.float32)(w.state)
        assert torch.allclose(P0, P1, atol=1e-4) and torch.equal(L0, L1)
    # timing runs on the CPU path
    t = ev.time_writer(A, [ev.writer_prefix(tok, r) for r in fit[:12]], "steps", 4, eos, allowed, batch=3, warmup=1)
    assert t["n_batches"] == 3 and t["median_s_per_query"] > 0
    t = ev.time_writer(A, [ev.writer_prefix(tok, r) for r in fit[:12]], "vec-mlp", 4, eos, allowed, maps, 3, 1)
    assert t["median_s_per_query"] > 0


# ---------------------------------------------------------------- the runner on a tiny C3-soft bridge


def st_allowed(root):
    from callosum.train.data import entity_vocab
    tok = transformers.AutoTokenizer.from_pretrained(root / "b")
    return sorted(set(entity_vocab(tok, root / "data")) | {tok.eos_token_id})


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


@pytest.fixture(scope="module")
def run_dir(env, tmp_path_factory):
    from callosum.train.loop import train
    root, _ = env
    out = tmp_path_factory.mktemp("run") / "c3soft"
    train(_soft_cfg(root), 0, out, device="cpu", log=lambda *_: 0)
    return out


def test_runner_and_analysis_on_tiny_models(env, run_dir, tmp_path, capsys, monkeypatch):
    import _tier2_entity_vector as rv
    import tier2_entity_vector as an

    from callosum.eval import entity_vector as evm
    root, _ = env
    small = ev.MLPConfig(hidden=16, max_epochs=3, patience=2)
    monkeypatch.setattr(evm, "MLPConfig", lambda: small)                     # a tiny MLP for the smoke run
    out = tmp_path / "out"
    common = ["--run", str(run_dir), "--a", str(root / "a"), "--b", str(root / "b"), "--data", str(root / "data"),
              "--out", str(out), "--device", "cpu", "--batch", "8", "--seeds", "0", "1", "--limit", "40"]
    assert rv.main(["--mode", "main", "--print", *common]) == 0
    assert "MISSING" not in capsys.readouterr().out and not out.exists()      # a dry run writes nothing
    assert rv.main(["--mode", "main", "--print", *common, "--files", "nope"]) == 0
    assert "MISSING" in capsys.readouterr().out
    assert rv.main(["--mode", "main", *common, "--files", "nope"]) == 3
    # precondition inputs
    assert rv.main(["--mode", "pre", *common]) == 0
    probe = json.loads((out / "probe.json").read_text())
    assert set(probe["per_seed"]) == {"0", "1"} and all(0 <= r["acc"] <= 1 for r in probe["per_seed"].values())
    assert all(r["disjoint"] and set(r["overlaps"].values()) == {0} for r in probe["per_seed"].values())
    fit0 = torch.load(out / "fits" / "s0.pt", weights_only=False)
    assert fit0["mlp"] is None and all(x in ev.LAMS for x in fit0["ridge"]["lam"]) and fit0["key"]
    r0 = probe["per_seed"]["0"]
    assert r0["n_scored"] + r0["n_unseen_entity"] == r0["n"] and r0["probe"].startswith("logistic")
    assert {"first_token_a2_head", "first_token_logistic", "length_logistic", "length_majority_rate",
            "ridge_map_identity_read"} <= set(r0["descriptive"])
    # the caches are keyed on the settings: a stale key is redone, a matching one kept
    st = torch.load(out / "states" / "joint_train.pt")
    assert st["key"] == ev.states_key(4, str(root / "a"), st_allowed(root))
    st["key"] = "stale"
    torch.save(st, out / "states" / "joint_train.pt")
    fit0["key"] = "stale"
    torch.save(fit0, out / "fits" / "s0.pt")
    t_fit1 = (out / "fits" / "s1.pt").stat().st_mtime_ns
    assert rv.main(["--mode", "pre", *common]) == 0
    assert torch.load(out / "states" / "joint_train.pt")["key"] != "stale"
    assert torch.load(out / "fits" / "s0.pt", weights_only=False)["key"] != "stale"
    assert (out / "fits" / "s1.pt").stat().st_mtime_ns == t_fit1          # same states key, same settings: kept
    # every arm on the default files (the frozen landmark numbers do not apply to random models; no timing: the
    # tiny files hold fewer than three batches of 128)
    smoke = ["--no-landmark-check", "--no-timing"]
    assert rv.main(["--mode", "main", *common, *smoke]) == 0
    files = list(rv.MAIN_FILES)
    for f in files:
        for arm in ev.FIXED_ARMS:
            recs = [json.loads(x) for x in (out / "preds" / f"{arm}-{f}.jsonl").read_text().splitlines()]
            assert {"pred", "correct", "margin", "logp", "writer", "keys", "kind"} <= set(recs[0])
        for s in (0, 1):
            for arm in ev.VEC_ARMS + ev.SHUF_ARMS:
                assert (out / "preds" / f"{arm}-s{s}-{f}.jsonl").is_file()
    lm = json.loads((out / "landmarks.json").read_text())
    assert set(lm) == {"argmax", "c3soft"}
    am = [json.loads(x) for x in (out / "preds" / "argmax-joint_fresh_key.jsonl").read_text().splitlines()]
    tx = [json.loads(x) for x in (out / "preds" / "text-joint_fresh_key.jsonl").read_text().splitlines()]
    # the same name crosses in both (a random writer's token string need not re-tokenise to its own ids, so the
    # answers are compared only in the unit test above, on real names)
    assert [r["name"] for r in am] == [r["name"] for r in tx]
    sh = [json.loads(x) for x in (out / "preds" / "vec-ridge-shuf-s0-confab_fresh.jsonl").read_text().splitlines()]
    assert all(r["donor"] != r["id"] for r in sh)
    assert {r["kind"] for r in sh} <= {"known", "unknown"}
    assert all({"pred_len_head", "pred_len_decode", "decoded_name", "len_head_ok", "len_decode_ok", "key"} <= set(r)
               for r in sh)          # the first 40 rows are known people
    assert torch.load(out / "fits" / "s0.pt", weights_only=False)["mlp"] is not None
    before = (out / "preds" / "vec-mlp-s1-joint_fresh_key.jsonl").stat().st_mtime_ns
    assert rv.main(["--mode", "main", *common, *smoke]) == 0                   # resumable: kept
    assert (out / "preds" / "vec-mlp-s1-joint_fresh_key.jsonl").stat().st_mtime_ns == before
    assert rv.main(["--mode", "main", *common, "--no-timing"]) == 6           # random models miss the landmarks
    # the analysis on the preds
    pre = tmp_path / "pre.json"
    assert an.main(["pre", "--dir", str(out), "--json", str(pre)]) == 4       # seed 2 missing: not ok
    p = out / "preds"
    stats = {f: an.file_stats(an.load_file(p, f, (0, 1)), 50, (0, 1)) for f in (an.JOINT, an.CONFAB)}
    assert stats[an.JOINT]["n"] == 40 and set(stats[an.JOINT]["seed_summary"]) == set(an.PER_SEED)
    v = an.verdicts(stats[an.JOINT], stats[an.CONFAB], {"ratio": {"vec-ridge": 0.3, "vec-mlp": 0.6}}, (0, 1))
    assert v["H-V4"]["reading"] == "holds" and v["H-V4"]["arms_holding"] == ["vec-ridge"]
    assert v["H-V1"]["reading"] in ("holds", "fails", "split")


# ---------------------------------------------------------------- the decision rule on hand-built numbers


def _stats(acc_diff: dict, aurc_diff: dict) -> dict:
    return {"acc_diff": {k: {"point": v[0], "ci": [v[1], v[2]]} for k, v in acc_diff.items()},
            "aurc_diff": {k: {"point": v[0], "ci": [v[1], v[2]]} for k, v in aurc_diff.items()}}


def _scenario(shuf_lo=0.5, v1_point=0.03, v2_lo=0.1, v3_hi=0.01, mlp_v1_point=None):
    acc, aurc = {}, {}
    for s in (0, 1, 2):
        for arm in ("vec-ridge", "vec-mlp"):
            a = f"{arm}-s{s}"
            acc[f"{a} - shuf"] = (0.6, shuf_lo, 0.7)
            p = mlp_v1_point if (arm == "vec-mlp" and mlp_v1_point is not None) else v1_point
            acc[f"argmax - {a}"] = (p if not isinstance(p, list) else p[s], -0.1, 0.2)
            acc[f"{a} - text-1step"] = (0.2, v2_lo, 0.3)
            aurc[f"{a} - c3soft"] = (0.0, -0.01, v3_hi)
    return _stats(acc, {}), _stats({}, aurc)


def test_decision_rule():
    import tier2_entity_vector as an
    j, c = _scenario()
    v = an.verdicts(j, c, {"ratio": {"vec-ridge": 0.2, "vec-mlp": 0.25}})
    assert all(v[h]["reading"] == "holds" for h in ("H-V1", "H-V2", "H-V3", "H-V4"))
    # H-V1 with the MLP only, split across seeds for ridge
    j, c = _scenario(v1_point=[0.03, 0.09, 0.08], mlp_v1_point=0.01)
    v = an.verdicts(j, c, None)
    assert v["per_arm"]["vec-ridge"]["H-V1"]["reading"] == "split"
    assert v["H-V1"]["reading"] == "holds" and v["H-V1"]["arms_holding"] == ["vec-mlp"]
    assert v["H-V4"]["reading"] == "not testable"
    # the shuffled control not beaten: no positive reading
    j, c = _scenario(shuf_lo=-0.01)
    v = an.verdicts(j, c, {"ratio": {"vec-ridge": 0.2, "vec-mlp": 0.2}})
    assert all(v[h]["reading"] == "fails" for h in ("H-V1", "H-V2", "H-V3"))
    assert v["per_arm"]["vec-mlp"]["S"]["reading"] == "fails" and v["H-V4"]["reading"] == "holds"
    # H-V2 needs the interval above zero; H-V3 the upper end within +0.02
    j, c = _scenario(v2_lo=0.0, v3_hi=0.021)
    v = an.verdicts(j, c, {"ratio": {"vec-ridge": 0.6, "vec-mlp": 0.51}})
    assert [v[h]["reading"] for h in ("H-V2", "H-V3", "H-V4")] == ["fails", "fails", "fails"]
    assert an.combine({"0": True, "1": False}) == "split" and an.combine({"0": False}) == "fails"


def test_precondition_and_boot():
    import tier2_entity_vector as an
    ok = an.precondition({"per_seed": {"0": {"acc": 0.95}, "1": {"acc": 0.91}, "2": {"acc": 0.90}}})
    assert ok["ok"]
    assert not an.precondition({"per_seed": {"0": {"acc": 0.95}, "1": {"acc": 0.89}, "2": {"acc": 0.99}}})["ok"]
    assert not an.precondition({"per_seed": {"0": {"acc": 0.95}}})["ok"]              # a seed missing
    keys = [[f"p{i // 2}"] for i in range(40)]
    a = [1.0] * 30 + [0.0] * 10
    b = [1.0] * 20 + [0.0] * 20
    r = an.boot(keys, {"a": a, "b": b}, {"a": (list(range(40, 0, -1)), a), "b": ([1.0] * 40, b)},
                {"a - b": [(1, "a"), (-1, "b")]}, {"a - b": [(1, "a"), (-1, "b")]}, n_boot=200)
    assert r["acc_diff"]["a - b"]["point"] == pytest.approx(0.25)
    lo, hi = r["acc_diff"]["a - b"]["ci"]
    assert 0 < lo <= 0.25 <= hi
    assert r["aurc"]["a"] == pytest.approx(0.0, abs=0.08) and r["aurc"]["a"] < r["aurc"]["b"]


def test_preds_key_covers_the_splice_length_rule(monkeypatch, tmp_path):
    import _tier2_entity_vector as rv
    S, fit = {"key": "s"}, {"key": "f"}
    k = rv.preds_key(S, fit)
    assert k != rv.preds_key(S, None) and k != rv.preds_key({"key": "t"}, fit)
    rows = [{"id": "a"}, {"id": "b"}]
    p = tmp_path / "x.jsonl"
    p.write_text("".join(json.dumps({"id": r["id"], "key": k}) + "\n" for r in rows))
    assert rv._covers(p, rows, k)
    monkeypatch.setattr(ev, "SPLICE_RULE", "another splice-length rule")
    assert rv.preds_key(S, fit) != k and not rv._covers(p, rows, rv.preds_key(S, fit))   # redone, not kept
