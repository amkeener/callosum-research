"""E2 diagnostics (callosum.eval.e2_diag; plan-adw-e2-diagnostics) on tiny synthetic data, CPU: the conditional
baseline is exact on planted groups; a planted suffix signal is found and the shuffled-within-group control loses it;
restricting to G(t) never scores outside the group; the MLP and the logistic are deterministic per seed; the D4
collector's prefix and step positions."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from callosum.eval import e2_diag as dg

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts" / "analysis", ROOT / "scripts" / "dl385"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def test_mode_table_is_exact_on_planted_groups():
    keys = ["a"] * 5 + ["b"] * 4 + ["c"]
    labels = ["x", "x", "y", "x", "z", "q", "r", "r", "q", "s"]
    t = dg.mode_table(labels, keys, range(10))
    assert t == {"a": "x", "b": "q", "c": "s"}            # b: q and r tie 2-2 -> smaller str
    assert dg.values_by_key(labels, keys, range(10))["a"] == ["x", "y", "z"]
    assert dg.mode_table(labels, keys, [3, 4]) == {"a": "x"}   # only the given rows count
    assert dg.table_predict(t, ["b", "zz"], [0, 1]) == ["q", None]


def test_unique_first_share():
    ent_first = {"e1": 1, "e2": 1, "e3": 2}
    # rows: e1 (first 1, shared with e2), e3 (first 2, alone), e9 not in the set with first 3 (no entity), e9 with 2
    assert dg.unique_first_share([1, 2, 3, 2], ["e1", "e3", "e9", "e9"], ent_first) == 0.5


def test_derange_within_keeps_groups_and_never_self():
    keys = ["a"] * 6 + ["b"] * 3 + ["c"]
    idx = list(range(10))
    d = dg.derange_within(keys, idx, seed=0)
    for i, j in zip(idx, d):
        assert keys[i] == keys[j]
        assert (i != j) or keys[i] == "c"                  # the one-row group keeps its own
    assert sorted(d) == idx                                # a permutation
    assert d == dg.derange_within(keys, idx, seed=0)
    assert d != dg.derange_within(keys, idx, seed=1)


def test_restricted_argmax_never_leaves_the_group():
    g = torch.Generator().manual_seed(0)
    S = torch.randn(50, 12, generator=g)
    allowed = [[k % 12, (k + 5) % 12] for k in range(49)] + [[]]
    j = dg.restricted_argmax(S, allowed)
    for a, x in zip(allowed[:-1], j[:-1]):
        assert x in a
    assert j[-1] == -1
    assert dg.restricted_argmax(S, [None] * 50) == S.argmax(-1).tolist()


def _suffix_data(n_ent=24, per=30, d=16, seed=0, signal=True):
    """Entities in groups of 4 sharing a first token. The state carries the first token on dims 0-5 (one-hot-ish)
    and, when `signal`, the entity within its group on dims 6-9."""
    g = torch.Generator().manual_seed(seed)
    labels, first, subj = [], [], []
    X = torch.randn(n_ent * per, d, generator=g) * 0.3
    for e in range(n_ent):
        for r in range(per):
            i = e * per + r
            labels.append(f"e{e}")
            first.append(e // 4)
            subj.append(f"p{i // 3}")
            X[i, e // 4] += 3.0
            if signal:
                X[i, 6 + e % 4] += 3.0
    return X, labels, first, subj


def _split(n, per=30):
    tr = [i for i in range(n) if i % per < 20]
    va = [i for i in range(n) if 20 <= i % per < 25]
    te = [i for i in range(n) if i % per >= 25]
    return tr, va, te


def _d3(X, labels, first, tr, va, te, Xfit=None):
    groups = dg.values_by_key(labels, first, tr)
    path = dg.fit_linear(X if Xfit is None else Xfit, labels, tr, lams=(1e-3, 1e-1), max_iter=100)
    lam, _ = dg.select(path, X, labels, va, [groups[first[i]] for i in va])
    pred = dg.predict(path, lam, X, te, [groups[first[i]] for i in te])
    for p, i in zip(pred, te):
        assert p in groups[first[i]]                       # never outside G(t)
    return dg.accuracy(pred, labels, te)


def test_planted_suffix_found_and_shuffled_control_loses_it():
    X, labels, first, _ = _suffix_data()
    tr, va, te = _split(len(labels))
    base = dg.mode_table(labels, first, tr)
    base_acc = dg.accuracy(dg.table_predict(base, first, te), labels, te)
    real = _d3(X, labels, first, tr, va, te)
    donors = dg.derange_within(first, tr, seed=0)
    shuf = _d3(X, labels, first, tr, va, te, Xfit=dg.with_donors(X, tr, donors))
    assert real > 0.95
    assert base_acc < 0.35
    assert shuf < 0.5 and real - shuf > 0.4
    # no signal beyond the first token: the real probe is near the baseline
    X0, *_ = _suffix_data(signal=False)
    assert _d3(X0, labels, first, tr, va, te) < 0.5


def test_logistic_and_mlp_are_deterministic_per_seed():
    X, labels, first, _ = _suffix_data(n_ent=8, per=20)
    tr, va, _ = _split(len(labels), per=20)
    a = dg.fit_linear(X, labels, tr, lams=(1e-2,), max_iter=50)
    b = dg.fit_linear(X, labels, tr, lams=(1e-2,), max_iter=50)
    assert torch.equal(a.fits[1e-2][0], b.fits[1e-2][0])
    cfg = dg.MLPProbeConfig(hidden=16, max_epochs=6, patience=3)
    m1 = dg.fit_mlp(X, labels, tr, va, seed=3, wds=(0.0, 1e-2), cfg=cfg)
    m2 = dg.fit_mlp(X, labels, tr, va, seed=3, wds=(0.0, 1e-2), cfg=cfg)
    m3 = dg.fit_mlp(X, labels, tr, va, seed=4, wds=(0.0, 1e-2), cfg=cfg)
    for wd in (0.0, 1e-2):
        assert all(torch.equal(m1.fits[wd][k], m2.fits[wd][k]) for k in m1.fits[wd])
    assert not all(torch.equal(m1.fits[0.0][k], m3.fits[0.0][k]) for k in m1.fits[0.0])
    wd, acc = dg.select(m1, X, labels, va)
    assert wd in (0.0, 1e-2) and acc[wd] == max(acc.values())


def test_mlp_finds_a_nonlinear_signal_the_linear_probe_misses():
    # XOR of two dims decides the class inside each group
    g = torch.Generator().manual_seed(1)
    n = 1200
    X = torch.randn(n, 6, generator=g)
    labels = [int((X[i, 0] > 0) ^ (X[i, 1] > 0)) for i in range(n)]
    tr, va, te = list(range(800)), list(range(800, 1000)), list(range(1000, n))
    lin = dg.fit_linear(X, labels, tr, lams=(1e-3,), max_iter=100)
    la = dg.accuracy(dg.predict(lin, 1e-3, X, te), labels, te)
    m = dg.fit_mlp(X, labels, tr, va, seed=0, wds=(0.0,), cfg=dg.MLPProbeConfig(hidden=32, batch=64, max_epochs=200))
    ma = dg.accuracy(dg.predict(m, 0.0, X, te), labels, te)
    assert la < 0.65 and ma > 0.85


def test_paired_bootstrap_and_mean_range():
    ids = [f"r{i}" for i in range(40)]
    subj = [f"p{i // 2}" for i in range(40)]
    r = dg.paired(ids, subj, [1] * 30 + [0] * 10, [0] * 40, n_boot=200)
    assert r["diff"] == 0.75 and r["ci"][0] > 0.5
    assert dg.mean_range([0.1, 0.3, 0.2]) == {"mean": 0.2, "range": [0.1, 0.3]}


def test_step_positions_of_the_collector():
    import _tier2_e2_steps as st
    # prefix of 5 tokens, a 3-token name: 3 steps fed (min(3, L)), states at prefix end + s
    seq, n_fed = st.step_input([1, 2, 3, 4, 5], [7, 8, 9])
    assert seq == [1, 2, 3, 4, 5, 7, 8, 9] and n_fed == 3
    assert st.step_positions(5, n_fed) == [4, 5, 6, 7]
    seq, n_fed = st.step_input([1, 2], [7, 8, 9, 10])        # a 4-token name feeds 3 tokens
    assert seq == [1, 2, 7, 8, 9] and n_fed == 3
    seq, n_fed = st.step_input([1, 2], [7])
    assert n_fed == 1 and st.step_positions(2, n_fed) == [1, 2]
    assert st.valid_steps(1) == [True, True, False, False]
    assert st.valid_steps(4) == [True, True, True, True]


# ---------------------------------------------------------------- protocol fix (plan-adw-e2-protocol-fix)


def _rel_data(n_ent=24, per=30, d=16, seed=0, suffix=True, relation=True):
    """Groups of 4 entities share a first token (dims 0-5). Two relations: entities 0, 1 of a group are 'r0',
    2, 3 are 'r1'. The state carries the relation (dim 12) when `relation`, and the entity within its relation pair
    (dim 13) when `suffix`."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n_ent * per, d, generator=g) * 0.3
    labels, first, rel = [], [], []
    for e in range(n_ent):
        for r in range(per):
            i = e * per + r
            labels.append(f"e{e}")
            first.append(e // 4)
            rel.append("r0" if e % 4 < 2 else "r1")
            X[i, e // 4] += 3.0
            if relation:
                X[i, 12] += 3.0 if e % 4 < 2 else -3.0
            if suffix:
                X[i, 13] += 3.0 if e % 2 else -3.0
    return X, labels, first, rel


def _ent_first(c):
    return int(c[1:]) // 4


def _cond_acc(X, labels, first, tr, va, te, Xfit=None):
    p = dg.fit_conditional(X if Xfit is None else Xfit, labels, first, _ent_first, tr, lams=(1e-3, 1e-1),
                           max_iter=100)
    ck = dg.class_keys(p.classes, _ent_first)
    lam, _ = dg.select(p, X, labels, va, dg.group_sets(p.classes, ck, [first[i] for i in va]))
    allowed = dg.group_sets(p.classes, ck, [first[i] for i in te])
    pred = dg.predict(p, lam, X, te, allowed)
    for q, a in zip(pred, allowed):
        assert q in a                                      # the conditional readout never leaves its group
    return dg.accuracy(pred, labels, te)


def test_relation_keyed_baseline_is_exact_on_planted_keys():
    keys = [(1, "r0")] * 3 + [(1, "r1")] * 3 + [(2, "r0")]
    labels = ["a", "a", "b", "c", "c", "c", "d"]
    t = dg.mode_table(labels, keys, range(7))
    assert t == {(1, "r0"): "a", (1, "r1"): "c", (2, "r0"): "d"}


def test_suffix_signal_survives_the_relation_shuffle_and_a_relation_only_signal_does_not():
    X, labels, first, rel = _rel_data()
    tr, va, te = _split(len(labels))
    keys = list(zip(first, rel))
    shuf = dg.with_donors(X, tr, dg.derange_within(keys, tr, seed=0))
    real, sh = _cond_acc(X, labels, first, tr, va, te), _cond_acc(X, labels, first, tr, va, te, Xfit=shuf)
    assert real > 0.95 and real - sh > 0.3                 # the within-relation suffix is lost by the shuffle
    X0, *_ = _rel_data(suffix=False)                       # only the relation: real and shuffled both reach 1/2
    shuf0 = dg.with_donors(X0, tr, dg.derange_within(keys, tr, seed=0))
    r0, s0 = _cond_acc(X0, labels, first, tr, va, te), _cond_acc(X0, labels, first, tr, va, te, Xfit=shuf0)
    assert r0 < 0.7 and abs(r0 - s0) < 0.15


def test_restricted_mlp_training_stays_in_group():
    X, labels, first, _ = _rel_data(n_ent=8, per=30)
    tr, va, te = _split(len(labels), per=30)
    assert te
    sets = dg.values_by_key(labels, first, tr)
    cfg = dg.MLPProbeConfig(hidden=32, batch=32, max_epochs=150, patience=30)
    m = dg.fit_mlp(X, labels, tr, va, seed=0, wds=(0.0,), cfg=cfg,
                   allowed_va=[sets[first[i]] for i in va], allowed_tr=[sets[first[i]] for i in tr])
    pred = dg.predict(m, 0.0, X, te, [sets[first[i]] for i in te])
    assert all(p in sets[first[i]] for p, i in zip(pred, te))
    assert dg.accuracy(pred, labels, te) > 0.9


def test_anchored_readout_at_large_lam_implies_the_heads_first_token():
    g = torch.Generator().manual_seed(2)
    V, d, n = 6, 10, 300
    E = torch.randn(V, d, generator=g)
    X = torch.randn(n, d, generator=g) * 2
    head_first = (X @ E.T).argmax(-1).tolist()
    labels = [f"t{t}-{i % 2}" for i, t in enumerate(head_first)]   # two entities per first token

    def first_of(c):
        return int(c[1:].split("-")[0])
    p = dg.fit_anchored(X, labels, list(range(n)), lambda c: E[first_of(c)], lams=(1e4,), max_iter=50)
    pred = dg.predict(p, 1e4, X, range(n))
    assert dg.implied_first(pred, first_of) == head_first


def test_pool_labels_keep_the_group():
    labels = ["a", "a", "a", "b", "c", "c"]
    keys = [1, 1, 1, 1, 2, 2]
    out = dg.pool_labels(labels, keys, range(6), k=2)
    assert out == ["a", "a", "a", (dg.OTHER, 1), "c", "c"]
    assert dg.is_other(out[3]) and not dg.is_other(out[0])


def test_protocol_reading_follows_the_preregistered_table():
    import tier2_e2_protocol as tp

    def seed(lo_b, lo_s, hi, both):
        return {"minus_baseline_t_arel": {"ci": [lo_b, hi]}, "minus_shuffled_t_arel": {"ci": [lo_s, hi]},
                "minus_baseline_t_bothrel": {"diff": both}}
    strong = {str(s): seed(0.07, 0.06, 0.2, 0.08) for s in range(3)}
    assert tp.reading(strong, True).startswith("a substantial, robust")
    weak_both = {str(s): seed(0.07, 0.06, 0.2, 0.03) for s in range(3)}
    assert "closing" in tp.reading(weak_both, True) and tp.reading(weak_both, True).startswith("inconclusive")
    one_seed = dict(strong, **{"2": seed(0.04, 0.06, 0.2, 0.08)})
    assert tp.reading(one_seed, True).startswith("inconclusive")
    none = {str(s): seed(-0.03, -0.02, 0.015, 0.0) for s in range(3)}
    assert tp.reading(none, True).startswith("the tested readouts show no")
    assert "closing" in tp.reading({}, False)


def test_choose_prefers_the_best_then_the_simplest():
    assert dg.choose({"R4": 0.1, "R1": 0.3, "R2": 0.3}, {"R4": True, "R1": True, "R2": True}) == "R1"
    assert dg.choose({"R4": 0.5, "R2": 0.3}, {"R4": False, "R2": True}) == "R2"
    assert dg.choose({"R4": 0.5}, {"R4": False}) is None
