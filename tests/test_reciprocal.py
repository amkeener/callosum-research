"""Reciprocal handoff, A to B to A (callosum.eval.reciprocal; plan-adw-reciprocal-handoff) on tiny random models,
CPU: soft-soft = c3soft, argmax-argmax = c3argmax, text-text = c6, oracle = c6o and none = c2 row for row; a hidden
handoff leaves the phrase unresolved; shuffles are derangements within the owner order; the runner's plan, resume
and integrity unit end to end; the analysis' preconditions, verdicts and integrity failure on synthetic rows."""
from __future__ import annotations

import gzip
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest
import torch
from _tier4_tiny import TinyLM, WordTok, chain_row

from callosum.data import tier4 as t4
from callosum.eval import chain as ch
from callosum.eval import reciprocal as rc

ROOT = Path(__file__).resolve().parents[1]
V = 400
T = 1.5
PEOPLE = ["Stim Plaex", "Kou Zan", "Dar Holt", "Mira Sol", "Pu Ponmei", "Bem Tal", "Qel Var"]
CITIES = ["Geth", "Vrim", "Nengriar", "Stouth", "Piatirti", "Kraeskugur", "Orphy"]
ORGS = ["Zoustol Trust", "Paen Partners"]
ENTITIES = [{"name": x} for x in PEOPLE + CITIES + ORGS]
_SPECS = [("hometown", "port", "mayor"), ("employer", "headquarters", "mayor"), ("hometown", "sister city", "port"),
          ("bank", "headquarters", "port")]


def _rows(n: int, prefix: str = "t") -> list[dict]:
    """n three-hop chains, owners (0, 1, 0) and (1, 0, 1) mixed (about 2 : 1), every phrasing."""
    rng = random.Random(7)
    out = []
    for i in range(n):
        rels = _SPECS[i % len(_SPECS)]
        b1 = rng.choice(ORGS if rels[0] in ("employer", "bank") else CITIES)
        path = (b1, rng.choice(CITIES), rng.choice(PEOPLE if rels[2] == "mayor" else CITIES))
        owners = (1, 0, 1) if i % 3 == 2 else (0, 1, 0)
        out.append(chain_row(f"{prefix}{i:02d}", PEOPLE[i % len(PEOPLE)], rels, path, owners, phr=i % 4))
    return out


ROWS = _rows(11)
TWO_HOP = [chain_row("h0", "Stim Plaex", ("hometown", "mayor"), ("Geth", "Pu Ponmei"), (0, 1), phr=1),
           chain_row("h1", "Kou Zan", ("hometown", "mayor"), ("Vrim", "Bem Tal"), (1, 0), phr=0)]


def _phrase(r: dict) -> str:
    return r["question"][r["spans"][0][0]:r["spans"][0][1]]


@pytest.fixture(scope="module")
def tok():
    texts = [r["question"] + "\nAnswer:" for r in ROWS + TWO_HOP]
    texts += [x for r in ROWS + TWO_HOP for x in (r["literals"] or []) if x]
    texts += [" " + e["name"] for e in ENTITIES] + [" unknown", "'s", " x"]
    texts += [f"{e['name']}'s {t4.RELATIONS[r][2]}" for e in ENTITIES for r in t4.RELATIONS]
    texts += [ch.writer_text(r, 2, _phrase(r), "prefix") for r in ROWS]   # the hidden handoff-1 prompt
    texts += [w for e in ENTITIES for w in e["name"].split()]            # a random writer's name can start a string
    return WordTok(texts, V)


@pytest.fixture(scope="module")
def specs():
    return [TinyLM(V, seed=s) for s in (1, 2)]


class Spy(rc.ReciprocalExecutor):
    """Records every writer and reader call's jobs."""

    def __init__(self, *a):
        super().__init__(*a)
        self.writes: list[list] = []
        self.answers: list[list] = []

    def _write(self, jobs, cfg):
        self.writes.append(list(jobs))
        return super()._write(jobs, cfg)

    def _answer(self, jobs, cfg):
        self.answers.append(list(jobs))
        return super()._answer(jobs, cfg)


@pytest.fixture()
def ex(specs, tok):
    return Spy(specs, tok, ch.name_vocab(tok, ENTITIES))


def _cfg(batch=64, arm="c3soft"):
    return ch.ExecConfig(n=2, arm=arm, temp=T if arm == "c3soft" else 1.0, batch=batch)


def _strip(recs):
    return [{k: v for k, v in r.items() if k != "recip"} for r in recs]


def _mod(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- arms


def test_arm_tags_and_validation():
    assert rc.Arm("soft", "soft").tag == "soft-soft"
    assert rc.Arm("gold", "gold").tag == "oracle" and rc.Arm("hidden", "hidden").tag == "none"
    assert rc.Arm("soft", "hidden").tag == "forward-only" and rc.Arm("hidden", "soft").tag == "return-only"
    assert rc.Arm(shuffle=(1,), seed=0).tag == "shuffle-1-s0" and rc.Arm(shuffle=(1, 2), seed=2).tag == "shuffle-both-s2"
    assert rc.Arm("text", "text", shuffle=(2,), seed=1).tag == "text-text-shuffle-2-s1"
    assert rc.Arm(alone="b").tag == "alone-b"
    assert rc.preds_stem(rc.Arm("soft", "text"), 2) == "recip-soft-text-oracle-n2"
    for bad in ({"h1": "c3soft"}, {"shuffle": (1,)}, {"seed": 0}, {"shuffle": (2, 1), "seed": 0},
                {"h1": "hidden", "shuffle": (1,), "seed": 0}, {"h2": "gold", "shuffle": (2,), "seed": 0},
                {"alone": "c"}, {"alone": "a", "seed": 0}, {"shuffle": (3,), "seed": 0}):
        with pytest.raises(ValueError):
            rc.Arm(**bad)
    tags = [a.tag for a in rc.arm_set((0, 1, 2))]
    assert len(tags) == len(set(tags)) == 8 + 2 + 9
    assert tags[:5] == ["soft-soft", "argmax-argmax", "text-text", "oracle", "none"] == list(rc.IDENTITIES)
    for want in ("forward-only", "return-only", "soft-text", "text-soft", "alone-b", "shuffle-both-s1"):
        assert want in tags


# ---------------------------------------------------------------- identities with the existing arms


@pytest.mark.parametrize("batch", [4, 64])
@pytest.mark.parametrize("arm,ref", [(rc.Arm("soft", "soft"), "c3soft"), (rc.Arm("argmax", "argmax"), "c3argmax"),
                                     (rc.Arm("text", "text"), "c6"), (rc.Arm("gold", "gold"), "c6o")])
def test_identity_arms_equal_the_existing_arms_row_for_row(ex, arm, ref, batch):
    got = ex.run_arm(ROWS, arm, _cfg(batch))
    want = ch.Executor(ex.specs, ex.tok, ex.vocab.tolist()).run(ROWS, _cfg(batch, ref))
    assert _strip(got) == want                       # every field: pred, scores, names, hop scores, fail
    assert [r["recip"]["arm"] for r in got] == [arm.tag] * len(ROWS)
    assert rc.mismatches(got, want) == []


@pytest.mark.parametrize("batch", [4, 64])
def test_none_is_c2_and_alone_a(ex, batch):
    none = ex.run_arm(ROWS, rc.Arm("hidden", "hidden"), _cfg(batch))
    c2 = ch.Executor(ex.specs, ex.tok, ex.vocab.tolist()).run(ROWS, _cfg(batch, "c2"))
    alone = ex.run_arm(ROWS, rc.Arm(alone="a"), _cfg(batch))
    for a, b, c in zip(none, c2, alone):
        assert a["pred"] == b["pred"] == c["pred"] and a["correct"] == b["correct"] == c["correct"]
        assert a["scores"] == b["scores"] == c["scores"]          # the neutral writer scores, the same reader margin
    assert rc.mismatches(none, c2) == []


def test_alone_b_is_the_hop2_owner_on_the_original_question(ex, tok):
    recs = ex.run_arm(ROWS, rc.Arm(alone="b"), _cfg())
    assert not ex.writes and len(ex.answers) == 1
    for r, rec, (k, seq) in zip(ROWS, recs, ex.answers[0]):
        assert k == r["owners"][1] == rec["routes"][2] == rec["recip"]["alone_domain"]
        assert seq == ch._ids(tok, r["question"] + "\nAnswer:")
    a = ex.run_arm(ROWS, rc.Arm(alone="a"), _cfg())
    assert [x["routes"][2] for x in a] == [r["owners"][0] for r in ROWS]


def test_plain_run_is_unchanged(ex):
    plain = ch.Executor(ex.specs, ex.tok, ex.vocab.tolist())
    for arm in ("c6", "c3argmax", "c3soft", "c6o", "c2", "shuf"):
        assert ex.run(ROWS + TWO_HOP, _cfg(4, arm)) == plain.run(ROWS + TWO_HOP, _cfg(4, arm))


def test_run_arm_rejects_other_settings(ex, specs, tok):
    for cfg in (_cfg(arm="c6"), ch.ExecConfig(n=2, arm="c3soft", shuffle=True), ch.ExecConfig(n=2, arm="c3soft",
                                                                                           writer_prompt="phrase")):
        with pytest.raises(ValueError):
            ex.run_arm(ROWS, rc.Arm(), cfg)
    with pytest.raises(ValueError, match="3-hop"):
        ex.run_arm(ROWS + TWO_HOP, rc.Arm(), _cfg())
    with pytest.raises(ValueError, match="unique"):
        ex.run_arm(ROWS + ROWS[:1], rc.Arm(), _cfg())
    routed = rc.ReciprocalExecutor(specs, tok, ch.name_vocab(tok, ENTITIES), router=object())
    with pytest.raises(ValueError, match="oracle"):
        routed.run_arm(ROWS, rc.Arm(), _cfg())


# ---------------------------------------------------------------- hidden


def test_hidden_handoff_1_leaves_the_hop1_phrase_in_the_writer_prompt(ex, tok):
    recs = ex.run_arm(ROWS, rc.Arm("hidden", "soft"), _cfg())          # return-only
    hop1, hop2 = ex.writes
    for r, rec, (k1, s1), (k2, s2) in zip(ROWS, recs, hop1, hop2):
        noun = t4.RELATIONS[r["relations"][1]][2]
        q = r["question"]
        assert (k1, k2) == (r["owners"][0], r["owners"][1])
        assert s1 == ch._ids(tok, q[:r["spans"][0][1]])                # A still writes X; it is not sent
        want = ch.insert(q[:ch.phrase_starts(r)[1]], _phrase(r), f"'s {noun}")
        assert _phrase(r) in want and want.endswith(f"{_phrase(r)}'s {noun}")
        assert s2 == ch._ids(tok, want) and all(isinstance(x, int) for x in s2)
        assert rec["recip"]["msg_ok"][0] is None and rec["recip"]["modes"] == ["hidden", "soft"]
        assert len(rec["names"]) == 2                                  # both writers ran and are recorded
    # handoff 2 is soft: A reads Y's distributions where the hop-2 phrase stood
    for r, (k, seq) in zip(ROWS, ex.answers[0]):
        pre = r["question"][:ch.phrase_starts(r)[1]].removesuffix(" ")
        assert k == r["owners"][2] and seq[:len(ch._ids(tok, pre))] == ch._ids(tok, pre)


def test_hidden_handoff_2_leaves_the_hop2_phrase_in_the_reader_input(ex, tok):
    recs = ex.run_arm(ROWS, rc.Arm("text", "hidden"), _cfg())
    for r, rec, (_, seq) in zip(ROWS, recs, ex.answers[0]):
        noun = t4.RELATIONS[r["relations"][1]][2]
        form1 = ch.form_text(r, 1, rec["names"][0])                     # A's own X as text, the hop-2 phrase kept
        assert f"the {noun} of" in form1.lower()
        assert seq == ch._ids(tok, form1 + "\nAnswer:")
        assert rec["recip"]["msg_ok"][1] is None
    ex.answers.clear()
    recs = ex.run_arm(ROWS, rc.Arm("soft", "hidden"), _cfg())           # forward-only: X spliced in A's embeddings
    soft = ex.run_arm(ROWS, rc.Arm("argmax", "hidden"), _cfg())
    for r, rec, (_, seq), (_, seq_argmax) in zip(ROWS, recs, ex.answers[0], ex.answers[1]):
        q = r["question"]
        pre, tail = ch._ids(tok, q[:r["spans"][0][0]].removesuffix(" ")), ch._ids(tok, q[r["spans"][0][1]:] + "\nAnswer:")
        mid = seq[len(pre):len(seq) - len(tail)]
        assert seq[:len(pre)] == pre and seq[len(seq) - len(tail):] == tail
        assert all(isinstance(x, torch.Tensor) for x in mid) and len(mid) == rec["hop_scores"][0]["n_tokens"]
        assert seq_argmax == ch._ids(tok, ch.form_text(r, 1, rec["names"][0]) + "\nAnswer:")   # splice-consistent
    assert [r["names"] for r in soft] == [r["names"] for r in recs]


def test_none_reads_the_original_question(ex, tok):
    ex.run_arm(ROWS, rc.Arm("hidden", "hidden"), _cfg())
    for r, (k, seq) in zip(ROWS, ex.answers[0]):
        assert k == r["owners"][0] and seq == ch._ids(tok, r["question"] + "\nAnswer:")


def test_mixed_arms_take_each_handoff_in_its_own_form(ex, tok):
    st = ex.run_arm(ROWS, rc.Arm("soft", "text"), _cfg())
    w_st, a_st = ex.writes[1], ex.answers[0]
    ex.writes.clear()
    ex.answers.clear()
    ss = ex.run_arm(ROWS, rc.Arm("soft", "soft"), _cfg())
    for (_, x), (_, y) in zip(w_st, ex.writes[1]):                      # handoff 1 soft in both: B's prompt is equal
        assert len(x) == len(y) and all(torch.equal(p, q) if isinstance(p, torch.Tensor) else p == q
                                        for p, q in zip(x, y))
    assert [r["names"] for r in st] == [r["names"] for r in ss]
    for r, rec, (_, seq) in zip(ROWS, st, a_st):                        # handoff 2 text: Y's name re-tokenised
        assert seq == ch._ids(tok, ch.form_text(r, 2, rec["names"][1]) + "\nAnswer:")
    ex.writes.clear()
    ts = ex.run_arm(ROWS, rc.Arm("text", "soft"), _cfg())
    for r, rec, (_, seq) in zip(ROWS, ts, ex.writes[1]):                # handoff 1 text: X's name re-tokenised
        assert seq == ch._ids(tok, ch.writer_text(r, 2, rec["names"][0], "prefix"))


# ---------------------------------------------------------------- shuffles


def _groups(rows, batch):
    """Chunk index and owner order of every row (the reader call it is deranged in)."""
    return {r["id"]: (i // max(2, batch), rc.owner_order(r)) for i, r in enumerate(rows)}


@pytest.mark.parametrize("batch", [8, 64])
@pytest.mark.parametrize("which", [(1,), (2,), (1, 2)])
def test_shuffles_are_derangements_within_the_owner_order(ex, which, batch):
    rows = _rows(24, "s")
    grp = _groups(rows, batch)
    by_seed = []
    for seed in (0, 1, 2):
        recs = ex.run_arm(rows, rc.Arm(shuffle=which, seed=seed), _cfg(batch))
        for h in (1, 2):
            donors = {r["id"]: r["recip"]["donors"][h - 1] for r in recs}
            if h not in which:
                assert set(donors.values()) == {None}
                assert all(r["recip"]["shuffled"][h - 1] is None for r in recs)
                continue
            assert all(r["recip"]["shuffled"][h - 1] is True for r in recs)      # every group has >= 2 rows here
            for rid, d in donors.items():
                assert d is not None and d != rid and grp[d] == grp[rid]         # another row, same call and order
            assert sorted(donors.values()) == sorted(donors)                     # a permutation: each donates once
        by_seed.append([tuple(r["recip"]["donors"]) for r in recs])
        again = ex.run_arm(rows, rc.Arm(shuffle=which, seed=seed), _cfg(batch))
        assert again == recs                                                     # seeded
        if which == (1, 2):   # the handoff-2 donor's Y does not derive from the row's own X (groups of >= 3)
            d1 = {r["id"]: r["recip"]["donors"][0] for r in recs}
            size = {g: sum(x == g for x in grp.values()) for g in set(grp.values())}
            for r in recs:
                back = d1[r["recip"]["donors"][1]] == r["id"]
                assert r["recip"]["own_source"] is back
                assert back is (size[grp[r["id"]]] == 2)             # two rows can only swap back
            assert {n == 2 for n in size.values()} == ({True, False} if batch == 8 else {False})
        else:
            assert all(r["recip"]["own_source"] is None for r in recs)
    assert len({tuple(x) for x in by_seed}) == 3                                 # the seeds differ


def test_shuffled_message_is_the_donors(ex, tok):
    rows = _rows(12, "m")
    base = {r["id"]: r for r in ex.run_arm(rows, rc.Arm("text", "text"), _cfg())}
    ex.writes.clear()
    ex.answers.clear()
    one = ex.run_arm(rows, rc.Arm("text", "text", shuffle=(1,), seed=0), _cfg())
    for r, rec, (_, seq) in zip(rows, one, ex.writes[1]):       # B reads the donor's X
        donor = base[rec["recip"]["donors"][0]]
        assert seq == ch._ids(tok, ch.writer_text(r, 2, donor["names"][0], "prefix"))
        assert rec["names"][0] == base[r["id"]]["names"][0]     # the row's own writer is what is recorded
        assert rec["recip"]["msg_ok"][0] == ch.exact_match(donor["names"][0], r["bridges"][0])
    ex.answers.clear()
    two = ex.run_arm(rows, rc.Arm("text", "text", shuffle=(2,), seed=0), _cfg())
    for r, rec, (_, seq) in zip(rows, two, ex.answers[0]):      # A reads the donor's Y; the chain before it is its own
        donor = base[rec["recip"]["donors"][1]]
        assert rec["names"] == base[r["id"]]["names"]
        assert seq == ch._ids(tok, ch.form_text(r, 2, donor["names"][1]) + "\nAnswer:")
    # soft: the donor's distributions, position for position
    ex.answers.clear()
    ex.run_arm(rows, rc.Arm("soft", "soft"), _cfg())
    own = {r["id"]: seq for r, (_, seq) in zip(rows, ex.answers[0])}
    ex.answers.clear()
    soft2 = ex.run_arm(rows, rc.Arm(shuffle=(2,), seed=1), _cfg())
    for r, rec, (_, seq) in zip(rows, soft2, ex.answers[0]):
        got = [x for x in seq if isinstance(x, torch.Tensor)]
        want = [x for x in own[rec["recip"]["donors"][1]] if isinstance(x, torch.Tensor)]
        assert len(got) == len(want) and all(torch.equal(a, b) for a, b in zip(got, want))


def test_small_groups(ex):
    rows = _rows(3, "g")                                         # orders 010, 010, 101: a group of two and of one
    recs = ex.run_arm(rows, rc.Arm(shuffle=(1, 2), seed=0), _cfg())
    assert [r["recip"]["shuffled"] for r in recs] == [[True, True], [True, True], [False, False]]
    assert [r["recip"]["donors"][0] for r in recs] == ["g01", "g00", None]
    assert [r["recip"]["own_source"] for r in recs] == [True, True, True]     # two rows: the swap comes back
    assert recs[2]["shuffled"] == [False, False]


def test_derange():
    rng = random.Random(0)
    for n in range(2, 9):
        p, ok = rc.derange(n, rng)
        assert ok and sorted(p) == list(range(n)) and all(a != b for a, b in enumerate(p))
    for n in range(3, 9):
        for _ in range(20):
            p1, _ = rc.derange(n, rng)
            avoid = [p1.index(a) for a in range(n)]              # the row that was handed a's message
            p2, ok = rc.derange(n, rng, avoid)
            assert ok and all(p2[a] != a and p2[a] != avoid[a] for a in range(n))
            assert all(p1[p2[a]] != a for a in range(n))
    p, ok = rc.derange(2, rng, [1, 0])
    assert p == [1, 0] and not ok
    with pytest.raises(ValueError):
        rc.derange(1, rng)


def test_mismatches():
    a = [{"id": "x", "pred": " A", "correct": 1}, {"id": "y", "pred": "B", "correct": 0}]
    b = [{"id": "y", "pred": "B", "correct": 0}, {"id": "x", "pred": "A", "correct": 1}]
    assert rc.mismatches(a, b) == ["x"] and rc.mismatches(a, b, strip=True) == []
    assert rc.mismatches(a, [{**b[0], "correct": 1}, b[1]], strip=True) == ["y"]
    with pytest.raises(ValueError):
        rc.mismatches(a, b[:1])
    with pytest.raises(ValueError):
        rc.mismatches(a, [b[0], {**b[1], "id": "z"}])


# ---------------------------------------------------------------- the runner, end to end on tiny models


@pytest.fixture(scope="module")
def run():
    return _mod("t4recip_run", "scripts/dl385/_tier4_reciprocal.py")


@pytest.fixture(scope="module")
def an():
    return _mod("t4recip_an", "scripts/analysis/tier4_reciprocal.py")


def test_plan_units(run):
    pre = run.plan_units(2, "pre", ["n2_joint_val"], [0, 1, 2], 1.5)
    assert [u.stem for u in pre[:5]] == ["c6-oracle-n2", "c3argmax-oracle-n2", "c3soft-t1.5-oracle-n2",
                                         "c6o-oracle-n2", "c2-oracle-n2"]
    assert [u.phase for u in pre] == [1] * 10 + [2] * 3
    assert [u.stem for u in pre[10:]] == ["recip-alone-b-oracle-n2", "recip-forward-only-oracle-n2",
                                          "recip-return-only-oracle-n2"]
    main = run.plan_units(2, "main", ["n2_joint_test3"], [0, 1, 2], 2.0)
    assert len(main) == 5 + 19 and len({u.stem for u in main}) == 24
    assert main[2].stem == "c3soft-t2-oracle-n2" and main[-1].stem == "recip-shuffle-both-s2-oracle-n2"
    assert run.ref_stems(2, 1.5) == {"soft-soft": "c3soft-t1.5-oracle-n2", "argmax-argmax": "c3argmax-oracle-n2",
                                     "text-text": "c6-oracle-n2", "oracle": "c6o-oracle-n2", "none": "c2-oracle-n2"}


def test_print_needs_no_gpu_and_lists_missing(run, capsys, tmp_path):
    args = ["--data", str(tmp_path), "--specs", str(tmp_path / "s{k}"), "--T", "1.5", "--out", str(tmp_path / "o"),
            "--frozen", "none"]
    assert run.main([*args, "--print"]) == 0
    out = capsys.readouterr().out
    assert "MISSING" in out and "device=cuda:0" in out and "24 units" in out and "set=retrained" in out
    assert run.main(args) == 3
    assert run.main([*args, "--mode", "pre", "--set", "original", "--print"]) == 0
    assert "13 units" in capsys.readouterr().out


def _world(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    (data / "n2_joint_test3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    (data / "n2_joint_val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in TWO_HOP + _rows(9, "v")))
    (data / "entities.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ENTITIES))
    for k in (0, 1):
        (tmp_path / f"s{k}").mkdir()
    return data


def test_runner_and_analysis_end_to_end(run, an, tok, specs, tmp_path, monkeypatch, capsys):
    from callosum.train import trainees
    data = _world(tmp_path)
    monkeypatch.setattr(run, "_load", lambda path, device, dtype: specs[int(path[-1])])
    monkeypatch.setattr(trainees, "load_tokenizer", lambda name: tok)
    out = tmp_path / "o"
    base = ["--data", str(data), "--specs", str(tmp_path / "s{k}"), "--T", "1.5", "--out", str(out), "--device",
            "cpu", "--batch", "4"]
    assert run.load_rows(data / "n2_joint_val.jsonl") == _rows(9, "v")             # the 2-hop rows are dropped
    for name in ("retrained", "original"):
        assert run.main([*base, "--set", name, "--mode", "pre", "--frozen", "none"]) == 0
    text = capsys.readouterr().out
    assert "integrity n2_joint_val: soft-soft = c3soft-t1.5-oracle-n2 [in-job]: 9/9 rows equal" in text
    preds = out / "retrained" / "preds"
    assert len(list(preds.glob("*-n2_joint_val.jsonl"))) == 13
    # resume: nothing to do the second time
    assert run.main([*base, "--mode", "pre", "--frozen", "none"]) == 0
    assert "0 of 13 units to run" in capsys.readouterr().out
    # the time budget stops before the first unit
    assert run.main([*base, "--mode", "main", "--frozen", "none", "--max-min", "-1"]) == 5
    # main, with frozen preds = this world's reference arms (written by a first pass), then a corrupted copy
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    plain = ch.Executor(specs, tok, ch.name_vocab(tok, ENTITIES))
    for arm in ("c6", "c3argmax", "c3soft", "c6o", "c2"):
        recs = plain.run(ROWS, ch.ExecConfig(n=2, arm=arm, temp=T if arm == "c3soft" else 1.0, batch=4))
        stem = ch.preds_tag(arm, 2, "oracle", T if arm == "c3soft" else None)
        (frozen / f"{stem}-n2_joint_test3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    bad = tmp_path / "frozen_bad"
    bad.mkdir()
    for p in frozen.iterdir():
        recs = [json.loads(x) for x in p.read_text().splitlines()]
        if p.name.startswith("c6-"):
            recs[3]["pred"] = " somebody else"
        (bad / p.name).write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert run.main([*base, "--mode", "main", "--frozen", str(bad)]) == 7          # fails before any other arm runs
    err = capsys.readouterr()
    assert "INTEGRITY UNIT FAILED" in err.err and "MISMATCH ['t03']" in err.out
    assert not (preds / "recip-soft-text-oracle-n2-n2_joint_test3.jsonl").exists()
    assert run.main([*base, "--mode", "main", "--frozen", str(bad), "--integrity", "warn", "--limit", "5",
                     "--out", str(tmp_path / "o2")]) == 0
    for name in ("retrained", "original"):
        assert run.main([*base, "--set", name, "--mode", "main", "--frozen", str(frozen)]) == 0
    text = capsys.readouterr().out
    assert "text-text = c6-oracle-n2 [frozen]: 11/11 rows equal" in text
    assert len(list(preds.glob("*-n2_joint_test3.jsonl"))) == 24
    summary = json.loads((out / "retrained" / "recip_main_n2.json").read_text())
    assert summary["integrity"]["n2_joint_test3"]["ok"] and len(summary["integrity"]["n2_joint_test3"]["checks"]) == 10

    # -- the analysis on those preds. Random models know nothing: P-a fails, the experiment is void (exit 4).
    pre_json, main_json = tmp_path / "pre.json", tmp_path / "main.json"
    assert an.main(["pre", "--dir", str(out), "--json", str(pre_json)]) == 4
    pre = json.loads(pre_json.read_text())
    assert pre["ok"] is False and pre["sets"]["retrained"]["n"] == 9 and pre["sets"]["retrained"]["integrity"]["ok"]
    assert set(pre["sets"]["retrained"]["n_by_order"]) == {"010", "101"}
    assert an.main(["check-pre", "--json", str(pre_json)]) == 4
    assert an.main(["check-pre", "--json", str(tmp_path / "nope.json")]) == 3
    per_item = tmp_path / "per_item"
    for name in ("retrained", "original"):
        (per_item / name).mkdir(parents=True)
        with gzip.open(per_item / name / "rc_oracle_n2.jsonl.gz", "wt") as fh:
            for arm in ("c6", "c3argmax", "c3soft"):
                stem = ch.preds_tag(arm, 2, "oracle", T if arm == "c3soft" else None)
                for r in (json.loads(x) for x in (frozen / f"{stem}-n2_joint_test3.jsonl").read_text().splitlines()):
                    fh.write(json.dumps({"id": r["id"], "arm": arm, "T": T if arm == "c3soft" else None,
                                         "pred": (r["pred"] or "").strip(), "correct": r["correct"],
                                         "split": "n2_joint_test3", "router": "oracle"}) + "\n")
            fh.write(json.dumps({"id": "other", "arm": "c6", "pred": "x", "correct": 0, "split": "n2_confab"}) + "\n")
    args = ["main", "--dir", str(out), "--pre-json", str(pre_json), "--per-item", str(per_item), "--n-boot", "50",
            "--json", str(main_json)]
    assert an.main(args) == 0
    rep = json.loads(main_json.read_text())
    assert rep["void"] is True and set(rep["sets"]) == {"retrained", "original"}
    st = rep["sets"]["retrained"]
    assert st["integrity"]["ok"] and len(st["integrity"]["checks"]) == 8 and st["T"] == 1.5
    assert set(st["stats"]) == {"all", "010", "101"} and st["stats"]["all"]["n"] == 11
    assert st["stats"]["010"]["n"] + st["stats"]["101"]["n"] == 11
    assert set(rep["headline"]["as_predicted"]) == {"H-R1", "H-R2", "H-R3", "H-R4", "H-R5"}
    assert 0 < st["descriptives"]["shuffle-both-s0"]["shuffled_frac"] <= 1.0     # chunks of 4: some lone rows
    # a frozen export that disagrees: the analysis refuses, writes nothing
    main_json.unlink()
    with gzip.open(per_item / "retrained" / "rc_oracle_n2.jsonl.gz", "rt") as fh:
        rows = [json.loads(x) for x in fh]
    rows[2]["pred"] = "somebody else"
    with gzip.open(per_item / "retrained" / "rc_oracle_n2.jsonl.gz", "wt") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
    assert an.main(args) == 7 and not main_json.exists()
    assert "INTEGRITY UNIT FAILED" in capsys.readouterr().err
    # a missing arm file: exit 3
    (preds / "recip-text-soft-oracle-n2-n2_joint_test3.jsonl").unlink()
    assert an.main(args) == 3


# ---------------------------------------------------------------- the analysis on synthetic rows


def _recs(flags, orders=None, subjects=None):
    orders = orders or ["010" if i % 2 == 0 else "101" for i in range(len(flags))]
    return [{"id": f"row{i:04d}", "keys": [subjects[i] if subjects else f"S{i}"], "pred": "A" if f else "B",
             "correct": int(f), "owners": [int(c) for c in o], "name_ok": [True, True],
             "recip": {"T": 1.5, "shuffled": [None, None], "msg_ok": [True, True], "own_source": None}}
            for i, (f, o) in enumerate(zip(flags, orders))]


def _rate(n, k):
    """n flags, the first k of each owner order set (so both orders have the same accuracy)."""
    return [1 if i // 2 < k // 2 else 0 for i in range(n)]


def _val(oracle=95, none=2, alone_b=2, fwd=6, ret=6, n=100):
    return {"oracle": _recs(_rate(n, oracle)), "none": _recs(_rate(n, none)), "alone-b": _recs(_rate(n, alone_b)),
            "forward-only": _recs(_rate(n, fwd)), "return-only": _recs(_rate(n, ret))}


def test_preconditions_thresholds(an):
    ok = an.preconditions(_val())
    assert ok["ok"] and ok["P-a"] and ok["P-b"] and ok["P-c"] and ok["n"] == 100
    assert ok["n_by_order"] == {"010": 50, "101": 50} and ok["accuracy"]["oracle"] == 0.94
    assert an.preconditions(_val(oracle=90))["P-a"] and not an.preconditions(_val(oracle=88))["P-a"]
    assert an.preconditions(_val(fwd=10))["P-c"] and not an.preconditions(_val(fwd=12))["P-c"]
    assert not an.preconditions(_val(ret=12))["ok"]
    assert not an.preconditions(_val(none=6))["P-b"]
    # each specialist alone is read per domain: d0 = `none` on the 010 rows + `alone-b` on the 101 rows
    v = _val(none=0, alone_b=0)
    for r in v["none"]:
        if r["owners"] == [0, 1, 0] and int(r["id"][3:]) < 12:
            r["correct"] = 1                                      # d0 alone answers 6 of its 50 hop-1/3 rows
    p = an.preconditions(v)
    assert p["alone_by_domain"] == {"d0": 0.06, "d1": 0.0} and p["accuracy"]["none"] == 0.06 and not p["P-b"]
    v = _val(none=0, alone_b=0)
    for r in v["alone-b"]:
        if r["owners"] == [0, 1, 0] and int(r["id"][3:]) < 12:
            r["correct"] = 1                                      # d1 alone, as the hop-2 owner
    p = an.preconditions(v)
    assert p["alone_by_domain"] == {"d0": 0.0, "d1": 0.06} and p["checks"]["P-b none <= 0.05"] and not p["P-b"]


def _arms(an, n=200, **acc):
    base = {"soft-soft": 190, "argmax-argmax": 190, "text-text": 194, "oracle": 196, "none": 2, "alone-b": 2,
            "forward-only": 8, "return-only": 8, "soft-text": 192, "text-soft": 186}
    base |= {f"{sh}-s{s}": 4 for sh in an.SHUFFLES for s in an.SEEDS}
    base |= {k.replace("_", "-"): v for k, v in acc.items()}
    return {tag: _recs(_rate(n, k)) for tag, k in base.items()}


def test_verdicts_as_predicted(an):
    stats = an.split_stats(_arms(an), n_boot=200)
    assert set(stats) == {"all", "010", "101"} and stats["all"]["n"] == 200 and stats["010"]["n"] == 100
    assert stats["all"]["acc"]["soft-soft"] == 0.95 and stats["all"]["acc"]["shuffle-1 (mean of seeds)"] == 0.02
    v = an.verdicts(stats)
    assert v["H-R1"]["holds"] and v["H-R2"]["holds"] and v["H-R4"]["holds"] and v["H-R5"]["holds"]
    assert not v["H-R3"]["holds"]                       # loss-2 0.04 against loss-1 0.01
    assert v["H-R3"]["loss-1"]["point"] == 0.01 and v["H-R3"]["loss-2"]["point"] == 0.04
    assert v["H-R3"]["loss-2 - loss-1"]["point"] == 0.03
    assert v["as_predicted"] == dict.fromkeys(an.PREDICTION, True)
    assert set(v["H-R4"]["per_order"]) == {"010", "101"}


def test_h_r1_and_h_r4_thresholds(an):
    v = an.verdicts(an.split_stats(_arms(an, soft_soft=186, oracle=196), n_boot=20))     # exactly oracle - 0.05
    assert v["H-R1"]["holds"] and v["H-R4"]["holds"]
    v = an.verdicts(an.split_stats(_arms(an, soft_soft=184, oracle=196), n_boot=20))
    assert not v["H-R1"]["holds"] and not v["H-R4"]["holds"]
    # pooled holds, one order fails: H-R4 fails alone
    arms = _arms(an)
    for r in arms["soft-soft"]:
        r["correct"] = int(r["owners"] == [0, 1, 0] or int(r["id"][3:]) < 180)           # 101 rows: 0.90
    v = an.verdicts(an.split_stats(arms, n_boot=20))
    assert v["H-R1"]["holds"] and not v["H-R4"]["holds"]
    assert v["H-R4"]["per_order"]["010"]["holds"] and not v["H-R4"]["per_order"]["101"]["holds"]


def test_h_r2_needs_both_handoffs_off_zero(an):
    arms = _arms(an) | {f"shuffle-2-s{s}": _recs(_rate(200, 190)) for s in (0, 1, 2)}    # shuffling Y changes nothing
    v = an.verdicts(an.split_stats(arms, n_boot=100))
    assert not v["H-R2"]["holds"] and v["H-R2"]["per_handoff"] == {"shuffle-1": True, "shuffle-2": False}
    assert v["H-R2"]["diff"]["shuffle-2"] == {"point": 0.0, "ci": [0.0, 0.0]}
    assert v["H-R2"]["per_seed"]["shuffle-1"]["s0"]["point"] == 0.93


def test_h_r3_and_h_r5_are_two_sided_within_002(an):
    v = an.verdicts(an.split_stats(_arms(an, soft_text=192, text_soft=188), n_boot=20))  # 0.02 apart: holds
    assert v["H-R3"]["holds"]
    v = an.verdicts(an.split_stats(_arms(an, soft_text=186, text_soft=192), n_boot=20))  # the return costs LESS
    assert not v["H-R3"]["holds"] and v["H-R3"]["one_sided_return_costs_at_most_0.02_more"]
    v = an.verdicts(an.split_stats(_arms(an, argmax_argmax=194), n_boot=20))
    assert v["H-R5"]["holds"] and v["H-R5"]["decisive"] is False
    assert not an.verdicts(an.split_stats(_arms(an, argmax_argmax=196), n_boot=20))["H-R5"]["holds"]


def test_boot_is_paired_and_clustered(an):
    flags = [1, 1, 0, 0, 1, 0, 1, 1]
    keys = [[f"S{i // 2}"] for i in range(8)]                    # two rows per subject
    out = an.boot({"a": flags, "b": flags, "c": [1 - f for f in flags]}, keys,
                  {"a - b": [(1, "a"), (-1, "b")], "a + c": [(1, "a"), (1, "c")]}, n_boot=200)
    assert out["acc"] == {"a": 0.625, "b": 0.625, "c": 0.375}
    assert out["diff"]["a - b"] == {"point": 0.0, "ci": [0.0, 0.0]}                  # the same draws on both sides
    assert out["diff"]["a + c"] == {"point": 1.0, "ci": [1.0, 1.0]}
    assert out["ci"]["a"][0] < 0.625 < out["ci"]["a"][1]
    whole = an.boot({"a": [1, 1, 0, 0]}, [["S0"], ["S0"], ["S1"], ["S1"]], {}, n_boot=200)
    assert whole["ci"]["a"] == [0.0, 1.0]                        # clusters move together


def test_split_stats_needs_aligned_rows(an):
    arms = _arms(an, n=20)
    arms["oracle"] = arms["oracle"][::-1]
    with pytest.raises(ValueError):
        an.split_stats(arms, n_boot=5)


def test_integrity_raises(an):
    arms = {t: _recs([1, 0, 1]) for t in an.IDENTITIES}
    refs = {t: _recs([1, 0, 1]) for t in an.IDENTITIES}
    assert an.integrity(arms, refs, None)["ok"] and len(an.integrity(arms, refs, None)["checks"]) == 5
    frozen = {t: [{**r, "pred": f" {r['pred']} "} for r in _recs([1, 0, 1])] for t in an.FROZEN_ARMS}
    assert len(an.integrity(arms, refs, frozen)["checks"]) == 8          # the export's preds are stripped
    refs["text-text"][1]["pred"] = "C"
    with pytest.raises(an.IntegrityError, match="text-text = c6"):
        an.integrity(arms, refs, None)
    refs = {t: _recs([1, 0, 1]) for t in an.IDENTITIES}
    with pytest.raises(an.IntegrityError, match="different rows"):
        an.integrity(arms, refs, {t: _recs([1, 0]) for t in an.FROZEN_ARMS})
    with pytest.raises(an.IntegrityError):
        an.integrity(arms, refs, {"soft-soft": _recs([1, 0, 1])})        # an arm with no frozen rows
