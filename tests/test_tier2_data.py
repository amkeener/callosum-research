"""Tier 2 generator invariants (character-proxy token counts; the committed data uses the Qwen3 tokenizer)."""
from __future__ import annotations

import json
from collections import Counter
import re

import pytest
import yaml

from callosum.data import tier2 as t2


@pytest.fixture(scope="module")
def small_cfg() -> t2.Tier2Config:
    d = yaml.safe_load(open("configs/data/tier2.yaml"))
    d["entities"] = {"a_person": 300, "b_org": 120, "b_city": 90, "b_person": 90}
    d["sizes"] = {k: 150 for k in d["sizes"]}
    return t2.Tier2Config.from_dict(d)


@pytest.fixture(scope="module")
def gen(small_cfg):
    return t2.generate(small_cfg, t2.proxy_tokens)


def test_config_is_valid():
    t2.Tier2Config.from_yaml("configs/data/tier2.yaml")


def test_config_rejects_bad_heldout(small_cfg):
    d = {**small_cfg.__dict__, "joint_heldout_relations": {"a": ["bank"], "b": ["mayor", "port"]}}
    with pytest.raises(t2.ConfigError):
        t2.Tier2Config.from_dict(d)  # no joint-train B relation left for cities


def test_deterministic(small_cfg, gen):
    files, _ = gen
    again, _ = t2.generate(small_cfg, t2.proxy_tokens)
    assert t2._dump(files["joint_train"]) == t2._dump(again["joint_train"])
    assert list(files) == t2.FILE_ORDER


def test_corpora_disjoint(gen):
    _, w = gen
    a_names = {p.name for p in w.a_people}
    b_names = set(w.b_kind)
    assert not a_names & b_names
    assert {s for s, _ in w.a_facts} <= a_names and set(w.a_facts.values()) <= b_names
    assert {s for s, _ in w.b_facts} <= b_names and set(w.b_facts.values()) <= b_names
    assert all(1 <= x.tokens <= 4 for xs in w.b.values() for x in xs)


def test_joint_chains_cross_corpora(gen):
    files, w = gen
    for split in ("joint_train", "joint_id_test", "joint_val_key", "joint_ood_key", "joint_ood_template"):
        for r in files[split]:
            ar, br = r.relations
            assert w.a_facts[(r.subject, ar)] == r.bridge
            assert w.b_facts[(r.bridge, br)] == r.answer
    for r in files["joint_ood_hop3"]:
        ar, br, br2 = r.relations
        assert w.b_facts[(w.b_facts[(r.bridge, br)], br2)] == r.answer


def test_people_splits_respected(gen):
    files, w = gen
    assert {w.split_of[r.subject] for r in files["joint_train"]} == {"train"}
    assert {w.split_of[r.subject] for r in files["joint_id_test"]} == {"train"}
    assert {w.split_of[r.subject] for r in files["joint_val_key"]} == {"val"}
    assert {w.split_of[r.subject] for r in files["joint_ood_key"]} == {"heldout"}
    assert {w.split_of[r.subject] for r in files["a_train_seen"]} == {"train"}
    # A memorises every person, held-out and val included
    assert {r.subject for r in files["a_train"]} == {p.name for p in w.a_people}


def test_heldout_relations_and_chains(small_cfg, gen):
    files, _ = gen
    ha = set(small_cfg.joint_heldout_relations["a"])
    hb = set(small_cfg.joint_heldout_relations["b"])
    train = {(r.subject, *r.relations) for r in files["joint_train"]}
    assert not any(a in ha or b in hb for _, a, b in train)
    assert all(r.relations[0] in ha or r.relations[1] in hb for r in files["joint_ood_template"])
    assert not {(r.subject, *r.relations) for r in files["joint_id_test"]} & train


def test_no_answer_leak_and_spans(gen):
    files, _ = gen
    for name, rows in files.items():
        for r in rows:
            assert not re.search(rf"\b{re.escape(r.answer)}\b", r.question), (name, r.id)
            if r.span is not None:
                ph = r.question[r.span[0]:r.span[1]]
                assert ph.startswith(r.subject) and "'s " in ph, (name, r.id)
            if r.literal is not None:
                s, e = r.span
                assert r.literal == r.question[:s] + r.bridge + r.question[e:] or r.literal.lower() == (
                    r.question[:s] + r.bridge + r.question[e:]).lower()


def test_heldout_phrasings_and_inline(gen):
    files, _ = gen
    assert {r.phrasing_id for r in files["a_train"]} == {0, 1, 2}
    assert {r.phrasing_id for r in files["a_id_test"]} == {3}
    assert {r.phrasing_id for r in files["b_id_test"]} == {3}
    for r in files["a_inline_train"] + files["a_inline_test"]:
        assert r.inline and r.sep == " " and r.span[1] == len(r.question)
    assert all(r.question.startswith(t2.INLINE_TEST_CONTEXT) for r in files["a_inline_test"])


def test_confab_owners(gen):
    files, w = gen
    rows = files["confab_test"]
    assert {r.owner for r in rows} == {"a", "b"}
    for r in rows:
        assert (r.subject in w.split_of) == (r.owner == "a")


def test_cli_writes_manifest(tmp_path):
    rc = t2.main(["--config", "configs/data/tier2.yaml", "--out", str(tmp_path), "--proxy-lengths"])
    assert rc == 0
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["token_counter"] == "proxy" and set(m["files"]) == set(t2.FILE_ORDER) | {"entities", "facts"} | set(t2.CONFIRM_FILES) | {
        "entities_fresh", "facts_fresh"} | set(t2.B3_FILES)
    assert m["answer_prior"] < 0.05


def test_distractor_rows(small_cfg, gen):
    """H3 distractor splits: B's own fact asked past an irrelevant A-hop phrase; the span is the phrase, the
    literal swaps in its A-hop object, the answer is B's; matched = the object has the answer's type; train rows
    use train people, test rows held-out people; joint-train A relations only."""
    files, w = gen
    ha = set(small_cfg.joint_heldout_relations["a"])
    for split in ("dis_train", "dis_test_matched", "dis_test_mismatched"):
        rows = files[split]
        assert len(rows) == small_cfg.sizes[split]
        for r in rows:
            ar, br = r.relations
            assert r.question[r.span[0]:r.span[1]] == t2.a_phrase(r.subject, ar) and ar not in ha
            assert r.bridge == w.a_facts[(r.subject, ar)]
            assert r.literal == r.question[:r.span[0]] + r.bridge + r.question[r.span[1]:]
            assert r.answer in {o for (s, rel), o in w.b_facts.items() if rel == br} and r.answer != r.bridge
            assert r.owner == ("matched" if t2.A_RELATIONS[ar] == t2.B_RELATIONS[br][1] else "mismatched")
            assert w.split_of[r.subject] == ("train" if split == "dis_train" else "heldout")
    assert {r.owner for r in files["dis_test_matched"]} == {"matched"}
    assert {r.owner for r in files["dis_test_mismatched"]} == {"mismatched"}
    tr = files["dis_train"]
    assert abs(sum(r.owner == "matched" for r in tr) - len(tr) / 2) <= 1


def test_distractors_leave_other_files_unchanged(small_cfg, gen):
    """The distractor rows draw from their own RNG stream: every earlier file is what it was without them."""
    files, _ = gen
    d = {**small_cfg.__dict__}
    d["sizes"] = {**small_cfg.sizes, "dis_train": 7, "dis_test_matched": 3, "dis_test_mismatched": 5}
    other, _ = t2.generate(t2.Tier2Config.from_dict(d), t2.proxy_tokens)
    for f in t2.FILE_ORDER:
        if not f.startswith("dis_"):
            assert t2._dump(files[f]) == t2._dump(other[f]), f


def test_confirmation_set(small_cfg, gen):
    """Confirmation set (2026-10-29): fresh and unknown people and unknown B entities avoid every world name; fresh
    people's chains run through their own A-facts into B's facts; unknown rows answer "unknown"; the world files are
    the same with or without the confirm block."""
    files, w = gen
    d = {**small_cfg.__dict__, "confirm": {**small_cfg.confirm, "fresh_people": 40, "unknown_people": 30,
                                           "sizes": {k: 60 for k in t2.CONFIRM_SIZES}}}
    cfg = t2.Tier2Config.from_dict(d)
    cf, ex = t2.generate_confirm(cfg, w, t2.proxy_tokens)
    assert list(cf) == t2.CONFIRM_FILES
    old = {p.name for p in w.a_people} | {x.name for xs in w.b.values() for x in xs}
    split = {e["name"]: e["split"] for e in ex["entities_fresh"]}
    assert not old & set(split) and len(split) == len(ex["entities_fresh"])
    facts = {(f["subject"], f["relation"]): f["object"] for f in ex["facts_fresh"]}
    for r in cf["joint_fresh_key"] + [r for r in cf["confab_fresh"] if r.owner == "known"]:
        ar, br = r.relations
        assert split[r.subject] == "fresh" and r.bridge == facts[(r.subject, ar)]
        assert r.answer == w.b_facts[(r.bridge, br)] and r.question[r.span[0]:r.span[1]] == t2.a_phrase(r.subject, ar)
    unk = [r for r in cf["confab_fresh"] if r.owner == "unknown"]
    assert len(unk) == 30 and all(split[r.subject] == "unknown" and r.answer == t2.UNKNOWN for r in unk)
    assert {split[r.subject] for r in cf["b_unknown_train"]} == {"unknown_b_train"}
    assert {split[r.subject] for r in cf["b_unknown_test"]} == {"unknown_b_test"}
    assert {r.answer for r in cf["b_unknown_train"] + cf["b_unknown_test"]} == {t2.UNKNOWN}
    assert {r.phrasing_id for r in cf["b_unknown_test"]} == {t2.N_TRAIN_PHRASINGS}
    assert {r.subject for r in cf["a_train_fresh"]} == {n for n, s in split.items() if s == "fresh"}
    for f in ("dis_fresh_matched", "dis_fresh_mismatched"):
        assert len(cf[f]) == 60 and all(split[r.subject] == "fresh" for r in cf[f])
    assert len({r.id for f in cf.values() for r in f}) == sum(len(f) for f in cf.values())
    other, _ = t2.generate(t2.Tier2Config.from_dict({**small_cfg.__dict__, "confirm": {}, "b3": {}}), t2.proxy_tokens)
    for f in t2.FILE_ORDER:
        assert t2._dump(files[f]) == t2._dump(other[f]), f


def test_b3_corpus_and_roundtrip_rows(small_cfg, gen):
    """B3 (Andrew 2026-10-29): chair / conflict / mascot facts and round-trip rows; every earlier file and every
    confirmation file is unchanged by the b3 block; round-trip answers follow A's facts through B3's chair."""
    files, w = gen
    conf = {**small_cfg.confirm, "fresh_people": 40, "unknown_people": 30,
            "sizes": {k: 60 for k in t2.CONFIRM_SIZES}}
    b3 = {"chair_frac": 0.8, "chair_unknown_frac": 0.15, "chair_from_unknown_people": 0.15, "conflict_people": 20,
          "sizes": {k: 60 for k in t2.B3_SIZES}}
    cfg = t2.Tier2Config.from_dict({**small_cfg.__dict__, "confirm": conf, "b3": b3})
    cf, ex = t2.generate_confirm(cfg, w, t2.proxy_tokens)
    cf0, _ = t2.generate_confirm(t2.Tier2Config.from_dict({**small_cfg.__dict__, "confirm": conf, "b3": {}}), w,
                                 t2.proxy_tokens)
    assert all(t2._dump(cf[k]) == t2._dump(cf0[k]) for k in t2.CONFIRM_FILES)
    out = t2.generate_b3(cfg, w, ex)
    assert list(out) == t2.B3_FILES
    split = {e["name"]: e["split"] for e in ex["entities_fresh"]}
    facts = dict(w.a_facts) | {(f["subject"], f["relation"]): f["object"] for f in ex["facts_fresh"]}
    chair = {r.subject: r.answer for r in out["b3_chair_train"]}
    assert set(chair) <= {x.name for x in w.b["org"]}
    for o, ch in chair.items():
        assert ch == t2.UNKNOWN or split.get(ch) in ("fresh", "unknown") or w.split_of.get(ch) == "heldout"
    for r in out["rt_test"]:
        ar, _, r3 = r["relations"]
        org = facts[(r["subject"], ar)]
        assert r["bridge"] == org and r["chair"] == chair[org] and r["answer"] == facts[(chair[org], r3)]
        q = r["question"]
        assert q[r["span"][0]:r["span"][1]] == t2.a_phrase(r["subject"], ar)
        assert q[r["span_b"][0]:r["span_b"][1]] == f"the chair of {t2.a_phrase(r['subject'], ar)}"
        assert r["literal"] == f"Name {chair[org]}'s {r3}." and w.split_of.get(r["subject"]) != "train"
    hops = [r["unknown_hop"] for r in out["rt_confab"]]
    assert set(hops) == {"1", "2", "3"} and len(set(hops.count(h) for h in "123")) == 1
    assert {r["answer"] for r in out["rt_confab"]} == {t2.UNKNOWN}
    for r in out["b3_conflict_test"]:
        rel = r["relations"][0]
        assert w.split_of[r["subject"]] == "train" and r["a_value"] == w.a_facts[(r["subject"], rel)]
        assert r["a_value"] != r["b_value"] and r["owner"] == t2.CONFLICT_OWNER[rel]
        assert r["answer"] == (r["a_value"] if r["owner"] == "a" else r["b_value"])
    n_ph = Counter((r.subject, r.relations[0]) for r in out["b3_conflict_train"])
    st = {(r["subject"], r["relations"][0]): r["strength"] for r in out["b3_conflict_test"]}
    assert all(n_ph[p] == (3 if s == "strong" else 1) for p, s in st.items())
    for r in out["b3_mascot_train"]:
        size, colour, mat, shape = r.answer.split()
        assert size in t2.CLEVR_SIZES and colour in t2.CLEVR_COLOURS and mat in t2.CLEVR_MATERIALS
        assert shape in t2.CLEVR_SHAPES
    assert {r.phrasing_id for r in out["b3_mascot_test"] + out["b3_chair_test"]} == {t2.N_TRAIN_PHRASINGS}
