"""7B scale check data builder (callosum.data.musique_split) on a synthetic MuSiQue-shaped source. CPU only."""
from __future__ import annotations

import json
import random

import pytest

from callosum.data import musique_split as ms
from callosum.eval.scoring import answer_match, is_unknown, squad_normalize


def _item(k: int, bridge: str, n_para: int = 20, form: str = "nl") -> dict:
    rng = random.Random(k)
    h1, h2 = rng.sample(range(n_para), 2)
    paras = [{"idx": i, "title": f"T{k}-{i}", "paragraph_text": f"text {k} {i}", "is_supporting": i in (h1, h2)}
             for i in range(n_para)]
    q2 = {"nl": "Who is the spouse of #1 ?", "rel": "#1 >> spouse", "mid": "What city is #1 from?"}[form]
    return {"id": f"2hop__{k}_{k + 1}", "paragraphs": paras, "question": f"Question number {k}?",
            "question_decomposition": [
                {"id": k, "question": f"Thing{k} >> performer", "answer": bridge, "paragraph_support_idx": h1},
                {"id": k + 1, "question": q2, "answer": f"Answer {k}", "paragraph_support_idx": h2}],
            "answer": f"Answer {k}", "answer_aliases": [f"Ans {k}"], "answerable": True}


@pytest.fixture()
def source(tmp_path):
    items = []
    k = 0
    for b in range(60):           # 60 bridge entities, 1 to 9 rows each
        for _ in range(1 + b % 9):
            items.append(_item(k, f"The Bridge {b}", 20 if k % 7 else 18, ("nl", "rel", "mid")[k % 3]))
            k += 1
    bad = _item(9001, "Bad One")
    bad["question_decomposition"][1]["question"] = "Who is (#1) married to?"   # #1 not after a space: dropped
    three = _item(9002, "Three Hop")
    three["question_decomposition"].append(dict(three["question_decomposition"][1]))
    (tmp_path / "a.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items[::2] + [bad]))
    (tmp_path / "b.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items[1::2] + [three]))
    return tmp_path, len(items)


CFG = ms.SplitConfig(files=["a.jsonl", "b.jsonl"], cap_per_bridge=3, sizes={"pilot": 10, "cal": 30, "test": 60},
                     seeds={"pilot": [0], "cal": [0], "test": [0, 1]}, passages=[10, 20])


def test_usable_filter_and_counts(source):
    src, n = source
    items = ms.load_items(src, CFG.files)
    assert len(items) == n                      # the "(#1)" row and the 3-hop row are dropped
    assert all(len(i["question_decomposition"]) == 2 for i in items)


def test_splits_exact_and_disjoint_by_bridge(source):
    src, _ = source
    sp = ms.assign_splits(ms.load_items(src, CFG.files), CFG.sizes, CFG.cap_per_bridge, CFG.split_seed)
    assert {s: len(v) for s, v in sp.items()} == CFG.sizes
    keys = {s: {ms.bridge_key(i) for i in v} for s, v in sp.items()}
    assert not keys["pilot"] & keys["cal"] and not keys["cal"] & keys["test"] and not keys["pilot"] & keys["test"]
    ids = [i["id"] for v in sp.values() for i in v]
    assert len(ids) == len(set(ids))
    for v in sp.values():                       # the cap holds per bridge entity
        cnt: dict = {}
        for i in v:
            cnt[ms.bridge_key(i)] = cnt.get(ms.bridge_key(i), 0) + 1
        assert max(cnt.values()) <= CFG.cap_per_bridge
    assert ms.bridge_key(sp["test"][0]).startswith("bridge ")   # SQuAD-normalised: the article is gone


def test_supply_short_raises(source):
    src, _ = source
    with pytest.raises(ValueError, match="supply short"):
        ms.assign_splits(ms.load_items(src, CFG.files), {"pilot": 10, "cal": 30, "test": 500}, 3, 0)


@pytest.mark.parametrize("P", [10, 20])
def test_context_partition(source, P):
    src, _ = source
    sp = ms.assign_splits(ms.load_items(src, CFG.files), CFG.sizes, CFG.cap_per_bridge, CFG.split_seed)
    rows = ms.build_rows(sp["test"], "test", 0, P)
    assert sum(r["withheld"] for r in rows) == len(rows) // 2
    for r in rows:
        w, rd = set(r["writer_idx"]), set(r["reader_idx"])
        assert r["h2_idx"] not in w                      # the hop-2 paragraph never reaches the writer
        assert r["h1_idx"] not in rd and r["h2_idx"] in rd   # the reader has hop 2 and never hop 1
        assert (r["h1_idx"] in w) == (not r["withheld"])     # withheld: the writer has neither
        assert len(w) == len(r["writer_idx"]) and len(rd) == len(r["reader_idx"])
        assert len(r["reader_idx"]) == min(P, 19) or len(r["reader_idx"]) == min(P, 17)
        assert len(r["writer_idx"]) == len(r["reader_idx"]) or r["withheld"]   # P = 20 withheld: one fewer exists
        assert [p["idx"] for p in r["writer_paras"]] == r["writer_idx"]
        assert r["hop2"] == r["hop2_pre"] + "#1" + r["hop2_post"]
        assert r["hop2_pre"] == "" or r["hop2_pre"].endswith(" ")
        assert r["h1_para"]["idx"] == r["h1_idx"]


def test_seed_changes_halves_not_membership(source):
    src, _ = source
    sp = ms.assign_splits(ms.load_items(src, CFG.files), CFG.sizes, CFG.cap_per_bridge, CFG.split_seed)
    a, b = ms.build_rows(sp["test"], "test", 0, 10), ms.build_rows(sp["test"], "test", 1, 10)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert [r["withheld"] for r in a] != [r["withheld"] for r in b]
    assert ms.dumps(a) == ms.dumps(ms.build_rows(sp["test"], "test", 0, 10))     # same seed, same bytes


def test_build_all_same_bytes_and_ids_have_no_text(source, tmp_path):
    src, _ = source
    m1 = ms.build_all(CFG, src, tmp_path / "o1", tmp_path / "ids")
    m2 = ms.build_all(CFG, src, tmp_path / "o2")
    assert m1["files"] == m2["files"] and len(m1["files"]) == (1 + 1 + 2) * 2
    f = m1["files"]["test-s1-p10.jsonl"]
    assert f["rows"] == 60 and f["withheld"] == 30 and f["known"] == 30
    assert ms.file_sha256(tmp_path / "o1" / "test-s1-p10.jsonl") == f["sha256"]
    ids = ms.load_rows(tmp_path / "ids" / "test-s1-p10.jsonl")
    assert set(ids[0]) == set(ms.ID_FIELDS)
    assert "text " not in (tmp_path / "ids" / "test-s1-p10.jsonl").read_text()
    assert ms.load_rows(tmp_path / "o1" / "cal-s0-p10.jsonl", limit=5)[4]["split"] == "cal"


def test_answer_match_squad():
    assert squad_normalize("The  Beatles!") == "beatles"
    assert answer_match(" the Beatles.", "Beatles") and answer_match("NYC", "New York City", ["NYC"])
    assert not answer_match("", "Beatles") and not answer_match("Beatles band", "Beatles")
    assert answer_match("Steve Hillage\nmore", "steve hillage")
    assert is_unknown(" Unknown.") and not is_unknown("unknown soldier")
