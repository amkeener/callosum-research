"""CPU tests for the closed-book free-form adapter (note appendix A2); no model loads."""
from __future__ import annotations

import pytest

from test_c2c_tools import BASE_YAML, _load, mec

cb = _load("closedbook")


def test_squad_normalisation():
    assert cb.normalize_answer("The  Beatles!") == "beatles"
    assert cb.normalize_answer("An apple, a day") == "apple day"
    assert cb.normalize_answer("U.S.A.") == "usa"


def test_first_line_and_em():
    assert cb.first_line("\n Paris \nIt is the capital.") == "Paris"
    assert cb.first_line("") == ""
    assert cb.exact_match("the Paris.", ["Paris", "Paname"])
    assert not cb.exact_match("Paris, France", ["Paris"])
    assert not cb.exact_match("", [""])


def test_strip_think():
    body, had = cb.strip_think("<think>\n\n</think>\n\nParis")
    assert had and body == "Paris"
    assert cb.strip_think("Paris") == ("Paris", False)


def test_gold_aliases():
    tq = {"answer": {"aliases": ["Sinclair Lewis", "Harry Sinclair Lewis"], "value": "Sinclair Lewis"}}
    assert cb.gold_aliases("triviaqa-cb", tq) == ["Sinclair Lewis", "Harry Sinclair Lewis"]
    assert cb.gold_aliases("nq-open", {"answer": ["1990", " 1990 ", "x"]}) == ["1990", "x"]
    with pytest.raises(ValueError):
        cb.gold_aliases("mmlu-redux", {})


def test_prompt_has_question():
    p = cb.build_prompt("  who wrote Babbitt? ")
    assert p.endswith("Question: who wrote Babbitt?") and "answer only" in p
    assert [m["role"] for m in cb.FEWSHOT_MESSAGES] == ["user", "assistant"] * 3


@pytest.mark.parametrize("ds", mec.CLOSEDBOOK)
@pytest.mark.parametrize("mode", ["receiver", "sharer", "rosetta"])
def test_config_closedbook(ds, mode):
    cfg = mec.build_config(BASE_YAML, mode, ds, "out", checkpoint="ck" if mode == "rosetta" else None, limit=20)
    assert cfg["model"]["generation_config"] == {"do_sample": False, "max_new_tokens": 32}
    assert cfg["eval"]["dataset"] == ds and cfg["eval"]["answer_method"] == "generate"
    assert cfg["eval"]["use_template"] is True and cfg["eval"]["limit"] == 20
    assert BASE_YAML["model"]["generation_config"]["max_new_tokens"] == 64  # base untouched


def test_config_closedbook_rejects_two_stage_and_logits():
    with pytest.raises(ValueError):
        mec.build_config(BASE_YAML, "two_stage", "nq-open", "out")
    with pytest.raises(ValueError):
        mec.build_config(BASE_YAML, "receiver", "nq-open", "out", answer_method="logits")


es = _load("e_split_freeform")


class _Tok:
    """Fake tokenizer: one token per word."""

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": s.split()}


def test_answer_size_uses_character_shortest_alias():
    assert es.answer_size(["The Beatles", "Fab Four"], _Tok()) == ("single", 1, 1)
    assert es.answer_size(["Harry S Lewis", "Lewis"], _Tok()) == ("single", 1, 1)
    # "ab cd" (5 chars, 2 tokens) is shorter than "abcdef" (1 token): bucket multi, sensitivity sees 1
    assert es.answer_size(["ab cd", "abcdef"], _Tok()) == ("multi", 2, 1)


def _c(d, se, n=1000):
    return {"n": n, "A_minus_E": d, "A_minus_E_se": se}


def test_reading_rules():
    assert es.reading({"single": _c(3, 1), "multi": _c(0, 0.5), "single & sharer only": _c(5, 2)})["reading"] == 1
    assert es.reading({"single": _c(0.5, 1), "multi": _c(0.2, 0.5), "single & sharer only": _c(1, 2)})["reading"] == 2
    assert es.reading({"single": _c(0.5, 1), "multi": _c(2, 0.5), "single & sharer only": _c(1, 2)})["reading"] == 3
    # single positive and resolved but not resolvably above multi -> 4
    assert es.reading({"single": _c(3, 1), "multi": _c(2, 0.5), "single & sharer only": _c(1, 2)})["reading"] == 4
    # null pattern with a small single bucket -> 4 (underpowered)
    r = es.reading({"single": _c(0.5, 1, n=200), "multi": _c(0.2, 0.5), "single & sharer only": _c(1, 2, n=20)})
    assert r["reading"] == 4 and r["single_underpowered"]
