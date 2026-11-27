"""Exact-match scorer for integer answers."""
from __future__ import annotations

import pytest

from callosum.eval.scoring import exact_match, normalize_int_answer, score_rows


@pytest.mark.parametrize("text,want", [
    ("42", "42"), ("The answer is 42.", "42"), ("+7", "7"), ("042", "42"), ("-0", "0"),
    ("1,234,567", "1234567"), ("x = -15", "-15"), ("−12", "-12"), ("3 then 4", "4"),
    ("  9\n", "9"), ("no idea", None), ("", None), (None, None),
])
def test_normalize(text, want):
    assert normalize_int_answer(text) == want


def test_exact_match_and_score_rows():
    assert exact_match("The result: 12", "12") and not exact_match("13", "12")
    rows = [{"id": "a", "answer": "1"}, {"id": "b", "answer": "-2"}, {"id": "c", "answer": "3"}]
    s = score_rows(rows, {"a": "1", "b": "nope"})
    assert s == {"n": 3, "correct": 1, "accuracy": 1 / 3, "no_answer": 2}


def test_entity_answers():
    assert exact_match(" Orvex Group", "Orvex Group") and exact_match("orvex  group.\nWho", "Orvex Group")
    assert not exact_match("Orvex", "Orvex Group") and not exact_match("", "Orvex Group")
    rows = [{"id": "a", "answer": "Bem"}, {"id": "b", "answer": "Kou Partners"}, {"id": "c", "answer": "12"}]
    s = score_rows(rows, {"a": " Bem", "b": "   ", "c": "12"})
    assert s == {"n": 3, "correct": 2, "accuracy": 2 / 3, "no_answer": 1}


def test_inline_sep_target():
    from callosum.train.data import target_text
    assert target_text({"inline": True, "answer": "42"}) == "42"
    assert target_text({"inline": True, "sep": " ", "answer": "Bem"}) == " Bem"
    assert target_text({"answer": "Bem"}) == " Bem"


def test_cot_target_and_extraction():
    from callosum.eval.scoring import cot_bridge, cot_final, cot_target
    joint = {"answer": "Brae Bra", "bridge": "Bruth Industries", "relations": ["employer", "founder"]}
    assert cot_target(joint) == "employer: Bruth Industries. founder: Brae Bra"
    assert cot_target({"answer": "Drou", "relations": ["birthplace"]}) == "Drou"
    assert cot_final(" employer: Bruth Industries. founder: Brae Bra\nmore") == "Brae Bra"
    assert cot_final(" Drou") == "Drou" and cot_final(None) is None
    assert cot_bridge(" employer: Bruth Industries. founder: Brae Bra") == "Bruth Industries"
    assert cot_bridge(" Drou") is None
    assert exact_match(cot_final(" birthplace: Drou. port: Solsoth."), "Solsoth")
