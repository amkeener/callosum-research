"""Exact-match scoring: integer answers (tier 1) and entity names (tier 2). No judge involvement.

A gold answer that is an integer is scored as tier 1 always was; any other gold is an entity name, compared
after `normalize_text` (first line, surrounding space and trailing punctuation dropped, case and inner
whitespace folded)."""
from __future__ import annotations

import json
import re
from pathlib import Path

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_INT = re.compile(r"[-+]?\d+")


def normalize_int_answer(text: str | None) -> str | None:
    """The last signed integer in `text`, canonicalised ("+7" -> "7", "042" -> "42", "-0" -> "0")."""
    if text is None:
        return None
    s = _THOUSANDS.sub("", text.strip().replace("−", "-"))
    found = _INT.findall(s)
    return str(int(found[-1])) if found else None


_GOLD_INT = re.compile(r"\s*[-+]?\d+\s*")


def normalize_text(text: str | None) -> str | None:
    """Entity answer: first line, stripped of space and trailing . , ; : ! ?, casefolded; empty -> None."""
    if text is None:
        return None
    s = " ".join(text.strip().split("\n", 1)[0].split()).rstrip(".,;:!?").strip().casefold()
    return s or None


def cot_target(row: dict) -> str:
    """C1-CoT training target (Ender 2026-10-30): a two-hop row names its intermediate first,
    "<relation 1>: <bridge>. <relation 2>: <answer>"; any other row keeps its answer. Tier 4 rows carrying
    `bridges: [b1, b2]` with three relations name both intermediates, "<r1>: <b1>. <r2>: <b2>. <r3>: <answer>"
    (a row whose bridges are incomplete, an unknown chain, keeps its answer)."""
    bridges, rels = row.get("bridges"), row.get("relations") or []
    if bridges and len(rels) == 3 and len(bridges) == 2:
        if not all(bridges):
            return row["answer"]
        return ". ".join(f"{r}: {x}" for r, x in zip(rels, [*bridges, row["answer"]]))
    if row.get("bridge") and len(row.get("relations") or []) == 2:
        r1, r2 = row["relations"]
        return f"{r1}: {row['bridge']}. {r2}: {row['answer']}"
    return row["answer"]


def cot_final(text: str | None) -> str | None:
    """The final answer of a CoT generation: first line, after the last ": " (a plain answer passes through)."""
    if text is None:
        return None
    line = text.strip().split("\n", 1)[0]
    return line.rsplit(": ", 1)[-1]


def cot_bridge(text: str | None) -> str | None:
    """The intermediate a CoT generation named ("<r1>: <bridge>. <r2>: ..."), or None."""
    line = (text or "").strip().split("\n", 1)[0]
    parts = line.split(": ")
    return parts[1].rsplit(". ", 1)[0] if len(parts) >= 3 else None


def normalize(text: str | None, gold: str) -> str | None:
    return normalize_int_answer(text) if _GOLD_INT.fullmatch(gold) else normalize_text(text)


def exact_match(pred: str | None, gold: str) -> bool:
    p = normalize(pred, gold)
    return p is not None and p == normalize(gold, gold)


def score_rows(rows: list[dict], preds: dict[str, str | None]) -> dict:
    """rows: dicts with id and answer; preds: id -> raw model text (missing = no answer)."""
    correct = no_answer = 0
    for r in rows:
        p = preds.get(r["id"])
        if normalize(p, r["answer"]) is None:
            no_answer += 1
        elif exact_match(p, r["answer"]):
            correct += 1
    n = len(rows)
    return {"n": n, "correct": correct, "accuracy": correct / n if n else 0.0,
            "no_answer": no_answer}


def _read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def score_jsonl(data_path: str | Path, preds_path: str | Path) -> dict:
    preds = {p["id"]: p.get("prediction") for p in _read_jsonl(preds_path)}
    return score_rows(_read_jsonl(data_path), preds)


# ---------------------------------------------------------------- real-data answers (plan-adw-7b-scale-check, D3)

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def squad_normalize(text: str | None) -> str:
    """SQuAD answer normalisation of the first line: lower case, punctuation and articles removed, whitespace
    folded. Empty for None."""
    s = (text or "").strip().split("\n", 1)[0].lower()
    s = _ARTICLES.sub(" ", _PUNCT.sub(" ", s.replace("_", " ")))
    return " ".join(s.split())


def answer_match(pred: str | None, gold: str, aliases: list[str] | tuple[str, ...] = ()) -> bool:
    """SQuAD exact match of `pred` against the gold answer or any alias (an empty prediction never matches)."""
    p = squad_normalize(pred)
    return bool(p) and any(p == squad_normalize(g) for g in (gold, *aliases) if g)


def is_unknown(pred: str | None) -> bool:
    """The explicit abstention: the answer normalises to "unknown"."""
    return squad_normalize(pred) == "unknown"
