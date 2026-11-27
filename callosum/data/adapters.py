"""JSONL loading and C2C `DATASET_CONFIGS`-shaped entries for tier data (no C2C import)."""
from __future__ import annotations

import json
from pathlib import Path


def load_rows(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def to_c2c_examples(rows: list[dict]) -> list[dict]:
    """Free-form entries: question and the integer answer string, no choices."""
    return [{"question": r["question"], "answer": r["answer"]} for r in rows]


def c2c_dataset_config(name: str, path: str | Path) -> dict:
    return {"name": name, "path": str(path), "answer_method": "exact_match",
            "question_key": "question", "answer_key": "answer"}
