"""Tier 1 results aggregation (no models)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("collect", ROOT / "experiments/tier1/collect.py")
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)


def _row(cond, seed, split, acc, ts="2026-10-24T00:00:00Z", k=16):
    return {"condition": cond, "k": k, "seed": seed, "split": split, "accuracy": acc, "n": 100,
            "timestamp": ts}


def test_mean_range_and_latest_wins(tmp_path):
    rows = [_row("c3", s, "joint_ood_key", a) for s, a in ((42, 0.2), (43, 0.4), (44, 0.3))]
    rows.append(_row("c3", 44, "joint_ood_key", 0.6, ts="2026-10-25T00:00:00Z"))  # re-eval
    rows.append(_row("c7", 42, "joint_ood_key", 0.01, k=None))
    s = {(x["condition"], x["split"]): x for x in collect.summarize(rows)}
    c3 = s[("c3", "joint_ood_key")]
    assert c3["n_seeds"] == 3 and c3["mean"] == round((0.2 + 0.4 + 0.6) / 3, 4)
    assert (c3["min"], c3["max"]) == (0.2, 0.6)
    t = collect.table(collect.summarize(rows), ["joint_ood_key"])
    assert "40.0 [20.0, 60.0]" in t and "| c7 |" in t
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    collect.SUMMARY = tmp_path / "summary.jsonl"
    assert collect.main(["--results", str(p), "--check", "c3"]) == 0
    assert collect.main(["--results", str(p), "--check", "c7"]) == 1


def test_ci_and_diff_from_preds(tmp_path, capsys):
    collect.PREDS = tmp_path / "preds"
    collect.PREDS.mkdir()
    for cond, k, acc in (("c3", 16, 1), ("c7", None, 0)):
        for seed in (42, 43):
            stem = cond + (f"-k{k}" if k else "") + f"-s{seed}-joint_ood_key.jsonl"
            (collect.PREDS / stem).write_text("".join(
                json.dumps({"id": str(i), "keys": [f"K{i % 10:04d}"], "correct": acc,
                            "pred": "1"}) + "\n" for i in range(40)))
    rows = [_row("c3", s, "joint_ood_key", 1.0) for s in (42, 43)] + \
        [_row("c7", s, "joint_ood_key", 0.0, k=None) for s in (42, 43)]
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    collect.SUMMARY = tmp_path / "summary.jsonl"
    assert collect.main(["--results", str(p), "--splits", "joint_ood_key",
                         "--diff", "c3:16", "c7"]) == 0
    out = capsys.readouterr().out
    assert "(100.0-100.0)" in out and "c3:16 - c7 on joint_ood_key: +100.0 pts" in out
