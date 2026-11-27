"""Tier 2 fix arm, confirmation report (README "C3 fix arm": F1-F4). Person-clustered bootstrap (95 %) over the
fresh split's rows; soft - argmax differences are paired on the same rows and the same person draws.

    python3 scripts/dl385/_tier2_fix_report.py [--scratch ./scratch/tier2] [--soft c3soft-t0.5]
        [--argmax c3argmax] [--b2 c2-b2] [--json PATH]

Inputs: tier1_eval preds (`preds/<cond>-k1-s0-<file>.jsonl`, rows {id, keys, correct}), confabulation items
(`confab_items/<tag>-<file>.jsonl`, rows {id, owner, answered, correct, margin}) and confab.jsonl (each condition's
ref_median_margin), plus the A2 / B2 step probe on joint_fresh_key for c6s.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from callosum.eval.bootstrap import ci, diff_ci  # noqa: E402


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _ref_median(scratch: Path, cond: str) -> float:
    rows = [r for r in _jsonl(scratch / "confab.jsonl") if r["condition"] == cond and r["split"] == "confab_fresh"]
    return rows[-1]["confab_ref_median_margin"]


def _confab(scratch: Path, cond: str, tag: str, keys: dict[str, list[str]]) -> dict[str, list[dict]]:
    """owner -> items with `correct` replaced by the outcome measured: unknown rows -> said "unknown"
    (= correct); every row -> confabulated (answered wrongly with margin >= the condition's ref median)."""
    med = _ref_median(scratch, cond)
    items = _jsonl(scratch / "confab_items" / f"{tag}-confab_fresh.jsonl")
    conf = [{"id": i["id"], "keys": keys[i["id"]], "owner": i["owner"],
             "correct": float(i["answered"] and not i["correct"] and i["margin"] >= med)} for i in items]
    unk = [{"id": i["id"], "keys": keys[i["id"]], "correct": float(i["correct"])}
           for i in items if i["owner"] == "unknown"]
    return {"unknown_said": unk, "confab_all": conf,
            "confab_unknown": [c for c in conf if c["owner"] == "unknown"],
            "confab_known": [c for c in conf if c["owner"] == "known"]}


def _r(d: dict) -> dict:
    return {k: round(d[k], 4) for k in ("mean", "lo", "hi")} | {"n": d["n_items"], "persons": d["n_keys"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", default="./scratch/tier2")
    ap.add_argument("--soft", default="c3soft-t0.5")
    ap.add_argument("--argmax", default="c3argmax")
    ap.add_argument("--b2", default="c2-b2")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    s = Path(a.scratch)
    pr = lambda c, f: _jsonl(s / "preds" / f"{c}-k1-s0-{f}.jsonl")  # noqa: E731
    keys = {r["id"]: r["keys"] for r in pr(a.argmax, "confab_fresh")}
    out: dict = {}
    jf = {c: pr(c, "joint_fresh_key") for c in (a.soft, a.argmax)}
    shuf = {c: pr(f"{c}-evalshuf", "joint_fresh_key") for c in (a.soft, a.argmax)}
    for c in (a.soft, a.argmax):
        out[c] = {"joint_fresh_key": _r(ci(jf[c])), "shuffled": _r(ci(shuf[c]))}
        for f in ("dis_fresh_matched", "dis_fresh_mismatched", "b_unknown_test"):
            out[c][f] = _r(ci(pr(c, f)))
    probe = json.loads((s / "step_probe" / "step_probe_a2b2_fresh.json").read_text())
    out["c6s"], out["c6o"], out["b2_alone_joint"] = probe["c6s"], probe["c6o"], probe["b_alone"]
    cf = {c: _confab(s, c, f"{c}-s0", keys) for c in (a.soft, a.argmax)}
    cf[a.b2] = _confab(s, a.b2, a.b2, keys)
    for c, d in cf.items():
        out.setdefault(c, {})["confab"] = {k: _r(ci(v)) for k, v in d.items()}
    am, so = out[a.argmax]["joint_fresh_key"]["mean"], out[a.soft]["joint_fresh_key"]["mean"]
    d_acc = _r(diff_ci(jf[a.soft], jf[a.argmax]))
    d_unk = _r(diff_ci(cf[a.soft]["unknown_said"], cf[a.argmax]["unknown_said"]))
    d_conf = _r(diff_ci(cf[a.soft]["confab_all"], cf[a.argmax]["confab_all"]))
    out["F1_argmax_minus_c6s"] = round(am - probe["c6s"], 4)
    out["F1"] = abs(am - probe["c6s"]) <= 0.05
    out["F2_soft_minus_argmax"] = d_acc
    out["F2"] = so >= am - 0.02
    out["F3_unknown_soft_minus_argmax"] = d_unk
    out["F3_confab_soft_minus_argmax"] = d_conf
    unk_ok, conf_ok = d_unk["lo"] > 0, d_conf["hi"] < 0
    out["F3"] = "supported" if unk_ok and conf_ok else (
        "null" if not (d_unk["lo"] > 0 or d_unk["hi"] < 0 or d_conf["lo"] > 0 or d_conf["hi"] < 0) else "mixed")
    out["F4"] = out[a.soft]["shuffled"]["mean"] <= 0.02
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
