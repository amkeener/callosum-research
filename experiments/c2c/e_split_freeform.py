#!/usr/bin/env python3
"""Free-form E split (note appendix A2; plan specs/plan/plan-adw-c2c-freeform-esplit.md).

    python3 experiments/c2c/e_split_freeform.py [--eval-root $CALLOSUM_SCRATCH/c2c/eval]
        [--datasets triviaqa-cb nq-open] [--tag ""] [--tokenizer Qwen/Qwen2.5-0.5B-Instruct]
        [--out experiments/c2c/e_split_freeform.json]

Joins the four per-item CSVs that closedbook.py wrote (receiver alone, sharer alone, A = released
fuser, E = released fuser with the previous item's sharer prompt) on (subject, question_id,
question). Buckets (pre-registered): the shortest normalised gold alias, tokenised with the sharer's
tokenizer after a leading space, is one token ("single") or more ("multi"); crossed with the sharer x
receiver buckets (sharer only / both / receiver only / neither). Per bucket: n, accuracies, A - E with
the paired SE from discordant pairs, A - receiver with its paired SE. Pooled over both datasets and
per dataset. The reading (1-4) is evaluated on the pooled cells exactly as pre-registered; the
difference A-E(single) - A-E(multi) uses the unpaired SE sqrt(se_s^2 + se_m^2).

Nothing is re-run. Exit 0 ok, 3 a CSV is missing. Python 3.10.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from closedbook import normalize_answer  # noqa: E402
from e_split import PAIR, acc, paired  # noqa: E402

DATASETS = ["triviaqa-cb", "nq-open"]
SIZES = ("single", "multi")
KEYS = ("all", *SIZES, *[f"{s} & {p}" for s in SIZES for p in PAIR.values()], *PAIR.values())
RUNS = {"A": "A-rosetta-{ds}{t}", "E": "E-rosetta-{ds}-shuf{t}", "receiver": "A-receiver-{ds}{t}",
        "sharer": "A-sharer-{ds}{t}"}
ARMS = tuple(RUNS)
MIN_SINGLE = 300


def load(root: Path, name: str) -> dict | None:
    files = sorted(glob.glob(str(root / name / "*_cot.csv")))
    if not files:
        return None
    csv.field_size_limit(1 << 26)
    rows = list(csv.DictReader(open(files[-1], newline="", encoding="utf-8")))
    return {(r["subject"], r["question_id"], r["question"].strip()[:200]): r for r in rows}


def answer_size(aliases: list[str], tok) -> tuple[str, int, int]:
    """Bucket by the shortest normalised alias (fewest characters, as pre-registered), sharer tokens after
    a space. Returns (bucket, its token count, the fewest tokens of any alias: a sensitivity check)."""
    norm = sorted({normalize_answer(a) for a in aliases} - {""}, key=lambda s: (len(s), s))
    if not norm:
        return "multi", 0, 0
    counts = {s: len(tok(" " + s, add_special_tokens=False)["input_ids"]) for s in norm}
    n_tok = counts[norm[0]]
    return ("single" if n_tok == 1 else "multi"), n_tok, min(counts.values())


def cell(b: dict[str, list[bool]]) -> dict:
    dAE, seAE = paired(b["A"], b["E"])
    dAR, seAR = paired(b["A"], b["receiver"])
    return {"n": len(b["A"]), "receiver": acc(b["receiver"]), "sharer": acc(b["sharer"]), "A": acc(b["A"]),
            "E": acc(b["E"]), "A_minus_E": dAE, "A_minus_E_se": seAE, "A_minus_receiver": dAR,
            "A_minus_receiver_se": seAR}


def resolved(c: dict | None) -> bool:
    return bool(c) and c["n"] > 0 and abs(c["A_minus_E"]) > 2 * c["A_minus_E_se"]


def reading(p: dict) -> dict:
    """Apply the pre-registered readings 1-4 to the pooled cells."""
    s, m, so = p.get("single"), p.get("multi"), p.get("single & sharer only")
    diff = diff_se = None
    if s and m:
        diff = s["A_minus_E"] - m["A_minus_E"]
        diff_se = math.sqrt(s["A_minus_E_se"] ** 2 + m["A_minus_E_se"] ** 2)
    out = {"single_minus_multi": diff, "single_minus_multi_se": diff_se,
           "n_single": s["n"] if s else 0, "n_multi": m["n"] if m else 0,
           "n_single_sharer_only": so["n"] if so else 0}
    r1 = bool(s and resolved(s) and s["A_minus_E"] > 0 and diff is not None and diff - 2 * diff_se > 0)
    r2 = bool(s and m and not resolved(s) and not resolved(m) and not resolved(so))
    r3 = bool(m and resolved(m) and s and m["A_minus_E"] >= s["A_minus_E"])
    underpowered = out["n_single"] < MIN_SINGLE
    if r1:
        rd = 1
    elif r3:
        rd = 3
    elif r2 and not underpowered:
        rd = 2
    else:
        rd = 4
    out.update({"reading": rd, "criteria": {"r1": r1, "r2": r2, "r3": r3}, "single_underpowered": underpowered})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", default=os.path.join(os.environ.get("CALLOSUM_SCRATCH", "./scratch"), "c2c", "eval"))
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--tag", default="", help="job-name suffix, e.g. lim20 for the smoke test")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default=str(HERE / "e_split_freeform.json"))
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    root = Path(a.eval_root)
    t = f"-{a.tag}" if a.tag else ""
    out: dict = {"tokenizer": a.tokenizer, "tag": a.tag, "datasets": {}, "pooled": {}, "joined": {}}
    pooled: dict[str, dict[str, list]] = {}
    hdr = "| dataset | bucket | n | receiver | sharer | A | E | A - E (SE) | A - receiver (SE) |"
    print(hdr + "\n|---|---|---|---|---|---|---|---|---|")
    for ds in a.datasets:
        runs = {k: load(root, v.format(ds=ds, t=t)) for k, v in RUNS.items()}
        missing = [RUNS[k].format(ds=ds, t=t) for k, v in runs.items() if v is None]
        if missing:
            print(f"e_split_freeform: {ds}: missing {missing}", file=sys.stderr)
            return 3
        ids = set.intersection(*(set(r) for r in runs.values()))
        out["joined"][ds] = {"n_joined": len(ids), **{k: len(v) for k, v in runs.items()}}
        buckets: dict[str, dict[str, list]] = {}
        tok_hist: dict[int, int] = {}
        switch = 0
        for qid in sorted(ids, key=lambda k: int(k[1])):
            aliases = json.loads(runs["A"][qid]["true_answer"])
            size, n_tok, n_min = answer_size(aliases, tok)
            switch += int(size == "multi" and n_min == 1)
            tok_hist[n_tok] = tok_hist.get(n_tok, 0) + 1
            ok = {k: runs[k][qid]["is_correct"] == "True" for k in ARMS}
            pair = PAIR[(ok["sharer"], ok["receiver"])]
            for key in ("all", size, f"{size} & {pair}", pair):
                for store in (buckets, pooled):
                    b = store.setdefault(key, {k: [] for k in ARMS})
                    for k in ARMS:
                        b[k].append(ok[k])
        # format diagnostic: share of items whose scored first line is longer than five words (a sentence)
        out["joined"][ds]["long_first_line_pct"] = {
            k: round(100 * sum(len(runs[k][q]["pred"].split()) > 5 for q in ids) / max(len(ids), 1), 1) for k in ARMS}
        out["joined"][ds]["sharer_tokens_hist"] = dict(sorted(tok_hist.items()))
        # items whose character-shortest alias is multi-token but another alias is one token
        out["joined"][ds]["multi_with_a_one_token_alias"] = switch
        out["datasets"][ds] = {}
        for key in KEYS:
            if key in buckets:
                c = cell(buckets[key])
                out["datasets"][ds][key] = c
                print(f"| {ds} | {key} | {c['n']} | {c['receiver']:.1f} | {c['sharer']:.1f} | {c['A']:.1f} | {c['E']:.1f} "
                      f"| {c['A_minus_E']:+.2f} ({c['A_minus_E_se']:.2f}) | {c['A_minus_receiver']:+.2f} ({c['A_minus_receiver_se']:.2f}) |")
        out["datasets"][ds]["_reading"] = reading(out["datasets"][ds])
    for key in KEYS:
        if key in pooled:
            c = cell(pooled[key])
            out["pooled"][key] = c
            print(f"| pooled | {key} | {c['n']} | {c['receiver']:.1f} | {c['sharer']:.1f} | {c['A']:.1f} | {c['E']:.1f} "
                  f"| {c['A_minus_E']:+.2f} ({c['A_minus_E_se']:.2f}) | {c['A_minus_receiver']:+.2f} ({c['A_minus_receiver_se']:.2f}) |")
    out["reading"] = reading(out["pooled"])
    r = out["reading"]
    print(f"reading {r['reading']} (criteria {r['criteria']}); single - multi {r['single_minus_multi']:+.2f} "
          f"(SE {r['single_minus_multi_se']:.2f}); n single {r['n_single']}"
          + (" UNDERPOWERED" if r["single_underpowered"] else ""))
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
