"""C6 text channel between the frozen specialists (eval only, nothing trains).

    python -m callosum.eval.text_channel --a DIR --b DIR --mode c6a|c6b|c6s [--files ...]
        [--limit N] [--device cuda] [--batch 128] [--results PATH]

c6a  C2C-style two-stage: A reads the joint prompt and writes up to 64 tokens; B reads A's text
     followed by the prompt.
c6b  scripted per-key channel (the plan's text ceiling): A is asked each key in its training
     phrasing ("What is the value of K0017?"); B reads "K0017 = 5, K0204 = 7. " + the prompt.
c6s  substitution: A's recalled values replace the keys in the expression, so B sees literal
     arithmetic in its own training format. Not a channel either model learned; an upper bound on
     what a text pipeline with an orchestrator can do, reported beside c6b.
c6o  oracle ceiling (Andrew, 2026-10-24): the TRUE values (keys.jsonl) replace the keys, no A at
     all. B's own arithmetic on these items bounds what any bridge can reach; C3 is reported as a
     fraction of it. Roughly A_recall^n_keys x B_accuracy is what c6s should land near.
Rows go to the same results file as tier1_eval (condition = mode).

Tier 2 (a data dir with facts.jsonl; 2026-10-29): c6o = the row's `literal` (the bridge entity in place of the
A-hop phrase); c6s = A is given the phrase alone in its inline format ("<P>'s <rel>" -> " <O>") and its greedy
answer replaces the phrase. --a-text writes A's answer per row id (JSONL), the cache the text-scaffolded latent
arm (c3scaf) reads so that it and c6s see the same A text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.data.tier1 import A_PHRASINGS
from callosum.eval.scoring import normalize_int_answer, score_rows
from callosum.eval.tier1_eval import TEST_FILES, _git_head, _PlainModel, _scratch, predict, write_preds
from callosum.train.trainees import load_tokenizer

KEY = re.compile(r"K\d{4}")


def recall(a, tok, keys: list[str], device, batch: int) -> dict[str, str | None]:
    rows = [{"id": k, "question": A_PHRASINGS[0].format(k=k), "answer": "0"} for k in keys]
    preds = predict(a, tok, rows, device, batch)
    return {k: normalize_int_answer(preds.get(k)) for k in keys}


def build_rows_tier2(mode: str, rows: list[dict], a, tok, device, batch: int) -> tuple[list[dict], dict[str, str]]:
    """-> routed rows, and A's answer per row id (c6s; empty for c6o)."""
    if mode == "c6o":
        return [{**r, "question": r["literal"]} if r.get("literal") else r for r in rows], {}
    if mode != "c6s":
        raise ValueError(f"tier 2 text channel: c6o or c6s, not {mode}")
    hop = [r for r in rows if r.get("span") is not None]
    asks = [{"id": r["id"], "question": r["question"][r["span"][0]:r["span"][1]], "answer": "x",
             "inline": True, "sep": " "} for r in hop]
    texts = predict(a, tok, asks, device, batch)
    names = {k: " ".join(v.strip().split("\n", 1)[0].split()) for k, v in texts.items()}
    out = []
    for r in rows:
        if r.get("span") is None:
            out.append(r)
            continue
        s0, s1 = r["span"]
        out.append({**r, "question": r["question"][:s0] + names.get(r["id"], "") + r["question"][s1:]})
    return out, names


def build_rows(mode: str, rows: list[dict], a, tok, device, batch: int,
               true_values: dict[str, int] | None = None) -> list[dict]:
    if mode == "c6o":
        return [{**r, "question": KEY.sub(lambda m: str(true_values[m.group(0)]), r["question"])}
                for r in rows]
    if mode == "c6a":
        texts = predict(a, tok, rows, device, batch, max_new_tokens=64)
        return [{**r, "question": f"{texts.get(r['id'], '').strip()}\n{r['question']}"}
                for r in rows]
    keys = sorted({k for r in rows for k in KEY.findall(r["question"])})
    vals = recall(a, tok, keys, device, batch)
    out = []
    for r in rows:
        ks = list(dict.fromkeys(KEY.findall(r["question"])))
        if mode == "c6b":
            ctx = ", ".join(f"{k} = {vals[k] if vals[k] is not None else '?'}" for k in ks)
            q = f"{ctx}. {r['question']}" if ks else r["question"]
        else:  # c6s
            q = KEY.sub(lambda m: vals[m.group(0)] or "0", r["question"])
        out.append({**r, "question": q})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default=None, help="specialist A (not needed for c6o)")
    ap.add_argument("--b", required=True)
    ap.add_argument("--mode", required=True, choices=["c6a", "c6b", "c6s", "c6o"])
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--files", nargs="*", default=[f for f in TEST_FILES if f.startswith("joint")])
    ap.add_argument("--data", default="data/tier1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--results", default=os.path.join(_scratch(), "tier1", "results.jsonl"))
    ap.add_argument("--preds-dir", default=os.path.join(_scratch(), "tier1", "preds"))
    ap.add_argument("--a-text", default=None, help="tier 2 c6s: write A's answer per row id here (JSONL, appended)")
    a = ap.parse_args(argv)
    tier2 = (Path(a.data) / "facts.jsonl").is_file()
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32
    tok = load_tokenizer(a.tokenizer)
    if a.mode != "c6o" and not a.a:
        ap.error("--a is required except for c6o")
    spec_b = _PlainModel(a.b, a.device, dtype)
    spec_a = _PlainModel(a.a, a.device, dtype) if a.mode != "c6o" else None
    for m in (spec_a, spec_b):
        if m is not None:
            m.pad = tok.pad_token_id
    true_values = None if tier2 else {r["key"]: r["value"] for r in load_rows(Path(a.data) / "keys.jsonl")}
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = Path(a.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    for f in a.files:
        path = Path(a.data) / f"{f}.jsonl"
        rows = load_rows(path)[:a.limit] if a.limit else load_rows(path)
        if tier2:
            routed, names = build_rows_tier2(a.mode, rows, spec_a, tok, a.device, a.batch)
            if a.a_text and names:
                Path(a.a_text).parent.mkdir(parents=True, exist_ok=True)
                with open(a.a_text, "a") as fh:
                    fh.writelines(json.dumps({"id": k, "file": f, "a_text": v}) + "\n" for k, v in names.items())
        else:
            routed = build_rows(a.mode, rows, spec_a, tok, a.device, a.batch, true_values)
        preds = predict(spec_b, tok, routed, a.device, a.batch, max_len=256)
        s = score_rows(rows, preds)
        write_preds(a.preds_dir, {"condition": a.mode}, f, rows, preds)
        row = {"condition": a.mode, "k": None, "seed": None, "split": f, "n": s["n"],
               "accuracy": round(s["accuracy"], 4), "no_answer": s["no_answer"],
               "checkpoint": f"a={a.a} b={a.b}", "eval_shuffle": False, "limit": a.limit,
               "git_head": _git_head(), "timestamp": stamp,
               "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{a.mode} {f:20s} n={s['n']:5d} acc={s['accuracy']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
