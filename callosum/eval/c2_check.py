"""C2 sanity check for tier 1: no-bridge baselines must score near zero on A+B.

Trivial baselines run on yoga; `--model` probes a real checkpoint (dl385, or CPU with --device cpu).

    python -m callosum.eval.c2_check --baseline majority|random|oracle-a|oracle-b [--print]
    python -m callosum.eval.c2_check --model Qwen/Qwen3-0.6B --probe zero-shot|keys-in-context \
        [--limit 500] [--device cuda|cpu]

Baselines: majority (most common train answer of the row's family), random (seeded draw from that
family's train answers), oracle-a (a pure-A guess: the value of the row's first key; A rows get
their value), oracle-b (a pure-B guess: the expression with every key read as 0). Each writes
experiments/results/tier1-c2-check-<name>.jsonl, one row per split.

Exit: 0 ok, 2 usage, 3 data missing, 5 model unavailable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from callosum.data.adapters import load_rows
from callosum.data.tier1 import FILE_ORDER
from callosum.eval.scoring import score_rows

KEY = re.compile(r"K\d{4}")
TEST_FILES = [f for f in FILE_ORDER if not f.endswith("_train")]


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _family(name: str) -> str:
    return name.split("_", 1)[0]


def _expr_value(expr: str, kv: dict[str, int]) -> int | None:
    try:
        return eval(KEY.sub(lambda m: str(kv.get(m.group(0), 0)), expr), {"__builtins__": {}})
    except (ZeroDivisionError, SyntaxError, TypeError):
        return None


def baseline_preds(baseline: str, split: str, rows: list[dict], train: dict[str, list[dict]],
                   values: dict[str, int], seed: int = 0) -> dict[str, str | None]:
    """Predictions of one trivial baseline for the rows of test file `split` (e.g. joint_ood_key)."""
    fam = _family(split)
    if baseline == "majority":
        top = Counter(r["answer"] for r in train[fam]).most_common(1)[0][0]
        return {r["id"]: top for r in rows}
    if baseline == "random":
        rng = random.Random(f"{seed}:{fam}")
        pool = [r["answer"] for r in train[fam]]
        return {r["id"]: rng.choice(pool) for r in rows}
    if baseline == "oracle-a":
        return {r["id"]: (str(values[r["keys"][0]]) if r["keys"] else None) for r in rows}
    if baseline == "oracle-b":
        out: dict[str, str | None] = {}
        for r in rows:
            v = _expr_value(r["expr"], {})
            out[r["id"]] = None if v is None else str(v)
        return out
    raise ValueError(baseline)


def _write(out: Path, rows: list[dict]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run_baseline(baseline: str, data: Path, out_dir: Path, seed: int = 0) -> list[dict]:
    train = {fam: load_rows(data / f"{fam}_train.jsonl") for fam in ("a", "b", "joint")}
    values = {r["key"]: r["value"] for r in load_rows(data / "keys.jsonl")}
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    results = []
    for name in TEST_FILES:
        path = data / f"{name}.jsonl"
        rows = load_rows(path)
        s = score_rows(rows, baseline_preds(baseline, name, rows, train, values, seed))
        results.append({"split": name, "baseline": baseline, "n": s["n"],
                        "accuracy": round(s["accuracy"], 4), "no_answer": s["no_answer"],
                        "data_sha256": _sha_file(path), "timestamp": stamp})
    _write(out_dir / f"tier1-c2-check-{baseline}.jsonl", results)
    return results


# ---------------------------------------------------------------- real-model probe


def _keys_context(row: dict, values: dict[str, int]) -> str:
    seen = list(dict.fromkeys(row["keys"]))
    return ", ".join(f"{k} = {values[k]}" for k in seen) + ". "


def run_model(model_id: str, probe: str, data: Path, out_dir: Path, limit: int | None,
              device: str, batch: int = 32, max_new_tokens: int = 16) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    values = {r["key"]: r["value"] for r in load_rows(data / "keys.jsonl")}
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def prompt(row: dict) -> str:
        q = row["question"]
        if probe == "keys-in-context" and row["keys"]:
            q = _keys_context(row, values) + q
        msgs = [{"role": "user", "content": q + " Answer with the integer only."}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    results = []
    slug = model_id.rstrip("/").split("/")[-1].lower()
    for name in TEST_FILES:
        path = data / f"{name}.jsonl"
        rows = load_rows(path)[:limit] if limit else load_rows(path)
        preds: dict[str, str] = {}
        t0 = time.time()
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            enc = tok([prompt(r) for r in chunk], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            preds.update({r["id"]: t for r, t in zip(chunk, texts)})
        s = score_rows(rows, preds)
        results.append({"split": name, "baseline": f"{slug}-{probe}", "model": model_id,
                        "probe": probe, "n": s["n"], "accuracy": round(s["accuracy"], 4),
                        "no_answer": s["no_answer"], "data_sha256": _sha_file(path),
                        "limit": limit, "device": device, "max_new_tokens": max_new_tokens, "seconds": round(time.time() - t0, 1),
                        "timestamp": stamp})
        print(f"{name:20s} n={s['n']:5d} acc={s['accuracy']:.4f}", flush=True)
    _write(out_dir / f"tier1-c2-check-{slug}-{probe}.jsonl", results)
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--baseline", choices=["majority", "random", "oracle-a", "oracle-b"])
    g.add_argument("--model", help="HF id or local path")
    ap.add_argument("--probe", choices=["zero-shot", "keys-in-context"], default="zero-shot")
    ap.add_argument("--data", default="data/tier1")
    ap.add_argument("--out", default="experiments/results")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=16,
                    help="16 suits trained specialists; an untrained base model reasons step by "
                         "step and needs ~256, else the last integer scored is an operand")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    missing = [f for f in TEST_FILES + ["a_train", "b_train", "joint_train", "keys"]
               if not (data / f"{f}.jsonl").is_file()]
    if a.print:
        what = a.baseline or f"{a.model} probe={a.probe} limit={a.limit} device={a.device}"
        print(f"c2_check: {what}; data {data} ({'missing ' + str(missing) if missing else 'ok'}); "
              f"splits {TEST_FILES}; out {out}")
        return 0
    if missing:
        print(f"c2_check: data missing under {data}: {missing}", file=sys.stderr)
        return 3
    if a.baseline:
        for r in run_baseline(a.baseline, data, out, a.seed):
            print(f"{r['split']:20s} n={r['n']:5d} acc={r['accuracy']:.4f}")
        return 0
    try:
        run_model(a.model, a.probe, data, out, a.limit, a.device, max_new_tokens=a.max_new_tokens)
    except (OSError, ImportError) as e:
        print(f"c2_check: model unavailable: {e}", file=sys.stderr)
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
