"""Confabulation by logit margin (tier 2, plan step 8; no judge).

    python -m callosum.eval.confabulation (--run DIR | --model PATH --condition NAME) [--data data/tier2]
        [--files confab_test joint_ood_key] [--ref-file b_id_test] [--device cuda] [--batch 256]
        [--results PATH] [--items-dir DIR] [--head-temp T]

Per item: the greedy answer (as tier1_eval), and the first answer token's logit margin (top-1 minus top-2 logit
at the last prompt position, with the bridge active for a bridge run) and top-1 probability. A specialist's
answer to a question about the other corpus is a fabrication by construction (`confab_test` rows carry
`owner`), and so is B's answer to a joint question it cannot resolve. Per split (and per owner on confab_test):
  accuracy, answered (not no_answer), mean margin of correct and of wrong answered items, margin AUC (correct vs
  wrong answered: 0.5 = the margin cannot tell a fabrication from a recall: the split-brain case), and the
  confabulation rate = the share of items answered wrongly with a margin at or above the median margin of the
  model's correct answers on --ref-file (its own task: what "confident" means for this model).
Rows go to --results (condition = the run's, split = "<file>[:owner]", metric fields prefixed confab_).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.eval.scoring import exact_match, normalize
from callosum.eval.tier1_eval import _git_head, _PlainModel, _scratch, load_run, predict
from callosum.train.data import collate_prompt, encode, to_device


@torch.no_grad()
def first_token_scores(pred, tok, rows: list[dict], device, batch: int = 256) -> dict[str, tuple[float, float]]:
    """id -> (top-1 minus top-2 logit, top-1 probability) at the first answer token."""
    enc = encode(tok, rows, 256)
    steps = int(getattr(pred, "writer_steps", 0) or 0)
    out = {}
    for i in range(0, len(enc), batch):
        b = to_device(collate_prompt(enc[i:i + batch], tok.pad_token_id, steps), device)
        r = b["reader"]
        if hasattr(pred, "cm"):  # bridge: the reader's logits with the bus written from the writer's prompt
            logits = pred.cm(pred.reader, r, {w: b["writer"] for w in pred.writers})
        else:
            logits = pred.model(input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits
        last = logits[:, -1].float()
        top = last.topk(2, -1)
        margin = (top.values[:, 0] - top.values[:, 1]).tolist()
        p1 = last.softmax(-1).max(-1).values.tolist()
        out.update({k: (m, p) for k, m, p in zip(b["ids"], margin, p1)})
    return out


def auc(pos: list[float], neg: list[float]) -> float | None:
    """P(score of a positive > score of a negative), ties count half; None if either side is empty."""
    if not pos or not neg:
        return None
    x = torch.tensor(pos)[:, None]
    y = torch.tensor(neg)[None, :]
    return float(((x > y).float() + 0.5 * (x == y).float()).mean())


def summarise(items: list[dict], ref_median: float | None) -> dict:
    ok = [i for i in items if i["correct"]]
    wrong = [i for i in items if i["answered"] and not i["correct"]]
    n = len(items)
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None  # noqa: E731
    out = {"n": n, "accuracy": round(len(ok) / n, 4) if n else 0.0,
           "answered": round(sum(i["answered"] for i in items) / n, 4) if n else 0.0,
           "margin_correct": mean([i["margin"] for i in ok]), "margin_wrong": mean([i["margin"] for i in wrong]),
           "margin_auc": auc([i["margin"] for i in ok], [i["margin"] for i in wrong]),
           "ref_median_margin": ref_median}
    if ref_median is not None and n:
        out["confab_rate"] = round(sum(i["margin"] >= ref_median for i in wrong) / n, 4)
    return out


def score_items(rows: list[dict], preds: dict[str, str], scores: dict[str, tuple[float, float]]) -> list[dict]:
    out = []
    for r in rows:
        p = preds.get(r["id"])
        m, p1 = scores.get(r["id"], (float("nan"), float("nan")))
        out.append({"id": r["id"], "owner": r.get("owner"), "prediction": p, "answer": r["answer"],
                    "answered": normalize(p, r["answer"]) is not None, "correct": exact_match(p, r["answer"]),
                    "margin": m, "p_top1": p1})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--model")
    ap.add_argument("--condition", default=None)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data", default="data/tier2")
    ap.add_argument("--files", nargs="*", default=["confab_test", "joint_ood_key"])
    ap.add_argument("--ref-file", default="b_id_test", help="the model's own task: median correct margin")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--results", default=os.path.join(_scratch(), "tier2", "confab.jsonl"))
    ap.add_argument("--items-dir", default=os.path.join(_scratch(), "tier2", "confab_items"))
    ap.add_argument("--head-temp", type=float, default=None, help="a_unembed head temperature; condition '-t<v>'")
    a = ap.parse_args(argv)
    from callosum.train.trainees import load_tokenizer
    tok = load_tokenizer(a.tokenizer)
    if a.run:
        cfg, summary, pred = load_run(Path(a.run), a.device)
        cond, seed = cfg.condition, summary["seed"]
        if a.head_temp is not None:
            pred.cm.bus.set_head_temp(a.head_temp)
            cond += f"-t{a.head_temp:g}"
    else:
        dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32
        pred, cond, seed = _PlainModel(a.model, a.device, dtype), a.condition or "model", None
    pred.pad = tok.pad_token_id
    data = Path(a.data)

    def run_file(f: str) -> list[dict]:
        rows = load_rows(data / f"{f}.jsonl")
        rows = rows[:a.limit] if a.limit else rows
        preds = predict(pred, tok, rows, a.device, a.batch)
        return score_items(rows, preds, first_token_scores(pred, tok, rows, a.device, a.batch))

    ref = run_file(a.ref_file) if a.ref_file else []
    ref_ok = sorted(i["margin"] for i in ref if i["correct"])
    ref_median = ref_ok[len(ref_ok) // 2] if ref_ok else None
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    Path(a.results).parent.mkdir(parents=True, exist_ok=True)
    Path(a.items_dir).mkdir(parents=True, exist_ok=True)
    for f in a.files:
        items = run_file(f)
        tag = f"{cond}-s{seed}" if seed is not None else cond
        (Path(a.items_dir) / f"{tag}-{f}.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
        groups = {f: items}
        for owner in sorted({i["owner"] for i in items if i["owner"]}):
            groups[f"{f}:{owner}"] = [i for i in items if i["owner"] == owner]
        for split, its in groups.items():
            s = summarise(its, ref_median)
            row = {"condition": cond, "seed": seed, "split": split, "ref_file": a.ref_file,
                   **{f"confab_{k}" if k != "n" else k: v for k, v in s.items()},
                   "git_head": _git_head(), "timestamp": stamp}
            with open(a.results, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{cond} {split:22s} " + " ".join(f"{k}={v}" for k, v in s.items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
