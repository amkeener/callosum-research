#!/usr/bin/env python3
"""Tier 4 specialists' known-vs-unknown confidence AUC (Ender 2026-11-01: "run the known-vs-unknown confidence AUC
per specialist; retrain with more unknown rows only if that fails").

    python3 scripts/dl385/_tier4_spec_conf.py [--n 8] [--runs $CALLOSUM_SCRATCH/tier4/runs/spec-d{k}-tier4-s0]
        [--data data/tier4] [--device cuda] [--batch 256] [--limit N] [--out $CALLOSUM_SCRATCH/tier4/compose/spec_conf]
        [--json PATH]

C6-tau abstains on the specialist's confidence, not on an explicit "unknown" answer, so what matters is whether each
specialist's confidence separates subjects it knows (d{k}_id_test: trained subjects, held-out phrasing) from subjects
nobody knows (d{k}_unknown_test). Each specialist k < n generates greedily on both files (the eval's prompt, 16 new
tokens) with the per-token top-2 probabilities; per row, over the generated answer tokens (eos / pad excluded; no
token = -inf on every score), `_tier2_a_conf.py`'s statistics: pmax_min, pmax_mean, logp_sum, margin_min, neg_ent.
Per specialist: accuracy on id_test, the fraction of unknown_test answered "unknown", and per score the AUC of known
(positive) vs unknown (negative), rank-based (Mann-Whitney, ties count half), plus the best score; then the pooled
AUC over all specialists' rows.

Pre-stated bar: best-score AUC >= 0.85 for every specialist = confidence separates known from unknown, no retrain;
below = flagged (retrain that specialist with more unknown rows). Per-row JSONL: <out>/spec-d{k}-<file>.jsonl.
fp16 on cuda, fp32 on cpu; never bf16. Exit: 0 ok, 3 run or data missing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from callosum.data.adapters import load_rows  # noqa: E402
from callosum.eval.scoring import exact_match  # noqa: E402
from callosum.eval.tier1_eval import load_run  # noqa: E402
from callosum.train.data import collate_prompt, encode, to_device  # noqa: E402
from callosum.train.trainees import load_tokenizer  # noqa: E402

SCORES = ("pmax_min", "pmax_mean", "logp_sum", "margin_min", "neg_ent")
FILES = ("id_test", "unknown_test")
BAR = 0.85
NEW_TOKENS = 16


def auc(pos: list[float], neg: list[float]) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie), rank-based (Mann-Whitney U / (n_pos n_neg)); nan if a side is empty."""
    if not pos or not neg:
        return float("nan")
    order = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg], key=lambda x: x[0])
    rank_sum, i = 0.0, 0
    while i < len(order):
        j = i
        while j < len(order) and order[j][0] == order[i][0]:
            j += 1
        avg = (i + 1 + j) / 2  # average 1-based rank of the tie block [i, j)
        rank_sum += avg * sum(lab for _, lab in order[i:j])
        i = j
    n_pos = len(pos)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * len(neg))


@torch.no_grad()
def score_rows(model, tok, rows: list[dict], device, batch: int) -> list[dict]:
    enc = encode(tok, rows, 128)
    out = []
    for i in range(0, len(enc), batch):
        b = to_device(collate_prompt(enc[i:i + batch], tok.pad_token_id), device)
        r = b["reader"]
        g = model.generate(input_ids=r["input_ids"], attention_mask=r["attention_mask"], max_new_tokens=NEW_TOKENS,
                           do_sample=False, pad_token_id=tok.pad_token_id, output_scores=True,
                           return_dict_in_generate=True)
        seq = g.sequences[:, r["input_ids"].shape[1]:]
        probs = torch.stack([s.float().softmax(-1) for s in g.scores], 1)  # (B, T, V)
        top = probs.topk(2, -1).values
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
        for j, rid in enumerate(b["ids"]):
            ids = seq[j].tolist()
            keep = [k for k, t in enumerate(ids) if t not in (tok.pad_token_id, tok.eos_token_id)]
            text = tok.decode([ids[k] for k in keep], skip_special_tokens=True)
            rec = {"id": rid, "text": text, "n_tok": len(keep)}
            if not keep:
                rec.update({s: float("-inf") for s in SCORES})
            else:
                pm, mg, en = top[j, keep, 0], top[j, keep, 0] - top[j, keep, 1], ent[j, keep]
                rec.update({"pmax_min": pm.min().item(), "pmax_mean": pm.mean().item(),
                            "logp_sum": pm.clamp_min(1e-12).log().sum().item(), "margin_min": mg.min().item(),
                            "neg_ent": -en.mean().item()})
            out.append(rec)
    return out


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--runs", default=None, help="specialist run dir template with {k}")
    ap.add_argument("--data", default="data/tier4")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    tmpl = a.runs or os.path.join(_scratch(), "tier4", "runs", "spec-d{k}-tier4-s0")
    out = Path(a.out or os.path.join(_scratch(), "tier4", "compose", "spec_conf"))
    runs = [Path(tmpl.format(k=k)) for k in range(a.n)]
    data = {(k, f): Path(a.data) / f"d{k}_{f}.jsonl" for k in range(a.n) for f in FILES}
    missing = [str(p) for p in runs if not (p / "run_config.json").is_file()] + \
        [str(p) for p in data.values() if not p.is_file()]
    if missing:
        print(f"specconf4: missing inputs: {missing}", file=sys.stderr)
        return 3
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"n": a.n, "bar": BAR, "scores": list(SCORES), "specialists": {}}
    pooled: dict = {s: ([], []) for s in SCORES}
    print(f"specconf4: n={a.n} runs={tmpl} data={a.data} bar: best AUC >= {BAR} per specialist", flush=True)
    print(f"{'spec':6s} {'acc_id':>7s} {'unk_say':>8s} " + " ".join(f"{s:>10s}" for s in SCORES) + "  best")
    for k, run in enumerate(runs):
        cfg, _, tr = load_run(run, a.device)
        tok = load_tokenizer(cfg.tokenizer or next(iter(cfg.models.values())))
        tok.padding_side = "left"
        tr.pad = tok.pad_token_id
        recs: dict[str, list[dict]] = {}
        for f in FILES:
            rows = load_rows(data[(k, f)])[: a.limit]
            recs[f] = score_rows(tr.model, tok, rows, a.device, a.batch)
            for rec, row in zip(recs[f], rows):
                rec["correct"] = exact_match(rec["text"], row["answer"])
                rec["says_unknown"] = exact_match(rec["text"], "unknown")
            (out / f"spec-d{k}-{f}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs[f]))
        aucs = {s: auc([x[s] for x in recs["id_test"]], [x[s] for x in recs["unknown_test"]]) for s in SCORES}
        for s in SCORES:
            pooled[s][0].extend(x[s] for x in recs["id_test"])
            pooled[s][1].extend(x[s] for x in recs["unknown_test"])
        best = max(SCORES, key=lambda s: aucs[s])
        rep = {"run": str(run), "n_id": len(recs["id_test"]), "n_unknown": len(recs["unknown_test"]),
               "accuracy_id": round(sum(x["correct"] for x in recs["id_test"]) / max(1, len(recs["id_test"])), 4),
               "unknown_says_unknown": round(sum(x["says_unknown"] for x in recs["unknown_test"])
                                             / max(1, len(recs["unknown_test"])), 4),
               "no_token": sum(x["n_tok"] == 0 for f in FILES for x in recs[f]),
               "auc": {s: round(v, 4) for s, v in aucs.items()}, "best_score": best,
               "best_auc": round(aucs[best], 4), "passes": aucs[best] >= BAR}
        report["specialists"][f"d{k}"] = rep
        print(f"d{k:<5d} {rep['accuracy_id']:7.3f} {rep['unknown_says_unknown']:8.3f} "
              + " ".join(f"{aucs[s]:10.4f}" for s in SCORES) + f"  {best} {'ok' if rep['passes'] else 'FLAGGED'}",
              flush=True)
        del tr
        if torch.device(a.device).type == "cuda":
            torch.cuda.empty_cache()
    report["pooled_auc"] = {s: round(auc(*pooled[s]), 4) for s in SCORES}
    flagged = [d for d, r in report["specialists"].items() if not r["passes"]]
    report["flagged"] = flagged
    report["verdict"] = ("confidence separates known from unknown for every specialist; no retrain" if not flagged
                         else f"flagged (best AUC < {BAR}): {flagged}; retrain these with more unknown rows")
    print(f"pooled {'':16s} " + " ".join(f"{report['pooled_auc'][s]:10.4f}" for s in SCORES))
    print(f"specconf4: {report['verdict']}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
