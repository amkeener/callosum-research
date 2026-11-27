#!/usr/bin/env python3
"""Tier 2 C1-CoT calibration (Ender 2026-10-31): does keeping the specialists separate buy calibration?

    python3 scripts/dl385/_tier2_c1_calib.py <C1-CoT run dir> [--scratch ./scratch/tier2]
        [--files confab_fresh] [--argmax c3argmax] [--n-boot 1000] [--device cuda] [--batch 256] [--json PATH]

C1-CoT's greedy generation (as its eval: "<r1>: <bridge>. <r2>: <answer>") with the per-token distributions. Its
answer = the text after the last ": " (callosum.eval.scoring.cot_final), correct as scored by its eval. Its
confidence, per row, over three token segments of its own output: `hop1` (the intermediate it names: the closest
analogue of A2's confidence), `final` (the answer after the last ": "), `all` (every generated token); per segment
pmax_min, logp_sum, margin_min (as `_tier2_a_conf.py`). Every C1-CoT score is swept and the best by AURC is named:
the most favourable generalist, so the comparison is conservative for C6-tau. C6-tau = `_tier2_risk_coverage.py`'s
best (C3-argmax's answers gated on A2's confidence). Paired AURC difference on the same rows, person-clustered
bootstrap (95 %). C6-tau's AURC below C1-CoT's beyond the interval = a calibration advantage of the composed system.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from callosum.data.adapters import load_rows  # noqa: E402
from callosum.eval.scoring import cot_final, exact_match  # noqa: E402
from callosum.eval.tier1_eval import COT_NEW_TOKENS, load_run  # noqa: E402
from callosum.train.data import collate_prompt, encode, to_device  # noqa: E402
from callosum.train.trainees import load_tokenizer  # noqa: E402

SEGMENTS = ("hop1", "final", "all")
STATS = ("pmax_min", "logp_sum", "margin_min")


def _rc():
    spec = importlib.util.spec_from_file_location("rc", Path(__file__).with_name("_tier2_risk_coverage.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def segment_of(text: str, starts: list[int]) -> dict[str, list[int]]:
    """Token indices (by character start in the decoded continuation) of each segment."""
    line_end = text.find("\n")
    line_end = len(text) if line_end < 0 else line_end
    first, last = text.find(": "), text[:line_end].rfind(": ")
    hop_end = text.rfind(". ", 0, last) if last > first >= 0 else -1
    seg = {"all": [i for i, c in enumerate(starts) if c < line_end]}
    seg["final"] = [i for i, c in enumerate(starts) if last >= 0 and last + 1 <= c < line_end] if last >= 0 else seg["all"]
    seg["hop1"] = [i for i, c in enumerate(starts) if first + 1 <= c < hop_end] if hop_end > first >= 0 else []
    return seg


def stats(p: torch.Tensor, idx: list[int]) -> dict[str, float]:
    """p: (T, 2) top-1 / top-2 probabilities of the generated tokens."""
    if not idx:
        return {s: float("-inf") for s in STATS}
    q = p[idx]
    return {"pmax_min": q[:, 0].min().item(), "logp_sum": q[:, 0].clamp_min(1e-12).log().sum().item(),
            "margin_min": (q[:, 0] - q[:, 1]).min().item()}


@torch.no_grad()
def score_rows(tr, tok, rows: list[dict], device, batch: int) -> list[dict]:
    enc = encode(tok, rows, 128)
    out = []
    for i in range(0, len(enc), batch):
        b = to_device(collate_prompt(enc[i:i + batch], tok.pad_token_id), device)
        r = b["reader"]
        g = tr.model.generate(input_ids=r["input_ids"], attention_mask=r["attention_mask"],
                              max_new_tokens=COT_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id,
                              output_scores=True, return_dict_in_generate=True)
        n_in = r["input_ids"].shape[1]
        seq = g.sequences[:, n_in:]
        probs = torch.stack([s.float().softmax(-1).topk(2, -1).values for s in g.scores], 1)  # (B, T, 2)
        for j, rid in enumerate(b["ids"]):
            ids = seq[j].tolist()
            keep = [k for k, t in enumerate(ids) if t not in (tok.pad_token_id, tok.eos_token_id)]
            text, starts = "", []
            for k in keep:
                starts.append(len(text))
                text += tok.decode([ids[k]], skip_special_tokens=True)
            seg = segment_of(text, starts)
            p = probs[j, keep] if keep else probs[j, :0]
            sc = {f"{s}_{k}": v for s in SEGMENTS for k, v in stats(p, seg[s]).items()}
            out.append({"id": rid, "text": text, "answer": cot_final(text), **sc})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--scratch", default="./scratch/tier2")
    ap.add_argument("--files", nargs="*", default=["confab_fresh"])
    ap.add_argument("--argmax", default="c3argmax")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    rc = _rc()
    cfg, summary, tr = load_run(Path(a.run), a.device)
    tok = load_tokenizer(cfg.tokenizer or next(iter(cfg.models.values())))
    tok.padding_side = "left"
    s = Path(a.scratch)
    report = {}
    for f in a.files:
        rows = load_rows(Path(cfg.data_dir) / f"{f}.jsonl")
        gold = {r["id"]: r["answer"] for r in rows}
        mine = {x["id"]: x for x in score_rows(tr, tok, rows, a.device, a.batch)}
        outp = s / "c1_conf" / f"{cfg.condition}-s{summary['seed']}-{f}.jsonl"
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text("".join(json.dumps(x) + "\n" for x in mine.values()))
        arg = {i["id"]: i for i in rc._jsonl(s / "confab_items" / f"{a.argmax}-s0-{f}.jsonl")}
        ac = {i["id"]: i for i in rc._jsonl(s / "a_conf" / f"{a.argmax}-aconf-{f}.jsonl")}
        keys = {r["id"]: r["keys"] for r in rc._jsonl(s / "preds" / f"{a.argmax}-k1-s0-{f}.jsonl")}
        ids = [i for i in arg if i in ac and i in keys and i in mine]
        ca = [float(arg[i]["correct"]) for i in ids]
        c1 = [float(exact_match(mine[i]["answer"], gold[i])) for i in ids]
        curves = {f"C6-tau/{sc}": ([ac[i][sc] for i in ids], ca) for sc in rc.A_SCORES}
        best6 = min(rc.A_SCORES, key=lambda sc: rc.aurc(*curves[f"C6-tau/{sc}"]))
        names = [f"{sg}_{st}" for sg in SEGMENTS for st in STATS]
        for n in names:
            curves[f"C1-CoT/{n}"] = ([mine[i][n] for i in ids], c1)
        best1 = min(names, key=lambda n: rc.aurc(*curves[f"C1-CoT/{n}"]))
        curves["oracle-C1-CoT"] = (c1, c1)
        rep = {"n": len(ids), "c1cot_accuracy": round(sum(c1) / len(c1), 4),
               "c6tau_accuracy": round(sum(ca) / len(ca), 4), "best_c6tau_score": best6,
               "best_c1cot_score": best1, "curves": {}}
        for n, (sc, c) in curves.items():
            rep["curves"][n] = {"aurc": round(rc.aurc(sc, c), 4),
                                "sel_acc": {str(cv): round(rc.at_cov(sc, c, cv), 4) for cv in rc.COVERAGES}}
        main_curves = {n: curves[n] for n in (f"C6-tau/{best6}", f"C1-CoT/{best1}", "C1-CoT/hop1_pmax_min")}
        pairs = [(f"C1-CoT/{best1}", f"C6-tau/{best6}"), ("C1-CoT/hop1_pmax_min", f"C6-tau/{best6}")]
        rep["aurc_ci"] = rc.boot(main_curves, [keys[i] for i in ids], pairs, a.n_boot)
        report[f] = rep
        print(f"== {f} (n={len(ids)}; acc C1-CoT {rep['c1cot_accuracy']} / C6-tau answers {rep['c6tau_accuracy']})")
        for n, v in rep["curves"].items():
            print(f"  {n:24s} AURC {v['aurc']:.4f} {rep['aurc_ci'].get(n, '')}  sel_acc {v['sel_acc']}")
        for x, y in pairs:
            print(f"  {x} - {y}: {rep['aurc_ci'][f'{x} - {y}']}")
    if a.json:
        Path(a.json).write_text(json.dumps(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
