#!/usr/bin/env python3
"""Tier 4 generalist confidence and AURC against the composed system (plan-adw-phase4-tier4 steps 11 and 15;
the quality scoping's Q1-Q5 inputs). Generalises `_tier2_c1_calib.py` to N domains and 3-hop chains.

    python3 scripts/dl385/_tier4_c1_calib.py <C1-CoT run dir or name under $CALLOSUM_SCRATCH/tier4/runs> --n N
        [--files n{N}_confab n{N}_joint_test2 n{N}_joint_test3] [--router oracle] [--T-from <select-t json>]
        [--sub final] [--dir $CALLOSUM_SCRATCH/tier4/compose] [--n-boot 1000] [--device cuda] [--batch 128]
        [--limit N] [--json PATH]

The generalist generates greedily as its eval does ("<r1>: <b1>. <r2>: <answer>", three parts for a 3-hop row;
`callosum.eval.scoring.cot_final` = the text after the last ": ") with the per-token top-2 probabilities. Its
confidence per row, over token segments of its own output: `hop1` (the first intermediate it names), `hop2` (the
second, 3-hop rows only; -inf otherwise), `final` (the answer), `all` (every generated token); per segment pmax_min,
logp_sum, margin_min (`_tier2_a_conf.py`'s statistics). Every score is swept and the best by AURC is named, the
most favourable generalist, so the comparison is conservative for C6-tau.

The composed arms are read from `_tier4_compose.py`'s preds (`--dir`/preds/, the tag of `callosum.eval.chain.preds_tag`):
c6 gated on logp_sum = C6-tau (pre-registered), c3soft at the chosen T (--T-from) gated on final_margin, c3argmax.
Rows are matched by id; the paired AURC differences (generalist best - C6-tau, generalist final_logp_sum - C6-tau,
generalist best - C3-soft) use the same subject-clustered bootstrap draws (`_tier2_risk_coverage.boot`, 95 %).
Accuracy by hops and by unknown hop is reported for both (Q3, Q4). A missing composed preds file is reported and the
generalist's own curves still land (exit 0 with "composed": null), so the stage can run before compose4.

Preds: <dir>/c1_conf/<condition>-s<seed>[-<sub>]-<file>.jsonl. fp16 on cuda, fp32 on cpu; never bf16.
Exit: 0 ok, 2 usage, 3 run or data missing.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from callosum.data.adapters import load_rows  # noqa: E402
from callosum.eval.chain import SCORES, preds_tag  # noqa: E402
from callosum.eval.scoring import cot_final, exact_match  # noqa: E402
from callosum.eval.tier1_eval import COT_NEW_TOKENS, load_run  # noqa: E402
from callosum.train.data import collate_prompt, encode, to_device  # noqa: E402
from callosum.train.trainees import load_tokenizer  # noqa: E402

SEGMENTS = ("hop1", "hop2", "final", "all")
STATS = ("pmax_min", "logp_sum", "margin_min")
C6_PRIMARY = "logp_sum"
SOFT_PRIMARY = "final_margin"


def _rc():
    spec = importlib.util.spec_from_file_location("rc2", Path(__file__).with_name("_tier2_risk_coverage.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _num(x) -> float:
    x = float(x)
    return float("-inf") if x != x else x


def segment_of(text: str, starts: list[int]) -> dict[str, list[int]]:
    """Token indices (by character start in the decoded continuation) of each segment of the first line
    "<r1>: <x1>. <r2>: <x2>[. <r3>: <x3>]": hop1 = x1 (when there are 2+ parts), hop2 = x2 (3+ parts), final = the
    last part's value, all = the whole line. A line without ": " is all-final."""
    line_end = text.find("\n")
    line_end = len(text) if line_end < 0 else line_end
    line = text[:line_end]
    parts, pos, spans = line.split(". "), 0, []
    for part in parts:
        colon = part.find(": ")
        spans.append((pos + colon + 2, pos + len(part)) if colon >= 0 else (pos, pos + len(part)))
        pos += len(part) + 2
    idx = lambda lo, hi: [i for i, c in enumerate(starts) if lo <= c < hi]  # noqa: E731
    seg = {"all": idx(0, line_end), "final": idx(*spans[-1])}
    seg["hop1"] = idx(*spans[0]) if len(parts) >= 2 else []
    seg["hop2"] = idx(*spans[1]) if len(parts) >= 3 else []
    return seg


def stats(p: torch.Tensor, idx: list[int]) -> dict[str, float]:
    """p: (T, 2) top-1 / top-2 probabilities of the generated tokens."""
    if not idx:
        return {s: float("-inf") for s in STATS}
    q = p[idx]
    return {"pmax_min": q[:, 0].min().item(), "logp_sum": q[:, 0].clamp_min(1e-12).log().sum().item(),
            "margin_min": (q[:, 0] - q[:, 1]).min().item()}


@torch.no_grad()
def score_rows(tr, tok, rows: list[dict], device, batch: int) -> tuple[list[dict], dict]:
    enc = encode(tok, rows, 128)
    out, t0, n_tok = [], time.time(), 0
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
            n_tok += len(keep)
            text, starts = "", []
            for k in keep:
                starts.append(len(text))
                text += tok.decode([ids[k]], skip_special_tokens=True)
            seg = segment_of(text, starts)
            p = probs[j, keep] if keep else probs[j, :0]
            sc = {f"{s}_{k}": v for s in SEGMENTS for k, v in stats(p, seg[s]).items()}
            out.append({"id": rid, "text": text, "answer": cot_final(text), **sc})
    wall = time.time() - t0
    return out, {"rows": len(out), "wall_s": round(wall, 2), "s_per_query": round(wall / max(1, len(out)), 4),
                 "gen_tokens_per_s": round(n_tok / max(wall, 1e-9), 1), "batch": batch}


def by_group(rows: list[dict], correct: dict[str, float]) -> dict:
    g: dict[str, list[float]] = {}
    for r in rows:
        if r["id"] not in correct:
            continue
        keys = [f"hops{r.get('hops')}", "unknown" if r.get("unknown_hop") else "known"]
        if r.get("unknown_hop"):
            keys.append(f"unknown_hop{r['unknown_hop']}")
        for k in keys:
            g.setdefault(k, []).append(correct[r["id"]])
    return {k: {"accuracy": round(sum(v) / len(v), 4), "n": len(v)} for k, v in sorted(g.items())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--router", default="oracle")
    ap.add_argument("--T-from", default=None)
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--sub", default="final", help="final, last or gpuh-<x> of a keep: best+final run")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    rc = _rc()
    run = Path(a.run) if Path(a.run).is_dir() else Path(_scratch()) / "tier4" / "runs" / a.run
    if not (run / "summary.json").is_file():
        print(f"c1calib4: no run at {run}", file=sys.stderr)
        return 3
    d = Path(a.dir or os.path.join(_scratch(), "tier4", "compose"))
    files = a.files or [f"n{a.n}_confab", f"n{a.n}_joint_test2", f"n{a.n}_joint_test3"]
    temp = float(json.loads(Path(a.T_from).read_text())["T"]) if a.T_from else a.T
    cfg, summary, tr = load_run(run, a.device, a.sub)
    tok = load_tokenizer(cfg.tokenizer or next(iter(cfg.models.values())))
    tok.padding_side = "left"
    tag = f"{cfg.condition}-s{summary['seed']}" + (f"-{a.sub}" if a.sub != "final" else "")
    report = {"run": str(run), "condition": cfg.condition, "seed": summary["seed"], "sub": a.sub, "n": a.n,
              "router": a.router, "T": temp, "files": {}}
    print(f"c1calib4: run={run.name} sub={a.sub} n={a.n} router={a.router} T={temp} files={files}", flush=True)
    for f in files:
        path = Path(cfg.data_dir) / f"{f}.jsonl"
        if not path.is_file():
            print(f"c1calib4: no data file {path}", file=sys.stderr)
            return 3
        rows = load_rows(path)[: a.limit]
        gold = {r["id"]: r["answer"] for r in rows}
        meta = {r["id"]: r for r in rows}
        mine_l, timing = score_rows(tr, tok, rows, a.device, a.batch)
        mine = {x["id"]: x for x in mine_l}
        outp = d / "c1_conf" / f"{tag}-{f}.jsonl"
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text("".join(json.dumps(x) + "\n" for x in mine_l))
        c1 = {i: float(exact_match(mine[i]["answer"], gold[i])) for i in mine}
        names = [f"{sg}_{st}" for sg in SEGMENTS for st in STATS]
        rep: dict = {"n": len(mine), "generalist_accuracy": round(sum(c1.values()) / max(1, len(c1)), 4),
                     "generalist_by": by_group(rows, c1), "timing": timing, "composed": None}
        # composed arms (compose4 preds), matched by id
        arms = {"c6": d / "preds" / f"{preds_tag('c6', a.n, a.router)}-{f}.jsonl",
                "c3argmax": d / "preds" / f"{preds_tag('c3argmax', a.n, a.router)}-{f}.jsonl"}
        if temp is not None:
            arms["c3soft"] = d / "preds" / f"{preds_tag('c3soft', a.n, a.router, temp)}-{f}.jsonl"
        recs = {arm: {r["id"]: r for r in _jsonl(p)} for arm, p in arms.items() if p.is_file()}
        missing = [str(p) for arm, p in arms.items() if arm not in recs]
        if missing:
            print(f"c1calib4: composed preds missing (generalist curves only): {missing}", file=sys.stderr)
        ids = sorted(set(mine) & set.intersection(*(set(r) for r in recs.values()))) if "c6" in recs else sorted(mine)
        keys = [[meta[i].get("subject")] for i in ids]
        c1v = [c1[i] for i in ids]
        curves: dict = {f"C1-CoT/{nm}": ([_num(mine[i][nm]) for i in ids], c1v) for nm in names}
        curves["C1-CoT/oracle"] = (c1v, c1v)
        best1 = min(names, key=lambda nm: rc.aurc(*curves[f"C1-CoT/{nm}"]))
        rep["best_generalist_score"] = best1
        main_names = {f"C1-CoT/{best1}", "C1-CoT/final_logp_sum", "C1-CoT/all_logp_sum"}
        pairs: list[tuple[str, str]] = []
        if "c6" in recs:
            comp: dict = {"accuracy": {}, "by": {}, "best_score": {}}
            for arm, rr in recs.items():
                cv = [float(rr[i]["correct"]) for i in ids]
                comp["accuracy"][arm] = round(sum(cv) / max(1, len(cv)), 4)
                comp["by"][arm] = by_group(rows, {i: float(rr[i]["correct"]) for i in ids})
                for s in (*SCORES, "final_margin", "final_logp"):
                    curves[f"{arm}/{s}"] = ([_num(rr[i]["scores"][s]) for i in ids], cv)
                comp["best_score"][arm] = min((*SCORES, "final_margin", "final_logp"),
                                              key=lambda s: rc.aurc(*curves[f"{arm}/{s}"]))
            ref = f"c6/{C6_PRIMARY}"
            main_names |= {ref, f"c6/{comp['best_score']['c6']}"}
            pairs = [(f"C1-CoT/{best1}", ref), ("C1-CoT/final_logp_sum", ref), ("C1-CoT/all_logp_sum", ref)]
            if comp["best_score"]["c6"] != C6_PRIMARY:  # the generalist's best against C6's best (post hoc, labelled)
                pairs.append((f"C1-CoT/{best1}", f"c6/{comp['best_score']['c6']}"))
            if "c3soft" in recs:
                soft = f"c3soft/{SOFT_PRIMARY}"
                main_names |= {soft, f"c3soft/{comp['best_score']['c3soft']}"}
                pairs += [(f"C1-CoT/{best1}", soft), (soft, ref)]
            rep["composed"] = comp
        rep["curves"] = {}
        for nm, (sc, c) in curves.items():
            rep["curves"][nm] = {"aurc": round(rc.aurc(sc, c), 4),
                                 "sel_acc": {str(cv): round(rc.at_cov(sc, c, cv), 4) for cv in rc.COVERAGES}}
        rep["aurc_ci"] = rc.boot({nm: curves[nm] for nm in sorted(main_names)}, keys, pairs, a.n_boot)
        rep["pairs"] = [f"{x} - {y}" for x, y in pairs]
        report["files"][f] = rep
        print(f"== {f} (n={len(ids)}; generalist acc {rep['generalist_accuracy']}; best score {best1}; "
              f"composed acc {rep['composed'] and rep['composed']['accuracy']}; {timing})")
        for nm in sorted(main_names):
            v = rep["curves"][nm]
            print(f"  {nm:26s} AURC {v['aurc']:.4f} {rep['aurc_ci'].get(nm, '')}  sel_acc {v['sel_acc']}")
        for x, y in pairs:
            print(f"  {x} - {y}: {rep['aurc_ci'][f'{x} - {y}']}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
