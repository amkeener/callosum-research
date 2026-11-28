#!/usr/bin/env python3
"""Tier 4 composition (plan-adw-phase4-tier4 steps 8 and 11; eval only, nothing trains): the N-way multi-hop
executor (callosum.eval.chain) over the N-world's frozen specialists.

    python3 scripts/dl385/_tier4_compose.py --n N [--router oracle|<router run dir or name>]
        [--arm c6 c3soft c3argmax c6o c2 shuf] [--files n{N}_joint_test2 n{N}_joint_test3 n{N}_confab]
        [--T 0.5 0.7 1 1.5 2 | --T-from <select-t json>] [--shuffle] [--writer-prompt prefix|phrase]
        [--writer-unknown] [--steps 4] [--data data/tier4] [--specs <template with {k}>]
        [--spec-override K=PATH ...] [--tag TAG] [--device cuda] [--batch 128] [--limit N] [--seed 0] [--out DIR]
        [--json PATH] [--gate [--recall-file id_test]] [--print]

Per (arm, T, file): preds JSONL at <out>/preds/<arm>[-t<T>][-shuf]-<router>-n<N>-<file>.jsonl (one row per chain:
pred, correct, writer confidence scores and the final reader's margin, per-hop route / route_ok / writer name /
name_ok / hop scores, the first failed hop and its kind), a results row appended to <out>/results.jsonl, and the
summary (accuracy, per-hop router top-1 and writer step accuracy, first-failure split, accuracy by hops and unknown
hop) in --json. T applies to c3soft only (one run per value); --T-from reads {"T": x} from
`_tier4_risk_coverage.py select-t`. When c6 and c3argmax both run, their row agreement is reported (tier 2's F1
check: C3-argmax = text). Specialists: --specs with {k} (default $CALLOSUM_SCRATCH/tier4/runs/spec-d{k}-tier4-s0/
final), k = 0..N-1; --spec-override K=PATH (repeatable) replaces specialist K's path (a directory, or a run name
looked up as $CALLOSUM_SCRATCH/tier4/runs/<name>/final: the domain update's spec-d0v2-tier4-s0, plan step 14).
A --router that is not a directory is looked up under $CALLOSUM_SCRATCH/tier4/runs/; its final/ is loaded. --tag
suffixes the router part of every preds tag (oracle.v1, <router>.v2) so evals of other specialist sets on the same
files (--data data/tier4_v2) do not overwrite each other; the error split then reads the oracle preds of the same tag.

--gate (step 8, P0, on the first file named *joint_test2): C2 <= 0.02, shuffled <= 0.02, c6o >= 0.9 x the mean
final-hop specialist recall (each N-world specialist's accuracy on d{k}_<recall-file>, averaged over the file's rows
by their final-hop owner). Needs arms c2, shuf and c6o in the same call.

fp16 on cuda, fp32 on cpu; never bf16. Exit: 0 ok, 2 usage, 3 input missing, 4 a P0 gate missed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

GATE_FLOOR = 0.02
GATE_C6O_FRAC = 0.9


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _load(path: str, device, dtype):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def router_dir(spec: str) -> Path:
    p = Path(spec)
    return p if p.is_dir() else Path(_scratch()) / "tier4" / "runs" / spec


def spec_overrides(items: list[str], n: int) -> dict[int, str]:
    """--spec-override K=PATH entries -> {k: specialist dir}; a PATH that is not a directory names a run under
    $CALLOSUM_SCRATCH/tier4/runs/ (its final/)."""
    out: dict[int, str] = {}
    for it in items:
        k, _, p = it.partition("=")
        if not k.isdigit() or not p:
            raise ValueError(f"--spec-override K=PATH (got {it!r})")
        if not 0 <= int(k) < n:
            raise ValueError(f"--spec-override {it}: K outside 0..{n - 1}")
        out[int(k)] = p if Path(p).is_dir() else str(Path(_scratch()) / "tier4" / "runs" / p / "final")
    return out


def specialist_recall(ex, tok, data: Path, n: int, recall_file: str, batch: int) -> dict[int, float]:
    from callosum.eval.chain import ExecConfig
    from callosum.eval.scoring import exact_match
    from callosum.train.data import prompt_text
    out = {}
    cfg = ExecConfig(n=n, arm="c2", batch=batch)
    for k in range(n):
        rows = _jsonl(data / f"d{k}_{recall_file}.jsonl")
        res = ex._answer([(k, list(tok(prompt_text(r), add_special_tokens=False)["input_ids"])) for r in rows], cfg)
        out[k] = sum(exact_match(t, r["answer"]) for (t, _, _), r in zip(res, rows)) / max(1, len(rows))
    return out


def gate(report: dict, rows_by_file: dict, recall: dict[int, float], n: int) -> dict:
    f = next((x for x in rows_by_file if "joint_test2" in x), None)
    if f is None:
        return {"ok": False, "error": "no *joint_test2 file"}
    acc = {arm: report.get(f"{arm}|{f}", {}).get("accuracy") for arm in ("c2", "shuf", "c6o")}
    known = [r for r in rows_by_file[f] if not r.get("unknown_hop")]
    ref = sum(recall[r["owners"][-1]] for r in known) / max(1, len(known))
    checks = {"c2<=0.02": acc["c2"] is not None and acc["c2"] <= GATE_FLOOR,
              "shuf<=0.02": acc["shuf"] is not None and acc["shuf"] <= GATE_FLOOR,
              "c6o>=0.9xrecall": acc["c6o"] is not None and acc["c6o"] >= GATE_C6O_FRAC * ref}
    return {"file": f, "n": n, "accuracy": acc, "recall_per_domain": {f"d{k}": round(v, 4) for k, v in recall.items()},
            "recall_ref": round(ref, 4), "c6o_bar": round(GATE_C6O_FRAC * ref, 4), "checks": checks,
            "ok": all(checks.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--router", default="oracle")
    ap.add_argument("--arm", nargs="+", default=["c6", "c3soft"])
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--T", nargs="+", type=float, default=[1.0])
    ap.add_argument("--T-from", default=None)
    ap.add_argument("--soft-mode", default="mix", choices=["mix", "tailperm", "tailflat"],
                    help="c3soft diagnostic (callosum.eval.chain.soft_transform); not mix: the preds tag's router "
                         "part gets .<mode> (as --tag does), so the c3soft preds are not overwritten")
    ap.add_argument("--shuffle", action="store_true", help="derange every handoff (any writer arm)")
    ap.add_argument("--writer-prompt", default="prefix", choices=["prefix", "phrase"])
    ap.add_argument("--writer-unknown", action="store_true",
                    help="add ' unknown' to the step vocabulary; a writer that names it ends the chain")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--data", default="data/tier4")
    ap.add_argument("--specs", default=None, help="specialist path template with {k}")
    ap.add_argument("--spec-override", action="append", default=[], metavar="K=PATH",
                    help="specialist K's dir (or run name under $CALLOSUM_SCRATCH/tier4/runs/); repeatable")
    ap.add_argument("--tag", default=None, help="suffix on the router part of the preds tags (oracle.<tag>)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--recall-file", default="id_test")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)

    from callosum.eval.chain import ARMS
    bad = [x for x in a.arm if x not in ARMS]
    if bad or a.n < 2:
        ap.error(f"--arm from {ARMS} (got {bad}); --n >= 2")
    if a.gate and not {"c2", "shuf", "c6o"} <= set(a.arm):
        ap.error("--gate needs --arm c2 shuf c6o in the same call")
    data = Path(a.data)
    files = a.files or [f"n{a.n}_joint_test2", f"n{a.n}_joint_test3", f"n{a.n}_confab"]
    temps = a.T
    if a.T_from:
        temps = [float(json.loads(Path(a.T_from).read_text())["T"])]
    tmpl = a.specs or os.path.join(_scratch(), "tier4", "runs", "spec-d{k}-tier4-s0", "final")
    try:
        over = spec_overrides(a.spec_override, a.n)
    except ValueError as e:
        ap.error(str(e))
    specs = [over.get(k, tmpl.format(k=k)) for k in range(a.n)]
    rdir = None if a.router == "oracle" else router_dir(a.router)
    rtag = "oracle" if rdir is None else rdir.name
    otag = "oracle"  # the oracle run the error split is read against
    if a.soft_mode != "mix":
        a.tag = f"{a.tag}.{a.soft_mode}" if a.tag else a.soft_mode
    if a.tag:
        rtag, otag = f"{rtag}.{a.tag}", f"oracle.{a.tag}"
    out = Path(a.out or os.path.join(_scratch(), "tier4", "compose"))
    missing = [str(data / f"{f}.jsonl") for f in files if not (data / f"{f}.jsonl").is_file()]
    missing += [s for s in specs if not Path(s).is_dir()]
    if rdir is not None and not (rdir / "final").is_dir():
        missing.append(str(rdir / "final"))
    if not (data / "entities.jsonl").is_file():
        missing.append(str(data / "entities.jsonl"))
    if a.gate:
        missing += [str(data / f"d{k}_{a.recall_file}.jsonl") for k in range(a.n)
                    if not (data / f"d{k}_{a.recall_file}.jsonl").is_file()]
    if a.print:
        print(f"compose4: n={a.n} router={rtag} arms={a.arm} T={temps} files={files} specs={specs} -> {out}"
              + (f" MISSING {missing}" if missing else ""))
        return 0
    if missing:
        print(f"compose4: missing {missing}", file=sys.stderr)
        return 3

    import torch

    from callosum.eval.chain import ExecConfig, Executor, Router, error_split, name_vocab, preds_tag, summarise
    from callosum.train.trainees import load_tokenizer
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32  # Turing: never bf16
    tok = load_tokenizer(a.tokenizer)
    models = [_load(s, a.device, dtype) for s in specs]
    router = None if rdir is None else Router(_load(str(rdir / "final"), a.device, dtype), tok, a.n)
    vocab = name_vocab(tok, _jsonl(data / "entities.jsonl"), unknown=a.writer_unknown)
    ex = Executor(models, tok, vocab, router)
    print(f"compose4: n={a.n} router={rtag} vocab={len(vocab)} arms={a.arm} T={temps}", flush=True)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows_by_file = {}
    for f in files:
        rows = _jsonl(data / f"{f}.jsonl")
        rows_by_file[f] = rows[:a.limit] if a.limit else rows
    report: dict = {"n": a.n, "router": rtag, "writer_prompt": a.writer_prompt, "steps": a.steps,
                    "writer_unknown": a.writer_unknown, "seed": a.seed, "timestamp": stamp, "data": str(data),
                    "specs": specs, "spec_override": {str(k): p for k, p in sorted(over.items())}, "eval_tag": a.tag,
                    "runs": {}}
    recs_by: dict[tuple[str, str], list[dict]] = {}
    for arm in a.arm:
        for t in (temps if arm == "c3soft" else [None]):
            cfg = ExecConfig(n=a.n, arm=arm, temp=t or 1.0, soft_mode=a.soft_mode, steps=a.steps, writer_prompt=a.writer_prompt,
                             shuffle=a.shuffle and arm != "c6o" and arm != "c2", writer_unknown=a.writer_unknown,
                             seed=a.seed, batch=a.batch)
            tag = preds_tag(arm, a.n, rtag, t, cfg.shuffle)
            for f, rows in rows_by_file.items():
                t0 = time.time()
                recs = ex.run(rows, cfg)
                wall = time.time() - t0
                recs_by[(tag, f)] = recs
                (out / "preds" / f"{tag}-{f}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
                s = summarise(recs)
                s["timing"] = {"wall_s": round(wall, 2), "s_per_query": round(wall / max(1, len(recs)), 4),
                               "batch": a.batch}  # C7: inference cost per query, h x 0.6B passes (+ router)
                report["runs"][f"{tag}|{f}"] = s
                if t is None:  # the landmark arms the gate reads
                    report[f"{arm}|{f}"] = s
                with (out / "results.jsonl").open("a") as fh:
                    fh.write(json.dumps({"tag": tag, "arm": arm, "T": t, "n_domains": a.n, "router": rtag,
                                         "split": f, "n": s["n"], "accuracy": s["accuracy"],
                                         "writer_prompt": a.writer_prompt, "timestamp": stamp, "eval_tag": a.tag,
                                         "data": str(data), "spec_override": sorted(over),
                                         "data_sha256": hashlib.sha256((data / f"{f}.jsonl").read_bytes()).hexdigest(),
                                         }) + "\n")
                print(f"{tag:34s} {f:18s} n={s['n']:5d} acc={s['accuracy']:.4f} route={s['route']} "
                      f"writer={s['writer']} fail={s['fail_kind']}", flush=True)
    if "c6" in a.arm and "c3argmax" in a.arm:
        agree = {}
        for f in rows_by_file:
            x = recs_by[(preds_tag("c6", a.n, rtag, None, a.shuffle), f)]
            y = recs_by[(preds_tag("c3argmax", a.n, rtag, None, a.shuffle), f)]
            agree[f] = round(sum(p["pred"] == q["pred"] for p, q in zip(x, y)) / max(1, len(x)), 4)
        report["agreement_c3argmax_c6"] = agree
        print(f"C3-argmax = C6 (row agreement): {agree}", flush=True)
    if rdir is not None:  # the oracle run of the same arm, if present on disk: the routing / handoff error split
        split = {}
        for (tag, f), recs in recs_by.items():
            p = out / "preds" / f"{tag.replace(f'-{rtag}-', f'-{otag}-')}-{f}.jsonl"
            if p.is_file():
                split[f"{tag}|{f}"] = error_split(_jsonl(p), recs)
        report["error_split"] = split
    rc = 0
    if a.gate:
        rec = specialist_recall(ex, tok, data, a.n, a.recall_file, a.batch)
        report["gate"] = g = gate(report, rows_by_file, rec, a.n)
        print(f"P0 gate n={a.n}: {g}", flush=True)
        rc = 0 if g.get("ok") else 4
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(report, indent=1) + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
