#!/usr/bin/env python3
"""7B scale check: the fp32 reference, the fp16 / memory / throughput probe and the prefix-cache check
(plan-adw-7b-scale-check steps 6 and 7). Eval only.

    # CPU, fp32: the reference logits of the first --rows pilot rows (step 6), one model in one role
    python3 scripts/dl385/_scale7b_probe.py ref --pair configs/scale7b/p1.yaml --role writer|reader
        [--rows 40] [--device cpu] [--batch 4] [--print]

    # a card: (a) fp16 against that reference, (b) peak memory by batch and P, (c) prompt tokens/s  (step 7)
    python3 scripts/dl385/_scale7b_probe.py check --pair configs/scale7b/p1.yaml --role writer|reader
        [--device cuda:0] [--dtype fp16] [--batches 4 8 16] [--Ps 10 20] [--print]

    # cached-prefix logits against the one-pass reference on real weights (any device)
    python3 scripts/dl385/_scale7b_probe.py cache --pair configs/scale7b/rehearsal.yaml --limit 24
        [--rows 8] [--device cpu] [--arms ...] [--tol 1e-3] [--print]

ref / check use the first decision of one prompt per row: the writer's plain prompt, or the reader's c6o arm (the
true bridge as text: no writer needed). The reference keeps the top-64 logits per row. check (a) passes when no
logit is inf or NaN and the argmax agrees on >= 0.99 of rows; max |delta logit| over the reference's top-64 and the
margin shift are reported. (b) runs the longest rows of the pilot file at each batch size and P and records peak
allocated memory (an out-of-memory is recorded, not fatal). (c) times a prefix pass and a suffix arm at batch 8.
cache needs the writer records of the same pair and --limit (run `_scale7b_writer.py --limit N` first).

Files: <out>/probe/<model>.<role>.ref.json, <model>.<role>.json, cache-<pair>.json.
fp16 on cuda, fp32 on cpu; never bf16. Exit: 0 ok, 2 usage, 3 input missing, 6 the fp16 or cache check failed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from callosum.eval import scale7b_io as io

AGREE = 0.99
CACHE_ARMS = ["text", "textwu", "argmax", "soft-t1-k8", "soft-t2-k64", "c6o", "c2", "shuftext", "shufsoft-t1-k8",
              "c1ctx", "cb"]


def _first(eng, rows, role, pr, tm, batch, rc):
    """Per row the first-decision logits (fp32, cpu) of the role's probe prompt."""
    out = []
    tail = rc._ids(eng.tok, tm.tail)
    for c in range(0, len(rows), batch):
        chunk = rows[c:c + batch]
        if str(eng.dev) == "cpu":
            io.quiet_wait()          # shared host: a CPU run sleeps through SCALE7B_QUIET
        if role == "writer":
            pre = eng.prefix([rc._ids(eng.tok, rc.writer_prefix(r, pr, tm)) for r in chunk])
            suf = [rc._ids(eng.tok, rc.writer_suffix(r, pr, tm, "plain")) for r in chunk]
        else:
            pre = eng.prefix([rc._ids(eng.tok, rc.reader_prefix(r, pr, tm)) for r in chunk])
            suf = [rc.arm_suffix(r, rc.Arm("c6o"), None, eng, pr, tail) for r in chunk]
        out += [g.first_logits for g in eng.generate(pre, suf, 1, keep_first=True)]
    return out


def compare(ref: list[dict], logits: list) -> dict:
    """fp16 logits against the fp32 reference rows ({"id", "ids", "vals"}: top-64)."""
    import torch
    bad = sum(int(not torch.isfinite(x).all()) for x in logits)
    agree, dmax, dmargin = 0, 0.0, 0.0
    for r, x in zip(ref, logits):
        ids = torch.tensor(r["ids"])
        agree += int(int(x.argmax()) == r["ids"][0])
        d = (x[ids] - torch.tensor(r["vals"])).abs()
        dmax = max(dmax, float(d.max()) if torch.isfinite(d).all() else float("inf"))
        top = x.topk(2).values
        dmargin = max(dmargin, abs(float(top[0] - top[1]) - (r["vals"][0] - r["vals"][1])))
    n = max(1, len(ref))
    return {"rows": len(ref), "non_finite_rows": bad, "argmax_agreement": round(agree / n, 4),
            "max_abs_delta_logit_top64": round(dmax, 4), "max_abs_delta_margin": round(dmargin, 4),
            "ok": bad == 0 and agree / n >= AGREE}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ref", "check", "cache"):
        p = sub.add_parser(name)
        p.add_argument("--pair", required=True)
        p.add_argument("--device", default="cpu" if name != "check" else "cuda:0")
        p.add_argument("--dtype", default=None, choices=["fp16", "fp32"])
        p.add_argument("--rows", type=int, default=8 if name == "cache" else 40)
        p.add_argument("--batch", type=int, default=4)
        p.add_argument("--out", default=None)
        p.add_argument("--print", action="store_true", dest="dry")
        if name != "cache":
            p.add_argument("--role", required=True, choices=["writer", "reader"])
        if name == "check":
            p.add_argument("--batches", nargs="+", type=int, default=[4, 8, 16])
            p.add_argument("--Ps", nargs="+", type=int, default=[10, 20])
        if name == "cache":
            p.add_argument("--limit", type=int, required=True)
            p.add_argument("--arms", nargs="+", default=CACHE_ARMS)
            p.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args(argv)
    cfg = io.load_pair(a.pair)
    dtype = "fp32" if a.device == "cpu" else (a.dtype or cfg.get("dtype", "fp16"))
    pt = io.paths(cfg, "pilot", 0, cfg["P"], a.out)
    role = getattr(a, "role", "reader")
    model_id = io.model_of(cfg, role)
    tag = model_id.split("/")[-1]
    ref_path = pt["probe"] / f"{tag}.{role}.ref.json"
    out_path = {"ref": ref_path, "check": pt["probe"] / f"{tag}.{role}.json",
                "cache": pt["probe"] / f"cache-{cfg['name']}.json"}[a.cmd]
    plan = {"cmd": a.cmd, "pair": cfg["name"], "role": role, "model": model_id, "device": a.device, "dtype": dtype,
            "rows": a.rows, "data": str(pt["data"]), "data_exists": pt["data"].is_file(), "out": str(out_path)}
    if a.cmd == "check":
        plan |= {"ref": str(ref_path), "ref_exists": ref_path.is_file(), "batches": a.batches, "Ps": a.Ps}
    if a.dry:
        print(json.dumps(plan, indent=1))
        return 0
    if not pt["data"].is_file() or (a.cmd == "check" and not ref_path.is_file()):
        print(f"probe: missing {pt['data']} or the fp32 reference {ref_path} (`probe ref` on the CPU first)",
              file=sys.stderr)
        return 3
    import torch

    from callosum.data.musique_split import load_rows
    from callosum.eval import realchain as rc
    pr = rc.Prompts.load(io.ROOT / cfg["prompts"])
    pt["probe"].mkdir(parents=True, exist_ok=True)
    cuda = a.device.startswith("cuda")

    if a.cmd == "cache":
        lp = io.paths(cfg, "pilot", 0, cfg["P"], a.out, a.limit)
        rows = rc.sort_by_length(load_rows(pt["data"], a.limit), "reader")[:a.rows]
        writer = {m: {r["id"]: r for r in io.read_jsonl(io.writer_file(lp["writer"], m))} for m in ("plain", "wu")}
        if any(r["id"] not in writer[m] for m in writer for r in rows):
            print(f"probe cache: writer records missing under {lp['writer']}.* (run the writer with --limit {a.limit})",
                  file=sys.stderr)
            return 3
        model, tok = rc.load_model(model_id, a.device, dtype)
        eng, tm = rc.Engine(model, tok), rc.Template.from_tokenizer(tok, pr)
        arms = [rc.parse_arm(n) for n in a.arms]
        res = {}
        for cached in (True, False):
            t0 = time.time()
            first: dict = {}
            preds: dict = {}
            for part in rc.iter_reader(eng, rows, writer, arms, pr, tm, a.batch, cfg["reader"]["max_new_tokens"],
                                       cached=cached, keep_first=True):
                for n, lg in part.pop("_first").items():
                    first.setdefault(n, []).extend(lg)
                for n, recs in part.items():
                    preds.setdefault(n, []).extend(r["pred"] for r in recs)
            res[cached] = (first, preds, time.time() - t0)
        rep = {**plan, "arms": {}, "seconds": {"cached": round(res[True][2], 1), "uncached": round(res[False][2], 1)}}
        for n in a.arms:
            d = max(float((x - y).abs().max()) for x, y in zip(res[True][0][n], res[False][0][n]))
            same = sum(p == q for p, q in zip(res[True][1][n], res[False][1][n]))
            rep["arms"][n] = {"max_abs_delta_logit": round(d, 6), "same_preds": f"{same}/{len(rows)}"}
        rep["max_abs_delta_logit"] = max(v["max_abs_delta_logit"] for v in rep["arms"].values())
        rep["first_token_is_think"] = sum(
            int(tok.decode([int(x.argmax())]).strip().startswith("<think")) for v in res[True][0].values() for x in v)
        rep["ok"] = rep["max_abs_delta_logit"] <= a.tol and all(
            v["same_preds"] == f"{len(rows)}/{len(rows)}" for v in rep["arms"].values())
        out_path.write_text(json.dumps(rep, indent=1) + "\n")
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] else 6

    rows = sorted(load_rows(pt["data"]), key=lambda r: r["id"])[:a.rows]
    model, tok = rc.load_model(model_id, a.device, dtype)
    eng, tm = rc.Engine(model, tok), rc.Template.from_tokenizer(tok, pr)
    t0 = time.time()
    logits = _first(eng, rows, role, pr, tm, a.batch, rc)
    if a.cmd == "ref":
        ref = []
        for r, x in zip(rows, logits):
            top = x.topk(64)
            ref.append({"id": r["id"], "ids": top.indices.tolist(), "vals": top.values.tolist()})
        body = {**plan, "seconds": round(time.time() - t0, 1), "prompts_sha256": io.lock_state(cfg["prompts"])["sha256"],
                "prompt_tokens_per_s": round(eng.tokens_in / max(1e-9, eng.seconds), 1), "rows": ref}
        ref_path.write_text(json.dumps(body) + "\n")
        print(json.dumps({k: v for k, v in body.items() if k != "rows"} | {"n": len(ref)}, indent=1))
        return 0
    refd = json.loads(ref_path.read_text())
    rep = {**plan, "prompts_match_reference": refd.get("prompts_sha256") == io.lock_state(cfg["prompts"])["sha256"]}
    if not rep["prompts_match_reference"]:
        print(f"probe check: {ref_path} was made with another prompt wording; rerun `probe ref`", file=sys.stderr)
        return 3
    by = {r["id"]: r for r in refd["rows"]}
    rep["fp16_vs_fp32"] = compare([by[r["id"]] for r in rows if r["id"] in by],
                                  [x for r, x in zip(rows, logits) if r["id"] in by])
    rep["memory"] = []
    for P in a.Ps:
        f = io.paths(cfg, "pilot", 0, P, a.out)["data"]
        if not f.is_file():
            continue
        long = rc.sort_by_length(load_rows(f), role)
        for b in a.batches:
            ent = {"P": P, "batch": b, "max_prompt_chars": sum(len(p["text"]) for p in long[0][f"{role}_paras"])}
            try:
                if cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                _first(eng, long[:b], role, pr, tm, b, rc)
                ent["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else None
            except torch.OutOfMemoryError:
                ent["peak_gb"] = "oom"
            rep["memory"].append(ent)
    if cuda:
        torch.cuda.empty_cache()
    sample = rc.sort_by_length(load_rows(pt["data"]), role)[20:52]     # typical rows, not the longest
    eng.tokens_in, eng.seconds = 0, 0.0
    t0 = time.time()
    _first(eng, sample, role, pr, tm, 8, rc)
    rep["throughput"] = {"rows": len(sample), "batch": 8, "prompt_tokens": eng.tokens_in,
                         "prompt_tokens_per_s": round(eng.tokens_in / max(1e-9, eng.seconds), 1),
                         "seconds_per_row": round((time.time() - t0) / len(sample), 3)}
    out_path.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0 if rep["fp16_vs_fp32"]["ok"] else 6


if __name__ == "__main__":
    sys.exit(main())
