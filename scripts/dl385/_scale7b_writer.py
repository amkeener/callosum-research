#!/usr/bin/env python3
"""7B scale check, stage 1: the writer (plan-adw-7b-scale-check steps 8, 10, 12, 13). Eval only, nothing trains.

    python3 scripts/dl385/_scale7b_writer.py --pair configs/scale7b/p1.yaml --split cal --seed 0
        [--device cuda:0] [--dtype fp16|fp32] [--P 10] [--modes plain wu closed] [--batch 8] [--limit N]
        [--out DIR] [--no-prefix-cache] [--allow-unfrozen] [--print]

One frozen writer answers the hop-1 sub-question of every row from its own passages. Modes: plain (the rule does
not mention "unknown"), wu (it does; the text-wu arm), closed (no passages; the parametric-leak landmark). plain and
wu share one prefix pass per batch (the passages), closed is a short pass of its own. Per row and mode a writer
record: the emitted name tokens, the top-64 logits of each (ids and fp32 values, what the soft arm mixes), tier 2's
confidence statistics over the full vocabulary, and whether the name is the bridge.

Output: <out>/writer/<pair>/<split>-s<seed>-p<P>.<mode>.jsonl, appended per batch (a rerun resumes), and
<...>.done.json when every row is there (the reader stage waits for it). cal and test refuse to run unless
configs/scale7b/prompts.yaml is the frozen one (experiments/scale7b/prompts.lock; --allow-unfrozen for pilot work).
fp16 on cuda, fp32 on cpu; never bf16. Exit: 0 ok, 2 usage, 3 input missing, 5 prompts not frozen.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from callosum.eval import scale7b_io as io


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--split", required=True, choices=["pilot", "cal", "test"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--P", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default=None, choices=["fp16", "fp32"])
    ap.add_argument("--modes", nargs="+", default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-prefix-cache", action="store_true", help="the reference path: one full pass per mode")
    ap.add_argument("--allow-unfrozen", action="store_true")
    ap.add_argument("--print", action="store_true", dest="dry")
    a = ap.parse_args(argv)
    cfg = io.load_pair(a.pair)
    P = a.P or cfg["P"]
    pt = io.paths(cfg, a.split, a.seed, P, a.out, a.limit)
    modes = a.modes or cfg["writer"]["modes"]
    batch = a.batch or cfg["writer"]["batch"]
    dtype = "fp32" if a.device == "cpu" else (a.dtype or cfg.get("dtype", "fp16"))
    model_id = io.model_of(cfg, "writer")
    lock = io.lock_state(cfg["prompts"])
    files = {m: io.writer_file(pt["writer"], m) for m in modes}
    done_marker = Path(f"{pt['writer']}.done.json")
    plan = {"stage": "writer", "pair": cfg["name"], "model": model_id, "device": a.device, "dtype": dtype,
            "split": a.split, "seed": a.seed, "P": P, "modes": modes, "batch": batch, "limit": a.limit,
            "data": str(pt["data"]), "data_exists": pt["data"].is_file(),
            "out": {m: str(p) for m, p in files.items()}, "done_marker": str(done_marker),
            "already_done": done_marker.is_file(), "prompts_frozen": lock["frozen"],
            "prefix_cache": not a.no_prefix_cache}
    if a.dry:
        print(json.dumps(plan, indent=1))
        return 0
    if not pt["data"].is_file():
        print(f"writer: missing {pt['data']} (python3 -m callosum.data.musique_split)", file=sys.stderr)
        return 3
    if a.split in io.FROZEN_SPLITS and not lock["frozen"] and not a.allow_unfrozen:
        print(f"writer: {cfg['prompts']} is not the frozen prompt file (lock {lock['locked']}, now {lock['sha256']}); "
              "run `_scale7b_run.py freeze` after the pilot, before cal", file=sys.stderr)
        return 5

    from callosum.data.musique_split import load_rows
    from callosum.eval import realchain as rc
    rows = rc.sort_by_length(load_rows(pt["data"], a.limit), "writer")
    ids = [r["id"] for r in rows]
    pt["writer"].parent.mkdir(parents=True, exist_ok=True)
    fin = io.complete(files, ids)                      # modes already complete are left alone
    run_modes = [m for m in modes if m not in fin]
    done = io.resume({m: files[m] for m in run_modes}, ids)
    todo = [r for r in rows if r["id"] not in done]
    print(f"writer {cfg['name']} {a.split} s{a.seed} p{P}: {len(rows)} rows, {len(done)} done, {len(todo)} to run; "
          f"{model_id} {dtype} on {a.device}", flush=True)
    t0 = time.time()
    eng = None
    if todo:
        model, tok = rc.load_model(model_id, a.device, dtype)
        pr = rc.Prompts.load(io.ROOT / cfg["prompts"])
        eng = rc.Engine(model, tok, topk=cfg["writer"]["topk"])
        tm = rc.Template.from_tokenizer(tok, pr)
        n = 0
        for part in rc.iter_writer(eng, todo, pr, tm, run_modes, batch, cfg["writer"]["max_new_tokens"],
                                   cached=not a.no_prefix_cache):
            for m, recs in part.items():
                io.append(files[m], recs)
            n += len(next(iter(part.values())))
            if n % (batch * 10) < batch:
                print(f"  {n}/{len(todo)} rows, {eng.tokens_in / max(1e-9, eng.seconds):.0f} prompt tok/s, "
                      f"{time.time() - t0:.0f} s", flush=True)
    recs = {m: io.read_jsonl(p) for m, p in files.items()}
    summ = {}
    for m, rs in recs.items():
        kn = [r for r in rs if not r["withheld"]]
        wh = [r for r in rs if r["withheld"]]
        summ[m] = {"n": len(rs), "name_ok_known": round(sum(r["name_ok"] for r in kn) / max(1, len(kn)), 4),
                   "name_ok_withheld": round(sum(r["name_ok"] for r in wh) / max(1, len(wh)), 4),
                   "unknown_known": round(sum(r["unknown"] for r in kn) / max(1, len(kn)), 4),
                   "unknown_withheld": round(sum(r["unknown"] for r in wh) / max(1, len(wh)), 4),
                   "empty": sum(not r["ids"] for r in rs),
                   "not_terminated": sum(not r["terminated"] for r in rs)}
    meta = {**plan, "rows": len(rows), "ran": len(todo), "seconds": round(time.time() - t0, 1),
            "model_seconds": round(eng.seconds, 1) if eng else 0.0, "prompt_tokens": eng.tokens_in if eng else 0,
            "prompt_tokens_per_s": round(eng.tokens_in / max(1e-9, eng.seconds), 1) if eng else None,
            "prompts_sha256": lock["sha256"], "git": io.git_sha(), "summary": summ,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if all(len(rs) == len(rows) for rs in recs.values()):
        done_marker.write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"summary": summ, "seconds": meta["seconds"], "prompt_tokens_per_s": meta["prompt_tokens_per_s"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
