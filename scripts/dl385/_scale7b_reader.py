#!/usr/bin/env python3
"""7B scale check, stage 2: the reader and every arm (plan-adw-7b-scale-check steps 8, 10, 12, 13). Eval only.

    python3 scripts/dl385/_scale7b_reader.py --pair configs/scale7b/p1.yaml --split cal --seed 0
        [--device cuda:0] [--dtype fp16|fp32] [--P 10] [--arms text textwu argmax soft c6o c2 shuftext shufsoft
        c1ctx cb | full names such as soft-t0.7-k8] [--T 0.5 0.7 1 1.5 2 3] [--K 8 64]
        [--tk-from <select.json> [--sweep]] [--wait MIN] [--batch 8] [--limit N] [--out DIR]
        [--no-prefix-cache] [--allow-unfrozen] [--print]

One frozen reader answers the hop-2 sub-question of every row from its own passages, once per arm (see
callosum.eval.realchain for the arms). Per batch the passages are encoded once and every arm is a short suffix run
against that KV cache (--no-prefix-cache: one full pass per arm, the reference path; same numbers, about 4x the
cost). `soft` and `shufsoft` expand over --T x --K (the pair's grid by default: the cal run). With --tk-from (the
test runs) they are run at (T*, K*) only, `soft` also at the accuracy-chosen point as a labelled extra arm, and
--sweep adds `soft` at K* for every T of the grid (exploratory, never used for selection).

Reads the writer records of the same pair / split / seed / P (stage 1); --wait MIN polls for the writer's
.done.json (the two stages on two cards). Output: <out>/preds/<pair>/<split>-s<seed>-p<P>/<arm>.jsonl in the
tier 4 preds format (`id`, `keys` = bridge entity, `correct` = S-paper, `scores{...}`) plus `correct_gold`,
`unknown`, `withheld`; appended per batch (a rerun resumes; a new arm set starts a new pass over all rows for the
missing arms only), and done.json. Exit: 0 ok, 2 usage, 3 input missing, 5 prompts not frozen.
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

GRID_KINDS = ("soft", "shufsoft")


def arm_names(kinds: list[str], temps: list[float], ks: list[int], sel: dict | None, sweep: bool) -> list[str]:
    """Arm kinds -> arm names (no torch). Without `sel` the grid kinds expand over T x K; with it they run at
    (T*, K*), soft also at (T_acc, K_acc), and `sweep` adds soft at K* for every T."""
    out: list[str] = []
    for kd in kinds:
        if kd not in GRID_KINDS:
            names = [kd]
        elif sel is None:
            names = [f"{kd}-t{float(t):g}-k{int(k)}" for t in temps for k in ks]
        else:
            pts = [(sel["T"], sel["K"])]
            if kd == "soft":
                pts.append((sel["T_acc"], sel["K_acc"]))
                if sweep:
                    pts += [(t, sel["K"]) for t in temps]
            names = [f"{kd}-t{float(t):g}-k{int(k)}" for t, k in pts]
        out += [n for n in names if n not in out]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--split", required=True, choices=["pilot", "cal", "test"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--P", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default=None, choices=["fp16", "fp32"])
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--T", nargs="+", type=float, default=None)
    ap.add_argument("--K", nargs="+", type=int, default=None)
    ap.add_argument("--tk-from", default=None)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--wait", type=float, default=0.0, help="minutes to wait for the writer's .done.json")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--allow-unfrozen", action="store_true")
    ap.add_argument("--print", action="store_true", dest="dry")
    a = ap.parse_args(argv)
    cfg = io.load_pair(a.pair)
    P = a.P or cfg["P"]
    pt = io.paths(cfg, a.split, a.seed, P, a.out, a.limit)
    batch = a.batch or cfg["reader"]["batch"]
    dtype = "fp32" if a.device == "cpu" else (a.dtype or cfg.get("dtype", "fp16"))
    model_id = io.model_of(cfg, "reader")
    lock = io.lock_state(cfg["prompts"])
    sel = None
    if a.tk_from:
        if not Path(a.tk_from).is_file():
            if not a.dry:
                print(f"reader: missing {a.tk_from} (select-t on cal)", file=sys.stderr)
                return 3
            sel = {"T": 1.0, "K": 8, "T_acc": 1.0, "K_acc": 8, "placeholder": True}
        else:
            sel = json.loads(Path(a.tk_from).read_text())
    kinds = a.arms or cfg["arms"]["test" if a.split == "test" else "cal"]
    temps, ks = a.T or cfg["grid"]["T"], a.K or cfg["grid"]["K"]
    names = arm_names(kinds, temps, ks, sel, a.sweep)
    files = {n: pt["preds"] / f"{n}.jsonl" for n in names}
    modes = sorted({"wu" if n == "textwu" else "plain" for n in names
                    if n.split("-")[0] in ("text", "textwu", "argmax", "soft", "shuftext", "shufsoft")})
    wfiles = {m: io.writer_file(pt["writer"], m) for m in modes}
    wdone = Path(f"{pt['writer']}.done.json")
    plan = {"stage": "reader", "pair": cfg["name"], "model": model_id, "device": a.device, "dtype": dtype,
            "split": a.split, "seed": a.seed, "P": P, "arms": names, "n_arms": len(names), "batch": batch,
            "limit": a.limit, "data": str(pt["data"]), "data_exists": pt["data"].is_file(),
            "writer": {m: str(p) for m, p in wfiles.items()}, "writer_done": wdone.is_file(),
            "select": sel, "out": str(pt["preds"]), "prompts_frozen": lock["frozen"],
            "prefix_cache": not a.no_prefix_cache}
    if a.dry:
        print(json.dumps(plan, indent=1))
        return 0
    if not pt["data"].is_file():
        print(f"reader: missing {pt['data']}", file=sys.stderr)
        return 3
    if a.split in io.FROZEN_SPLITS and not lock["frozen"] and not a.allow_unfrozen:
        print(f"reader: {cfg['prompts']} is not the frozen prompt file; run `_scale7b_run.py freeze` first",
              file=sys.stderr)
        return 5
    t_wait = time.time()
    wfailed = Path(f"{pt['writer']}.failed")          # written by the driver when the writer stage failed
    while modes and not wdone.is_file() and not wfailed.is_file() and time.time() - t_wait < a.wait * 60:
        time.sleep(20)
    if wfailed.is_file() and not wdone.is_file():
        print(f"reader: the writer stage failed ({wfailed})", file=sys.stderr)
        return 3
    from callosum.data.musique_split import load_rows
    from callosum.eval import realchain as rc
    rows = rc.sort_by_length(load_rows(pt["data"], a.limit), "reader")
    ids = [r["id"] for r in rows]
    writer = {m: {r["id"]: r for r in io.read_jsonl(p)} for m, p in wfiles.items()}
    short = {m: len(ids) - len(set(ids) & set(v)) for m, v in writer.items()}
    if any(short.values()):
        print(f"reader: the writer stage is not complete for these rows (missing per mode: {short}); "
              f"run _scale7b_writer.py first or pass --wait", file=sys.stderr)
        return 3
    pt["preds"].mkdir(parents=True, exist_ok=True)
    fin = io.complete(files, ids)                      # arms already complete are left alone
    run_names = [n for n in names if n not in fin]
    done = io.resume({n: files[n] for n in run_names}, ids)
    todo = set(ids) - done
    print(f"reader {cfg['name']} {a.split} s{a.seed} p{P}: {len(rows)} rows, {len(done)} done, {len(todo)} to run, "
          f"{len(names)} arms; {model_id} {dtype} on {a.device}", flush=True)
    t0 = time.time()
    eng = None
    if todo:
        model, tok = rc.load_model(model_id, a.device, dtype)
        pr = rc.Prompts.load(io.ROOT / cfg["prompts"])
        eng = rc.Engine(model, tok)
        tm = rc.Template.from_tokenizer(tok, pr)
        arms = [rc.parse_arm(n) for n in run_names]
        n = 0
        for part in rc.iter_reader(eng, rows, writer, arms, pr, tm, batch, cfg["reader"]["max_new_tokens"],
                                   seed=a.seed, cached=not a.no_prefix_cache, perm_rows=rows, todo=todo):
            for name, recs in part.items():
                io.append(files[name], recs)
            n += len(next(iter(part.values())))
            if n % (batch * 10) < batch:
                print(f"  {n}/{len(todo)} rows, {eng.tokens_in / max(1e-9, eng.seconds):.0f} prompt tok/s, "
                      f"{time.time() - t0:.0f} s", flush=True)
        if getattr(eng, "oom_splits", 0):
            print(f"  {eng.oom_splits} batches were halved after running out of memory", flush=True)
    summ = {}
    for name, p in files.items():
        rs = io.read_jsonl(p)
        kn = [r for r in rs if not r["withheld"]]
        wh = [r for r in rs if r["withheld"]]
        summ[name] = {"n": len(rs), "accuracy": round(sum(r["correct"] for r in rs) / max(1, len(rs)), 4),
                      "known": round(sum(r["correct"] for r in kn) / max(1, len(kn)), 4),
                      "withheld": round(sum(r["correct"] for r in wh) / max(1, len(wh)), 4),
                      "unknown_rate": round(sum(r["unknown"] for r in rs) / max(1, len(rs)), 4)}
    if "text" in summ and "argmax" in summ:
        t = {r["id"]: r["pred"] for r in io.read_jsonl(files["text"])}
        g = {r["id"]: r["pred"] for r in io.read_jsonl(files["argmax"])}
        summ["argmax_equals_text"] = round(sum(t[i] == g.get(i) for i in t) / max(1, len(t)), 4)
    meta = {**plan, "rows": len(rows), "ran": len(todo), "seconds": round(time.time() - t0, 1),
            "model_seconds": round(eng.seconds, 1) if eng else 0.0, "prompt_tokens": eng.tokens_in if eng else 0,
            "prompt_tokens_per_s": round(eng.tokens_in / max(1e-9, eng.seconds), 1) if eng else None,
            "prompts_sha256": lock["sha256"], "git": io.git_sha(), "summary": summ,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if all(v.get("n") == len(rows) for k, v in summ.items() if isinstance(v, dict)):
        (pt["preds"] / "done.json").write_text(json.dumps(meta, indent=1) + "\n")
    for name, v in summ.items():
        print(f"  {name:22s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
