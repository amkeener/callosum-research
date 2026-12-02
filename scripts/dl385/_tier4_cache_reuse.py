#!/usr/bin/env python3
"""Tier 4 cache reuse between same-base specialists (plan-adw-channel-options E3; speed only, eval only: nothing
trains): the arms of `callosum.eval.cache_reuse` over the N = 8 world's frozen specialists and the base.

    python3 scripts/dl385/_tier4_cache_reuse.py [--n 8] [--lengths 200 800 2000] [--seeds 0 1 2]
        [--per-domain 100] [--joint-rows 800] [--arms ...] [--timing-per-domain 8] [--timing-batches 1 8]
        [--repeats 3] [--token-budget 12000] [--specs <template with {k}>] [--base Qwen/Qwen3-0.6B]
        [--passages PATH] [--data data/tier4] [--out DIR] [--device cuda:0] [--limit N] [--max-min M]
        [--force] [--print]

Rows (fixed by the pre-registration in experiments/tier4/README.md, "Cache reuse (E3)"): one-hop = a seeded sample
of --per-domain rows of each d{k}_id_test (k < N; reader k, writer (k + 1) mod N); joint = a seeded sample of
--joint-rows known 2-hop rows of n{N}_joint_test2 (writer owners[0], reader owners[1]); both kept in file order.
Calibration rows (the gated arm's tau; disjoint from the test rows): a seeded sample of --cal-per-domain other
rows of each d{k}_id_test and --cal-joint other joint rows, every arm at every L, passage seed 0.
Timing rows = the first --timing-per-domain one-hop rows of each domain, passage seed 0. --limit (smoke runs) keeps
the first N rows of each domain's sample and of the joint sample.

Units, in order (each its own preds file; one with every row and exactly the requested arms is skipped,
--force redoes it):
  nocontext-{onehop,joint}            the reference with no passage (the specialists' own prompt)
  cal-{onehop,joint}-L{L}-s0          every arm on the calibration rows
  cache-{onehop,joint}-L{L}-s{seed}   every arm, passage and shuffle seed `seed`, for the first seed at every L
  timing-L{L}                         the reader's prefill timing at each L (after the first seed's accuracy)
  cache-... for the remaining seeds
Preds: <out>/preds/<unit>.jsonl (one record per row; timing: one per timed batch); a results row per accuracy unit
in <out>/results.jsonl; the row and passage manifest in <out>/manifest.json. Files are written to a temporary name
and renamed. --max-min M: no new unit starts after M minutes (exit 5; run again to resume).

Defaults: the retrained specialists of the freeze ($CALLOSUM_FREEZE, default
/path/to/host-disk/backups/callosum/freeze-2026-11-03: tier4/runs/spec-d{k}u-tier4-s0/final), read only; the base from the
HF cache; WikiText-103 (wikitext-103-raw-v1, test) from the HF datasets cache, its paragraphs cached once in
<out>/wikitext103_test_paragraphs.json (or --passages, a JSON list of paragraphs or a raw text file).

fp16 on cuda, fp32 on cpu; never bf16. Uses --device as given and never sets CUDA_VISIBLE_DEVICES (the GPU queue
does). Exit: 0 ok, 2 usage, 3 input missing, 5 the time budget was reached before every unit ran.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from callosum.eval.cache_reuse import ALL_ARMS, ARMS, LENGTHS, SPLICE_ARMS

DEFAULT_ARMS = ARMS + SPLICE_ARMS
PARAS_CACHE = "wikitext103_test_paragraphs.json"


def _freeze() -> Path:
    return Path(os.environ.get("CALLOSUM_FREEZE", "/path/to/host-disk/backups/callosum/freeze-2026-11-03")) / "tier4"


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sample(rows: list[dict], k: int, tag: str) -> list[dict]:
    """A seeded sample of k rows (all of them when k >= len), kept in file order."""
    if k >= len(rows):
        return list(rows)
    idx = sorted(random.Random(f"cache-reuse:rows:{tag}").sample(range(len(rows)), k))
    return [rows[i] for i in idx]


def select_rows(data: Path, n: int, per_domain: int, joint_rows: int, cal_per_domain: int = 0, cal_joint: int = 0,
                limit: int | None = None) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """(test rows, calibration rows). Test: a seeded sample of `per_domain` rows of each d{k}_id_test and of
    `joint_rows` known 2-hop rows of n{N}_joint_test2. Calibration (the gated arm's tau): seeded samples of the
    rows NOT in the test sample, `cal_per_domain` per domain and `cal_joint` joint rows, so the two are disjoint.
    `limit` (smoke runs) keeps the first `limit` rows of each domain's sample and of the joint sample."""
    cut = (lambda r: r[:limit]) if limit else (lambda r: r)
    one: list[dict] = []
    cal_one: list[dict] = []
    for k in range(n):
        f = f"d{k}_id_test"
        allr = _jsonl(data / f"{f}.jsonl")
        test = sample(allr, per_domain, f)
        taken = {r["id"] for r in test}
        one += cut(test)
        cal_one += cut(sample([r for r in allr if r["id"] not in taken], cal_per_domain, f"cal:{f}"))
    joint = [r for r in _jsonl(data / f"n{n}_joint_test2.jsonl") if r.get("unknown_hop") is None and r["hops"] == 2]
    jt = sample(joint, joint_rows, f"n{n}_joint_test2")
    taken = {r["id"] for r in jt}
    jc = sample([r for r in joint if r["id"] not in taken], cal_joint, f"cal:n{n}_joint_test2")
    return {"onehop": one, "joint": cut(jt)}, {"onehop": cal_one, "joint": cut(jc)}


def timing_rows(onehop: list[dict], per_domain: int) -> list[dict]:
    seen: Counter = Counter()
    out = []
    for r in onehop:
        k = r["owners"][0]
        if seen[k] < per_domain:
            out.append(r)
            seen[k] += 1
    return out


@dataclass
class Unit:
    name: str
    kind: str                  # nocontext | cache | timing
    file: str | None = None    # onehop | joint
    length: int = 0
    seed: int | None = None
    expect: int = 0            # lines in a finished preds file
    arms: list[str] | None = None   # the arm set its records must hold (None: timing)
    split: str = "test"        # test | cal


def n_timing_records(t_rows: list[dict], batches: list[int]) -> int:
    """Timed batches at one L: per batch size, ceil(rows / size) per domain (as `run_timing` chunks them)."""
    per = Counter(r["owners"][0] for r in t_rows)
    return sum(-(-c // b) for b in batches for c in per.values())


def plan_units(rows: dict[str, list[dict]], lengths: list[int], seeds: list[int], t_rows: list[dict],
               t_batches: list[int], arms: list[str], cal: dict[str, list[dict]] | None = None) -> list[Unit]:
    units = [Unit(f"nocontext-{f}", "nocontext", f, expect=len(rows[f]), arms=["nocontext"]) for f in rows]
    if cal and any(cal.values()):
        units += [Unit(f"cal-{f}-L{L}-s0", "cache", f, L, 0, len(cal[f]), list(arms), "cal")
                  for L in lengths for f in cal if cal[f]]

    def acc(seed: int) -> list[Unit]:
        return [Unit(f"cache-{f}-L{L}-s{seed}", "cache", f, L, seed, len(rows[f]), list(arms))
                for L in lengths for f in rows]

    units += acc(seeds[0])
    if t_rows:
        units += [Unit(f"timing-L{L}", "timing", "onehop", L, 0, n_timing_records(t_rows, t_batches))
                  for L in lengths]
    for s in seeds[1:]:
        units += acc(s)
    return units


def done(unit: Unit, preds: Path) -> bool:
    """The unit's preds file has one line per row and (accuracy units) its records hold exactly the unit's arms."""
    p = preds / f"{unit.name}.jsonl"
    if not p.is_file():
        return False
    lines = [x for x in p.read_text().splitlines() if x.strip()]
    if len(lines) != unit.expect:
        return False
    if unit.arms is not None and lines and set(json.loads(lines[0])["arms"]) != set(unit.arms):
        return False
    return True


def _write(path: Path, recs: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in recs))
    os.replace(tmp, path)


def _load(path: str, device, dtype):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def base_available(base: str) -> bool:
    if Path(base).is_dir():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(base, "config.json"), str)
    except Exception:  # noqa: BLE001
        return False


def paragraphs(out: Path, local: str | None, write: bool) -> tuple[list[str] | None, str]:
    """(paragraphs or None, where from). The HF datasets cache is read offline in a dry run."""
    from callosum.eval.cache_reuse import load_wikitext_paragraphs
    if local:
        return (load_wikitext_paragraphs(local), local) if Path(local).is_file() else (None, local)
    cached = out / PARAS_CACHE
    if cached.is_file():
        return json.loads(cached.read_text()), str(cached)
    if not write:
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    try:
        paras = load_wikitext_paragraphs()
    except Exception as e:  # noqa: BLE001
        return None, f"wikitext-103-raw-v1 test (HF datasets cache): {type(e).__name__}"
    if write:
        out.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_name(cached.name + ".tmp")
        tmp.write_text(json.dumps(paras))
        os.replace(tmp, cached)
    return paras, "HF datasets wikitext-103-raw-v1 test"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--lengths", nargs="+", type=int, default=list(LENGTHS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--per-domain", type=int, default=100)
    ap.add_argument("--joint-rows", type=int, default=800)
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    ap.add_argument("--timing-per-domain", type=int, default=8)
    ap.add_argument("--timing-batches", nargs="+", type=int, default=[1, 8])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--token-budget", type=int, default=12000, help="context tokens per accuracy batch")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--data", default="data/tier4")
    ap.add_argument("--specs", default=None, help="specialist path template with {k}")
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--passages", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cal-per-domain", type=int, default=25, help="calibration rows per domain (gated arm)")
    ap.add_argument("--cal-joint", type=int, default=200, help="calibration joint rows (gated arm)")
    ap.add_argument("--limit", type=int, default=None, help="rows per domain and joint rows (smoke runs)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-min", type=float, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)

    bad = [x for x in a.arms if x not in ALL_ARMS]
    if bad or "own" not in a.arms or a.n < 2 or min(a.lengths) < 1 or not a.seeds:
        ap.error(f"--arms from {ALL_ARMS} including own (got {bad}); --n >= 2; --lengths >= 1; --seeds")
    if a.timing_per_domain and any(b > a.timing_per_domain or b < 1 for b in a.timing_batches):
        ap.error("--timing-batches between 1 and --timing-per-domain")
    data = Path(a.data)
    tmpl = a.specs or str(_freeze() / "runs" / "spec-d{k}u-tier4-s0" / "final")
    specs = [tmpl.format(k=k) for k in range(a.n)]
    files = [data / f"d{k}_id_test.jsonl" for k in range(a.n)] + [data / f"n{a.n}_joint_test2.jsonl",
                                                                   data / "entities.jsonl"]
    missing = [str(f) for f in files if not f.is_file()] + [s for s in specs if not base_available(s)]
    if not base_available(a.base):
        missing.append(f"base {a.base}")
    out = Path(a.out or os.path.join(_scratch(), "tier4", "cache_reuse"))
    preds = out / "preds"
    paras, para_src = paragraphs(out, a.passages, write=not a.print)
    if paras is None:
        missing.append(para_src)
    rows: dict[str, list[dict]] = {"onehop": [], "joint": []}
    cal: dict[str, list[dict]] = {"onehop": [], "joint": []}
    if not any(str(f) in missing for f in files):
        rows, cal = select_rows(data, a.n, a.per_domain, a.joint_rows, a.cal_per_domain, a.cal_joint, a.limit)
    t_rows = timing_rows(rows["onehop"], a.timing_per_domain) if a.timing_per_domain else []
    units = plan_units(rows, a.lengths, a.seeds, t_rows, a.timing_batches, a.arms, cal)
    if a.print:
        print(f"cache4: n={a.n} L={a.lengths} seeds={a.seeds} rows onehop={len(rows['onehop'])} "
              f"joint={len(rows['joint'])} cal={len(cal['onehop'])}+{len(cal['joint'])} timing={len(t_rows)}x{a.timing_batches} arms={a.arms} base={a.base} "
              f"passages={para_src} ({'?' if paras is None else len(paras)} paragraphs) device={a.device} -> {out}"
              + (f" MISSING {missing}" if missing else ""))
        for u in units:
            state = "done" if done(u, preds) else "todo"
            print(f"  {u.name:28s} {u.kind:9s} {u.expect:5d} records  {state}")
        print(f"cache4: {len(units)} units")
        return 0
    if missing:
        print(f"cache4: missing {missing}", file=sys.stderr)
        return 3

    import torch

    from callosum.eval import cache_reuse as cr
    from callosum.eval.chain import name_vocab
    from callosum.train.trainees import load_tokenizer
    t_start = time.time()
    todo = [u for u in units if a.force or not done(u, preds)]
    print(f"cache4: {len(todo)} of {len(units)} units to run", flush=True)
    if not todo:
        return 0
    preds.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32   # Turing: never bf16
    tok = load_tokenizer(a.tokenizer)
    src = cr.PassageSource(tok, paras)
    manifest = {"n": a.n, "lengths": a.lengths, "seeds": a.seeds, "arms": a.arms, "base": a.base, "specs": specs,
                "dtype": str(dtype), "passages": para_src, "n_paragraphs": len(paras),
                "paragraphs_sha256": hashlib.sha256(json.dumps(paras).encode()).hexdigest(),
                "data": str(data), "data_sha256": {f.name: _sha(f) for f in files},
                "rows": {f: [r["id"] for r in rs] for f, rs in rows.items()},
                "cal_rows": {f: [r["id"] for r in rs] for f, rs in cal.items()}, "timing_rows": [r["id"] for r in t_rows],
                "token_budget": a.token_budget, "timing_batches": a.timing_batches, "repeats": a.repeats}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    models = [_load(s, a.device, dtype) for s in specs]
    base = _load(a.base, a.device, dtype)
    ex = cr.CacheReuse(models, base, tok, name_vocab(tok, _jsonl(data / "entities.jsonl")), n=a.n, steps=a.steps)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rc = 0
    for u in todo:
        if a.max_min is not None and (time.time() - t_start) / 60 > a.max_min:
            print(f"cache4: time budget {a.max_min:g} min reached before {u.name}", file=sys.stderr, flush=True)
            rc = 5
            break
        t0 = time.time()
        if u.kind == "nocontext":
            recs = ex.run_nocontext(rows[u.file], batch=64)
        elif u.kind == "cache":
            which = cal if u.split == "cal" else rows
            recs = ex.run(which[u.file], src, u.length, u.seed, a.arms, batch=cr.batch_for(u.length, a.token_budget))
        else:
            recs = run_timing(cr, ex, src, t_rows, u.length, a.timing_batches, a.repeats)
        wall = time.time() - t0
        _write(preds / f"{u.name}.jsonl", recs)
        if u.kind != "timing":
            arms = list(recs[0]["arms"]) if recs else []
            acc = {arm: round(sum(r["arms"][arm]["correct"] for r in recs) / len(recs), 4) for arm in arms}
            with (out / "results.jsonl").open("a") as fh:
                fh.write(json.dumps({"unit": u.name, "file": u.file, "L": u.length, "seed": u.seed, "n": len(recs),
                                     "accuracy": acc, "wall_s": round(wall, 1), "timestamp": stamp}) + "\n")
            print(f"{u.name:28s} n={len(recs):4d} " + " ".join(f"{k}={v:.3f}" for k, v in acc.items()), flush=True)
        print(f"-- unit {u.name}: {wall:.1f} s", flush=True)
        if torch.device(a.device).type == "cuda":
            torch.cuda.empty_cache()
    print(f"cache4: {'STOPPED (time budget)' if rc else 'done'} after {(time.time() - t_start) / 60:.1f} min",
          flush=True)
    return rc


def run_timing(cr, ex, src, rows: list[dict], length: int, batches: list[int], repeats: int) -> list[dict]:
    """The reader's prefill timing at one L: per batch size, consecutive chunks of each domain's timing rows."""
    import torch
    dev = ex._device()
    recs = []
    by_dom: dict[int, list[dict]] = {}
    for r in rows:
        by_dom.setdefault(r["owners"][0], []).append(r)
    for b in batches:
        for rs in by_dom.values():
            for i in range(0, len(rs), b):
                part = rs[i:i + b]
                w, rd = cr.roles(part[0], ex.n)
                ctx = torch.tensor([src.ids(r["id"], 0, length) for r in part], dtype=torch.long, device=dev)
                reader = ex.specs[rd]
                split = cr.split_layer(reader)
                sources = {"writer": cr.encode_context(ex.specs[w], ctx, split),
                           "base": cr.encode_context(ex.base, ctx, split)}
                seqs = [cr._ids(ex.tok, cr.reader_prompt(r, None, ex.sep)) for r in part]
                t = cr.time_prefill(reader, ctx, seqs, sources, ex.eos, repeats=repeats)
                recs.append({"L": length, "batch": len(part), "batch_size": b, "reader": rd, "writer": w,
                             "ids": [r["id"] for r in part], "keys": [r.get("subject") for r in part],
                             "q_tokens": [len(s) for s in seqs], "seconds": t, "saving": cr.savings(t),
                             "device": str(dev)})
                del sources
    return recs


if __name__ == "__main__":
    sys.exit(main())
