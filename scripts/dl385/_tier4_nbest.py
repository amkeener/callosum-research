#!/usr/bin/env python3
"""Tier 4 n-best whole candidates (plan-adw-channel-options E1; eval only, nothing trains): the arms of
`callosum.eval.nbest` over one N-world's frozen specialists, with the paper's arms next to them.

    python3 scripts/dl385/_tier4_nbest.py --n N [--mode main|pre] [--routers oracle <run dir or name> ...]
        [--files F ...] [--ks 2 3] [--shuffle-seeds 0 1 2] [--shuffle-files confab]
        [--ref-arms c6 c3argmax c3soft] [--T-from PATH | --T x] [--specs <template with {k}>] [--data data/tier4]
        [--out DIR] [--device cuda:0] [--batch 128] [--limit N] [--max-min M] [--force] [--print]

--mode pre   the precondition's inputs: arm nbest-k1 (with the beam's candidates in every record) on the validation
             splits n{N}_conf_val and n{N}_joint_val, oracle routing. No reference arms, no shuffles.
--mode main  per router and file: the reference arms (c6, c3argmax, c3soft at the selected T) through the plain
             executor, then one n-best call for nbest-k1 and nbest-{marginal,embed,text}-k{2,3}, plus their
             shuffled-alternatives controls (seeds --shuffle-seeds) under ORACLE routing on the files whose name
             ends in one of --shuffle-files (default: the confabulation set, where H-N3 is scored). Default files
             n{N}_confab n{N}_joint_test2 n{N}_joint_test3.

Defaults are E1's setting: the retrained specialists of the freeze ($CALLOSUM_FREEZE, default
/path/to/host-disk/backups/callosum/freeze-2026-11-03: tier4/runs/spec-d{k}u-tier4-s0/final), the selected T per N
(tier4/compose_u/T_n{N}.json), routers by name under tier4/runs/ (their final/). Read only: nothing is written
under the freeze.

Preds: <out>/preds/<stem>-<file>.jsonl, in `_tier4_compose.py`'s row format (+ `nbest`, `scores.nbest_w1`), stems
`chain.preds_tag` for the reference arms and `nbest.preds_stem` (nbest-<mode>-k<k>[-shufalt<seed>]-<router>-n<N>)
for the others; a results row per file in <out>/results.jsonl; summaries merged into <out>/nbest_<mode>_n<N>.json.
Resumable: a unit (reference arm x file, or the n-best call of one router x file) whose preds files all exist with
one line per row is skipped (--force redoes it); files are written to a temporary name and renamed.
--max-min M: no new unit starts after M minutes (exit 5; run again to resume).

fp16 on cuda, fp32 on cpu; never bf16. Uses --device as given and never sets CUDA_VISIBLE_DEVICES (the GPU queue
does). Exit: 0 ok, 2 usage, 3 input missing, 5 the time budget was reached before every unit ran.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REF_ARMS = ("c6", "c3argmax", "c3soft")
PRE_FILES = ("conf_val", "joint_val")
MAIN_FILES = ("confab", "joint_test2", "joint_test3")
SHUFFLE_FILES = ("confab",)   # H-N3 is scored on the confabulation set


def _freeze() -> Path:
    return Path(os.environ.get("CALLOSUM_FREEZE", "/path/to/host-disk/backups/callosum/freeze-2026-11-03")) / "tier4"


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def router_dir(spec: str) -> Path:
    p = Path(spec)
    return p if p.is_dir() else _freeze() / "runs" / spec


@dataclass
class Unit:
    router: str                 # the router's tag: "oracle" or the run's name
    file: str
    kind: str                   # ref | nbest
    stems: list[str]            # preds file stems this unit writes
    arm: str | None = None      # ref: the chain arm
    temp: float | None = None   # ref c3soft: T
    arms: list = field(default_factory=list)   # nbest: the nbest.Arm list

    def paths(self, preds: Path) -> list[Path]:
        return [preds / f"{s}-{self.file}.jsonl" for s in self.stems]


def plan_units(n: int, mode: str, routers: list[str], files: list[str], ks: list[int], shuffle_seeds: list[int],
               shuffle_files: list[str], ref_arms: list[str], temp: float | None) -> list[Unit]:
    """The work of one call, in order: per router, per file, the reference arms then the n-best call."""
    from callosum.eval.chain import preds_tag
    from callosum.eval.nbest import Arm, arm_set, preds_stem
    units: list[Unit] = []
    for r in routers:
        for f in files:
            if mode == "pre":
                arms = [Arm("k1")]
            else:
                for arm in ref_arms:
                    t = temp if arm == "c3soft" else None
                    units.append(Unit(r, f, "ref", [preds_tag(arm, n, r, t)], arm=arm, temp=t))
                shuf = shuffle_seeds if r == "oracle" and any(f.endswith(s) for s in shuffle_files) else []
                arms = arm_set(ks, shuf)
            units.append(Unit(r, f, "nbest", [preds_stem(a, n, r) for a in arms], arms=arms))
    return units


def done(unit: Unit, preds: Path, n_rows: int) -> bool:
    """Every preds file of the unit exists with one line per row."""
    for p in unit.paths(preds):
        if not p.is_file():
            return False
        with p.open() as fh:
            if sum(1 for line in fh if line.strip()) != n_rows:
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--mode", default="main", choices=["main", "pre"])
    ap.add_argument("--routers", nargs="+", default=["oracle"])
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--ks", nargs="+", type=int, default=[2, 3])
    ap.add_argument("--shuffle-seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--shuffle-files", nargs="*", default=list(SHUFFLE_FILES), help="file-name suffixes")
    ap.add_argument("--ref-arms", nargs="*", default=list(REF_ARMS))
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--T-from", default=None)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--data", default="data/tier4")
    ap.add_argument("--specs", default=None, help="specialist path template with {k}")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-min", type=float, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)

    bad = [x for x in a.ref_arms if x not in REF_ARMS]
    if bad or a.n < 2 or min(a.ks) < 2:
        ap.error(f"--ref-arms from {REF_ARMS} (got {bad}); --n >= 2; --ks >= 2")
    if a.mode == "pre" and a.routers != ["oracle"]:
        ap.error("--mode pre runs under oracle routing")
    data = Path(a.data)
    files = a.files or [f"n{a.n}_{s}" for s in (PRE_FILES if a.mode == "pre" else MAIN_FILES)]
    tmpl = a.specs or str(_freeze() / "runs" / "spec-d{k}u-tier4-s0" / "final")
    specs = [tmpl.format(k=k) for k in range(a.n)]
    rdirs = {("oracle" if r == "oracle" else router_dir(r).name): (None if r == "oracle" else router_dir(r))
             for r in a.routers}
    t_from = Path(a.T_from) if a.T_from else _freeze() / "compose_u" / f"T_n{a.n}.json"
    need_t = a.mode == "main" and "c3soft" in a.ref_arms and a.T is None
    missing = [str(data / f"{f}.jsonl") for f in files if not (data / f"{f}.jsonl").is_file()]
    missing += [s for s in specs if not Path(s).is_dir()]
    missing += [str(d / "final") for d in rdirs.values() if d is not None and not (d / "final").is_dir()]
    if not (data / "entities.jsonl").is_file():
        missing.append(str(data / "entities.jsonl"))
    if need_t and not t_from.is_file():
        missing.append(str(t_from))
    temp = a.T
    if need_t and t_from.is_file():
        temp = float(json.loads(t_from.read_text())["T"])
    out = Path(a.out or os.path.join(_scratch(), "tier4", "compose_nbest"))
    preds = out / "preds"
    units = plan_units(a.n, a.mode, list(rdirs), files, a.ks, a.shuffle_seeds, a.shuffle_files, a.ref_arms, temp)
    if a.print:
        print(f"nbest4: mode={a.mode} n={a.n} routers={list(rdirs)} files={files} T={temp} ks={a.ks} "
              f"device={a.device} batch={a.batch} specs={specs} -> {out}" + (f" MISSING {missing}" if missing else ""))
        for u in units:
            what = u.arm if u.kind == "ref" else f"{len(u.arms)} n-best arms"
            print(f"  {u.router:24s} {u.file:18s} {u.kind:5s} {what} ({len(u.stems)} preds files)")
        print(f"nbest4: {len(units)} units, {sum(len(u.stems) for u in units)} preds files")
        return 0
    if missing:
        print(f"nbest4: missing {missing}", file=sys.stderr)
        return 3

    import torch

    from callosum.eval.chain import ExecConfig, Router, name_vocab, summarise
    from callosum.eval.nbest import NBestExecutor
    from callosum.train.trainees import load_tokenizer
    t_start = time.time()
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32   # Turing: never bf16
    rows_by = {f: (_jsonl(data / f"{f}.jsonl")[:a.limit] if a.limit else _jsonl(data / f"{f}.jsonl")) for f in files}
    sha = {f: hashlib.sha256((data / f"{f}.jsonl").read_bytes()).hexdigest() for f in files}
    todo = [u for u in units if a.force or not done(u, preds, len(rows_by[u.file]))]
    print(f"nbest4: mode={a.mode} n={a.n} routers={list(rdirs)} T={temp}: {len(todo)} of {len(units)} units to run",
          flush=True)
    summary_path = out / f"nbest_{a.mode}_n{a.n}.json"
    report = json.loads(summary_path.read_text()) if summary_path.is_file() else {"runs": {}}
    report.update(n=a.n, mode=a.mode, T=temp, ks=a.ks, width=a.width, steps=a.steps, batch=a.batch, seed=a.seed,
                  data=str(data), specs=specs, shuffle_seeds=a.shuffle_seeds)
    if not todo:
        return 0
    preds.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(a.tokenizer)
    models = [_load(s, a.device, dtype) for s in specs]
    vocab = name_vocab(tok, _jsonl(data / "entities.jsonl"))
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rc = 0
    for rtag, rdir in rdirs.items():
        mine = [u for u in todo if u.router == rtag]
        if not mine:
            continue
        router = None if rdir is None else Router(_load(str(rdir / "final"), a.device, dtype), tok, a.n)
        ex = NBestExecutor(models, tok, vocab, router)
        for u in mine:
            if a.max_min is not None and (time.time() - t_start) / 60 > a.max_min:
                print(f"nbest4: time budget {a.max_min:g} min reached before {u.router} {u.file} {u.kind}",
                      file=sys.stderr, flush=True)
                rc = 5
                break
            rows = rows_by[u.file]
            t0 = time.time()
            if u.kind == "ref":
                cfg = ExecConfig(n=a.n, arm=u.arm, temp=u.temp or 1.0, steps=a.steps, seed=a.seed, batch=a.batch)
                got = {u.stems[0]: ex.run(rows, cfg)}
            else:
                cfg = ExecConfig(n=a.n, arm="c3argmax", steps=a.steps, seed=a.seed, batch=a.batch)
                by_tag = ex.run_arms(rows, cfg, u.arms, kmax=max(a.ks), width=a.width)
                got = {s: by_tag[arm.tag] for s, arm in zip(u.stems, u.arms)}
            wall = time.time() - t0
            for stem, recs in got.items():
                _write(preds / f"{stem}-{u.file}.jsonl", recs)
                s = summarise(recs)
                s["timing"] = {"unit_wall_s": round(wall, 2), "unit_files": len(got), "batch": a.batch}
                report["runs"][f"{stem}|{u.file}"] = s
                with (out / "results.jsonl").open("a") as fh:
                    fh.write(json.dumps({"tag": stem, "kind": u.kind, "T": u.temp, "n_domains": a.n, "router": rtag,
                                         "split": u.file, "n": s["n"], "accuracy": s["accuracy"], "timestamp": stamp,
                                         "data": str(data), "data_sha256": sha[u.file]}) + "\n")
                print(f"{stem:40s} {u.file:18s} n={s['n']:5d} acc={s['accuracy']:.4f} fail={s['fail_kind']}",
                      flush=True)
            print(f"-- unit {u.router} {u.file} {u.kind}: {wall:.1f} s", flush=True)
            summary_path.write_text(json.dumps(report, indent=1) + "\n")
        del ex, router
        if rc:
            break
    print(f"nbest4: {'STOPPED (time budget)' if rc else 'done'} after {(time.time() - t_start) / 60:.1f} min",
          flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
