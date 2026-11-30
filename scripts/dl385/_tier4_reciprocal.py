#!/usr/bin/env python3
"""Tier 4 reciprocal handoff, A to B to A (plan-adw-reciprocal-handoff; eval only, nothing trains): the per-handoff
arms of `callosum.eval.reciprocal` on the N = 2 three-hop chains, with the existing arms next to them.

    python3 scripts/dl385/_tier4_reciprocal.py [--set retrained|original] [--mode main|pre] [--n 2]
        [--files F ...] [--shuffle-seeds 0 1 2] [--T-from PATH | --T x] [--specs <template with {k}>]
        [--frozen DIR] [--integrity fail|warn] [--data data/tier4] [--out DIR] [--device cuda:0] [--batch 128]
        [--limit N] [--max-min M] [--force] [--print]

--set        retrained (primary): the freeze's spec-d{k}u-tier4-s0, T and frozen preds from compose_u/;
             original (replication): spec-d{k}-tier4-s0, compose/. T is the set's own selected T (T_n{N}.json:
             1.5 retrained, 2 original at N = 2), the T its frozen c3soft predictions were made at.
--mode pre   validation: the 3-hop rows of n{N}_joint_val. The reference arms (c6, c3argmax, c3soft at T, c6o, c2)
             through the plain executor, then the five identity arms (soft-soft, argmax-argmax, text-text, oracle,
             none) and the precondition arms (alone-b, forward-only, return-only).
--mode main  test: n{N}_joint_test3. The reference arms, the five identity arms, then every other arm (alone-b,
             forward-only, return-only, soft-text, text-soft, shuffle-1 / shuffle-2 / shuffle-both per seed).
Only 3-hop rows of a file are run (n{N}_joint_val also holds 2-hop rows).

Integrity unit (first, before any other arm runs; exit 7 when it fails unless --integrity warn): each identity arm
equals, pred for pred and correct for correct, (a) the reference arm run in this call through the plain executor
and (b) on files that have them, the frozen predictions <frozen>/<ref stem>-<file>.jsonl (--frozen, default
$CALLOSUM_FREEZE/tier4/compose_u/preds or compose/preds). soft-soft = c3soft, argmax-argmax = c3argmax,
text-text = c6, oracle = c6o, none = c2. With --limit the frozen rows are matched by id.

Preds: <out>/<set>/preds/<stem>-<file>.jsonl (default out $CALLOSUM_SCRATCH/tier4/compose_recip), in
`_tier4_compose.py`'s row format (+ `recip`), stems `chain.preds_tag` for the reference arms and
`reciprocal.preds_stem` (recip-<arm>-oracle-n<N>) for the others; a results row per file in
<out>/<set>/results.jsonl; summaries merged into <out>/<set>/recip_<mode>_n<N>.json. Resumable: a unit whose preds
file exists with one line per row is skipped (--force redoes it); files are written to a temporary name and
renamed. --max-min M: no new unit starts after M minutes (exit 5; run again to resume).

fp16 on cuda, fp32 on cpu; never bf16. Uses --device as given and never sets CUDA_VISIBLE_DEVICES (the GPU queue
does). Read only under the freeze. Exit: 0 ok, 2 usage, 3 input missing, 5 the time budget was reached before every
unit ran, 7 the integrity unit failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REF_ARMS = ("c6", "c3argmax", "c3soft", "c6o", "c2")
SETS = {"retrained": {"specs": "spec-d{k}u-tier4-s0", "compose": "compose_u"},
        "original": {"specs": "spec-d{k}-tier4-s0", "compose": "compose"}}
FILES = {"pre": "joint_val", "main": "joint_test3"}
HOPS = 3


def _freeze() -> Path:
    return Path(os.environ.get("CALLOSUM_FREEZE", "/path/to/host-disk/backups/callosum/freeze-2026-11-03")) / "tier4"


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def load_rows(path: Path, limit: int | None = None) -> list[dict]:
    """The 3-hop rows of a chain file, in file order."""
    rows = [r for r in _jsonl(path) if r.get("hops") == HOPS]
    return rows[:limit] if limit else rows


@dataclass
class Unit:
    file: str
    kind: str                # ref | recip
    stem: str                # the preds file stem this unit writes
    arm: object              # ref: the chain arm name; recip: a reciprocal.Arm
    phase: int               # 1 = the integrity unit's inputs (reference + identity arms), 2 = the rest

    def path(self, preds: Path) -> Path:
        return preds / f"{self.stem}-{self.file}.jsonl"


def plan_units(n: int, mode: str, files: list[str], shuffle_seeds: list[int], temp: float | None) -> list[Unit]:
    """The work of one call, in order: per file the reference arms, the identity arms, then the other arms."""
    from callosum.eval.chain import preds_tag
    from callosum.eval.reciprocal import INTEGRITY_ARMS, PRE_ARMS, arm_set, preds_stem
    arms = list(PRE_ARMS) if mode == "pre" else arm_set(shuffle_seeds)
    ident = {a.tag for a in INTEGRITY_ARMS}
    units: list[Unit] = []
    for f in files:
        units += [Unit(f, "ref", preds_tag(a, n, "oracle", temp if a == "c3soft" else None), a, 1) for a in REF_ARMS]
        units += [Unit(f, "recip", preds_stem(a, n), a, 1 if a.tag in ident else 2) for a in arms]
    return sorted(units, key=lambda u: (files.index(u.file), u.phase))   # stable: order within a phase is kept


def ref_stems(n: int, temp: float | None) -> dict[str, str]:
    """identity arm tag -> the reference arm's preds stem."""
    from callosum.eval.chain import preds_tag
    from callosum.eval.reciprocal import IDENTITIES
    return {tag: preds_tag(ref, n, "oracle", temp if ref == "c3soft" else None) for tag, ref in IDENTITIES.items()}


def done(unit: Unit, preds: Path, n_rows: int) -> bool:
    p = unit.path(preds)
    if not p.is_file():
        return False
    with p.open() as fh:
        return sum(1 for line in fh if line.strip()) == n_rows


def integrity(preds: Path, frozen: Path | None, n: int, temp: float | None, file: str) -> dict:
    """The integrity unit on one file, from the preds on disk. -> {"ok", "checks": {<arm> = <ref> [frozen]:
    {"n", "mismatch", "ids"}}}. A frozen file that does not exist is skipped (the validation rows have none) and
    listed under "no_frozen"."""
    from callosum.eval.reciprocal import mismatches, preds_stem
    out: dict = {"file": file, "checks": {}, "no_frozen": [], "ok": True}
    for tag, ref in ref_stems(n, temp).items():
        got = _jsonl(preds / f"{preds_stem(tag, n)}-{file}.jsonl")
        sides = {"in-job": preds / f"{ref}-{file}.jsonl"}
        if frozen is not None:
            sides["frozen"] = frozen / f"{ref}-{file}.jsonl"
        for side, p in sides.items():
            if not p.is_file():
                if side == "frozen":
                    out["no_frozen"].append(p.name)
                    continue
                raise FileNotFoundError(p)
            want = _jsonl(p)
            if side == "frozen":   # --limit, or a file with other hop counts: match the rows this call ran
                ids = {r["id"] for r in got}
                want = [r for r in want if r["id"] in ids]
            bad = mismatches(got, want)
            out["checks"][f"{tag} = {ref} [{side}]"] = {"n": len(got), "mismatch": len(bad), "ids": bad[:20]}
            out["ok"] = out["ok"] and not bad
    return out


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
    ap.add_argument("--set", default="retrained", choices=sorted(SETS))
    ap.add_argument("--mode", default="main", choices=["main", "pre"])
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--shuffle-seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--T", type=float, default=None)
    ap.add_argument("--T-from", default=None)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--data", default="data/tier4")
    ap.add_argument("--specs", default=None, help="specialist path template with {k}")
    ap.add_argument("--frozen", default=None, help="directory of the frozen reference preds ('none' = skip)")
    ap.add_argument("--integrity", default="fail", choices=["fail", "warn"])
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-min", type=float, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="do not print per-arm accuracy (smoke runs)")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)

    if a.n < 2:
        ap.error("--n >= 2")
    sel = SETS[a.set]
    data = Path(a.data)
    files = a.files or [f"n{a.n}_{FILES[a.mode]}"]
    tmpl = a.specs or str(_freeze() / "runs" / sel["specs"] / "final")
    specs = [tmpl.format(k=k) for k in range(a.n)]
    t_from = Path(a.T_from) if a.T_from else _freeze() / sel["compose"] / f"T_n{a.n}.json"
    frozen = None if a.frozen == "none" else Path(a.frozen) if a.frozen else _freeze() / sel["compose"] / "preds"
    missing = [str(data / f"{f}.jsonl") for f in files if not (data / f"{f}.jsonl").is_file()]
    missing += [s for s in specs if not Path(s).is_dir()]
    if not (data / "entities.jsonl").is_file():
        missing.append(str(data / "entities.jsonl"))
    if a.T is None and not t_from.is_file():
        missing.append(str(t_from))
    temp = a.T
    if temp is None and t_from.is_file():
        temp = float(json.loads(t_from.read_text())["T"])
    if frozen is not None and not frozen.is_dir():
        missing.append(str(frozen))
    out = Path(a.out or os.path.join(_scratch(), "tier4", "compose_recip")) / a.set
    preds = out / "preds"
    units = plan_units(a.n, a.mode, files, a.shuffle_seeds, temp)
    rows_by = {f: load_rows(data / f"{f}.jsonl", a.limit) for f in files if (data / f"{f}.jsonl").is_file()}
    if a.print:
        print(f"recip4: set={a.set} mode={a.mode} n={a.n} files={files} T={temp} device={a.device} batch={a.batch} "
              f"specs={specs} frozen={frozen} -> {out}" + (f" MISSING {missing}" if missing else ""))
        for f in files:
            rows = rows_by.get(f, [])
            orders: dict[str, int] = {}
            for r in rows:
                key = "".join(str(k) for k in r.get("owners") or [])
                orders[key] = orders.get(key, 0) + 1
            have = [] if frozen is None else [s for s in ref_stems(a.n, temp).values()
                                              if (frozen / f"{s}-{f}.jsonl").is_file()]
            print(f"  {f}: {len(rows)} 3-hop rows, owner orders {dict(sorted(orders.items()))}; frozen reference "
                  f"preds for {len(have)} of {len(REF_ARMS)} arms")
        for u in units:
            print(f"  {u.file:18s} phase {u.phase} {u.kind:5s} {u.stem}")
        print(f"recip4: {len(units)} units")
        return 0
    if missing:
        print(f"recip4: missing {missing}", file=sys.stderr)
        return 3
    empty = [f for f, rows in rows_by.items() if len(rows) < 2]
    if empty:
        print(f"recip4: fewer than two 3-hop rows in {empty}", file=sys.stderr)
        return 3

    import torch

    from callosum.eval.chain import ExecConfig, name_vocab, summarise
    from callosum.eval.reciprocal import BASE_ARM, ReciprocalExecutor
    from callosum.train.trainees import load_tokenizer
    t_start = time.time()
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32   # Turing: never bf16
    sha = {f: hashlib.sha256((data / f"{f}.jsonl").read_bytes()).hexdigest() for f in files}
    todo = [u for u in units if a.force or not done(u, preds, len(rows_by[u.file]))]
    print(f"recip4: set={a.set} mode={a.mode} n={a.n} T={temp}: {len(todo)} of {len(units)} units to run", flush=True)
    summary_path = out / f"recip_{a.mode}_n{a.n}.json"
    report = json.loads(summary_path.read_text()) if summary_path.is_file() else {"runs": {}}
    report.update(n=a.n, mode=a.mode, set=a.set, T=temp, steps=a.steps, batch=a.batch, seed=a.seed, data=str(data),
                  specs=specs, shuffle_seeds=a.shuffle_seeds, limit=a.limit)
    preds.mkdir(parents=True, exist_ok=True)
    ex = None
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def run_units(batch_of: list[Unit]) -> int:
        nonlocal ex
        for u in batch_of:
            if a.max_min is not None and (time.time() - t_start) / 60 > a.max_min:
                print(f"recip4: time budget {a.max_min:g} min reached before {u.file} {u.stem}", file=sys.stderr,
                      flush=True)
                return 5
            if ex is None:
                tok = load_tokenizer(a.tokenizer)
                models = [_load(s, a.device, dtype) for s in specs]
                ex = ReciprocalExecutor(models, tok, name_vocab(tok, _jsonl(data / "entities.jsonl")))
            rows = rows_by[u.file]
            t0 = time.time()
            if u.kind == "ref":
                recs = ex.run(rows, ExecConfig(n=a.n, arm=u.arm, temp=temp if u.arm == "c3soft" else 1.0,
                                               steps=a.steps, seed=a.seed, batch=a.batch))
            else:
                recs = ex.run_arm(rows, u.arm, ExecConfig(n=a.n, arm=BASE_ARM, temp=temp, steps=a.steps,
                                                          seed=a.seed, batch=a.batch))
            wall = time.time() - t0
            _write(u.path(preds), recs)
            s = summarise(recs)
            s["timing"] = {"wall_s": round(wall, 2), "batch": a.batch}
            report["runs"][f"{u.stem}|{u.file}"] = s
            with (out / "results.jsonl").open("a") as fh:
                fh.write(json.dumps({"tag": u.stem, "kind": u.kind, "T": temp, "n_domains": a.n, "router": "oracle",
                                     "set": a.set, "split": u.file, "n": s["n"], "accuracy": s["accuracy"],
                                     "timestamp": stamp, "data": str(data), "data_sha256": sha[u.file],
                                     "limit": a.limit}) + "\n")
            acc = "" if a.quiet else f" acc={s['accuracy']:.4f}"
            print(f"{u.stem:36s} {u.file:18s} n={s['n']:5d}{acc} {wall:.1f} s", flush=True)
            summary_path.write_text(json.dumps(report, indent=1) + "\n")
        return 0

    rc = run_units([u for u in todo if u.phase == 1])
    if rc == 0:
        ok = True
        for f in files:
            chk = integrity(preds, frozen, a.n, temp, f)
            report.setdefault("integrity", {})[f] = chk
            ok = ok and chk["ok"]
            for name, c in chk["checks"].items():
                print(f"integrity {f}: {name}: {c['n'] - c['mismatch']}/{c['n']} rows equal"
                      + (f" MISMATCH {c['ids']}" if c["mismatch"] else ""), flush=True)
            if chk["no_frozen"]:
                print(f"integrity {f}: no frozen preds for {chk['no_frozen']}", flush=True)
        summary_path.write_text(json.dumps(report, indent=1) + "\n")
        if not ok:
            print("recip4: INTEGRITY UNIT FAILED: an identity arm does not reproduce its reference",
                  file=sys.stderr, flush=True)
            if a.integrity == "fail":
                return 7
        rc = run_units([u for u in todo if u.phase == 2])
    print(f"recip4: {'STOPPED (time budget)' if rc else 'done'} after {(time.time() - t_start) / 60:.1f} min",
          flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
