#!/usr/bin/env python3
"""Export compact per-example prediction files for the paper's calibration experiments, so the paired AURC
differences and their clustered bootstrap intervals can be recomputed without datasets or checkpoints
(`scripts/analysis/verify_per_item.py` does that from these files alone). CPU only; nothing is loaded but JSONL.

    python3 scripts/analysis/export_per_item.py [--freeze DIR] [--scratch DIR] [--out experiments/per_item]
        [--only tier2 tier4 generalist entropy_diag scale7b] [--digits 9] [--print]

Inputs: the per-row prediction files of the 2026-11-03 results freeze (--freeze, or $CALLOSUM_FREEZE; read only)
and of the build disk (--scratch, or $CALLOSUM_SCRATCH; read only). Which rows are exported is driven by the
committed summaries (`freeze/tier2/rescore_2x2.json`, `freeze/tier4/compose*/rc_*.json`,
`freeze/tier4/compose/c1calib*.json`, `experiments/tier4/entropy_diag.json`,
`experiments/scale7b/results/p1/select.json`): the arms, the splits and the selected temperature of each summary.

Output: gzip JSONL under --out, one row per (example, arm), sorted by (split, id, arm), floats rounded to --digits
significant digits (9: enough to round-trip the float32 scores, so no ties are created), gzip header without name or time, so a re-run is byte-identical. `MANIFEST.json` lists each
file's rows, size, hashes, the summary it backs and its source files (relative to the freeze / scratch roots).
The schema is in `experiments/per_item/README.md`. No prompt, context or passage text is exported.

Non-finite scores: NaN (no score for the row) is written as null, +inf / -inf as the strings "inf" / "-inf".
Exit: 0 ok, 2 usage, 3 an input is missing, 4 an input breaks an assumption the export relies on.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from callosum.eval.scoring import exact_match  # noqa: E402  (torch-free)

EXPERIMENTS = ("tier2", "tier4", "generalist", "entropy_diag", "scale7b")
WRITER = ("logp_sum", "pmax_min", "pmax_mean", "margin_min", "neg_ent")  # callosum.eval.chain.SCORES, by name
TIER2_TEMPS = (0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2)  # _tier2_rescore_2x2.TEMPS
TIER2_SPLITS = ("confab_fresh", "joint_fresh_key")
TIER4_SETS = {"original": "compose", "retrained": "compose_u"}
GEN_SEGMENTS, GEN_STATS = ("hop1", "hop2", "final", "all"), ("pmax_min", "logp_sum", "margin_min")
DIAG_MODES = ("tailperm", "tailflat")
SCALE7B_SEEDS = (0, 1, 2)
# Nine significant digits round-trip a float32, which is what the models' scores are. Six is not enough: scores
# saturate near 1.0 and near 0.0, rounding ties them, and the tie order moves AURC in the fourth decimal.
DIGITS = 9


class ExportError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


# ------------------------------------------------------------------ encoding
def fnum(x, digits: int = DIGITS):
    """A score as written: finite -> rounded to `digits` significant digits; NaN / None -> None; inf -> a string."""
    if x is None:
        return None
    x = float(x)
    if x != x:
        return None
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(f"{x:.{digits}g}")


def text(s):
    return None if s is None else str(s).strip()


def dumps(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                   for r in rows).encode("utf-8")


def gz_bytes(raw: bytes) -> bytes:
    """Deterministic gzip: no file name, mtime 0, level 9."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as g:
        g.write(raw)
    return buf.getvalue()


def write_rows(path: Path, rows: list[dict]) -> dict:
    raw = dumps(rows)
    gz = gz_bytes(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gz)
    return {"rows": len(rows), "bytes": len(gz), "sha256": hashlib.sha256(gz).hexdigest(),
            "sha256_jsonl": hashlib.sha256(raw).hexdigest()}


def jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        raise ExportError(3, f"missing input: {p}")
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def by_id(rows: list[dict], what: str) -> dict[str, dict]:
    out = {r["id"]: r for r in rows}
    if len(out) != len(rows):
        raise ExportError(4, f"duplicate ids in {what}")
    return out


def preds_tag(arm: str, n: int, router: str, temp: float | None = None) -> str:
    """`callosum.eval.chain.preds_tag` without the shuffle flag (that module imports torch)."""
    t = f"-t{temp:g}" if arm.startswith("c3soft") and temp is not None else ""
    return f"{arm}{t}-{router}-n{n}"


# ------------------------------------------------------------------ row builders (pure; tested on synthetic input)
def tier2_rows(split: str, arg: list[dict], aconf: list[dict], keys: list[dict], soft: dict[float, list[dict]],
               digits: int = DIGITS) -> list[dict]:
    """Tier 2 confirmation: the text channel (C3-argmax's answers) and the soft channel at every T of the sweep.
    The writer's confidence (A2, one pass) is the same on every arm of an item."""
    ids = [r["id"] for r in arg]
    if ids != sorted(ids):  # the scorer walks the rows in file order; the export is sorted by id
        raise ExportError(4, f"tier 2 {split}: source rows are not in id order")
    ac, kk = by_id(aconf, f"a_conf {split}"), by_id(keys, f"keys {split}")
    out = []
    for arm, temp, rows in [("text", None, arg)] + [("soft", t, soft[t]) for t in sorted(soft)]:
        for r in rows:
            i = r["id"]
            if i not in ac or i not in kk:
                continue
            row = {"id": i, "cluster": sorted(kk[i]["keys"]), "split": split, "arm": arm, "T": temp,
                   "subject": r.get("owner"), "gold": text(r["answer"]), "pred": text(r["prediction"]),
                   "correct": int(bool(r["correct"])), "answered": bool(r["answered"])}
            row |= {f"w_{s}": fnum(ac[i][s], digits) for s in WRITER}
            row |= {"r_margin": fnum(r["margin"], digits), "r_p_top1": fnum(r["p_top1"], digits)}
            out.append(row)
    return sorted(out, key=lambda r: (r["id"], r["arm"] != "text", r["T"] or 0))


def tier4_rows(split: str, n: int, spec_set: str, router: str, arms: dict[str, tuple[float | None, list[dict]]],
               digits: int = DIGITS) -> list[dict]:
    """Tier 4 composed arms. arms[name] = (T or None, the compose preds). One row per (chain, arm)."""
    out = []
    for arm, (temp, rows) in arms.items():
        for r in rows:
            sc = r["scores"]
            row = {"id": r["id"], "cluster": sorted(r["keys"]), "split": split, "n": n, "set": spec_set,
                   "router": router, "arm": arm, "T": temp, "hops": r["hops"], "unknown_hop": r.get("unknown_hop"),
                   "gold": text(r["answer"]), "pred": text(r["pred"]), "correct": int(bool(r["correct"])),
                   "owners": r["owners"], "routes": r["routes"], "route_ok": [bool(x) for x in r["route_ok"]],
                   "handoff": [text(x) for x in r["names"]], "handoff_ok": [bool(x) for x in r["name_ok"]],
                   "stopped": r.get("stopped")}
            row |= {f"w_{s}": fnum(sc.get(s), digits) for s in WRITER}
            row |= {"r_margin": fnum(sc.get("final_margin"), digits), "r_logp": fnum(sc.get("final_logp"), digits)}
            out.append(row)
    order = {a: k for k, a in enumerate(arms)}
    return sorted(out, key=lambda r: (r["id"], order[r["arm"]]))


def generalist_rows(split: str, n: int, condition: str, seed: int, mine: list[dict], ref: list[dict],
                    digits: int = DIGITS) -> list[dict]:
    """A tier 4 generalist's rows. `mine` = its confidence file (`answer` there is its final answer); `ref` = a
    composed arm's preds on the same split, which carry the gold answer and the cluster key (the chain's subject)."""
    meta = by_id(ref, f"composed preds {split}")
    out = []
    for r in mine:
        m = meta.get(r["id"])
        if m is None:
            continue
        pred = r["answer"]
        row = {"id": r["id"], "cluster": sorted(m["keys"]), "split": split, "n": n, "arm": "generalist",
               "run": condition, "seed": seed, "hops": m["hops"], "unknown_hop": m.get("unknown_hop"),
               "gold": text(m["answer"]), "pred": text(pred), "correct": int(exact_match(pred, m["answer"]))}
        row |= {f"g_{sg}_{st}": fnum(r[f"{sg}_{st}"], digits) for sg in GEN_SEGMENTS for st in GEN_STATS}
        out.append(row)
    return sorted(out, key=lambda r: r["id"])


def scale7b_rows(seed: int, arms: dict[str, list[dict]], digits: int = DIGITS) -> list[dict]:
    """7B scale check, one data seed. arms[export name] = the reader stage's preds for that arm."""
    out = []
    for arm, rows in arms.items():
        for r in rows:
            sc = r["scores"]
            row = {"id": r["id"], "cluster": sorted(r["keys"]), "split": "test", "data_seed": seed, "arm": arm,
                   "T": r.get("T"), "K": r.get("K"), "withheld": bool(r["withheld"]), "gold": text(r["answer"]),
                   "pred": text(r["pred"]), "correct": int(bool(r["correct"])),
                   "correct_gold": int(bool(r["correct_gold"])), "unknown": bool(r["unknown"]),
                   "handoff": text(r.get("name")), "handoff_ok": None if r.get("name_ok") is None else bool(r["name_ok"]),
                   "stopped": r.get("stopped")}
            row |= {f"w_{s}": fnum(sc.get(s), digits) for s in WRITER}
            row |= {"r_margin": fnum(sc.get("final_margin"), digits), "r_logp": fnum(sc.get("final_logp"), digits)}
            out.append(row)
    order = {a: k for k, a in enumerate(arms)}
    return sorted(out, key=lambda r: (r["id"], order[r["arm"]]))


# ------------------------------------------------------------------ experiments
class Ctx:
    def __init__(self, freeze: Path, scratch: Path, out: Path, digits: int, summaries: Path = ROOT):
        self.freeze, self.scratch, self.out, self.digits, self.summaries = freeze, scratch, out, digits, summaries
        self.manifest: dict[str, dict] = {}

    def src(self, p: Path) -> str:
        for name, base in (("freeze", self.freeze), ("scratch", self.scratch)):
            try:
                return f"{name}:{p.relative_to(base).as_posix()}"
            except ValueError:
                pass
        raise ExportError(4, f"input outside the freeze and scratch roots: {p.name}")

    def emit(self, rel: str, rows: list[dict], summary: str, sources: list[Path]) -> None:
        info = write_rows(self.out / rel, rows)
        self.manifest[rel] = {**info, "summary": summary, "sources": sorted(self.src(p) for p in sources)}
        print(f"{rel}: {info['rows']} rows, {info['bytes']} bytes", flush=True)


def export_tier2(c: Ctx) -> None:
    s = c.freeze / "tier2"
    for split in TIER2_SPLITS:
        paths = {"arg": s / "confab_items" / f"c3argmax-s0-{split}.jsonl",
                 "ac": s / "a_conf" / f"c3argmax-aconf-{split}.jsonl",
                 "keys": s / "preds" / f"c3argmax-k1-s0-{split}.jsonl"}
        soft = {t: s / "confab_items" / f"c3soft-t{t:g}-s0-{split}.jsonl" for t in TIER2_TEMPS}
        soft = {t: p for t, p in soft.items() if p.is_file()}
        if not soft:
            raise ExportError(3, f"no tier 2 soft rows for {split} under {s}")
        rows = tier2_rows(split, jsonl(paths["arg"]), jsonl(paths["ac"]), jsonl(paths["keys"]),
                          {t: jsonl(p) for t, p in soft.items()}, c.digits)
        c.emit(f"tier2/{split}.jsonl.gz", rows, "freeze/tier2/rescore_2x2.json", [*paths.values(), *soft.values()])


def _router_of(stem: str) -> str:
    """rc_oracle_n8 -> oracle; rc_router-n8-tier4-s42 -> router-n8-tier4-s42."""
    name = stem[len("rc_"):]
    return "oracle" if name.startswith("oracle") else name


def export_tier4(c: Ctx) -> None:
    for spec_set, sub in TIER4_SETS.items():
        for summ in sorted((c.summaries / "freeze/tier4" / sub).glob("rc_*.json")):
            rep = json.loads(summ.read_text())
            router, rows, srcs = _router_of(summ.stem), [], []
            for split, r in rep.items():
                n = int(re.match(r"n(\d+)_", split).group(1))
                arms = {}
                for arm in r["accuracy"]:
                    temp = r["T"] if arm == "c3soft" else None
                    p = c.freeze / "tier4" / sub / "preds" / f"{preds_tag(arm, n, router, temp)}-{split}.jsonl"
                    arms[arm] = (temp, jsonl(p))
                    srcs.append(p)
                rows += tier4_rows(split, n, spec_set, router, arms, c.digits)
            c.emit(f"tier4/{spec_set}/{summ.stem}.jsonl.gz", rows, f"freeze/tier4/{sub}/{summ.name}", srcs)


def export_generalist(c: Ctx) -> None:
    comp = c.freeze / "tier4/compose"
    for summ in sorted((c.summaries / "freeze/tier4/compose").glob("c1calib*.json")):
        rep = json.loads(summ.read_text())
        if rep["sub"] != "final" or rep["router"] != "oracle":
            raise ExportError(4, f"{summ.name}: sub {rep['sub']!r} / router {rep['router']!r} is not handled")
        rows, srcs = [], []
        for split in rep["files"]:
            p = comp / "c1_conf" / f"{rep['condition']}-s{rep['seed']}-{split}.jsonl"
            ref = comp / "preds" / f"{preds_tag('c6', rep['n'], 'oracle')}-{split}.jsonl"
            rows += generalist_rows(split, rep["n"], rep["condition"], rep["seed"], jsonl(p), jsonl(ref), c.digits)
            srcs += [p, ref]
        c.emit(f"tier4/generalist/{summ.stem}.jsonl.gz", rows, f"freeze/tier4/compose/{summ.name}", srcs)


def export_entropy_diag(c: Ctx) -> None:
    """Only the two modified-tail arms are written: the unmodified mixture and C6 of this diagnostic are the
    freeze's retrained-set rows byte for byte (checked here), already in tier4/retrained/rc_oracle_n<N>."""
    rep = json.loads((c.summaries / "experiments/tier4/entropy_diag.json").read_text())
    d, fr = c.scratch / "tier4/compose_diag/preds", c.freeze / "tier4/compose_u/preds"
    per_n: dict[int, tuple[list, list]] = {}
    for split, r in rep.items():
        n = int(re.match(r"n(\d+)_", split).group(1))
        for arm in ("c6", "c3soft"):
            name = f"{preds_tag(arm, n, 'oracle', r['T'] if arm == 'c3soft' else None)}-{split}.jsonl"
            for p in (d / name, fr / name):
                if not p.is_file():
                    raise ExportError(3, f"missing input: {p}")
            if (d / name).read_bytes() != (fr / name).read_bytes():
                raise ExportError(4, f"entropy diag: {name} differs from the freeze's retrained-set file")
        arms = {}
        rows, srcs = per_n.setdefault(n, ([], []))
        for m in DIAG_MODES:
            p = d / f"c3soft-t{r['T']:g}-oracle.{m}-n{n}-{split}.jsonl"
            arms[f"c3soft.{m}"] = (r["T"], jsonl(p))
            srcs.append(p)
        rows += tier4_rows(split, n, "retrained", "oracle", arms, c.digits)
    for n, (rows, srcs) in sorted(per_n.items()):
        c.emit(f"tier4/entropy_diag/n{n}.jsonl.gz", rows, "experiments/tier4/entropy_diag.json", srcs)


def export_scale7b(c: Ctx) -> None:
    sel = json.loads((c.summaries / "experiments/scale7b/results/p1/select.json").read_text())
    names = {"text": "text", "textwu": "textwu", "soft": f"soft-t{float(sel['T']):g}-k{int(sel['K'])}"}
    acc = f"soft-t{float(sel['T_acc']):g}-k{int(sel['K_acc'])}"
    if acc != names["soft"]:
        names["softacc"] = acc
    for seed in SCALE7B_SEEDS:
        d = c.scratch / "scale7b/preds/p1" / f"test-s{seed}-p10"
        paths = {a: d / f"{f}.jsonl" for a, f in names.items()}
        rows = scale7b_rows(seed, {a: jsonl(p) for a, p in paths.items()}, c.digits)
        c.emit(f"scale7b/p1/test-s{seed}.jsonl.gz", rows,
               f"experiments/scale7b/results/p1/curves-test-s{seed}.json", list(paths.values()))


RUN = {"tier2": export_tier2, "tier4": export_tier4, "generalist": export_generalist,
       "entropy_diag": export_entropy_diag, "scale7b": export_scale7b}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--freeze", default=os.environ.get("CALLOSUM_FREEZE", "/path/to/host-disk/backups/callosum/freeze-2026-11-03"))
    ap.add_argument("--scratch", default=os.environ.get("CALLOSUM_SCRATCH", "./scratch"))
    ap.add_argument("--out", default=str(ROOT / "experiments/per_item"))
    ap.add_argument("--only", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    ap.add_argument("--digits", type=int, default=DIGITS, help="significant digits kept per score")
    ap.add_argument("--print", action="store_true", help="show the plan and exit")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.print:
        print(f"freeze {a.freeze}\nscratch {a.scratch}\nout {out}\nexperiments {a.only}\ndigits {a.digits}")
        return 0
    c = Ctx(Path(a.freeze), Path(a.scratch), out, a.digits)
    mpath = out / "MANIFEST.json"
    old = json.loads(mpath.read_text())["files"] if mpath.is_file() else {}
    try:
        for name in a.only:
            RUN[name](c)
    except ExportError as e:
        print(f"export_per_item: {e}", file=sys.stderr)
        return e.code
    files = dict(sorted({**old, **c.manifest}.items()))
    files = {k: v for k, v in files.items() if (out / k).is_file()}
    out.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps({"digits": a.digits, "files": files}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(c.manifest)} files, {sum(v['bytes'] for v in files.values()) / 1e6:.2f} MB in the manifest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
