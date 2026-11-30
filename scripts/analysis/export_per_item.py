#!/usr/bin/env python3
"""Export compact per-example prediction files for the paper's calibration experiments, so the paired AURC
differences and their clustered bootstrap intervals can be recomputed without datasets or checkpoints
(`scripts/analysis/verify_per_item.py` does that from these files alone). CPU only; nothing is loaded but JSONL.

    python3 scripts/analysis/export_per_item.py [--freeze DIR] [--scratch DIR] [--out experiments/per_item]
        [--only tier2 tier4 generalist entropy_diag scale7b tier4_tsel scale7b_cal scale7b_ladder inhibition
        nbest] [--digits 9] [--print]

Inputs: the per-row prediction files of the 2026-11-03 results freeze (--freeze, or $CALLOSUM_FREEZE; read only)
and of the build disk (--scratch, or $CALLOSUM_SCRATCH; read only). Which rows are exported is driven by the
committed summaries (`freeze/tier2/rescore_2x2.json`, `freeze/tier4/compose*/rc_*.json`,
`freeze/tier4/compose/c1calib*.json`, `experiments/tier4/entropy_diag.json`,
`experiments/scale7b/results/<pair>/select.json`): the arms, the splits and the selected temperature of each summary.
Added 2026-11-30: `tier4_tsel` (the validation rows the tier 4 temperature was chosen on), `scale7b_cal` (the 7B
calibration split: the whole T x K grid and the arms the preconditions read), `scale7b_ladder` (the reader-size
ladder's test rows), `inhibition` (two-way inhibition, `experiments/tier2/inhibition/`) and `nbest` (N-best whole
candidates, `experiments/tier4/nbest.json`).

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
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from callosum.eval.scoring import exact_match  # noqa: E402  (torch-free)

EXPERIMENTS = ("tier2", "tier4", "generalist", "entropy_diag", "scale7b", "tier4_tsel", "scale7b_cal",
               "scale7b_ladder", "inhibition", "nbest")
WRITER = ("logp_sum", "pmax_min", "pmax_mean", "margin_min", "neg_ent")  # callosum.eval.chain.SCORES, by name
TIER2_TEMPS = (0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2)  # _tier2_rescore_2x2.TEMPS
TIER2_SPLITS = ("confab_fresh", "joint_fresh_key")
TIER4_SETS = {"original": "compose", "retrained": "compose_u"}
GEN_SEGMENTS, GEN_STATS = ("hop1", "hop2", "final", "all"), ("pmax_min", "logp_sum", "margin_min")
DIAG_MODES = ("tailperm", "tailflat")
SCALE7B_SEEDS = (0, 1, 2)
TSEL_TEMPS = (0.5, 0.7, 1, 1.5, 2)          # the grid `_tier4_risk_coverage.py select-t` ran on n{N}_conf_val
TSEL_EXT = (3, 4)                           # the eval-only extension (original set, <compose>/tsweep)
TIER4_NS = (2, 4, 8)
SCALE7B_LADDER = ("r06", "r17", "r4", "s06")
SCALE7B_CAL = ("p1", "p2", *SCALE7B_LADDER)
SCALE7B_CAL_ARMS = ("text", "textwu", "argmax", "c6o", "c2", "cb", "shuftext")  # what the preconditions read
INH_R_SPLITS = ("joint_fresh_key", "dis_fresh_matched", "dis_fresh_mismatched", "confab_fresh")
INH_P = {"part_p": ("peer/preds", ("a_id_test", "b_id_test", "confab_test")),
         "tier4_p_orig": ("tier4-orig/peer/preds", ("d0_id_test", "d1_id_test")),
         "tier4_p_u": ("tier4-u/peer/preds", ("d0_id_test", "d1_id_test"))}
INH_SEL_T = (0.5, 0.7, 1, 1.5, 2, 3)        # the T grid of the chain selection (select.json T_scores_J_sel_R0)
INH_SEL_SPLITS = ("joint_val_key", "dis_train")
INH_SEL_PEER = {"tier2": ("alone", ("a_id_test_fresh", "joint_val_key-literal")),
                "tier4_orig": ("tier4-orig/alone", ("d0_inline_test", "d1_inline_test")),
                "tier4_u": ("tier4-u/alone", ("d0_inline_test", "d1_inline_test"))}
NBEST_T = {2: 1.5, 4: 1.5, 8: 2.0}          # scripts/analysis/tier4_nbest.py T_SEL (the retrained set's T)
NBEST_KS, NBEST_SEEDS, NBEST_MODES = (2, 3), (0, 1, 2), ("marginal", "embed", "text")
NBEST_KNOWN, NBEST_PRE = ("joint_test2", "joint_test3"), ("conf_val", "joint_val")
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


def fnum2(x, digits: int = DIGITS):
    """`fnum` for a score that may have been computed in double precision (a mixture's margin, a candidate weight):
    a float32 value is written with `digits` digits as everywhere else, anything else with 17 (a double round-trips).
    Nine digits tie doubles that saturate near 1, and the tie order moves AURC."""
    if x is None:
        return None
    x = float(x)
    if x != x or math.isinf(x) or struct.unpack("f", struct.pack("f", x))[0] == x:
        return fnum(x, digits)
    return float(f"{x:.17g}")


def text(s):
    return None if s is None else str(s).strip()


text_ = text  # `text` is also a parameter name below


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


def scale7b_rows(seed: int, arms, digits: int = DIGITS, split: str = "test") -> list[dict]:
    """7B scale check, one data seed. arms[export name] = the reader stage's preds for that arm; or a list of
    (export name, preds), where a name may repeat (the soft grid on `cal`: one entry per (T, K))."""
    pairs = list(arms.items()) if isinstance(arms, dict) else list(arms)
    out = []
    for pos, (arm, rows) in enumerate(pairs):
        for r in rows:
            sc = r["scores"]
            row = {"id": r["id"], "cluster": sorted(r["keys"]), "split": split, "data_seed": seed, "arm": arm,
                   "T": r.get("T"), "K": r.get("K"), "withheld": bool(r["withheld"]), "gold": text(r["answer"]),
                   "pred": text(r["pred"]), "correct": int(bool(r["correct"])),
                   "correct_gold": int(bool(r["correct_gold"])), "unknown": bool(r["unknown"]),
                   "handoff": text(r.get("name")), "handoff_ok": None if r.get("name_ok") is None else bool(r["name_ok"]),
                   "stopped": r.get("stopped")}
            row |= {f"w_{s}": fnum(sc.get(s), digits) for s in WRITER}
            row |= {"r_margin": fnum(sc.get("final_margin"), digits), "r_logp": fnum(sc.get("final_logp"), digits)}
            out.append((r["id"], pos, row))
    return [row for _, _, row in sorted(out, key=lambda x: x[:2])]


def _id_order(rows: list[dict], what: str) -> None:
    """The inhibition analysis walks rows in file order (AURC ties, the derangement); the export sorts by id."""
    ids = [r["id"] for r in rows]
    if ids != sorted(ids):
        raise ExportError(4, f"{what}: source rows are not in id order")


def inhibition_r_rows(split: str, arms: dict[str, list[dict]], text: list[dict] | None = None,
                      digits: int = DIGITS) -> list[dict]:
    """Two-way inhibition, Part R (a chain: A writes, B reads). arms[name] = the rows of one arm on `split`;
    `text` = the C6 text-channel rows of the same split (exported as arm `text`; no gate fields)."""
    out = []
    for pos, (arm, rows) in enumerate([*arms.items()] + ([("text", text)] if text else [])):
        _id_order(rows, f"inhibition {arm} {split}")
        for r in rows:
            row = {"id": r["id"], "cluster": sorted(k for k in r["keys"] if k is not None), "split": split,
                   "arm": arm, "kind": r.get("kind"), "gold": text_(r["answer"]), "pred": text_(r["pred"]),
                   "correct": int(bool(r["correct"])), "r_margin": fnum2(r["margin"], digits),
                   "w_logp_sum": fnum(r.get("logp_sum"), digits), "w_pmax_min": fnum(r.get("pmax_min"), digits),
                   "write_w": fnum(r.get("w"), digits), "g_a": fnum(r.get("g_a"), digits),
                   "g_b": fnum(r.get("g_b"), digits), "src": r.get("src"), "forced": r.get("forced"),
                   "handoff": text_(r.get("a_text"))}
            out.append((r["id"], pos, row))
    return [row for _, _, row in sorted(out, key=lambda x: x[:2])]


def inhibition_p_rows(split: str, arms: dict[str, list[dict]], digits: int = DIGITS) -> list[dict]:
    """Two-way inhibition, Part P (two peers answer one question; `wa`, `wb` are the mixture weights)."""
    out = []
    for pos, (arm, rows) in enumerate(arms.items()):
        _id_order(rows, f"inhibition {arm} {split}")
        for r in rows:
            row = {"id": r["id"], "cluster": sorted(k for k in r["keys"] if k is not None), "split": split,
                   "arm": arm, "owner": r.get("owner"), "gold": text_(r["answer"]), "pred": text_(r["pred"]),
                   "correct": int(bool(r["correct"])), "r_margin": fnum2(r["margin"], digits),
                   "r_logp": fnum(r["logp"], digits), "wa": fnum(r.get("wa"), digits), "wb": fnum(r.get("wb"), digits)}
            out.append((r["id"], pos, row))
    return [row for _, _, row in sorted(out, key=lambda x: x[:2])]


def inhibition_signal_rows(split: str, by_t: dict[float, list[dict]], digits: int = DIGITS) -> list[dict]:
    """The chain selection split: per T, B's answer with A's write (`write`) and with the write hidden (`hide`),
    and A's confidence in the name it wrote (the same on both rows)."""
    out = []
    for t in sorted(by_t):
        _id_order(by_t[t], f"inhibition signals {split} T={t:g}")
        for r in by_t[t]:
            ca = r["c_a"]
            for pos, arm in enumerate(("write", "hide")):
                p = r.get(arm)
                if p is None:
                    continue
                row = {"id": r["id"], "cluster": sorted(k for k in r["keys"] if k is not None), "split": split,
                       "arm": arm, "T": t, "kind": r.get("kind"), "gold": text_(r["answer"]), "pred": text_(p["pred"]),
                       "correct": int(bool(p["correct"])), "r_margin": fnum(p["margin"], digits),
                       "r_logp": fnum(p["logp"], digits), "handoff": text_(ca.get("name")),
                       "handoff_ok": None if ca.get("name_ok") is None else bool(ca["name_ok"])}
                row |= {f"w_{s}": fnum(ca.get(s), digits) for s in WRITER}
                out.append((r["id"], t, pos, row))
    return [row for *_, row in sorted(out, key=lambda x: x[:3])]


def inhibition_alone_rows(spec_set: str, split: str, rows: list[dict], digits: int = DIGITS) -> list[dict]:
    """The peer selection split: each part answering alone (arm `a`, `b`); `owner` is the part that knows it."""
    out = []
    for r in rows:
        for arm in ("a", "b"):
            p = r[arm]
            out.append({"id": r["id"], "cluster": sorted(k for k in r["keys"] if k is not None), "set": spec_set,
                        "split": split, "arm": arm, "owner": r.get("owner"), "kind": r.get("kind"),
                        "gold": text_(r["answer"]), "pred": text_(p["pred"]), "correct": int(bool(p["correct"])),
                        "r_margin": fnum(p["margin"], digits), "r_logp": fnum(p["logp"], digits)})
    return sorted(out, key=lambda r: (r["id"], r["arm"]))


def nbest_rows(split: str, n: int, router: str, arms: list[tuple[str, int, int | None, list[dict]]],
               digits: int = DIGITS) -> list[dict]:
    """N-best whole candidates (retrained set). arms = [(mode, k, shuffled-alternatives seed or None, preds)], mode
    in `k1`, `marginal`, `embed`, `text`. The tier 4 row, then the candidate record; the candidate list itself (the
    writer's beam, the same on every arm of a chain) is written on the `nbest-k1` rows only. The candidate weights
    are not written: they are exp(cand_logp) of the first k candidates, renormalised, and `w_nbest_w1` is the first."""
    out = []
    for pos, (mode, k, alt, rows) in enumerate(arms):
        base = tier4_rows(split, n, "retrained", router, {f"nbest-{mode}": (None, rows)}, digits)
        src = by_id(rows, f"nbest {mode} k{k} {split}")
        for row in base:
            r = src[row["id"]]
            nb = r.get("nbest") or {}
            del row["T"]
            row["r_margin"] = fnum2(r["scores"].get("final_margin"), digits)
            row |= {"k": k, "alt_seed": alt, "w_nbest_w1": fnum2(r["scores"].get("nbest_w1"), digits),
                    "used": None if not nb else [text_(x) for x in nb["used"]],
                    "bridge": text_(nb.get("gold")), "bridge_rank": nb.get("gold_rank"),
                    "alt_shuffled": nb.get("shuffled")}
            if mode == "k1":
                row |= {"cands": None if not nb else [text_(x["name"]) for x in nb["cands"]],
                        "cand_logp": None if not nb else [fnum(x["logp"], digits) for x in nb["cands"]]}
            out.append((row["id"], pos, row))
    return [row for _, _, row in sorted(out, key=lambda x: x[:2])]


# ------------------------------------------------------------------ experiments
class Ctx:
    def __init__(self, freeze: Path, scratch: Path, out: Path, digits: int, summaries: Path = ROOT):
        self.freeze, self.scratch, self.out, self.digits, self.summaries = freeze, scratch, out, digits, summaries
        self.manifest: dict[str, dict] = {}
        self.tables: dict[str, dict] = {}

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

    def table(self, rel: str, obj: dict, sources: list[Path]) -> None:
        """A small summary copied from the freeze because the repo does not carry it (plain JSON, not gzip)."""
        raw = (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8")
        (self.out / rel).parent.mkdir(parents=True, exist_ok=True)
        (self.out / rel).write_bytes(raw)
        self.tables[rel] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                            "sources": sorted(self.src(p) for p in sources)}
        print(f"{rel}: table, {len(raw)} bytes", flush=True)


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


def _same_as_freeze(a: Path, b: Path, what: str) -> None:
    for p in (a, b):
        if not p.is_file():
            raise ExportError(3, f"missing input: {p}")
    if a.read_bytes() != b.read_bytes():
        raise ExportError(4, f"{what}: {a.name} differs from the freeze's retrained-set file")


def export_tier4_tsel(c: Ctx) -> None:
    """The validation rows C3-soft's T was chosen on (n{N}_conf_val, oracle routing), every T of the grid, both
    specialist sets; for the original set also the eval-only extension to T = 3 and 4. The selection tables of
    `_tier4_risk_coverage.py select-t` (T_n{N}.json, T34_n{N}.json) are not in the repo, so they are copied into
    tier4/tsel.json; the committed number they lead to is the `T` of freeze/tier4/<set>/rc_oracle_n{N}.json."""
    keep = ("T", "score", "file", "n", "router", "aurc", "aurc_all_scores")
    tab: dict = {}
    tsrc: list[Path] = []
    for spec_set, sub in TIER4_SETS.items():
        d = c.freeze / "tier4" / sub
        for n in TIER4_NS:
            split, rows, srcs = f"n{n}_conf_val", [], []
            grid = [(t, d / "preds") for t in TSEL_TEMPS]
            if spec_set == "original":
                grid += [(t, d / "tsweep/preds") for t in TSEL_EXT]
            for t, pd in grid:
                p = pd / f"{preds_tag('c3soft', n, 'oracle', t)}-{split}.jsonl"
                rows += tier4_rows(split, n, spec_set, "oracle", {"c3soft": (float(t), jsonl(p))}, c.digits)
                srcs.append(p)
            rows.sort(key=lambda r: (r["id"], r["T"]))
            c.emit(f"tier4/{spec_set}/tsel_n{n}.jsonl.gz", rows, f"freeze/tier4/{sub}/rc_oracle_n{n}.json", srcs)
            for name, p in ((spec_set, d / f"T_n{n}.json"),
                            *([(f"{spec_set}_t34", d / f"tsweep/T34_n{n}.json")] if spec_set == "original" else [])):
                if not p.is_file():
                    raise ExportError(3, f"missing input: {p}")
                t = json.loads(p.read_text())
                tab.setdefault(name, {})[str(n)] = {k: t[k] for k in keep}
                tsrc.append(p)
    c.table("tier4/tsel.json", tab, tsrc)


def _scale7b_test(c: Ctx, pair: str) -> None:
    sel = json.loads((c.summaries / f"experiments/scale7b/results/{pair}/select.json").read_text())
    names = {"text": "text", "textwu": "textwu", "soft": f"soft-t{float(sel['T']):g}-k{int(sel['K'])}"}
    acc = f"soft-t{float(sel['T_acc']):g}-k{int(sel['K_acc'])}"
    if acc != names["soft"]:
        names["softacc"] = acc
    for seed in SCALE7B_SEEDS:
        d = c.scratch / "scale7b/preds" / pair / f"test-s{seed}-p10"
        paths = {a: d / f"{f}.jsonl" for a, f in names.items()}
        rows = scale7b_rows(seed, {a: jsonl(p) for a, p in paths.items()}, c.digits)
        c.emit(f"scale7b/{pair}/test-s{seed}.jsonl.gz", rows,
               f"experiments/scale7b/results/{pair}/curves-test-s{seed}.json", list(paths.values()))


def export_scale7b(c: Ctx) -> None:
    _scale7b_test(c, "p1")


def export_scale7b_ladder(c: Ctx) -> None:
    for pair in SCALE7B_LADDER:
        _scale7b_test(c, pair)


def _tk(stem: str) -> tuple[float, int]:
    _, t, k = stem.split("-")
    return float(t[1:]), int(k[1:])


def export_scale7b_cal(c: Ctx) -> None:
    """The calibration split of every pair (data seed 0, 1,000 rows): the whole soft grid (arm `soft`, one row per
    (T, K)), the arms the preconditions read, and the shuffled-soft control at the selected (T, K)."""
    for pair in SCALE7B_CAL:
        res = c.summaries / "experiments/scale7b/results" / pair
        sel = json.loads((res / "select.json").read_text())
        d = c.scratch / "scale7b/preds" / pair / "cal-s0-p10"
        grid = sorted((p for p in d.glob("soft-t*-k*.jsonl")), key=lambda p: _tk(p.stem))
        if not grid:
            raise ExportError(3, f"no soft grid under {d}")
        shuf = d / f"shufsoft-t{float(sel['T']):g}-k{int(sel['K'])}.jsonl"
        arms = [(a, d / f"{a}.jsonl") for a in SCALE7B_CAL_ARMS] + [("soft", p) for p in grid] + [("shufsoft", shuf)]
        rows = scale7b_rows(0, [(a, jsonl(p)) for a, p in arms], c.digits, split="cal")
        c.emit(f"scale7b/{pair}/cal-s0.jsonl.gz", rows, f"experiments/scale7b/results/{pair}/select.json; "
               f"experiments/scale7b/results/{pair}/gates.json", [p for _, p in arms])


def export_inhibition(c: Ctx) -> None:
    d, summ = c.scratch / "tier2/inhibition", "experiments/tier2/inhibition"
    arms = sorted({p.stem[:-len(s) - 1] for s in INH_R_SPLITS for p in (d / "preds").glob(f"*-{s}.jsonl")})
    if not arms:
        raise ExportError(3, f"no Part R rows under {d / 'preds'}")
    rows, srcs = [], []
    for split in INH_R_SPLITS:
        paths = {a: d / "preds" / f"{a}-{split}.jsonl" for a in arms}
        paths = {a: p for a, p in paths.items() if p.is_file()}
        tx = d / "text" / f"{split}.jsonl"
        rows += inhibition_r_rows(split, {a: jsonl(p) for a, p in paths.items()}, jsonl(tx), c.digits)
        srcs += [*paths.values(), tx]
        lm = d / "landmarks" / f"{split}-t0.5.jsonl"   # the integration check's pass: the same answers as R0's
        if lm.is_file():
            r0 = by_id(jsonl(paths["R0"]), f"R0 {split}")
            if any(x["write"]["pred"] != r0[x["id"]]["pred"] or x["write"]["correct"] != r0[x["id"]]["correct"]
                   for x in jsonl(lm)):
                raise ExportError(4, f"inhibition: the landmark pass on {split} differs from R0")
    c.emit("tier2/inhibition/part_r.jsonl.gz", rows, f"{summ}/summary.json", srcs)
    for name, (sub, splits) in INH_P.items():
        rows, srcs = [], []
        parms = sorted({p.stem[:-len(s) - 1] for s in splits for p in (d / sub).glob(f"*-{s}.jsonl")})
        if not parms:
            raise ExportError(3, f"no Part P rows under {d / sub}")
        for split in splits:
            paths = {a: d / sub / f"{a}-{split}.jsonl" for a in parms}
            rows += inhibition_p_rows(split, {a: jsonl(p) for a, p in paths.items()}, c.digits)
            srcs += paths.values()
        c.emit(f"tier2/inhibition/{name}.jsonl.gz", rows,
               f"{summ}/summary.json" if name == "part_p" else f"{summ}/{name}.json", srcs)
    rows, srcs = [], []
    for split in INH_SEL_SPLITS:
        paths = {t: d / "signals" / f"{split}-t{t:g}.jsonl" for t in INH_SEL_T}
        rows += inhibition_signal_rows(split, {float(t): jsonl(p) for t, p in paths.items()}, c.digits)
        srcs += paths.values()
    c.emit("tier2/inhibition/sel_chain.jsonl.gz", rows, f"{summ}/qgates.json; {summ}/select.json", srcs)
    rows, srcs = [], []
    for spec_set, (sub, splits) in INH_SEL_PEER.items():
        for split in splits:
            p = d / sub / f"{split}.jsonl"
            rows += inhibition_alone_rows(spec_set, split, jsonl(p), c.digits)
            srcs.append(p)
    c.emit("tier2/inhibition/sel_peer.jsonl.gz", rows,
           f"{summ}/qgates.json; {summ}/tier4_p_orig.json; {summ}/tier4_p_u.json", srcs)


def export_nbest(c: Ctx) -> None:
    """N-best E1. Oracle routing: n{N}_confab (every arm, both k, the shuffled-alternatives controls), the known
    chains of n{N}_joint_test2 / 3 (the three n-best modes) and the validation rows of the precondition (k1).
    C6, C3-argmax and C3-soft of this experiment are the freeze's retrained-set rows byte for byte (checked here),
    already in tier4/retrained/rc_oracle_n{N}. The trained-router rows (descriptive in the summary) are not
    exported: size."""
    d, fr = c.scratch / "tier4/compose_nbest/preds", c.freeze / "tier4/compose_u/preds"
    summ = "experiments/tier4/nbest.json"

    def frozen(n: int, router: str, split: str) -> None:
        for arm in ("c6", "c3argmax", "c3soft"):
            name = f"{preds_tag(arm, n, router, NBEST_T[n])}-{split}.jsonl"
            if (d / name).is_file() or split.endswith("_confab"):   # c6 is read on the confabulation set only
                _same_as_freeze(d / name, fr / name, "nbest")

    def arms_of(n: int, router: str, split: str, k1: bool, modes: bool, alts: bool) -> tuple[list, list]:
        spec = [("k1", 1, None, "nbest-k1")] if k1 else []
        if modes:
            spec += [(m, k, None, f"nbest-{m}-k{k}") for k in NBEST_KS for m in NBEST_MODES]
        if alts:
            spec += [(m, k, s, f"nbest-{m}-k{k}-shufalt{s}") for k in NBEST_KS for m in NBEST_MODES
                     for s in NBEST_SEEDS]
        paths = [d / f"{stem}-{router}-n{n}-{split}.jsonl" for *_, stem in spec]
        return [(m, k, s, jsonl(p)) for (m, k, s, _), p in zip(spec, paths)], paths

    for n in TIER4_NS:
        rows, srcs = [], []
        for suffix, flags in (("confab", (True, True, True)), *((s, (False, True, False)) for s in NBEST_KNOWN),
                              *((s, (True, False, False)) for s in NBEST_PRE)):
            split = f"n{n}_{suffix}"
            if suffix not in NBEST_PRE:
                frozen(n, "oracle", split)
            arms, paths = arms_of(n, "oracle", split, *flags)
            rows += nbest_rows(split, n, "oracle", arms, c.digits)
            srcs += paths
        c.emit(f"tier4/nbest/oracle_n{n}.jsonl.gz", rows, f"{summ}; experiments/tier4/nbest_pre.json", srcs)


RUN = {"tier2": export_tier2, "tier4": export_tier4, "generalist": export_generalist,
       "entropy_diag": export_entropy_diag, "scale7b": export_scale7b, "tier4_tsel": export_tier4_tsel,
       "scale7b_cal": export_scale7b_cal, "scale7b_ladder": export_scale7b_ladder, "inhibition": export_inhibition,
       "nbest": export_nbest}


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
    prev = json.loads(mpath.read_text()) if mpath.is_file() else {}
    old, old_tables = prev.get("files", {}), prev.get("tables", {})
    try:
        for name in a.only:
            RUN[name](c)
    except ExportError as e:
        print(f"export_per_item: {e}", file=sys.stderr)
        return e.code
    files = dict(sorted({**old, **c.manifest}.items()))
    files = {k: v for k, v in files.items() if (out / k).is_file()}
    out.mkdir(parents=True, exist_ok=True)
    tables = {k: v for k, v in sorted({**old_tables, **c.tables}.items()) if (out / k).is_file()}
    man = {"digits": a.digits, "files": files} | ({"tables": tables} if tables else {})
    mpath.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(c.manifest)} files, {sum(v['bytes'] for v in files.values()) / 1e6:.2f} MB in the manifest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
