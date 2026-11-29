#!/usr/bin/env python3
"""Two-way inhibition between the frozen tier 2 confirmation specialists A2 / B2 (plan-adw-two-way-inhibition;
pre-registration: experiments/tier2/README.md "Two-way inhibition"). Eval only, nothing trains; fp16 on the card
(fp32 on cpu), never bf16. The mechanism, the gate map and the decode rule live in `callosum/eval/inhibition.py`.

    python3 scripts/dl385/_tier2_inhibit.py --stage STAGE [--files SPEC ...] [--T T ...] [--select PATH]
        [--run DIR] [--a DIR] [--b DIR] [--data data/tier2] [--out DIR] [--device cuda:0] [--batch 512]
        [--limit N] [--arms ARM ...] [--peer-key peer] [--force] [--print]

A file SPEC is `name[@literal][:N]`: the first N rows of data/<name>.jsonl; `@literal` turns a joint row into B's
own single-hop question (the row's `literal`), owner b. Stages (each resumable: an output that covers the same rows
is kept unless --force):

  signals      Part R, both passes per row at each --T: <out>/signals/<file>-t<T>.jsonl {write, hide, c_a}.
               --write-only: the write pass alone (R0 = C3-soft) into <out>/landmarks/ (the integration check on
               the test splits, which reads no hidden-span pass before selection).
  text         C6 (tier 2's c6s: A2's name as text into B2's prompt) with B2's first-token margin: <out>/text/.
  alone        each part alone on the question (greedy answer, first-token margin): <out>/alone/<file>.jsonl. The
               Part P confidence c_i, and the "each part alone" landmark of Part R.
  select       Part R selection on joint_val_key + the first 1,000 rows of dis_train: T, then (k, tau) per gate,
               then lam; written under "chain" in --select.
  arms         Part R arms on the test splits with the frozen --select: <out>/preds/<arm>-<file>.jsonl.
  peer-select  Part P selection (k shared by the two gates, tau per gate): written under --peer-key in --select.
  peer-arms    Part P arms: <out>/peer/preds/<arm>-<file>.jsonl.

Selection rules (fixed before any run; the README has the reasons):
  T     the grid value with the best J on the selection split for R0 (no inhibition); a tie goes to the lower T.
  g_A   signal pmax_min; base rate = the share of selection rows whose handoff name is right; k = the grid value
        with the best selection J for R1; a tie goes to the smaller k.
  g_B   signal = B's margin on the hidden-span pass; base rate = the share of distractor rows; k by R2's J.
  lam   the grid value with the best selection J for R3-signed.
  peer  c_i = each part's own first-token margin; base rate = the share of selection questions the part owns;
        one k for both gates, by P-self's selection accuracy.
  Base rates are clipped to [0.01, 0.99]. R-shuf / P-shuf derange the confidences over all rows of the call (the
  files in the order given), seeds 0, 1, 2.

The script never sets CUDA_VISIBLE_DEVICES (the GPU queue does) and never writes under the freeze. Checkpoints
are read from the freeze (the scratch copies were cleaned): --run is the frozen C3-soft run dir whose bridge and
codebook are loaded with the specialists' paths overridden by --a / --b.
Exit: 0 ok, 2 usage, 3 input missing, 5 --select missing or without the part this stage needs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FREEZE = "/path/to/host-disk/backups/callosum/freeze-2026-11-03"
RUN = f"{FREEZE}/tier2/runs/c3softt05-tier2-s0"
SPEC_A = f"{FREEZE}/tier2/runs/spec-a2-tier2-s0/final"
SPEC_B = f"{FREEZE}/tier2/runs/spec-b2-tier2-s0/final"
SEL_FILES = ["joint_val_key", "dis_train:1000"]
TEST_FILES = ["joint_fresh_key", "dis_fresh_matched", "dis_fresh_mismatched", "confab_fresh"]
PEER_SEL_FILES = ["a_id_test_fresh:1000", "joint_val_key@literal"]
PEER_TEST_FILES = ["a_id_test", "b_id_test", "confab_test"]
STAGES = ("signals", "text", "alone", "select", "arms", "peer-select", "peer-arms")
BASE_CLIP = (0.01, 0.99)
MAX_NEW_TOKENS = 12


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _dump(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(p)


def _cached(p: Path, rows: list[dict], force: bool) -> list[dict] | None:
    """The rows of an output written earlier, when it covers exactly these rows in this order (else None: redo)."""
    if force or not p.is_file():
        return None
    old = _jsonl(p)
    return old if [x["id"] for x in old] == [r["id"] for r in rows] else None


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_spec(spec: str) -> tuple[str, bool, int | None, str]:
    """`name[@literal][:N]` -> (file, literal, limit, output tag)."""
    name, _, lim = spec.partition(":")
    name, _, mode = name.partition("@")
    if mode not in ("", "literal") or (lim and not lim.isdigit()):
        raise ValueError(f"file spec {spec!r}: name[@literal][:N]")
    return name, mode == "literal", int(lim) if lim else None, name + ("-literal" if mode else "")


def load_spec(data: Path, spec: str, limit: int | None = None) -> list[dict]:
    name, literal, lim, _ = parse_spec(spec)
    rows = _jsonl(data / f"{name}.jsonl")
    if literal:  # B's own single-hop question behind a joint row (several chains can share one: keep the first)
        seen, out = set(), []
        for r in rows:
            if r.get("literal") and r["literal"] not in seen:
                seen.add(r["literal"])
                out.append({"id": r["id"] + "-literal", "family": "b", "split": name + "-literal",
                            "question": r["literal"], "answer": r["answer"], "subject": r.get("bridge"),
                            "span": None, "owner": "b", "inline": False, "sep": ""})
        rows = out
    lim = min(x for x in (lim, limit) if x is not None) if (lim or limit) else None
    return rows[:lim] if lim else rows


def kind(row: dict) -> str:
    """Part R row kind: joint (needs A), dis (A irrelevant), known / unknown (confab_fresh)."""
    fam = row.get("family")
    if fam == "dis":
        return "dis"
    if fam == "confab":
        return row.get("owner") or "known"
    return "joint"


def owner(row: dict) -> str | None:
    """Part P: which part owns a single-hop question (a, b; None when nobody does)."""
    if row.get("owner") in ("a", "b"):
        return row["owner"]
    if row.get("domain") is not None:  # tier 4 fact rows: domain 0 = part a, 1 = part b; unknown rows: nobody
        if row.get("family") == "unknown" or (row.get("owners") or [0])[0] is None:
            return None
        return "ab"[int(row["domain"])] if int(row["domain"]) < 2 else None
    return {"a": "a", "b": "b"}.get(row.get("family"))


def _acc(xs) -> float:
    xs = list(xs)
    return sum(xs) / max(1, len(xs))


def _clip_rate(x: float) -> float:
    return min(max(x, BASE_CLIP[0]), BASE_CLIP[1])


# ---------------------------------------------------------------- Part R


def load_chain(a):
    """The frozen C3-soft bridge (run_config.json, final/bus.pt, codebook.pt) over the specialists at --a / --b."""
    import torch

    from callosum.train.config import RunConfig
    from callosum.train.trainees import build_trainee, load_tokenizer
    run = Path(a.run)
    cfg = RunConfig.from_dict(json.loads((run / "run_config.json").read_text()))
    cfg.models = {"a": a.a, "b": a.b}
    cfg.data_dir = a.data
    seed = json.loads((run / "summary.json").read_text())["seed"]
    tr = build_trainee(cfg, a.device, seed)  # fp16 on cuda (train.fp16), fp32 on cpu
    tr.load_trainable_state(torch.load(run / "final" / "bus.pt", map_location=a.device))
    if (run / "codebook.pt").is_file():
        tr.set_codebook(torch.load(run / "codebook.pt", map_location=a.device))
    tr.train_mode(False)
    tok = load_tokenizer(cfg.tokenizer or a.b)
    tr.pad = tok.pad_token_id
    return tr, tok


def chain_file(P, tok, rows: list[dict], a, temp: float, arms: dict | None = None, hide: bool = True) -> list[dict]:
    """Per row {write, hide, c_a, arms}; `arms`: name -> ArmSpec over the file's rows (sliced per batch)."""
    from callosum.eval.inhibition import ArmSpec, run_chain_batch
    from callosum.train.data import collate_prompt, encode, to_device
    enc = encode(tok, rows, 128)
    out = []
    for i in range(0, len(enc), a.batch):
        b = to_device(collate_prompt(enc[i:i + a.batch], tok.pad_token_id, P.tr.writer_steps), a.device)
        n = len(b["ids"])
        sub = None if arms is None else {
            k: ArmSpec(v.w[i:i + n], v.lam, None if v.push is None else v.push[i:i + n], v.emb) for k, v in arms.items()}
        res = run_chain_batch(P, b, temp, sub, hide)
        for j in range(n):
            out.append({"write": res["write"][j], "hide": res["hide"][j] if hide else None, "c_a": res["c_a"][j],
                        "arms": {k: v[j] for k, v in res["arms"].items()}})
    return out


def sig_row(r: dict, rec: dict, temp: float) -> dict:
    from callosum.eval.scoring import exact_match
    w, h, ca = rec["write"], rec["hide"], rec["c_a"]
    return {"id": r["id"], "keys": [r.get("subject")], "kind": kind(r), "answer": r["answer"], "T": temp,
            "write": {**w, "correct": int(exact_match(w["pred"], r["answer"]))},
            "hide": None if h is None else {**h, "correct": int(exact_match(h["pred"], r["answer"]))},
            "c_a": {**ca, "name_ok": int(exact_match(ca["name"], r["bridge"])) if r.get("bridge") else None}}


def signals(P, tok, data: Path, spec: str, a, temp: float, write_only: bool = False) -> list[dict]:
    tag = parse_spec(spec)[3]
    p = Path(a.out) / ("landmarks" if write_only else "signals") / f"{tag}-t{temp:g}.jsonl"
    rows = load_spec(data, spec, a.limit)
    old = _cached(p, rows, a.force)
    if old is not None:
        return old
    recs = chain_file(P, tok, rows, a, temp, hide=not write_only)
    out = [sig_row(r, rec, temp) for r, rec in zip(rows, recs)]
    _dump(p, out)
    print(f"signals {tag:22s} T={temp:g} n={len(out):5d} write={_acc(s['write']['correct'] for s in out):.4f}"
          + ("" if write_only else f" hide={_acc(s['hide']['correct'] for s in out):.4f}"), flush=True)
    return out


def build_arms(sigs: dict[str, list[dict]], gate_a, gate_b, lam: float, wanted: list[str]) -> dict[str, dict]:
    """file tag -> {arm: ArmSpec over the file's rows}. Confidences are pooled over the files in order; R-shuf-s<k>
    takes both of a row's confidences from one donor row (`derangement`, seed k)."""
    import torch

    from callosum.eval.inhibition import SIGNAL_A, ArmSpec, derangement, write_weight
    pooled = [s for f in sigs for s in sigs[f]]
    ga = gate_a([s["c_a"][SIGNAL_A] for s in pooled])
    gb = gate_b([s["hide"]["margin"] for s in pooled])
    needs = torch.tensor([float(s["kind"] != "dis") for s in pooled], dtype=torch.float64)
    full: dict[str, ArmSpec] = {}
    for arm in wanted:
        base = arm.split("@")[0]
        if base == "R-pick":
            continue
        if base.startswith("R-shuf"):
            perm = torch.tensor(derangement(len(pooled), int(base.rsplit("s", 1)[1])))
            full[arm] = ArmSpec(write_weight(base, ga[perm], gb[perm]))
        elif base == "R3-signed":
            full[arm] = ArmSpec(write_weight("R3", ga, gb), lam=lam, push=gb > 0.5)
        elif base == "R3-emb":
            full[arm] = ArmSpec(write_weight("R3", ga, gb), emb=True)
        else:
            full[arm] = ArmSpec(write_weight(base, ga, gb, needs))
    out, off = {}, 0
    for f, ss in sigs.items():
        n = len(ss)
        out[f] = {k: ArmSpec(v.w[off:off + n], v.lam, None if v.push is None else v.push[off:off + n], v.emb)
                  for k, v in full.items()}
        out[f]["__g"] = (ga[off:off + n].tolist(), gb[off:off + n].tolist())
        off += n
    return out


def arm_rows(rows: list[dict], sigs: list[dict], recs: list[dict], arm: str, g: tuple[list, list]) -> list[dict]:
    from callosum.eval.inhibition import pick_pass
    from callosum.eval.scoring import exact_match
    out = []
    for r, s, rec, ga, gb in zip(rows, sigs, recs, *g):
        x = pick_pass(s["write"], s["hide"]) if arm == "R-pick" else rec["arms"][arm]
        out.append({"id": r["id"], "keys": s["keys"], "kind": s["kind"], "answer": r["answer"], "pred": x["pred"],
                    "correct": int(exact_match(x["pred"], r["answer"])), "margin": x["margin"], "w": x["w"],
                    "src": x["src"], "forced": x["forced"], "g_a": ga, "g_b": gb,
                    "logp_sum": s["c_a"]["logp_sum"], "pmax_min": s["c_a"]["pmax_min"]})
    return out


def _sel_j(by_file: dict[str, list[dict]]) -> float:
    """J on the selection split: mean of the accuracy on the joint rows and on the distractor rows."""
    from callosum.eval.inhibition import j_metric
    rows = [r for rs in by_file.values() for r in rs]
    return j_metric(_acc(r["correct"] for r in rows if r["kind"] != "dis"),
                    _acc(r["correct"] for r in rows if r["kind"] == "dis"))


def _read_select(path: str) -> dict:
    p = Path(path)
    return json.loads(p.read_text()) if p.is_file() else {}


def _write_select(path: str, key: str, value: dict) -> None:
    sel = _read_select(path)
    sel[key] = value
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(sel, indent=1) + "\n")


def _provenance(data: Path, specs: list[str]) -> dict:
    return {"git_head": _git_head(), "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "files": specs,
            "data_sha256": {parse_spec(s)[0]: hashlib.sha256((data / f"{parse_spec(s)[0]}.jsonl").read_bytes()).hexdigest()
                            for s in specs}}


def stage_select(P, tok, data: Path, a) -> int:
    from callosum.eval.inhibition import (
        K_GRID,
        LAM_GRID,
        SIGNAL_A,
        SIGNAL_B,
        T_GRID,
        first_best,
        fit_gate,
    )
    specs = a.files or SEL_FILES
    temps = a.T or list(T_GRID)
    by_t = {t: {parse_spec(s)[3]: signals(P, tok, data, s, a, t) for s in specs} for t in temps}
    t_scores = {t: _sel_j({f: [{"kind": s["kind"], "correct": s["write"]["correct"]} for s in ss]
                           for f, ss in by_t[t].items()}) for t in temps}
    t_star = first_best(t_scores, temps)
    sigs = by_t[t_star]
    pooled = [s for ss in sigs.values() for s in ss]
    rows = {parse_spec(s)[3]: load_spec(data, s, a.limit) for s in specs}
    name_ok = [s["c_a"]["name_ok"] for s in pooled if s["c_a"]["name_ok"] is not None]
    base_a = _clip_rate(_acc(name_ok))
    base_b = _clip_rate(_acc(s["kind"] == "dis" for s in pooled))
    ca, cb = [s["c_a"][SIGNAL_A] for s in pooled], [s["hide"]["margin"] for s in pooled]
    gates_a = {k: fit_gate(SIGNAL_A, ca, k, base_a) for k in K_GRID}
    gates_b = {k: fit_gate(SIGNAL_B + "_hide", cb, k, base_b) for k in K_GRID}

    def run(arms_by_gate: dict[str, tuple]) -> dict[str, float]:
        """name -> (arm, gate_a, gate_b, lam): J on the selection split of each candidate."""
        specs_by_file: dict[str, dict] = {f: {} for f in sigs}
        g_by: dict[str, dict] = {f: {} for f in sigs}
        for name, (arm, ga, gb, lam) in arms_by_gate.items():
            built = build_arms(sigs, ga, gb, lam or 0.0, [arm])
            for f in sigs:
                specs_by_file[f][name] = built[f][arm]
                g_by[f][name] = built[f]["__g"]
        recs = {f: chain_file(P, tok, rows[f], a, t_star, specs_by_file[f]) for f in sigs}
        out = {}
        for name in arms_by_gate:
            preds = {f: [{**x, "arms": {name: x["arms"][name]}} for x in recs[f]] for f in sigs}
            out[name] = _sel_j({f: arm_rows(rows[f], sigs[f], preds[f], name, g_by[f][name]) for f in sigs})
        return out

    k_scores = run({**{f"R1@k{k:g}": ("R1", gates_a[k], gates_b[K_GRID[0]], None) for k in K_GRID},
                    **{f"R2@k{k:g}": ("R2", gates_a[K_GRID[0]], gates_b[k], None) for k in K_GRID}})
    k_a = first_best({k: k_scores[f"R1@k{k:g}"] for k in K_GRID}, K_GRID)
    k_b = first_best({k: k_scores[f"R2@k{k:g}"] for k in K_GRID}, K_GRID)
    ga, gb = gates_a[k_a], gates_b[k_b]
    lam_scores = run({"R3": ("R3", ga, gb, None), "R0": ("R0", ga, gb, None), "R-hide": ("R-hide", ga, gb, None),
                      **{f"R3-signed@lam{lam:g}": ("R3-signed", ga, gb, lam) for lam in LAM_GRID}})
    lam = first_best({x: lam_scores[f"R3-signed@lam{x:g}"] for x in LAM_GRID}, LAM_GRID)
    _write_select(a.select, "chain", {
        "T": t_star, "T_scores_J_sel_R0": {f"{t:g}": round(v, 4) for t, v in t_scores.items()},
        "gate_a": ga.to_dict(), "gate_b": gb.to_dict(), "lam": lam,
        "k_scores_J_sel": {k: round(v, 4) for k, v in k_scores.items()},
        "lam_scores_J_sel": {k: round(v, 4) for k, v in lam_scores.items()},
        "base_rate_a": base_a, "base_rate_b": base_b, "n": {f: len(ss) for f, ss in sigs.items()},
        "run": a.run, "a": a.a, "b": a.b, **_provenance(data, specs)})
    print(f"select: T={t_star:g} k_A={k_a:g} tau_A={ga.tau:.3f} k_B={k_b:g} tau_B={gb.tau:.3f} lam={lam:g} "
          f"J_sel R0={lam_scores['R0']:.4f} R-hide={lam_scores['R-hide']:.4f} R3={lam_scores['R3']:.4f} -> {a.select}",
          flush=True)
    return 0


def stage_arms(P, tok, data: Path, a) -> int:
    from callosum.eval.inhibition import R_ARMS, GateSpec
    sel = _read_select(a.select).get("chain")
    if not sel:
        print(f"inhibit: no chain selection in {a.select}", file=sys.stderr)
        return 5
    specs = a.files or TEST_FILES
    wanted = a.arms or list(R_ARMS)
    t, lam = float(sel["T"]), float(sel["lam"])
    ga, gb = GateSpec.from_dict(sel["gate_a"]), GateSpec.from_dict(sel["gate_b"])
    sigs = {parse_spec(s)[3]: signals(P, tok, data, s, a, t) for s in specs}
    built = build_arms(sigs, ga, gb, lam, wanted)
    preds = Path(a.out) / "preds"
    for s in specs:
        f = parse_spec(s)[3]
        rows = load_spec(data, s, a.limit)
        if all(_cached(preds / f"{arm}-{f}.jsonl", rows, a.force) is not None for arm in wanted):
            print(f"arms {f}: kept", flush=True)
            continue
        g = built[f].pop("__g")
        recs = chain_file(P, tok, rows, a, t, built[f])
        for arm in wanted:
            out = arm_rows(rows, sigs[f], recs, arm, g)
            _dump(preds / f"{arm}-{f}.jsonl", out)
            print(f"arm {arm:11s} {f:22s} n={len(out):5d} acc={_acc(r['correct'] for r in out):.4f} "
                  f"mean_w={_acc(r['w'] for r in out):.3f} forced={_acc(r['forced'] for r in out):.3f}", flush=True)
    return 0


def stage_text(data: Path, a) -> int:
    """C6 on tier 2 = c6s (`callosum.eval.text_channel`): A2's greedy name as text in place of the phrase."""
    import torch

    from callosum.eval.confabulation import first_token_scores
    from callosum.eval.scoring import exact_match
    from callosum.eval.text_channel import build_rows_tier2
    from callosum.eval.tier1_eval import _PlainModel, predict
    from callosum.train.trainees import load_tokenizer
    specs = a.files or SEL_FILES
    todo = [s for s in specs if _cached(Path(a.out) / "text" / f"{parse_spec(s)[3]}.jsonl",
                                        load_spec(data, s, a.limit), a.force) is None]
    if not todo:
        return 0
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32
    tok = load_tokenizer(a.b)
    ma, mb = _PlainModel(a.a, a.device, dtype), _PlainModel(a.b, a.device, dtype)
    ma.pad = mb.pad = tok.pad_token_id
    for s in todo:
        f = parse_spec(s)[3]
        rows = load_spec(data, s, a.limit)
        routed, names = build_rows_tier2("c6s", rows, ma, tok, a.device, a.batch)
        preds = predict(mb, tok, routed, a.device, a.batch, max_len=256)
        sc = first_token_scores(mb, tok, routed, a.device, a.batch)
        out = [{"id": r["id"], "keys": [r.get("subject")], "kind": kind(r), "answer": r["answer"],
                "pred": preds.get(r["id"]), "correct": int(exact_match(preds.get(r["id"]), r["answer"])),
                "margin": sc[r["id"]][0], "a_text": names.get(r["id"])} for r in rows]
        _dump(Path(a.out) / "text" / f"{f}.jsonl", out)
        print(f"text (c6s) {f:22s} n={len(out):5d} acc={_acc(r['correct'] for r in out):.4f}", flush=True)
    return 0


# ---------------------------------------------------------------- Part P


def load_parts(a):
    import torch
    from transformers import AutoModelForCausalLM

    from callosum.train.trainees import load_tokenizer
    dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32  # Turing: never bf16
    models = []
    for p in (a.a, a.b):
        m = AutoModelForCausalLM.from_pretrained(p, dtype=dtype).to(a.device).eval()
        for q in m.parameters():
            q.requires_grad_(False)
        models.append(m)
    return models, load_tokenizer(a.b)


def peer_decode(models, tok, rows: list[dict], weights, a) -> list[dict]:
    """The shared mixture decode over `rows` -> per row {pred, margin, logp}."""
    from callosum.eval.inhibition import mixture_decode
    from callosum.train.data import prompt_text
    out = []
    for i in range(0, len(rows), a.batch):
        chunk = rows[i:i + a.batch]
        seqs = [list(tok(prompt_text(r), add_special_tokens=False)["input_ids"]) for r in chunk]
        toks, margins, logps = mixture_decode(models, seqs, weights[i:i + len(chunk)], MAX_NEW_TOKENS,
                                              tok.eos_token_id)
        out += [{"pred": tok.decode(t, skip_special_tokens=True), "margin": m, "logp": lp}
                for t, m, lp in zip(toks, margins, logps)]
    return out


def alone(models, tok, data: Path, spec: str, a) -> list[dict]:
    import torch

    from callosum.eval.scoring import exact_match
    tag = parse_spec(spec)[3]
    p = Path(a.out) / "alone" / f"{tag}.jsonl"
    rows = load_spec(data, spec, a.limit)
    old = _cached(p, rows, a.force)
    if old is not None:
        return old
    res = []
    for i in range(2):
        w = torch.zeros(len(rows), 2, dtype=torch.float64)
        w[:, i] = 1.0
        res.append(peer_decode(models, tok, rows, w, a))
    out = []
    for r, xa, xb in zip(rows, *res):
        out.append({"id": r["id"], "keys": [r.get("subject")], "owner": owner(r), "kind": kind(r),
                    "answer": r["answer"],
                    "a": {**xa, "correct": int(exact_match(xa["pred"], r["answer"]))},
                    "b": {**xb, "correct": int(exact_match(xb["pred"], r["answer"]))}})
    _dump(p, out)
    print(f"alone {tag:22s} n={len(out):5d} A={_acc(x['a']['correct'] for x in out):.4f} "
          f"B={_acc(x['b']['correct'] for x in out):.4f}", flush=True)
    return out


def peer_arm_weights(arm: str, sig: list[dict], ga, gb, za, zb):
    import torch

    from callosum.eval.inhibition import derangement, peer_weights
    own = torch.tensor([float(s["owner"] == "a") if s["owner"] else 0.5 for s in sig], dtype=torch.float64)
    if arm.startswith("P-shuf"):
        perm = torch.tensor(derangement(len(sig), int(arm.rsplit("s", 1)[1])))
        return peer_weights(arm, ga, gb, other_a=ga[perm], other_b=gb[perm])
    return peer_weights(arm, ga, gb, za, zb, own)


def stage_peer_select(models, tok, data: Path, a) -> int:
    from callosum.eval.inhibition import K_GRID, first_best, fit_gate
    from callosum.eval.scoring import exact_match
    specs = a.files or PEER_SEL_FILES
    sig = [s for sp in specs for s in alone(models, tok, data, sp, a)]
    rows = [r for sp in specs for r in load_spec(data, sp, a.limit)]
    if any(s["owner"] is None for s in sig):
        print("inhibit: a peer selection row has no owner", file=sys.stderr)
        return 3
    base_a = _clip_rate(_acc(s["owner"] == "a" for s in sig))
    base_b = _clip_rate(_acc(s["owner"] == "b" for s in sig))
    ca, cb = [s["a"]["margin"] for s in sig], [s["b"]["margin"] for s in sig]
    scores, gates = {}, {}
    for k in K_GRID:
        gates[k] = (fit_gate("margin_a", ca, k, base_a), fit_gate("margin_b", cb, k, base_b))
        w = peer_arm_weights("P-self", sig, gates[k][0](ca), gates[k][1](cb), None, None)
        res = peer_decode(models, tok, rows, w, a)
        scores[k] = _acc(exact_match(x["pred"], r["answer"]) for x, r in zip(res, rows))
    k = first_best(scores, K_GRID)
    _write_select(a.select, a.peer_key, {
        "k": k, "gate_a": gates[k][0].to_dict(), "gate_b": gates[k][1].to_dict(),
        "k_scores_acc_sel_Pself": {f"{x:g}": round(v, 4) for x, v in scores.items()},
        "base_rate_a": base_a, "base_rate_b": base_b, "n": len(sig), "a": a.a, "b": a.b, **_provenance(data, specs)})
    print(f"peer-select [{a.peer_key}]: k={k:g} tau_A={gates[k][0].tau:.3f} tau_B={gates[k][1].tau:.3f} "
          f"acc_sel(P-self)={scores[k]:.4f} -> {a.select}", flush=True)
    return 0


def stage_peer_arms(models, tok, data: Path, a) -> int:
    from callosum.eval.inhibition import P_ARMS, GateSpec
    from callosum.eval.scoring import exact_match
    sel = _read_select(a.select).get(a.peer_key)
    if not sel:
        print(f"inhibit: no {a.peer_key!r} selection in {a.select}", file=sys.stderr)
        return 5
    specs = a.files or PEER_TEST_FILES
    wanted = a.arms or list(P_ARMS)
    gate_a, gate_b = GateSpec.from_dict(sel["gate_a"]), GateSpec.from_dict(sel["gate_b"])
    sigs = {parse_spec(s)[3]: alone(models, tok, data, s, a) for s in specs}
    pooled = [s for ss in sigs.values() for s in ss]
    ca, cb = [s["a"]["margin"] for s in pooled], [s["b"]["margin"] for s in pooled]
    ga, gb, za, zb = gate_a(ca), gate_b(cb), gate_a.z(ca), gate_b.z(cb)
    weights = {arm: peer_arm_weights(arm, pooled, ga, gb, za, zb) for arm in wanted}
    preds, off = Path(a.out) / "peer" / "preds", 0
    for s in specs:
        f = parse_spec(s)[3]
        n = len(sigs[f])
        rows = load_spec(data, s, a.limit)
        for arm in wanted:
            p = preds / f"{arm}-{f}.jsonl"
            if _cached(p, rows, a.force) is not None:
                continue
            w = weights[arm][off:off + n]
            if arm in ("A-alone", "B-alone"):
                res = [x["a" if arm == "A-alone" else "b"] for x in sigs[f]]
            else:
                res = peer_decode(models, tok, rows, w, a)
            out = [{"id": r["id"], "keys": sg["keys"], "owner": sg["owner"], "answer": r["answer"], "pred": x["pred"],
                    "correct": int(exact_match(x["pred"], r["answer"])), "margin": x["margin"], "logp": x["logp"],
                    "wa": float(ww[0]), "wb": float(ww[1])} for r, sg, x, ww in zip(rows, sigs[f], res, w.tolist())]
            _dump(p, out)
            print(f"peer {arm:10s} {f:18s} n={len(out):5d} acc={_acc(r['correct'] for r in out):.4f} "
                  f"mean_wa={_acc(r['wa'] for r in out):.3f}", flush=True)
        off += n
    return 0


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--files", nargs="*", default=None, help="file specs name[@literal][:N]; default per stage")
    ap.add_argument("--T", nargs="*", type=float, default=None, help="signals: temperatures (default 0.5); select: the grid")
    ap.add_argument("--write-only", action="store_true", help="signals: the write pass alone, into <out>/landmarks/")
    ap.add_argument("--select", default="experiments/tier2/inhibition/select.json")
    ap.add_argument("--peer-key", default="peer", help="the key of the Part P selection inside --select")
    ap.add_argument("--arms", nargs="*", default=None, help="arms / peer-arms: a subset (default all)")
    ap.add_argument("--run", default=RUN, help="the frozen C3-soft run dir (bridge + codebook)")
    ap.add_argument("--a", default=SPEC_A, help="specialist A2 (Part P: part a)")
    ap.add_argument("--b", default=SPEC_B, help="specialist B2 (Part P: part b)")
    ap.add_argument("--data", default="data/tier2")
    ap.add_argument("--out", default=os.path.join(_scratch(), "tier2", "inhibition"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=None, help="default 512 (Part R: C3-soft's eval batch), 128 (Part P)")
    ap.add_argument("--limit", type=int, default=None, help="at most N rows per file (smoke runs)")
    ap.add_argument("--force", action="store_true", help="recompute outputs that exist")
    ap.add_argument("--print", action="store_true", help="dry run: the plan and what is missing; no model is loaded")
    a = ap.parse_args(argv)
    peer = a.stage in ("alone", "peer-select", "peer-arms")
    chain = a.stage in ("signals", "select", "arms")
    default_files = {"signals": SEL_FILES, "text": SEL_FILES, "select": SEL_FILES, "arms": TEST_FILES,
                     "alone": PEER_SEL_FILES, "peer-select": PEER_SEL_FILES, "peer-arms": PEER_TEST_FILES}[a.stage]
    specs = a.files or default_files
    a.files = specs
    a.batch = a.batch or (128 if peer else 512)
    if a.stage == "signals":
        a.T = a.T or [0.5]
    data = Path(a.data)
    try:
        parsed = [parse_spec(s) for s in specs]
    except ValueError as e:
        ap.error(str(e))
    missing = [str(data / f"{name}.jsonl") for name, *_ in parsed if not (data / f"{name}.jsonl").is_file()]
    missing += [p for p in (a.a, a.b) if not (Path(p) / "config.json").is_file()]
    if chain:
        missing += [str(Path(a.run) / x) for x in ("run_config.json", "summary.json", "final/bus.pt", "codebook.pt")
                    if not (Path(a.run) / x).is_file()]
        if not (data / "entities.jsonl").is_file():
            missing.append(str(data / "entities.jsonl"))
    need_select = {"arms": "chain", "peer-arms": a.peer_key}.get(a.stage)
    if a.print:
        sel = "" if not need_select else (f" select[{need_select}]=" + (
            "ok" if _read_select(a.select).get(need_select) else "MISSING (written by the select job)"))
        print(f"inhibit: stage={a.stage} device={a.device} batch={a.batch} files={specs} T={a.T} "
              f"run={a.run if chain else '-'} a={a.a} b={a.b} data={data} -> {a.out}; select={a.select}{sel}"
              + (f" MISSING {missing}" if missing else ""))
        return 0
    if missing:
        print(f"inhibit: missing {missing}", file=sys.stderr)
        return 3
    if need_select and not _read_select(a.select).get(need_select):
        print(f"inhibit: no {need_select!r} selection in {a.select}", file=sys.stderr)
        return 5

    import torch
    if torch.device(a.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if chain:
        from callosum.eval.inhibition import ChainPasses
        tr, tok = load_chain(a)
        P = ChainPasses(tr, tok, MAX_NEW_TOKENS)
        if a.stage == "signals":
            for s in specs:
                for t in a.T:
                    signals(P, tok, data, s, a, t, a.write_only)
            return 0
        return stage_select(P, tok, data, a) if a.stage == "select" else stage_arms(P, tok, data, a)
    if a.stage == "text":
        return stage_text(data, a)
    models, tok = load_parts(a)
    if a.stage == "alone":
        for s in specs:
            alone(models, tok, data, s, a)
        return 0
    return stage_peer_select(models, tok, data, a) if a.stage == "peer-select" else stage_peer_arms(models, tok, data, a)


if __name__ == "__main__":
    sys.exit(main())
