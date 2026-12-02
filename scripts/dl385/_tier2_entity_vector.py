#!/usr/bin/env python3
"""One vector per entity on tier 2 (plan-adw-channel-options E2; pre-registration: experiments/tier2/README.md,
"Entity vector (E2)"). A2 writes, B2 reads, both frozen; only the maps of `callosum/eval/entity_vector.py` are
fitted. fp16 on the card (fp32 on cpu), never bf16; the fits are fp32.

    python3 scripts/dl385/_tier2_entity_vector.py --mode pre|main [--seeds 0 1 2] [--files F ...]
        [--run DIR] [--a DIR] [--b DIR] [--data data/tier2] [--out DIR] [--device cuda:0] [--fit-device D]
        [--batch 128] [--limit N] [--max-min M] [--no-timing] [--force] [--print]

--mode pre    the precondition's inputs: A2's single-pass states (and greedy names) on joint_train and
              joint_val_key; per seed the fit-val people (a seeded 15 % of joint_train's people), the ridge maps
              (vec-ridge: lambda by validation MSE; the identity probe: lambda by validation identity accuracy) and
              the probe's identity accuracy on joint_val_key (held-out people) -> <out>/probe.json.
--mode main   states on the test files; the MLP per seed; the integration landmarks (argmax and C3-soft on
              joint_fresh_key against the frozen 0.953 / 0.944, within 0.01; exit 6 otherwise, before any other
              arm); then per file the fixed arms (argmax, text, text-1step, c3soft) and per seed vec-ridge,
              vec-ridge-snap, vec-mlp and the shuffled-state controls (vec-ridge-shuf, vec-mlp-shuf); then the
              writer timing at batch 128 on joint_fresh_key -> <out>/timing.json. Default files joint_fresh_key,
              confab_fresh, joint_val_key (the last descriptive).

Checkpoints are read from the freeze (A2, B2 and the frozen C3-soft run, as `_tier2_inhibit.py`); nothing is
written under it. Out (default $CALLOSUM_SCRATCH/tier2/entity_vector): states/<file>.pt, fits/s<seed>.pt (+ .json),
probe.json, landmarks.json, preds/<arm>[-s<seed>]-<file>.jsonl, timing.json, results.jsonl. Resumable: a states
file, a fit or a preds file that covers the same rows is kept (--force redoes it); files are written to a temporary
name and renamed. --max-min M: no new unit starts after M minutes (exit 5; run again to resume).
Never sets CUDA_VISIBLE_DEVICES (the GPU queue does).
Exit: 0 ok, 2 usage, 3 input missing, 5 the time budget was reached, 6 the landmarks were not reproduced.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

FREEZE = "/path/to/host-disk/backups/callosum/freeze-2026-11-03"
RUN = f"{FREEZE}/tier2/runs/c3softt05-tier2-s0"
SPEC_A = f"{FREEZE}/tier2/runs/spec-a2-tier2-s0/final"
SPEC_B = f"{FREEZE}/tier2/runs/spec-b2-tier2-s0/final"
FIT_FILE = "joint_train"
PROBE_FILE = "joint_val_key"
MAIN_FILES = ("joint_fresh_key", "confab_fresh", "joint_val_key")
LANDMARK_FILE = "joint_fresh_key"
LANDMARKS = {"argmax": 0.953, "c3soft": 0.944}   # frozen C3-argmax (= c6s, F1) and C3-soft T 0.5, joint_fresh_key
LANDMARK_TOL = 0.01
MAX_NEW_TOKENS = 12
TIMING_BATCH = 128
TIMING_ROUNDS = 3


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _dump(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, p)


def _save_pt(p: Path, obj) -> None:
    import torch
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, p)


def _covers(p: Path, rows: list[dict], key: str | None = None) -> bool:
    """The preds file holds these rows in this order (and, with `key`, was written under that settings key)."""
    if not p.is_file():
        return False
    old = _jsonl(p)
    return [x["id"] for x in old] == [r["id"] for r in rows] and (key is None or all(x.get("key") == key for x in old))


def preds_key(S: dict, fit: dict | None) -> str:
    """The settings a preds file depends on: the states, the fits (vec arms) and the splice-length rule."""
    from callosum.eval import entity_vector as ev
    return ev.cache_key(states=S["key"], fits=None if fit is None else fit["key"], splice=ev.SPLICE_RULE)


def preds_path(out: Path, arm: str, seed: int | None, f: str) -> Path:
    return out / "preds" / (f"{arm}-{f}.jsonl" if seed is None else f"{arm}-s{seed}-{f}.jsonl")


def load_rows(data: Path, f: str, limit: int | None) -> list[dict]:
    rows = _jsonl(data / f"{f}.jsonl")
    return rows[:limit] if limit else rows


def plan_units(files: list[str], seeds: list[int]) -> list[tuple[str, int | None, str]]:
    """(arm, seed or None, file) in run order: the landmark file's argmax and c3soft first, then per file the
    fixed arms, then per seed the vec arms and their shuffled controls."""
    from callosum.eval.entity_vector import FIXED_ARMS, SHUF_ARMS, VEC_ARMS
    units: list[tuple[str, int | None, str]] = []
    if LANDMARK_FILE in files:
        units += [("argmax", None, LANDMARK_FILE), ("c3soft", None, LANDMARK_FILE)]
    for f in files:
        units += [(a, None, f) for a in FIXED_ARMS if (a, None, f) not in units]
        units += [(a, s, f) for s in seeds for a in VEC_ARMS + SHUF_ARMS]
    return units


class Ctx:
    """Models and helpers, loaded once (`load`)."""

    def __init__(self, a):
        self.a = a

    def load(self):
        import torch

        import _tier2_inhibit as ti
        from callosum.eval.entity_vector import stop_ids
        from callosum.eval.inhibition import ChainPasses
        from callosum.train.data import entity_vocab
        ns = argparse.Namespace(run=self.a.run, a=self.a.a, b=self.a.b, data=self.a.data, device=self.a.device)
        self.tr, self.tok = ti.load_chain(ns)
        self.kind = ti.kind
        self.A = self.tr.cm.specialists[self.tr.writers[0]]
        self.B = self.tr.cm.specialists[self.tr.reader]
        self.E = self.B.get_input_embeddings().weight
        self.vocab = entity_vocab(self.tok, self.a.data)
        self.eos = int(self.tok.eos_token_id)
        self.allowed = torch.tensor(sorted(set(self.vocab) | {self.eos}))
        self.stop = stop_ids(self.B, self.tok)
        self.P = ChainPasses(self.tr, self.tok, MAX_NEW_TOKENS)
        self.temp = float(json.loads((Path(self.a.run) / "run_config.json").read_text())["bus"]["head_temp"])
        self.steps = int(self.tr.writer_steps)
        from callosum.eval.entity_vector import EntityCodes
        self.codes = EntityCodes(self.tok, self.E, _b_names(self.a.data), self.steps)
        return self


# ---------------------------------------------------------------- states and fits


def states(C: Ctx, f: str, rows: list[dict]) -> dict:
    """A2's single-pass state and its greedy name (T steps) per row: <out>/states/<f>.pt."""
    import torch

    from callosum.eval.entity_vector import states_key, writer_pass, writer_prefix
    p = Path(C.a.out) / "states" / f"{f}.pt"
    key = states_key(C.steps, C.a.a, C.allowed.tolist())
    if p.is_file() and not C.a.force:
        old = torch.load(p, map_location="cpu")
        if old["ids"] == [r["id"] for r in rows] and old.get("key") == key:
            return old
    st, toks, stats = [], [], []
    for i in range(0, len(rows), C.a.batch):
        chunk = rows[i:i + C.a.batch]
        w = writer_pass(C.A, [writer_prefix(C.tok, r) for r in chunk], C.steps, C.eos, C.allowed)
        st.append(w.state)
        toks += w.toks
        stats += w.stats
    out = {"ids": [r["id"] for r in rows], "key": key, "state": torch.cat(st), "toks": toks, "stats": stats}
    _save_pt(p, out)
    print(f"states {f:18s} n={len(rows):5d} d={out['state'].shape[1]}", flush=True)
    return out


def writer_out(S: dict, idx: list[int] | None = None):
    from callosum.eval.entity_vector import WriterOut
    idx = list(range(len(S["ids"]))) if idx is None else idx
    return WriterOut(S["state"][idx], [S["toks"][i] for i in idx], [S["stats"][i] for i in idx])


def fits(C: Ctx, seed: int, fit_rows: list[dict], S_fit: dict, need_mlp: bool, probe_people: set[str]) -> dict:
    """The seed's maps (vec-ridge, the probe, and with need_mlp the MLP): <out>/fits/s<seed>.pt."""
    import torch

    from callosum.eval import entity_vector as ev
    p = Path(C.a.out) / "fits" / f"s{seed}.pt"
    key = ev.fits_key(S_fit["key"], seed)
    tr, va = ev.person_split(fit_rows, ev.FIT_VAL_FRAC, seed)
    groups = {"fit_train": ev.people(fit_rows, tr), "fit_val": ev.people(fit_rows, va), "probe": probe_people}
    ov = ev.overlaps(**groups)   # checked on every call, a cached fit included
    ev.check_disjoint(**groups)
    have = torch.load(p, map_location="cpu", weights_only=False) if p.is_file() and not C.a.force else None
    if have is not None and (have.get("fit_ids") != S_fit["ids"] or have.get("key") != key):
        have = None
    if have is not None and (have.get("mlp") is not None or not need_mlp):
        have["overlaps"] = ov
        return have
    ids = [ev.name_ids(C.tok, r["bridge"]) for r in fit_rows]
    Y, M, L = ev.slot_targets(C.E, ids, C.steps)
    X = S_fit["state"]
    t0 = time.time()
    if have is None:
        dev = C.a.fit_device or C.a.device
        ridge = ev.fit_ridge(X, Y, M, L, tr, va)
        names = [r["bridge"] for r in fit_rows]
        probe = ev.fit_logistic(X, names, tr, va, device=dev)                       # the precondition
        first = ev.fit_logistic(X, [x[0] for x in ids], tr, va, device=dev)         # descriptive
        length = ev.fit_logistic(X, [len(x) for x in ids], tr, va, device=dev)      # descriptive
        lens_tr = [len(ids[i]) for i in tr]
        have = {"fit_ids": S_fit["ids"], "key": key, "seed": seed, "n_train": len(tr), "n_val": len(va),
                "people_train": len(ev.people(fit_rows, tr)), "people_val": len(ev.people(fit_rows, va)),
                "ridge": ridge.state_dict(), "probe": probe.state_dict(), "probe_first": first.state_dict(),
                "probe_len": length.state_dict(), "len_majority": max(set(lens_tr), key=lens_tr.count),
                "mlp": None}
    if need_mlp and have.get("mlp") is None:
        dev = C.a.fit_device or C.a.device
        have["mlp"] = ev.fit_mlp(X, Y, M, L, tr, va, seed, device=dev).state_dict()
    have["overlaps"] = ov
    _save_pt(p, have)
    summ = {k: have[k] for k in ("seed", "key", "n_train", "n_val", "people_train", "people_val", "overlaps")}
    summ["ridge"] = {"lam_per_slot": have["ridge"]["lam"], "lam_len": have["ridge"]["lam_len"],
                     "val": {"mse_per_slot": {i: _str_keys({"m": v})["m"] for i, v in
                                              have["ridge"]["val"]["mse_per_slot"].items()},
                             "len_acc": _str_keys({"m": have["ridge"]["val"]["len_acc"]})["m"]}}
    for k in ("probe", "probe_first", "probe_len"):   # fit-val numbers only (the selection data)
        summ[k] = {"lam": have[k]["lam"], "n_classes": len(have[k]["classes"]),
                   "val": {x: (_str_keys({"m": v})["m"] if isinstance(v, dict) else v) for x, v in have[k]["val"].items()}}
    if have["mlp"] is not None:
        summ["mlp"] = {"cfg": have["mlp"]["cfg"], "epochs": have["mlp"]["val"]["epochs"],
                       "best_epoch": have["mlp"]["val"]["best_epoch"], "best": have["mlp"]["val"]["best"]}
    (p.with_suffix(".json")).write_text(json.dumps(summ, indent=1) + "\n")
    print(f"fits s{seed}: ridge lam per slot={summ['ridge']['lam_per_slot']} lam_len={summ['ridge']['lam_len']:g} "
          f"probe lam={summ['probe']['lam']:g} mlp={'yes' if have['mlp'] is not None else 'no'} "
          f"({time.time() - t0:.0f} s)", flush=True)
    return have


def _str_keys(d: dict) -> dict:
    return {k: ({f"{x:g}": v for x, v in m.items()} if isinstance(m, dict) else m) for k, m in d.items()}


def _b_names(data: str) -> list[str]:
    return [e["name"] for e in _jsonl(Path(data) / "entities.jsonl") if e["kind"] != "a_person"]


def maps_of(have: dict):
    from callosum.eval import entity_vector as ev
    return ev.Maps(ev.RidgeMap.from_state(have["ridge"]),
                   None if have.get("mlp") is None else ev.MLPMap.from_state(have["mlp"]))


def probe_report(C: Ctx, seed: int, have: dict, rows: list[dict], S: dict) -> dict:
    """The precondition on the held-out people: the logistic identity probe on the rows whose bridge entity is one
    of its classes (the others counted, not scored); descriptive: first token by A2's head and by a logistic probe,
    length by a logistic probe against the fit-train majority length, the ridge map's identity read."""
    from callosum.eval import entity_vector as ev
    names = [r["bridge"] for r in rows]
    ids = [ev.name_ids(C.tok, x) for x in names]
    X = S["state"]

    def read(key: str, labels: list) -> dict:
        pr = ev.LogisticProbe.from_state(have[key])
        sc = ev.scored(labels, pr.classes)
        got = pr.predict(X[sc]) if sc else []
        return {"acc": sum(g == labels[i] for g, i in zip(got, sc)) / max(1, len(sc)), "n_scored": len(sc),
                "n_unscored": len(labels) - len(sc), "lam": pr.lam, "n_classes": len(pr.classes)}

    ident = read("probe", names)
    lens = [len(x) for x in ids]
    head = [bool(t) and t[0] == x[0] for t, x in zip(S["toks"], ids)]
    codes = ev.EntityCodes(C.tok, C.E, _b_names(C.a.data), C.steps)
    P, _ = ev.RidgeMap.from_state(have["ridge"]).predict(X)
    ridge_id = codes.decode(P)
    return {"seed": seed, "file": PROBE_FILE, "n": len(rows), "probe": "logistic identity (amendment 1)",
            "acc": ident["acc"], "n_scored": ident["n_scored"], "n_unseen_entity": ident["n_unscored"],
            "lam": ident["lam"], "n_classes": ident["n_classes"],
            "descriptive": {
                "first_token_a2_head": sum(head) / max(1, len(rows)),
                "first_token_logistic": read("probe_first", [x[0] for x in ids]),
                "length_logistic": read("probe_len", lens),
                "length_majority_rate": sum(x == have["len_majority"] for x in lens) / max(1, len(rows)),
                "ridge_map_identity_read": sum(g == x for g, x in zip(ridge_id, names)) / max(1, len(rows))},
            "fit_people": have["people_train"], "fit_val_people": have["people_val"],
            "probe_people": len(ev.people(rows)), "overlaps": have["overlaps"],
            "disjoint": not any(have["overlaps"].values()), "fit_key": have["key"]}


# ---------------------------------------------------------------- arms


def chunks(n: int, batch: int) -> list[tuple[int, int]]:
    """Reader calls of `batch` rows in file order; a trailing one-row call is pooled into the one before it (a single
    row has no other row to take a shuffled state from)."""
    out = [(i, min(i + batch, n)) for i in range(0, n, batch)]
    if len(out) > 1 and out[-1][1] - out[-1][0] == 1:
        out[-2:] = [(out[-2][0], n)]
    return out


def run_arm(C: Ctx, arm: str, seed: int | None, f: str, rows: list[dict], S: dict, maps,
            key: str | None = None) -> list[dict]:
    """One arm on one file -> its records (each carries the preds `key`)."""
    import torch

    from callosum.eval import entity_vector as ev
    from callosum.eval.scoring import exact_match
    from callosum.train.data import collate_prompt, encode, to_device
    out: list[dict] = []
    for i, j in chunks(len(rows), C.a.batch):
        chunk = rows[i:j]
        w = writer_out(S, list(range(i, i + len(chunk))))
        if arm == "c3soft":
            b = to_device(collate_prompt(encode(C.tok, chunk, 128), C.tok.pad_token_id, C.tr.writer_steps), C.a.device)
            with torch.no_grad():
                po = C.P.write(b, C.temp)
            preds, margins, logps = po.text, po.margin, po.logp
            extra = [{} for _ in chunk]
        else:
            seqs, extra = ev.arm_inputs(arm, C.tok, chunk, w, maps, C.E, C.vocab, 0 if seed is None else seed,
                                        C.codes)
            ro = ev.reader_greedy(C.B, seqs, MAX_NEW_TOKENS, C.stop)
            preds = [C.tok.decode(t, skip_special_tokens=True) for t in ro.toks]
            margins, logps = ro.margin, ro.logp
        for j, (r, p, m, lp, ws, x) in enumerate(zip(chunk, preds, margins, logps, w.scores(), extra)):
            out.append({"id": r["id"], "keys": [r.get("subject")], "kind": C.kind(r), "answer": r["answer"],
                        "bridge": r.get("bridge"), "arm": arm, "seed": seed, "pred": p,
                        "correct": int(exact_match(p, r["answer"])), "margin": m, "logp": lp, "writer": ws,
                        "writer_name": ev.name_text(C.tok.decode(w.toks[j])), "key": key, **x})
    return out


def timing(C: Ctx, rows: list[dict], maps) -> dict:
    from callosum.eval.entity_vector import time_writer, writer_prefix
    seqs = [writer_prefix(C.tok, r) for r in rows]
    rounds: dict[str, list[dict]] = {"steps": [], "vec-ridge": [], "vec-mlp": []}
    for _ in range(TIMING_ROUNDS):
        for mode in rounds:
            if mode == "vec-mlp" and maps.mlp is None:
                continue
            rounds[mode].append(time_writer(C.A, seqs, mode, C.steps, C.eos, C.allowed, maps, TIMING_BATCH,
                                            device=C.a.device))
    med = {m: sorted(x["median_s_per_query"] for x in r)[len(r) // 2] for m, r in rounds.items() if r}
    return {"batch": TIMING_BATCH, "rounds": rounds, "median_s_per_query": med, "steps": C.steps,
            "ratio": {m: med[m] / med["steps"] for m in med if m != "steps"}, "device": C.a.device,
            "file": LANDMARK_FILE, "n_rows": len(rows)}


def landmark_check(out: Path, rows: list[dict], limit: int | None) -> dict:
    """argmax and c3soft on the landmark file against the frozen numbers (from their preds files, so a resumed run
    checks them too) -> <out>/landmarks.json."""
    lm = {}
    for arm, frozen in LANDMARKS.items():
        recs = _jsonl(preds_path(out, arm, None, LANDMARK_FILE))
        acc = sum(r["correct"] for r in recs) / max(1, len(recs))
        lm[arm] = {"acc": round(acc, 4), "frozen": frozen, "ok": abs(acc - frozen) <= LANDMARK_TOL, "n": len(recs),
                   "limit": limit}
    (out / "landmarks.json").write_text(json.dumps(lm, indent=1) + "\n")
    return lm


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["pre", "main"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--files", nargs="*", default=None, help="main: the arm files (default MAIN_FILES)")
    ap.add_argument("--fit-file", default=FIT_FILE)
    ap.add_argument("--probe-file", default=PROBE_FILE)
    ap.add_argument("--run", default=RUN, help="the frozen C3-soft run dir (bridge + codebook)")
    ap.add_argument("--a", default=SPEC_A)
    ap.add_argument("--b", default=SPEC_B)
    ap.add_argument("--data", default="data/tier2")
    ap.add_argument("--out", default=os.path.join(_scratch(), "tier2", "entity_vector"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fit-device", default=None, help="the MLP fit's device (default --device); fp32 always")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="at most N rows per file (smoke runs)")
    ap.add_argument("--max-min", type=float, default=None)
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--no-landmark-check", action="store_true", help="smoke runs: do not compare to the frozen numbers")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--print", action="store_true", help="dry run: the plan and what is missing; no model is loaded")
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    files = (a.files if a.files is not None else list(MAIN_FILES)) if a.mode == "main" else []
    need = sorted({a.fit_file, a.probe_file, *files})
    missing = [str(data / f"{f}.jsonl") for f in need if not (data / f"{f}.jsonl").is_file()]
    missing += [str(data / "entities.jsonl")] if not (data / "entities.jsonl").is_file() else []
    missing += [p for p in (a.a, a.b) if not (Path(p) / "config.json").is_file()]
    missing += [str(Path(a.run) / x) for x in ("run_config.json", "summary.json", "final/bus.pt", "codebook.pt")
                if not (Path(a.run) / x).is_file()]
    units = plan_units(files, a.seeds) if a.mode == "main" else []
    if a.print:
        print(f"entity_vector: mode={a.mode} seeds={a.seeds} fit={a.fit_file} probe={a.probe_file} files={files} "
              f"device={a.device} fit_device={a.fit_device or a.device} batch={a.batch} run={a.run} a={a.a} b={a.b} "
              f"data={data} -> {out}" + (f" MISSING {missing}" if missing else ""))
        for arm, s, f in units:
            p = preds_path(out, arm, s, f)
            print(f"  {arm:16s} {'-' if s is None else s!s:3s} {f:18s} {'kept' if p.is_file() else 'to run'}")
        if a.mode == "main":
            print(f"entity_vector: {len(units)} units" + ("" if a.no_timing else
                  f"; then the writer timing at batch {TIMING_BATCH} on {LANDMARK_FILE}"))
        return 0
    if missing:
        print(f"entity_vector: missing {missing}", file=sys.stderr)
        return 3

    import torch

    from callosum.eval import entity_vector as ev
    if torch.device(a.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    t_start = time.time()
    C = Ctx(a).load()
    fit_rows = load_rows(data, a.fit_file, a.limit)
    probe_rows = load_rows(data, a.probe_file, a.limit)
    S_fit = states(C, a.fit_file, fit_rows)
    S_probe = states(C, a.probe_file, probe_rows)
    probe_people = ev.people(probe_rows)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sha = {f: hashlib.sha256((data / f"{f}.jsonl").read_bytes()).hexdigest() for f in need}
    if a.mode == "pre":
        rep = {"seeds": a.seeds, "fit_file": a.fit_file, "probe_file": a.probe_file, "threshold": ev.PROBE_MIN,
               "per_seed": {}, "data_sha256": sha, "timestamp": stamp, "a": a.a, "b": a.b, "limit": a.limit}
        for s in a.seeds:
            have = fits(C, s, fit_rows, S_fit, False, probe_people)
            rep["per_seed"][str(s)] = r = probe_report(C, s, have, probe_rows, S_probe)
            print(f"probe s{s}: written to probe.json ({r['n_scored']} scored rows, {r['n_unseen_entity']} with an "
                  f"entity outside the classes; {r['probe_people']} held-out people)", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / "probe.json").write_text(json.dumps(rep, indent=1) + "\n")
        return 0

    have = {s: fits(C, s, fit_rows, S_fit, True, probe_people) for s in a.seeds}
    maps = {s: maps_of(h) for s, h in have.items()}
    rows_by = {f: load_rows(data, f, a.limit) for f in files}
    for f, rs in rows_by.items():
        if f != a.probe_file:   # a test file's people are neither fit people nor probe people
            ev.check_disjoint(fit=ev.people(fit_rows), test=ev.people(rs))
    S_by = {f: (S_probe if f == a.probe_file else states(C, f, rs)) for f, rs in rows_by.items()}
    rc = 0
    gate = LANDMARK_FILE in rows_by
    for arm, s, f in units:
        if gate and not (f == LANDMARK_FILE and arm in LANDMARKS and s is None):
            gate = False   # both landmark units are done (run now or kept): check them before anything else
            lm = landmark_check(out, rows_by[LANDMARK_FILE], a.limit)
            if not all(x["ok"] for x in lm.values()) and not a.no_landmark_check:
                print(f"entity_vector: the landmarks are not reproduced on {LANDMARK_FILE}: {lm}; stopping",
                      file=sys.stderr)
                return 6
        p = preds_path(out, arm, s, f)
        key = preds_key(S_by[f], None if s is None else have[s])
        if not a.force and _covers(p, rows_by[f], key):
            continue
        if a.max_min is not None and (time.time() - t_start) / 60 > a.max_min:
            print(f"entity_vector: time budget {a.max_min:g} min reached before {arm} s{s} {f}", file=sys.stderr)
            rc = 5
            break
        t0 = time.time()
        recs = run_arm(C, arm, s, f, rows_by[f], S_by[f], None if s is None else maps[s], key)
        _dump(p, recs)
        acc = sum(r["correct"] for r in recs) / max(1, len(recs))
        with (out / "results.jsonl").open("a") as fh:
            fh.write(json.dumps({"arm": arm, "seed": s, "split": f, "n": len(recs), "accuracy": round(acc, 4),
                                 "timestamp": stamp, "data_sha256": sha[f], "limit": a.limit,
                                 "wall_s": round(time.time() - t0, 2)}) + "\n")
        print(f"{arm:16s} s={'-' if s is None else s} {f:18s} n={len(recs):5d} acc={acc:.4f} "
              f"({time.time() - t0:.1f} s)", flush=True)
    if rc == 0 and not a.no_timing and LANDMARK_FILE in rows_by:
        tp = out / "timing.json"
        if a.force or not tp.is_file():
            t = timing(C, rows_by[LANDMARK_FILE], maps[a.seeds[0]])
            t.update(timestamp=stamp, seed_of_maps=a.seeds[0])
            tp.write_text(json.dumps(t, indent=1) + "\n")
            print(f"timing at batch {TIMING_BATCH}: {t['median_s_per_query']} s/query; ratio {t['ratio']}", flush=True)
    print(f"entity_vector: {'STOPPED (time budget)' if rc else 'done'} after {(time.time() - t_start) / 60:.1f} min",
          flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
