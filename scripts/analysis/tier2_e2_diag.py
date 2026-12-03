#!/usr/bin/env python3
"""E2 diagnostics D1-D7 (plan-adw-e2-diagnostics; pre-registration: experiments/tier2/README.md, "E2 diagnostics
(descriptive)") on run 2's cached one-pass states. CPU only (CUDA_VISIBLE_DEVICES="", 4 threads, nice 15).
Descriptive: no number here is a gate.

    python3 scripts/analysis/tier2_e2_diag.py cpu [--diag d1 d2 d3 d5 d6 d7] [--seeds 0 1 2] [--json PATH]
        [--states DIR] [--fits DIR] [--data DIR] [--a DIR] [--max-iter-d7 2000] [--print]
    python3 scripts/analysis/tier2_e2_diag.py posthoc [--seeds 0 1 2] [--json PATH]   (after d3 / d4)
    python3 scripts/analysis/tier2_e2_diag.py steps [--parts d4 mid] [--diag-states DIR] [--seeds 0 1 2] ...

cpu    D1 (first-token share and ceiling), D2 (native logits as features), D3 (suffix given the first token),
       D5 (frequent entities, learning curve), D6 (MLP probe), D7 (extended lambda grid) -> the JSON's d1..d7.
steps  D4 (identity after each teacher-forced step, from `scripts/dl385/_tier2_e2_steps.py`'s states) and D3 / D5
       on the mid-layer states (layers 7, 14, 21, step 0; outside E2's spec state) -> the JSON's d4 and mid.
Both merge into one JSON (default experiments/tier2/entity_vector/diagnostics.json); each diagnostic is written as
soon as its seeds finish. Run 2's files are checksummed before and after (sha256) and must not change.

Rules (the plan's): every choice (lambda, weight decay, epoch) uses fit-train / fit-val only, by run 2's
`person_split` seeds 0 1 2 (checked against run 2's fits); joint_val_key is the reporting set. Population: the
joint_val_key rows whose label is a class of the fitted readout (others counted). Differences: paired,
person-clustered bootstrap (1,000 draws, 95 %). Shuffled control: the readout refitted with the fit-train states
deranged inside first-token groups (D4: inside groups of the fed prefix plus the next token), selected and scored the
same way.
Exit: 0 ok, 2 usage, 3 an input is missing or inconsistent, 7 the D4 states failed their step-0 check, 8 run 2's
files changed during the run.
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FREEZE = "/path/to/host-disk/backups/callosum/freeze-2026-11-03"
RUN = f"{FREEZE}/tier2/runs/c3softt05-tier2-s0"
SPEC_A = f"{FREEZE}/tier2/runs/spec-a2-tier2-s0/final"
FIT_FILE, REP_FILE = "joint_train", "joint_val_key"
DIAGS = ("d1", "d2", "d3", "d5", "d6", "d7")
TARGETS = ("entity", "second", "length")


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _r(x):
    return None if x is None else round(float(x), 4)


class Data:
    """Run 2's rows, states, splits and probes; features by name (state, native, mid<l>, step<s>)."""

    def __init__(self, a, seeds):
        import torch

        from callosum.eval import entity_vector as ev
        from callosum.train.data import entity_vocab
        from callosum.train.trainees import load_tokenizer
        self.a, self.seeds = a, list(seeds)
        data, st, fits = Path(a.data), Path(a.states), Path(a.fits)
        rows_tr, rows_va = _jsonl(data / f"{FIT_FILE}.jsonl"), _jsonl(data / f"{REP_FILE}.jsonl")
        S_tr = torch.load(st / f"{FIT_FILE}.pt", map_location="cpu", weights_only=False)
        S_va = torch.load(st / f"{REP_FILE}.pt", map_location="cpu", weights_only=False)
        if S_tr["ids"] != [r["id"] for r in rows_tr] or S_va["ids"] != [r["id"] for r in rows_va]:
            raise ValueError("the cached states' rows differ from the data files")
        tok = load_tokenizer(json.loads((Path(a.run) / "run_config.json").read_text())["tokenizer"])
        self.eos = int(tok.eos_token_id)
        self.allowed = sorted(set(entity_vocab(tok, data)) | {self.eos})
        if S_tr["key"] != ev.states_key(ev.T_SLOTS, SPEC_A, self.allowed) or S_va["key"] != S_tr["key"]:
            raise ValueError("the states key does not match run 2's writer rule / step vocabulary")
        self.key = S_tr["key"]
        self.rows = rows_tr + rows_va
        self.n_train = len(rows_tr)
        self.ids = [r["id"] for r in self.rows]
        self.subjects = [r["subject"] for r in self.rows]
        self.nid = [ev.name_ids(tok, r["bridge"]) for r in self.rows]
        self.t = {"entity": [r["bridge"] for r in self.rows],
                  "second": [x[1] if len(x) > 1 else -1 for x in self.nid],
                  "length": [len(x) for x in self.nid],
                  "firsttok": [x[0] for x in self.nid]}
        self.first = self.t["firsttok"]
        self.toks = list(S_tr["toks"]) + list(S_va["toks"])
        self.X = torch.cat([S_tr["state"], S_va["state"]]).float()
        self.rep = list(range(self.n_train, len(self.rows)))
        self.ent_first = {e["name"]: ev.name_ids(tok, e["name"])[0] for e in _jsonl(data / "entities.jsonl")
                          if e["kind"] != "a_person"}
        self.split, self.run2 = {}, {}
        for s in self.seeds:
            F = torch.load(fits / f"s{s}.pt", map_location="cpu", weights_only=False)
            tr, va = ev.person_split(rows_tr, ev.FIT_VAL_FRAC, s)
            if F["fit_ids"] != S_tr["ids"] or (F["n_train"], F["n_val"]) != (len(tr), len(va)):
                raise ValueError(f"seed {s}: the split differs from run 2's fit")
            self.split[s] = (tr, va)
            self.run2[s] = ev.LogisticProbe.from_state(F["probe"])
        self._feat: dict = {}
        self.cache: dict = {}

    def classes(self, seed: int) -> set:
        return {self.t["entity"][i] for i in self.split[seed][0]}

    def pop(self, seed: int, idx=None) -> list[int]:
        """The rows (default: joint_val_key) whose entity is a fit-train class."""
        cl = self.classes(seed)
        return [i for i in (self.rep if idx is None else idx) if self.t["entity"][i] in cl]

    def feat(self, name: str):
        if name == "state":
            return self.X
        if name == "native":
            if "native" not in self._feat:
                import torch
                from safetensors import safe_open
                cfg = json.loads((Path(self.a.a) / "config.json").read_text())
                if not cfg.get("tie_word_embeddings", False):
                    raise ValueError("A2's head is not tied to its embeddings: load lm_head.weight instead")
                with safe_open(str(Path(self.a.a) / "model.safetensors"), "pt") as f:
                    E = f.get_tensor("model.embed_tokens.weight").float()
                Ea = E[torch.tensor(self.allowed)]
                self._feat["native"] = torch.log_softmax(self.X @ Ea.T, -1)
            return self._feat["native"]
        return self._feat[name]

    def set_feat(self, name: str, X) -> None:
        self._feat[name] = X.float()


def _paired(D, idx, a, b) -> dict:
    from callosum.eval.e2_diag import paired
    return paired([D.ids[i] for i in idx], [D.subjects[i] for i in idx], a, b)


def _flags(pred, labels, idx) -> list[int]:
    return [int(p == labels[i]) for p, i in zip(pred, idx)]


def _path(D, seed: int, feat: str, target: str, kind: str, shuf: bool, mode: str = "free", tr=None, va=None,
          lams=None, max_iter=None, tag: str = ""):
    """A fitted readout (cached per process). kind linear | mlp; mode free | cond (the MLP's early stop is restricted
    to the first-token group's labels); shuf: the fit-train states deranged inside first-token groups."""
    from callosum.eval import e2_diag as dg
    tr = D.split[seed][0] if tr is None else tr
    va = D.split[seed][1] if va is None else va
    key = (seed, feat, target, kind, shuf, mode, tag, tuple(lams or ()), max_iter)
    if key in D.cache:
        return D.cache[key]
    X, lab = D.feat(feat), D.t[target]
    if shuf:
        X = dg.with_donors(X, tr, dg.derange_within(D.first, tr, seed, "first"))
    t0 = time.time()
    if kind == "linear":
        p = dg.fit_linear(X, lab, tr, lams or dg.RUN2_LAMS, max_iter or 500)
    else:
        allowed = None
        if mode == "cond":
            vals = dg.values_by_key(lab, D.first, tr)
            allowed = [vals.get(D.first[i], []) for i in va]
        p = dg.fit_mlp(X, lab, tr, va, seed, allowed_va=allowed)
    _log(f"  fit s{seed} {feat}/{target}/{kind}{'/shuf' if shuf else ''}/{mode}{'/' + tag if tag else ''}: "
         f"{len(p.classes)} classes, {time.time() - t0:.0f} s")
    D.cache[key] = p
    return p


def _score(D, path, feat, target, sel_idx, rep_idx, tr_idx, allowed_fn=None) -> dict:
    """Select on `sel_idx` (fit-val), score on `rep_idx`; train accuracy on `tr_idx` (all restricted by
    allowed_fn when given)."""
    from callosum.eval import e2_diag as dg
    X, lab = D.feat(feat), D.t[target]
    al = (lambda idx: None) if allowed_fn is None else allowed_fn
    param, val = dg.select(path, X, lab, sel_idx, al(sel_idx))
    pred = dg.predict(path, param, X, rep_idx, al(rep_idx))
    tr_acc = dg.accuracy(dg.predict(path, param, X, tr_idx, al(tr_idx)), lab, tr_idx)
    out = {"param": param, "val_acc": {f"{k:g}": _r(v) for k, v in val.items()}, "train_acc": _r(tr_acc),
           "fitval_acc": _r(val[param]), "acc": _r(dg.accuracy(pred, lab, rep_idx)), "n": len(rep_idx),
           "flags": _flags(pred, lab, rep_idx)}
    if hasattr(path, "iters"):
        out["iters"] = {f"{k:g}": v for k, v in path.iters.items()}
        out["converged"] = {f"{k:g}": v < path.max_iter for k, v in path.iters.items()}
    if hasattr(path, "info"):
        out["epochs"] = {f"{k:g}": v for k, v in path.info.items()}
    return out


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "flags"}


# ---------------------------------------------------------------- D1


def d1(D, seed: int) -> dict:
    from callosum.eval import e2_diag as dg
    tr, _ = D.split[seed]
    lab, P = D.t["entity"], D.pop(seed)
    cl = D.classes(seed)
    native_first = [x[0] if x else D.eos for x in D.toks]
    table = dg.mode_table(lab, D.first, tr)
    true_f = _flags(dg.table_predict(table, D.first, P), lab, P)
    nat_f = _flags(dg.table_predict(table, native_first, P), lab, P)
    run2_f = _flags(D.run2[seed].predict(D.X[P]), lab, P)
    rep_lab = [lab[i] for i in D.rep]
    return {
        "unique_first_share_all_entities": _r(dg.unique_first_share([D.first[i] for i in D.rep], rep_lab, D.ent_first)),
        "unique_first_share_fit_classes": _r(dg.unique_first_share(
            [D.first[i] for i in D.rep], rep_lab, {e: f for e, f in D.ent_first.items() if e in cl})),
        "n_rep": len(D.rep), "n_scored": len(P), "n_unscored": len(D.rep) - len(P), "n_classes": len(cl),
        "ceiling_true_first": _r(sum(true_f) / len(P)),
        "ceiling_native_first": _r(sum(nat_f) / len(P)),
        "ceiling_true_first_all_rows": _r(sum(true_f) / len(D.rep)),
        "native_first_correct": _r(sum(native_first[i] == D.first[i] for i in D.rep) / len(D.rep)),
        "run2_probe_acc": _r(sum(run2_f) / len(P)),
        "run2_probe_lam": D.run2[seed].lam,
        "run2_probe_minus_ceiling": _paired(D, P, run2_f, true_f),
    }, {"ceiling": true_f, "run2": run2_f}


# ---------------------------------------------------------------- D2


def d2(D, seed: int, flags1: dict) -> dict:
    from callosum.eval import e2_diag as dg
    import torch
    tr, va = D.split[seed]
    lab, P = D.t["entity"], D.pop(seed)
    N = D.feat("native")
    al = torch.tensor(D.allowed)
    arg = al[N.argmax(-1)].tolist()
    native_first = [x[0] if x else D.eos for x in D.toks]
    table = dg.mode_table(lab, D.first, tr)
    zero_f = _flags(dg.table_predict(table, arg, P), lab, P)
    real = _path(D, seed, "native", "entity", "linear", False)
    r = _score(D, real, "native", "entity", D.pop(seed, va), P, tr)
    sh = _path(D, seed, "native", "entity", "linear", True)
    s = _score(D, sh, "native", "entity", D.pop(seed, va), P, tr)
    ftr = [i for i in tr]
    fcl = {D.first[i] for i in ftr}
    fva = [i for i in va if D.first[i] in fcl]
    frep = [i for i in D.rep if D.first[i] in fcl]
    fp = _path(D, seed, "native", "firsttok", "linear", False)
    fc = _score(D, fp, "native", "firsttok", fva, frep, ftr)
    return {"native_argmax_equals_cached_greedy": _r(sum(a == b for a, b in zip(arg, native_first)) / len(arg)),
            "n_features": N.shape[1],
            "zero_param": {"acc": _r(sum(zero_f) / len(P)), "n": len(P)},
            "logistic_identity": _strip(r),
            "logistic_identity_shuffled": _strip(s),
            "first_token_control": _strip(fc),
            "logistic_minus_ceiling": _paired(D, P, r["flags"], flags1["ceiling"]),
            "logistic_minus_run2_probe": _paired(D, P, r["flags"], flags1["run2"]),
            "logistic_minus_shuffled": _paired(D, P, r["flags"], s["flags"]),
            "zero_param_minus_ceiling": _paired(D, P, zero_f, flags1["ceiling"])}


# ---------------------------------------------------------------- D3


def d3(D, seed: int, feats=("state", "native"), mlp_feats=("state",)) -> dict:
    """Suffix given the true first token t, on the rows whose entity is a fit-train class sharing t with >= 1 other
    fit-train class."""
    from callosum.eval import e2_diag as dg
    tr, va = D.split[seed]
    lab = D.t["entity"]
    groups = dg.values_by_key(lab, D.first, tr)

    def pop(idx):
        return [i for i in D.pop(seed, idx) if len(groups.get(D.first[i], ())) >= 2]
    P, Pva, Ptr = pop(D.rep), pop(va), pop(tr)
    out: dict = {"n": len(P), "n_fitval": len(Pva), "n_fittrain": len(Ptr),
                 "share_of_scored": _r(len(P) / max(1, len(D.pop(seed))))}
    for target in TARGETS:
        tl = D.t[target]
        vals = dg.values_by_key(tl, D.first, tr)

        def allowed(idx, vals=vals):
            return [vals.get(D.first[i], []) for i in idx]
        base = dg.mode_table(tl, D.first, tr)
        bf = _flags(dg.table_predict(base, D.first, P), tl, P)
        res: dict = {"baseline_acc": _r(sum(bf) / max(1, len(P)))}
        if target == "entity":
            res["chance_1_over_G"] = _r(sum(1 / len(groups[D.first[i]]) for i in P) / max(1, len(P)))
        for feat in feats:
            for kind in ("linear", "mlp") if feat in mlp_feats else ("linear",):
                name = f"{feat}-{'logistic' if kind == 'linear' else 'mlp'}"
                mode = "cond" if kind == "mlp" else "free"
                rp = _path(D, seed, feat, target, kind, False, mode)
                sp = _path(D, seed, feat, target, kind, True, mode)
                r = _score(D, rp, feat, target, Pva, P, Ptr, allowed)
                s = _score(D, sp, feat, target, Pva, P, Ptr, allowed)
                res[name] = {**_strip(r), "shuffled": _strip(s),
                             "minus_baseline": _paired(D, P, r["flags"], bf),
                             "minus_shuffled": _paired(D, P, r["flags"], s["flags"])}
        out[target] = res
    return out


# ---------------------------------------------------------------- D5 (and D6 on its m = 10 subset)


def d5(D, seed: int, feat: str = "state", with_mlp: bool = True) -> dict:
    from callosum.eval import e2_diag as dg
    tr, va = D.split[seed]
    lab = D.t["entity"]
    counts = Counter(lab[i] for i in tr)
    out: dict = {"by_m": {}, "curve_m": dg.D5_CURVE_M, "curve": {}}
    for m in dg.D5_MIN_ROWS:
        cl = {e for e, c in counts.items() if c >= m}
        tr_m, va_m, rep_m = ([i for i in idx if lab[i] in cl] for idx in (tr, va, D.rep))
        maj = dg.mode_table(lab, [0] * len(lab), tr_m)[0]
        mf = [int(lab[i] == maj) for i in rep_m]
        rp = _path(D, seed, feat, "entity", "linear", False, tr=tr_m, va=va_m, tag=f"m{m}")
        sp = _path(D, seed, feat, "entity", "linear", True, tr=tr_m, va=va_m, tag=f"m{m}")
        r = _score(D, rp, feat, "entity", va_m, rep_m, tr_m)
        s = _score(D, sp, feat, "entity", va_m, rep_m, tr_m)
        out["by_m"][str(m)] = {"n_classes": len(cl), "n_fittrain": len(tr_m), "n_fitval": len(va_m),
                               "n": len(rep_m), "majority_acc": _r(sum(mf) / max(1, len(rep_m))),
                               "logistic": _strip(r), "shuffled": _strip(s),
                               "minus_majority": _paired(D, rep_m, r["flags"], mf),
                               "minus_shuffled": _paired(D, rep_m, r["flags"], s["flags"])}
        if m == dg.D5_CURVE_M:
            m10 = (cl, tr_m, va_m, rep_m, r, mf)
    cl, tr_m, va_m, rep_m, r10, mf = m10
    for k in dg.D5_CURVE:
        if k is None:
            out["curve"]["all"] = {"acc": r10["acc"], "train_acc": r10["train_acc"], "n_fittrain": len(tr_m)}
            continue
        rng = random.Random(f"{seed}:e2-diag-curve:{k}")
        by: dict = {}
        for i in tr_m:
            by.setdefault(lab[i], []).append(i)
        sub = []
        for e in sorted(by, key=str):
            g = sorted(by[e])
            rng.shuffle(g)
            sub += g[:k]
        sub.sort()
        p = _path(D, seed, feat, "entity", "linear", False, tr=sub, va=va_m, tag=f"curve{k}")
        r = _score(D, p, feat, "entity", va_m, rep_m, sub)
        out["curve"][str(k)] = {"acc": r["acc"], "train_acc": r["train_acc"], "fitval_acc": r["fitval_acc"],
                                "param": r["param"], "n_fittrain": len(sub)}
    if with_mlp:
        mp = _path(D, seed, feat, "entity", "mlp", False, tr=tr_m, va=va_m, tag="m10")
        ms = _path(D, seed, feat, "entity", "mlp", True, tr=tr_m, va=va_m, tag="m10")
        r = _score(D, mp, feat, "entity", va_m, rep_m, tr_m)
        s = _score(D, ms, feat, "entity", va_m, rep_m, tr_m)
        out["mlp_m10"] = {**_strip(r), "shuffled": _strip(s), "minus_linear": _paired(D, rep_m, r["flags"], r10["flags"]),
                          "minus_majority": _paired(D, rep_m, r["flags"], mf),
                          "minus_shuffled": _paired(D, rep_m, r["flags"], s["flags"])}
    return out


# ---------------------------------------------------------------- D6, D7


def d6(D, seed: int, flags1: dict) -> dict:
    tr, va = D.split[seed]
    P = D.pop(seed)
    mp = _path(D, seed, "state", "entity", "mlp", False)
    ms = _path(D, seed, "state", "entity", "mlp", True)
    lp = _path(D, seed, "state", "entity", "linear", False)
    r = _score(D, mp, "state", "entity", D.pop(seed, va), P, tr)
    s = _score(D, ms, "state", "entity", D.pop(seed, va), P, tr)
    lin = _score(D, lp, "state", "entity", D.pop(seed, va), P, tr)
    return {"mlp": _strip(r), "shuffled": _strip(s), "linear_refit_run2_protocol": _strip(lin),
            "mlp_minus_linear": _paired(D, P, r["flags"], lin["flags"]),
            "mlp_minus_ceiling": _paired(D, P, r["flags"], flags1["ceiling"]),
            "mlp_minus_shuffled": _paired(D, P, r["flags"], s["flags"]),
            "linear_refit_minus_run2_probe": _paired(D, P, lin["flags"], flags1["run2"])}, \
        {"mlp": r["flags"], "linear": lin["flags"]}


def d7(D, seed: int, flags1: dict, max_iter: int) -> dict:
    from callosum.eval import e2_diag as dg
    tr, va = D.split[seed]
    P = D.pop(seed)
    p = _path(D, seed, "state", "entity", "linear", False, lams=dg.D7_LAMS, max_iter=max_iter, tag="d7")
    r = _score(D, p, "state", "entity", D.pop(seed, va), P, tr)
    sp = _path(D, seed, "state", "entity", "linear", True, lams=(r["param"],), max_iter=max_iter, tag="d7")
    s = _score(D, sp, "state", "entity", D.pop(seed, va), P, tr)
    pos = [x for x in dg.D7_LAMS if x > 0]
    return {"grid": list(dg.D7_LAMS), "max_iter": max_iter, **_strip(r), "shuffled_at_chosen_lam": _strip(s),
            "edge_unregularised": r["param"] == min(dg.D7_LAMS), "edge_lowest_positive": r["param"] == min(pos),
            "minus_run2_probe": _paired(D, P, r["flags"], flags1["run2"]),
            "minus_ceiling": _paired(D, P, r["flags"], flags1["ceiling"]),
            "minus_shuffled": _paired(D, P, r["flags"], s["flags"])}


# ---------------------------------------------------------------- summaries


def _mr(per: dict, *path) -> dict:
    from callosum.eval.e2_diag import mean_range
    xs = []
    for v in per.values():
        for k in path:
            v = v[k]
        xs.append(v)
    return mean_range(xs)


def summarise(name: str, per: dict) -> dict:
    if name == "d1":
        return {k: _mr(per, k) for k in ("unique_first_share_all_entities", "unique_first_share_fit_classes",
                                         "ceiling_true_first", "ceiling_native_first", "run2_probe_acc")}
    if name == "d2":
        return {"zero_param": _mr(per, "zero_param", "acc"), "logistic_identity": _mr(per, "logistic_identity", "acc"),
                "logistic_identity_train": _mr(per, "logistic_identity", "train_acc"),
                "logistic_identity_shuffled": _mr(per, "logistic_identity_shuffled", "acc"),
                "first_token_control": _mr(per, "first_token_control", "acc"),
                "logistic_minus_ceiling": _mr(per, "logistic_minus_ceiling", "diff")}
    if name in ("d3",) or name.startswith("mid") and name.endswith("d3"):
        out = {}
        for t in TARGETS:
            any_seed = next(iter(per.values()))[t]
            out[t] = {"baseline": _mr(per, t, "baseline_acc")}
            for ro in (k for k in any_seed if isinstance(any_seed[k], dict) and "acc" in any_seed[k]):
                out[t][ro] = {"acc": _mr(per, t, ro, "acc"), "train": _mr(per, t, ro, "train_acc"),
                              "shuffled": _mr(per, t, ro, "shuffled", "acc"),
                              "minus_baseline": _mr(per, t, ro, "minus_baseline", "diff"),
                              "minus_shuffled": _mr(per, t, ro, "minus_shuffled", "diff")}
        return out
    if name == "d5" or name.startswith("mid") and name.endswith("d5"):
        any_seed = next(iter(per.values()))
        out = {f"m{m}": {"acc": _mr(per, "by_m", m, "logistic", "acc"), "majority": _mr(per, "by_m", m, "majority_acc"),
                         "shuffled": _mr(per, "by_m", m, "shuffled", "acc"),
                         "n_classes": _mr(per, "by_m", m, "n_classes")} for m in any_seed["by_m"]}
        out["curve"] = {k: _mr(per, "curve", k, "acc") for k in any_seed["curve"]}
        if "mlp_m10" in any_seed:
            out["mlp_m10"] = _mr(per, "mlp_m10", "acc")
        return out
    if name == "d6":
        return {"mlp": _mr(per, "mlp", "acc"), "mlp_train": _mr(per, "mlp", "train_acc"),
                "linear": _mr(per, "linear_refit_run2_protocol", "acc"), "shuffled": _mr(per, "shuffled", "acc"),
                "mlp_minus_linear": _mr(per, "mlp_minus_linear", "diff")}
    if name == "d7":
        return {"acc": _mr(per, "acc"), "train": _mr(per, "train_acc"), "lam": [v["param"] for v in per.values()],
                "minus_run2_probe": _mr(per, "minus_run2_probe", "diff"),
                "edge_unregularised": [v["edge_unregularised"] for v in per.values()]}
    if name == "d4":
        any_seed = next(iter(per.values()))
        return {s: {"probe": _mr(per, s, "probe", "acc"), "baseline": _mr(per, s, "baseline_acc"),
                    "shuffled": _mr(per, s, "shuffled", "acc"), "minus_baseline": _mr(per, s, "minus_baseline", "diff")}
                for s in any_seed if s.startswith("step")}
    return {}


# ---------------------------------------------------------------- D4 (steps) and the mid layers


def d4(D, seed: int, S: dict) -> dict:
    """Identity after s teacher-forced name tokens: the probe (run 2's protocol) on the step-s state against the
    most frequent fit-train entity whose name starts with the fed prefix; rows whose name is not complete (s < L)."""
    from callosum.eval import e2_diag as dg
    tr, va = D.split[seed]
    lab = D.t["entity"]
    out: dict = {}
    for s in dg.STEPS:
        live = [i for i in range(len(lab)) if s < D.t["length"][i]]
        ls = set(live)
        trs, vas = [i for i in tr if i in ls], [i for i in va if i in ls]
        P = [i for i in D.pop(seed) if i in ls]
        name = f"step{s}"
        D.set_feat(name, S["final"][:, s])
        pre = [tuple(x[:s]) for x in D.nid]
        nxt = [tuple(x[:s + 1]) for x in D.nid]
        base = dg.mode_table(lab, pre, trs)
        bf = _flags(dg.table_predict(base, pre, P), lab, P)
        rp = _path(D, seed, name, "entity", "linear", False, tr=trs, va=vas)
        key = (seed, name, "entity", "linear", True, "free", "prefix", (), None)
        if key not in D.cache:
            X = dg.with_donors(D.feat(name), trs, dg.derange_within(nxt, trs, seed, f"step{s}"))
            D.cache[key] = dg.fit_linear(X, lab, trs, dg.RUN2_LAMS, 500)
        sp = D.cache[key]
        r = _score(D, rp, name, "entity", D.pop(seed, vas), P, trs)
        sh = _score(D, sp, name, "entity", D.pop(seed, vas), P, trs)
        tf = S["tf_argmax"][:, s].tolist()
        out[name] = {"n": len(P), "baseline_acc": _r(sum(bf) / max(1, len(P))), "probe": _strip(r),
                     "shuffled": _strip(sh), "minus_baseline": _paired(D, P, r["flags"], bf),
                     "minus_shuffled": _paired(D, P, r["flags"], sh["flags"]),
                     "teacher_forced_next_token_agree": _r(sum(tf[i] == D.nid[i][s] for i in P) / max(1, len(P)))}
    greedy = [list(D.toks[i]) == list(D.nid[i]) for i in D.rep]
    out["greedy_name_agree_rep"] = _r(sum(greedy) / len(greedy))
    return out


# ---------------------------------------------------------------- post hoc (2026-12-02, after D3; descriptive)


def posthoc(D, seed: int, rep: dict) -> dict:
    """POST HOC, descriptive (coordinator, 2026-12-02, after D3's numbers were seen): D3's conditional baselines
    keyed on (t, the A-hop relation) and on (t, both relations) as well as on t, on D3's rows. The prompt's
    relation fixes the bridge's kind, which a t-only baseline ignores. An unseen key falls back to the t-only
    baseline (its share is recorded). D3's registered results are not changed; the readouts' excess over these
    baselines is a point difference only (their per-row predictions are not stored, so no interval). The same
    for D4's prefix baseline when present."""
    from callosum.eval import e2_diag as dg
    tr, _ = D.split[seed]
    lab = D.t["entity"]
    groups = dg.values_by_key(lab, D.first, tr)
    P = [i for i in D.pop(seed) if len(groups.get(D.first[i], ())) >= 2]
    rel1 = [r["relations"][0] for r in D.rows]
    rel2 = [tuple(r["relations"]) for r in D.rows]
    out: dict = {"n": len(P), "label": "post hoc, descriptive"}
    d3s = rep.get("d3", {}).get("per_seed", {}).get(str(seed))

    def keyed(tl, key, base_key, idx, tr_idx):
        t1, t0 = dg.mode_table(tl, key, tr_idx), dg.mode_table(tl, base_key, tr_idx)
        pred, fb = [], 0
        for i in idx:
            if key[i] in t1:
                pred.append(t1[key[i]])
            else:
                fb += 1
                pred.append(t0.get(base_key[i]))
        return _r(dg.accuracy(pred, tl, idx)), _r(fb / max(1, len(idx)))
    for target in TARGETS:
        tl = D.t[target]
        k1 = list(zip(D.first, rel1))
        k2 = list(zip(D.first, rel2))
        a0 = _r(dg.accuracy(dg.table_predict(dg.mode_table(tl, D.first, tr), D.first, P), tl, P))
        a1, fb1 = keyed(tl, k1, D.first, P, tr)
        a2, fb2 = keyed(tl, k2, D.first, P, tr)
        res = {"baseline_t": a0, "baseline_t_arel": a1, "fallback_t_arel": fb1, "baseline_t_bothrel": a2,
               "fallback_t_bothrel": fb2}
        if d3s is not None:
            if abs(d3s[target]["baseline_acc"] - a0) > 1e-4:
                raise ValueError(f"seed {seed} {target}: the t baseline does not reproduce D3's")
            for ro, x in d3s[target].items():
                if isinstance(x, dict) and "acc" in x:
                    res[ro] = {"acc": x["acc"], "excess_over_t": _r(x["acc"] - a0),
                               "excess_over_t_arel": _r(x["acc"] - a1), "excess_over_t_bothrel": _r(x["acc"] - a2),
                               "shuffled": x["shuffled"]["acc"]}
        out[target] = res
    d4s = rep.get("d4", {}).get("per_seed", {}).get(str(seed))
    if d4s is not None:
        out["d4"] = {}
        for s in dg.STEPS:
            live = {i for i in range(len(lab)) if s < D.t["length"][i]}
            trs = [i for i in tr if i in live]
            Ps = [i for i in D.pop(seed) if i in live]
            pre = [tuple(x[:s]) for x in D.nid]
            k1 = list(zip(pre, rel1))
            k2 = list(zip(pre, rel2))
            a1, fb1 = keyed(lab, k1, pre, Ps, trs)
            a2, fb2 = keyed(lab, k2, pre, Ps, trs)
            x = d4s[f"step{s}"]
            out["d4"][f"step{s}"] = {"n": len(Ps), "probe": x["probe"]["acc"], "baseline_prefix": x["baseline_acc"],
                                     "baseline_prefix_arel": a1, "fallback_arel": fb1,
                                     "baseline_prefix_bothrel": a2, "fallback_bothrel": fb2,
                                     "excess_over_prefix": _r(x["probe"]["acc"] - x["baseline_acc"]),
                                     "excess_over_prefix_arel": _r(x["probe"]["acc"] - a1),
                                     "excess_over_prefix_bothrel": _r(x["probe"]["acc"] - a2)}
    return out



# ---------------------------------------------------------------- commands


def _protected(a) -> list[Path]:
    st, fits = Path(a.states), Path(a.fits)
    return [st / f"{FIT_FILE}.pt", st / f"{REP_FILE}.pt", *(fits / f"s{s}.pt" for s in (0, 1, 2)),
            fits.parent / "probe.json"]


def _write(p: Path, rep: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(rep, indent=1, default=str) + "\n")
    os.replace(tmp, p)


def run(a, mode: str) -> int:
    prot = _protected(a)
    need = prot + [Path(a.data) / f"{f}.jsonl" for f in (FIT_FILE, REP_FILE, "entities")]
    need += [Path(a.a) / "model.safetensors", Path(a.run) / "run_config.json"]
    if mode == "steps":
        need += [Path(a.diag_states) / f"{f}.pt" for f in (FIT_FILE, REP_FILE)]
    missing = [str(p) for p in need if not p.is_file()]
    if a.print:
        print(f"e2_diag {mode}: diags={a.diag if mode == 'cpu' else getattr(a, 'parts', ['posthoc'])} seeds={a.seeds} -> {a.json}"
              + (f" MISSING {missing}" if missing else ""))
        return 0
    if missing:
        print(f"e2_diag: missing {missing}", file=sys.stderr)
        return 3
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    before = {str(p): _sha(p) for p in prot}
    out_p = Path(a.json)
    rep = json.loads(out_p.read_text()) if out_p.is_file() else {}
    try:
        D = Data(a, a.seeds)
    except ValueError as e:
        print(f"e2_diag: {e}", file=sys.stderr)
        return 3
    rep.setdefault("meta", {})
    rep["meta"].update({"descriptive": True, "plan": "specs/plan/completed/plan-adw-e2-diagnostics.md",
                        "states_key": D.key, "seeds": a.seeds, "n_fit": D.n_train, "n_rep": len(D.rep),
                        "torch_threads": torch.get_num_threads(), "checksums_before": before})
    from callosum.eval import e2_diag as dg
    t0 = time.time()
    flags1 = {}
    for s in a.seeds:       # D1's flags feed the other diagnostics' paired differences (cheap; always computed)
        res, flags1[s] = d1(D, s)
        rep.setdefault("d1", {"per_seed": {}})["per_seed"][str(s)] = res
    rep["d1"]["summary"] = summarise("d1", rep["d1"]["per_seed"])
    _write(out_p, rep)
    _log(f"d1 done: {rep['d1']['summary']}")
    jobs = []
    if mode == "cpu":
        jobs = [d for d in a.diag if d != "d1"]
    elif mode == "posthoc":
        jobs = ["posthoc"]
    else:
        jobs = list(a.parts)
        S = {f: torch.load(Path(a.diag_states) / f"{f}.pt", map_location="cpu", weights_only=False)
             for f in (FIT_FILE, REP_FILE)}
        for f, x in S.items():
            if not x["check"]["ok"] or x.get("cached_key") != D.key or x.get("limit"):
                print(f"e2_diag: {f}: the step states failed their step-0 check, use another cache or are a "
                      f"smoke run: {x['check']}", file=sys.stderr)
                return 7
        if S[FIT_FILE]["ids"] + S[REP_FILE]["ids"] != D.ids:
            print("e2_diag: the step states' rows differ", file=sys.stderr)
            return 3
        Sc = {k: torch.cat([S[FIT_FILE][k], S[REP_FILE][k]]) for k in ("final", "mid", "tf_argmax", "valid")}
        for j, layer in enumerate(S[FIT_FILE]["mid_layers"]):
            D.set_feat(f"mid{layer}", Sc["mid"][:, j])
    for name in jobs:
        if name == "mid":
            for layer in dg.MID_LAYERS:
                f = f"mid{layer}"
                for sub, fn in (("d3", lambda s, f=f: d3(D, s, feats=(f,), mlp_feats=(f,))),
                                ("d5", lambda s, f=f: d5(D, s, feat=f, with_mlp=False))):
                    per = {}
                    for s in a.seeds:
                        _log(f"{f} {sub} seed {s}")
                        per[str(s)] = fn(s)
                    rep.setdefault("mid", {"note": "outside E2's spec state (owner decision 1)"})[f"{f}_{sub}"] = {
                        "per_seed": per, "summary": summarise(f"{f}_{sub}", per)}
                    _write(out_p, rep)
            continue
        if name == "posthoc":
            ph = {str(s): posthoc(D, s, rep) for s in a.seeds}
            rep["posthoc_relation_baselines"] = {
                "label": "POST HOC, descriptive (requested 2026-12-02 after D3's numbers were seen); D3's registered "
                         "result is unchanged", "per_seed": ph}
            _write(out_p, rep)
            _log("posthoc done")
            continue
        per = {}
        for s in a.seeds:
            _log(f"{name} seed {s}")
            if name == "d2":
                per[str(s)] = d2(D, s, flags1[s])
            elif name == "d3":
                per[str(s)] = d3(D, s)
            elif name == "d5":
                per[str(s)] = d5(D, s)
            elif name == "d6":
                per[str(s)] = d6(D, s, flags1[s])[0]
            elif name == "d7":
                per[str(s)] = d7(D, s, flags1[s], a.max_iter_d7)
            elif name == "d4":
                per[str(s)] = d4(D, s, Sc)
        rep[name] = {"per_seed": per, "summary": summarise(name, per)}
        if name == "d7":
            rep[name]["max_iter"] = a.max_iter_d7
        _write(out_p, rep)
        _log(f"{name} done ({(time.time() - t0) / 60:.1f} min): {json.dumps(rep[name]['summary'])}")
    after = {str(p): _sha(p) for p in prot}
    rep["meta"]["checksums_after"] = after
    rep["meta"]["run2_files_unchanged"] = before == after
    rep["meta"][f"wall_min_{mode}"] = round((time.time() - t0) / 60, 1)
    _write(out_p, rep)
    if before != after:
        print("e2_diag: run 2's files changed during the run", file=sys.stderr)
        return 8
    _log(f"e2_diag {mode} done after {(time.time() - t0) / 60:.1f} min")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev_dir = os.path.join(_scratch(), "tier2", "entity_vector")
    for name in ("cpu", "steps", "posthoc"):
        p = sub.add_parser(name)
        p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
        p.add_argument("--json", default=str(ROOT / "experiments/tier2/entity_vector/diagnostics.json"))
        p.add_argument("--states", default=os.path.join(ev_dir, "states"))
        p.add_argument("--fits", default=os.path.join(ev_dir, "fits"))
        p.add_argument("--data", default=str(ROOT / "data/tier2"))
        p.add_argument("--a", default=SPEC_A)
        p.add_argument("--run", default=RUN)
        p.add_argument("--print", action="store_true")
        if name == "cpu":
            p.add_argument("--diag", nargs="+", default=list(DIAGS), choices=DIAGS)
            p.add_argument("--max-iter-d7", type=int, default=2000)
        elif name == "steps":
            p.add_argument("--diag-states", default=os.path.join(_scratch(), "tier2", "entity_vector_diag", "states"))
            p.add_argument("--parts", nargs="+", default=["d4", "mid"], choices=["d4", "mid"],
                           help="d4: identity per step; mid: D3 / D5 on the mid-layer states (hours of CPU)")
    a = ap.parse_args(argv)
    if a.cmd == "cpu" and "d1" not in a.diag:
        a.diag = ["d1", *a.diag]
    return run(a, a.cmd)


if __name__ == "__main__":
    sys.exit(main())
