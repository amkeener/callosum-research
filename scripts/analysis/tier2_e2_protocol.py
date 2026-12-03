#!/usr/bin/env python3
"""E2 protocol fix (specs/plan/completed/plan-adw-e2-protocol-fix.md; pre-registration: experiments/tier2/README.md, "E2
protocol fix"). An identity readout that passes the first-token control, then the relation-controlled reopen test.
CPU only (CUDA_VISIBLE_DEVICES="", 4 threads, nice 15). Descriptive; the reading goes to the owner.

    python3 scripts/analysis/tier2_e2_protocol.py select [--seeds 0 1 2] [--json PATH] [--print]
    python3 scripts/analysis/tier2_e2_protocol.py report [--seeds 0 1 2] [--json PATH] [--print]
    python3 scripts/analysis/tier2_e2_protocol.py select-amended   (amendment 1; from protocol_select.json, no refit)
    python3 scripts/analysis/tier2_e2_protocol.py report --select-json \
        experiments/tier2/entity_vector/protocol_select_amended.json
    python3 scripts/analysis/tier2_e2_protocol.py dryrun [--seeds 0] [--json PATH]   (timings and a projection only)

select  fit-train / fit-val only. Every candidate (R4, R1, R2, R2-MLP, R3) over its grid, per seed: the fit-val
        identity accuracy and the first-token control (the first token the readout implies; for R2 / R2-MLP / R3
        A2's argmax first token, the first stage). A setting is eligible when its control is >= 0.95; a candidate
        is eligible when it has an eligible setting on every seed, and its fit-val score is the mean over seeds of its
        best eligible setting's identity accuracy. The primary readout: `e2_diag.choose` (ties: R4 < R1 < R2 <
        R2-MLP < R3). -> protocol_select.json (no joint_val_key number in it; commit it before `report`), and the
        selected fits under <scratch>/tier2/entity_vector_diag/protocol_fits/.
report  joint_val_key. Per candidate: identity accuracy and the control. For the primary readout and run 2's three
        registered D3 readouts (refitted, predictions stored): D3(a) (the entity inside its true first-token group)
        against the (t, A-hop relation), t-only and (t, both relations) baselines, and against the shuffled controls
        (fit-train states deranged inside (t, A-hop relation) groups, and inside t groups), paired person-clustered
        intervals. D4 steps 0 and 1 for the primary readout (groups = the fed prefix + the next token). The reading
        table. Per-row predictions -> <scratch>/tier2/entity_vector_diag/preds/. -> protocol.json.
Exit: 0 ok, 2 usage, 3 an input is missing, 4 no candidate passes the control (select / report: the reading is
written), 5 protocol_select.json is missing or not committed, 8 run 2's files changed.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tier2_e2_diag as base  # noqa: E402

CANDS = ("R4", "R1", "R2", "R2-MLP", "R3")
FREE = ("R4", "R1")            # flat readouts: identity is the unrestricted argmax
REOPEN, ABSENT = 0.05, 0.02    # the reading table's margins (fixed in the plan)
AMEND_MARGIN = 0.01            # amendment 1: the control may trail A2's own head by at most this, per seed
LIMITS: dict = {"max_iter": 500, "mlp_epochs": None}   # the registered L-BFGS cap; the dry run lowers both


class Stage:
    """Per-stage profile in the log: wall time, process CPU time (all threads) and torch's thread count."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        import torch
        self.w, self.c, self.th = time.time(), time.process_time(), torch.get_num_threads()
        return self

    def __exit__(self, *exc):
        w, c = time.time() - self.w, time.process_time() - self.c
        self.wall = w
        base._log(f"  [stage] {self.name}: wall {w:.1f} s, cpu {c:.1f} s, threads {self.th}, cpu/wall {c / max(w, 1e-9):.2f}")
        return False


def _scratch() -> Path:
    return Path(os.environ.get("CALLOSUM_SCRATCH", "./scratch")) / "tier2" / "entity_vector_diag"


class Ctx:
    def __init__(self, a):
        import torch
        from safetensors import safe_open
        self.a = a
        self.D = D = base.Data(a, a.seeds)
        with safe_open(str(Path(a.a) / "model.safetensors"), "pt") as f:
            self.E = f.get_tensor("model.embed_tokens.weight").float()
        self.enid = {lab: tuple(x) for lab, x in zip(D.t["entity"], D.nid)}
        self.that = [x[0] if x else D.eos for x in D.toks]          # A2's argmax first token (run 2's cache)
        self.rel1 = [r["relations"][0] for r in D.rows]
        self.rel2 = [tuple(r["relations"]) for r in D.rows]
        self.torch = torch

    def rkey(self, i: int, s: int) -> tuple:
        """Row i's true group key at step s: the fed prefix plus the next token (step 0: the first token)."""
        return tuple(self.D.nid[i][:s + 1])

    def ckey(self, s: int):
        from callosum.eval import e2_diag as dg

        def f(c):
            return c[1] if dg.is_other(c) else self.enid[c][:s + 1]
        return f


# ---------------------------------------------------------------- candidates


def fit_cand(C: Ctx, seed: int, cand: str, X, tr, va, s: int, k: int | None = None, grid=None) -> tuple:
    """-> (path, labels, settings): one fitted path over the candidate's grid (R3: for one k)."""
    from callosum.eval import e2_diag as dg
    D = C.D
    ent = D.t["entity"]
    keys = [C.rkey(i, s) for i in range(len(ent))]
    mi = LIMITS["max_iter"]
    cfg = None if LIMITS["mlp_epochs"] is None else dg.MLPProbeConfig(max_epochs=LIMITS["mlp_epochs"])
    if cand == "R4":
        p = dg.fit_linear(X, ent, tr, grid or dg.R4_LAMS, mi)
        return p, ent, list(p.fits)
    if cand == "R1":
        p = dg.fit_anchored(X, ent, tr, lambda c: C.E[C.enid[c][s]], grid or dg.R1_LAMS, mi)
        return p, ent, list(p.fits)
    if cand == "R2":
        p = dg.fit_conditional(X, ent, keys, C.ckey(s), tr, grid or dg.R2_LAMS, mi)
        return p, ent, list(p.fits)
    if cand == "R3":
        lab = dg.pool_labels(ent, keys, tr, k)
        p = dg.fit_conditional(X, lab, keys, C.ckey(s), tr, grid or dg.R2_LAMS, mi)
        return p, lab, list(p.fits)
    if cand == "R2-MLP":
        sets = dg.values_by_key(ent, keys, tr)
        first_stage = first_keys(C, va, s)
        p = dg.fit_mlp(X, ent, tr, va, seed, wds=grid or dg.MLP_WDS, cfg=cfg,
                       allowed_tr=[sets[keys[i]] for i in tr],
                       allowed_va=[sets.get(k_, []) for k_ in first_stage])
        return p, ent, list(p.fits)
    raise ValueError(cand)


def first_keys(C: Ctx, idx, s: int) -> list[tuple]:
    """The first stage's group key per row: A2's argmax first token at step 0; at step s >= 1 the fed prefix plus
    the next token is not predicted by a first stage, so the true key is used (D4's comparison, as D3)."""
    return [(C.that[i],) if s == 0 else C.rkey(i, s) for i in idx]


def raw_predict(C: Ctx, cand: str, path, param, X, idx, s: int, restrict: list | None) -> list:
    """Predicted labels (pooled labels possible) for the `idx` rows; `restrict`: per-row group keys or None."""
    from callosum.eval import e2_diag as dg
    allowed = None
    if restrict is not None:
        allowed = dg.group_sets(path.classes, dg.class_keys(path.classes, C.ckey(s)), restrict)
    return dg.predict(path, param, X, idx, allowed)


def identity_preds(C: Ctx, cand: str, path, param, X, idx, s: int = 0) -> tuple[list, list, list]:
    """-> (entity predictions with "other" as None, the implied first tokens, raw predictions)."""
    from callosum.eval import e2_diag as dg
    restrict = None if cand in FREE else first_keys(C, idx, s)
    raw = raw_predict(C, cand, path, param, X, idx, s, restrict)
    pred = [None if p is None or dg.is_other(p) else p for p in raw]
    if cand in FREE:
        implied = [None if p is None else C.enid[p][0] for p in pred]
    else:
        implied = [C.that[i] for i in idx]
    return pred, implied, raw


def _acc(pred, lab, idx) -> float:
    return sum(int(p == lab[i]) for p, i in zip(pred, idx)) / max(1, len(idx))


# ---------------------------------------------------------------- select


def cmd_select(a) -> int:
    from callosum.eval import e2_diag as dg
    C = Ctx(a)
    D = C.D
    ent = D.t["entity"]
    out = {"plan": "specs/plan/completed/plan-adw-e2-protocol-fix.md", "control_min": dg.CONTROL_MIN, "tie_order": dg.TIE_ORDER,
           "grids": {"R1": dg.R1_LAMS, "R2": dg.R2_LAMS, "R3_k": dg.R3_KS, "R4": dg.R4_LAMS, "R2-MLP": dg.MLP_WDS},
           "per_seed": {}, "note": "fit-train / fit-val only; no joint_val_key number"}
    fits_dir = _scratch() / "protocol_fits"
    fits_dir.mkdir(parents=True, exist_ok=True)
    best: dict[str, dict] = {c: {} for c in CANDS}
    for seed in a.seeds:
        tr, va = D.split[seed]
        Pva = D.pop(seed, va)
        per: dict = {}
        for cand in CANDS:
            for k in (dg.R3_KS if cand == "R3" else (None,)):
                t0 = time.time()
                with Stage(f"select s{seed} {cand}{'' if k is None else f' k={k}'} fit"):
                    path, lab, grid = fit_cand(C, seed, cand, D.X, tr, va, 0, k)
                for param in grid:
                    pred, implied, raw = identity_preds(C, cand, path, param, D.X, Pva)
                    ctrl = sum(int(f == D.first[i]) for f, i in zip(implied, Pva)) / max(1, len(Pva))
                    row = {"identity_fitval": round(_acc(pred, ent, Pva), 4), "control_fitval": round(ctrl, 4),
                           "eligible": ctrl >= dg.CONTROL_MIN, "n_fitval": len(Pva)}
                    if cand == "R3":
                        row["other_pred_rate_fitval"] = round(sum(dg.is_other(p) for p in raw) / max(1, len(raw)), 4)
                        row["other_member_rate_fitval"] = round(sum(dg.is_other(lab[i]) for i in Pva)
                                                                / max(1, len(Pva)), 4)
                    name = f"{cand}" + (f"/k={k}" if k else "") + f"/{param:g}"
                    per[name] = row
                    cur = best[cand].get(seed)
                    if row["eligible"] and (cur is None or row["identity_fitval"] > cur["identity_fitval"]):
                        best[cand][seed] = {"identity_fitval": row["identity_fitval"], "param": param, "k": k,
                                            "setting": name}
                        base._log(f"  s{seed} {name}: eligible, fit-val identity {row['identity_fitval']}")
                b = best[cand].get(seed)
                if b is not None and b["k"] == k and b["setting"].startswith(cand):
                    C.torch.save({"path": path, "param": b["param"], "k": k, "labels_pooled": cand == "R3"},
                                 fits_dir / f"{cand}-s{seed}.pt")
                base._log(f"s{seed} {cand}{'' if k is None else f' k={k}'}: {time.time() - t0:.0f} s")
        out["per_seed"][str(seed)] = per
    elig = {c: all(s in best[c] for s in a.seeds) for c in CANDS}
    score = {c: sum(best[c][s]["identity_fitval"] for s in a.seeds) / len(a.seeds) for c in CANDS if elig[c]}
    out["eligible"] = elig
    out["fitval_score"] = {c: round(v, 4) for c, v in score.items()}
    out["selected_setting"] = {c: {str(s): best[c].get(s) for s in a.seeds} for c in CANDS}
    out["primary"] = dg.choose(score, elig)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1, default=str) + "\n")
    base._log(f"primary readout: {out['primary']} (eligible {elig}, fit-val {out['fitval_score']})")
    return 0 if out["primary"] else 4


# ---------------------------------------------------------------- report


def _committed(p: Path) -> bool:
    r = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", str(p)], capture_output=True, text=True)
    t = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(p)], capture_output=True)
    return r.returncode == 0 and not r.stdout.strip() and t.returncode == 0


def _baseline(D, keys, tr, idx, fallback) -> list:
    from callosum.eval import e2_diag as dg
    t1, t0 = dg.mode_table(D.t["entity"], keys, tr), dg.mode_table(D.t["entity"], fallback, tr)
    return [t1.get(keys[i], t0.get(fallback[i])) for i in idx]


def d3_block(C: Ctx, seed: int, name: str, fit, s: int, X, store: dict) -> dict:
    """D3(a) at step s for one readout. `fit(Xfit) -> (path, param, cand)` refits at the selected setting on the
    given training states (the shuffles). Rows: entity a class, s < L, true group (prefix + next token) holding
    >= 2 classes."""
    from callosum.eval import e2_diag as dg
    D = C.D
    tr, _ = D.split[seed]
    ent = D.t["entity"]
    live = [i for i in range(len(ent)) if s < D.t["length"][i]]
    ls = set(live)
    trs = [i for i in tr if i in ls]
    keys = [C.rkey(i, s) for i in range(len(ent))]
    grp = dg.values_by_key(ent, keys, trs)
    P = [i for i in D.pop(seed) if i in ls and len(grp.get(keys[i], ())) >= 2]
    kt_rel = [(k_, r) for k_, r in zip(keys, C.rel1)]
    kt_both = [(k_, r) for k_, r in zip(keys, C.rel2)]

    def flags_of(pred):
        return [int(p == ent[i]) for p, i in zip(pred, P)]

    def read(path, param, cand):
        raw = raw_predict(C, cand, path, param, X, P, s, [keys[i] for i in P])
        return [None if p is None or dg.is_other(p) else p for p in raw]
    with Stage(f"{name} step{s} real"):
        path, param, cand = fit(X, trs, None)
        real = flags_of(read(path, param, cand))
    res = {"n": len(P), "acc": round(sum(real) / max(1, len(P)), 4)}
    base_flags = {"t": flags_of(_baseline(D, keys, trs, P, keys)),
                  "t_arel": flags_of(_baseline(D, kt_rel, trs, P, keys)),
                  "t_bothrel": flags_of(_baseline(D, kt_both, trs, P, keys))}
    sh_flags = {}
    for tag, gkeys in (("t_arel", kt_rel), ("t", keys)):
        Xs = dg.with_donors(X, trs, dg.derange_within(gkeys, trs, seed, f"proto:{tag}:s{s}"))
        with Stage(f"{name} step{s} shuffle {tag}"):
            sp, sparam, _ = fit(Xs, trs, param)
            sh_flags[tag] = flags_of(read(sp, sparam, cand))
    for tag, f in base_flags.items():
        res[f"baseline_{tag}"] = round(sum(f) / max(1, len(P)), 4)
        res[f"minus_baseline_{tag}"] = base._paired(D, P, real, f)
    for tag, f in sh_flags.items():
        res[f"shuffled_{tag}"] = round(sum(f) / max(1, len(P)), 4)
        res[f"minus_shuffled_{tag}"] = base._paired(D, P, real, f)
    store[f"{name}-step{s}"] = [{"id": D.ids[i], "real": a_, **{f"base_{t}": base_flags[t][k] for t in base_flags},
                                 **{f"shuf_{t}": sh_flags[t][k] for t in sh_flags}}
                                for k, (i, a_) in enumerate(zip(P, real))]
    return res


def reading(per_seed: dict, eligible: bool) -> str:
    """The pre-registered table ("E2 protocol fix", Step 3). A substantial, robust entity-specific signal: the
    primary readout passed the control; on every seed both lower interval ends (over the (t, A-hop relation)
    baseline and its shuffle) exceed +0.05; and every seed's point excess over the (t, both relations) baseline is
    >= +0.05. Otherwise E2 is recommended closed (owner decision 5, 2026-12-03)."""
    if not eligible:
        return ("no candidate passes the control: not recoverable by a control-passing readout at this sample size; "
                "recommend closing E2")
    lo = [min(v["minus_baseline_t_arel"]["ci"][0], v["minus_shuffled_t_arel"]["ci"][0]) for v in per_seed.values()]
    hi = [max(v["minus_baseline_t_arel"]["ci"][1], v["minus_shuffled_t_arel"]["ci"][1]) for v in per_seed.values()]
    both = [v["minus_baseline_t_bothrel"]["diff"] for v in per_seed.values()]
    if all(x > REOPEN for x in lo) and all(x >= REOPEN for x in both):
        return ("a substantial, robust entity-specific signal beyond the next token and the prompt's relation: "
                "recommend reopening E2's vec arms under a new pre-registration with this readout")
    if all(x < ABSENT for x in hi):
        return ("the tested readouts show no entity information beyond the next token and the relation, to this "
                "resolution (not 'absent'): recommend closing E2")
    return "inconclusive: the substantial, robust criteria are not met; recommend closing E2 (pattern reported as is)"


def selected_fit(C: Ctx, cand: str, seed: int, st: dict, fits_dir: Path) -> dict:
    """The candidate's fit at its selected setting: the one `select` saved when it holds that setting (same k, the
    lam in its grid), else a refit at that single setting (deterministic: the same fit `select` made)."""
    p = fits_dir / f"{cand}-s{seed}.pt"
    if p.is_file():
        f = C.torch.load(p, map_location="cpu", weights_only=False)
        if f.get("k") == st.get("k") and st["param"] in f["path"].fits:
            return {"path": f["path"], "param": st["param"], "k": st.get("k")}
    tr, va = C.D.split[seed]
    with Stage(f"report refit {cand} s{seed} at {st['setting']}"):
        path, _, _ = fit_cand(C, seed, cand, C.D.X, tr, va, 0, st.get("k"), (st["param"],))
    return {"path": path, "param": st["param"], "k": st.get("k")}


def cmd_select_amended(a) -> int:
    """Amendment 1 (owner, 2026-12-03, before any joint_val_key number): a setting is eligible when its fit-val
    first-token control is >= A2's own head's first-token accuracy on the same fit-val rows minus 0.01, on that
    seed. Everything else as `select`: no refit; the settings and the primary follow from protocol_select.json's
    per-setting fit-val numbers (best eligible setting per seed, the first in grid order on ties; the primary by
    `e2_diag.choose`). The original selection file is left as it is. -> protocol_select_amended.json."""
    from callosum.eval import e2_diag as dg
    orig = json.loads(Path(a.select_json).read_text())
    D = base.Data(a, a.seeds)
    that = [x[0] if x else D.eos for x in D.toks]
    head = {}
    for seed in a.seeds:
        Pva = D.pop(seed, D.split[seed][1])
        head[seed] = sum(int(that[i] == D.first[i]) for i in Pva) / max(1, len(Pva))
    best: dict[str, dict] = {c: {} for c in CANDS}
    per_out: dict = {}
    for seed in a.seeds:
        gate = head[seed] - AMEND_MARGIN
        per_out[str(seed)] = {}
        for name, row in orig["per_seed"][str(seed)].items():     # grid order, as select wrote it
            parts = name.split("/")
            cand = parts[0]
            k = int(parts[1][2:]) if cand == "R3" else None
            param = float(parts[-1])
            ok = row["control_fitval"] >= round(gate, 4) - 1e-12
            per_out[str(seed)][name] = {**row, "eligible_amended": ok}
            cur = best[cand].get(seed)
            if ok and (cur is None or row["identity_fitval"] > cur["identity_fitval"]):
                best[cand][seed] = {"identity_fitval": row["identity_fitval"], "param": param, "k": k, "setting": name}
    elig = {c: all(s in best[c] for s in a.seeds) for c in CANDS}
    score = {c: sum(best[c][s]["identity_fitval"] for s in a.seeds) / len(a.seeds) for c in CANDS if elig[c]}
    out = {"amendment": "1 (owner, 2026-12-03): first-token control >= A2's own head on the same fit-val rows - 0.01, "
                        "per seed; decided after fit-val identity numbers had been seen and before any joint_val_key "
                        "number",
           "original_select": str(a.select_json), "original_primary": orig["primary"],
           "head_first_token_fitval": {str(s): round(v, 4) for s, v in head.items()},
           "gate_per_seed": {str(s): round(v - AMEND_MARGIN, 4) for s, v in head.items()},
           "tie_order": dg.TIE_ORDER, "per_seed": per_out, "eligible": elig,
           "fitval_score": {c: round(v, 4) for c, v in score.items()},
           "selected_setting": {c: {str(s): best[c].get(s) for s in a.seeds} for c in CANDS},
           "primary": dg.choose(score, elig), "note": "fit-train / fit-val only; no joint_val_key number"}
    Path(a.json).write_text(json.dumps(out, indent=1, default=str) + "\n")
    base._log(f"amended gate {out['gate_per_seed']}; eligible {elig}; fit-val {out['fitval_score']}; "
              f"primary {out['primary']}")
    return 0 if out["primary"] else 4


def cmd_report(a) -> int:
    from callosum.eval import e2_diag as dg
    sel_p = Path(a.select_json)
    if not sel_p.is_file() or not _committed(sel_p):
        print(f"e2_protocol: {sel_p} is missing or not committed", file=sys.stderr)
        return 5
    sel = json.loads(sel_p.read_text())
    if not sel["primary"]:      # the plan: no candidate eligible -> the run stops; no joint_val_key number is read
        rep0 = {"select": str(sel_p), "primary": None, "eligible": sel["eligible"], "reading": reading({}, False)}
        Path(a.json).write_text(json.dumps(rep0, indent=1) + "\n")
        base._log(f"reading: {rep0['reading']}")
        return 4
    C = Ctx(a)
    D = C.D
    ent = D.t["entity"]
    out_p = Path(a.json)
    rep: dict = {"select": str(sel_p), "primary": sel["primary"], "per_candidate": {}, "d3": {}, "d4": {}}
    store: dict = {}
    fits_dir = _scratch() / "protocol_fits"
    for cand in CANDS:          # identity and control on joint_val_key at each candidate's selected setting
        if not sel["eligible"].get(cand):
            continue
        per = {}
        for seed in a.seeds:
            f = selected_fit(C, cand, seed, sel["selected_setting"][cand][str(seed)], fits_dir)
            P = D.pop(seed)
            pred, implied, raw = identity_preds(C, cand, f["path"], f["param"], D.X, P)
            row = {"identity": round(_acc(pred, ent, P), 4), "n": len(P),
                   "control": round(sum(int(x == D.first[i]) for x, i in zip(implied, P)) / max(1, len(P)), 4),
                   "setting": sel["selected_setting"][cand][str(seed)]["setting"]}
            if cand == "R3":
                lab = dg.pool_labels(ent, [C.rkey(i, 0) for i in range(len(ent))], D.split[seed][0], f["k"])
                row["other_pred_rate"] = round(sum(dg.is_other(p) for p in raw) / max(1, len(raw)), 4)
                row["other_member_rate"] = round(sum(dg.is_other(lab[i]) for i in P) / max(1, len(P)), 4)
            per[str(seed)] = row
            store[f"{cand}-identity-s{seed}"] = [{"id": D.ids[i], "pred": p, "label": ent[i]} for p, i in zip(pred, P)]
        rep["per_candidate"][cand] = per
        base._log(f"identity {cand}: {per}")
    readouts = []
    if sel["primary"]:
        readouts.append(("primary-" + sel["primary"], sel["primary"]))
    readouts += [("run2-state-logistic", "run2-linear"), ("run2-state-mlp", "run2-mlp"),
                 ("run2-native-logistic", "run2-native")]
    for name, kind in readouts:
        per: dict = {}
        for seed in a.seeds:
            tr, va = D.split[seed]
            X = D.feat("native") if kind == "run2-native" else D.X
            st = sel["selected_setting"].get(kind, {}).get(str(seed)) if not kind.startswith("run2") else None

            def fit(Xfit, trs, param, kind=kind, seed=seed, st=st, va=va):
                return refit(C, kind, seed, Xfit, trs, va, st, 0)
            per[str(seed)] = d3_block(C, seed, f"{name}-s{seed}", fit, 0, X, store)
            base._log(f"d3 {name} s{seed}: {json.dumps({k: v for k, v in per[str(seed)].items() if 'minus' not in k})}")
        rep["d3"][name] = {"per_seed": per}
        out_p.write_text(json.dumps(rep, indent=1, default=str) + "\n")
    if sel["primary"]:
        S = {f: C.torch.load(Path(a.diag_states) / f"{f}.pt", map_location="cpu", weights_only=False)
             for f in (base.FIT_FILE, base.REP_FILE)}
        X1 = C.torch.cat([S[base.FIT_FILE]["final"][:, 1], S[base.REP_FILE]["final"][:, 1]]).float()
        prim = sel["primary"]
        rep["d4"]["step0"] = {"same_as": "d3 primary (step 0 is D3(a) on the same state)"}
        for step, X in ((1, X1),):
            per = {}
            for seed in a.seeds:
                tr, va = D.split[seed]
                st = sel["selected_setting"][prim][str(seed)]

                def fit(Xfit, trs, param, seed=seed, st=st, va=va, step=step):
                    return refit(C, prim, seed, Xfit, trs, va, st, step, reselect=param is None, param=param)
                per[str(seed)] = d3_block(C, seed, f"d4-{prim}-s{seed}", fit, step, X, store)
            rep["d4"][f"step{step}"] = {"per_seed": per}
        rep["reading"] = reading(rep["d3"]["primary-" + prim]["per_seed"], True)
    else:
        rep["reading"] = reading({}, False)
    pdir = _scratch() / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    for k, rows in store.items():
        (pdir / f"protocol-{k}.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    out_p.write_text(json.dumps(rep, indent=1, default=str) + "\n")
    base._log(f"reading: {rep['reading']}")
    return 0 if sel["primary"] else 4


def refit(C: Ctx, kind: str, seed: int, X, trs, va, st: dict | None, s: int, reselect: bool = False,
          param=None) -> tuple:
    """A readout at its selected setting, fitted on `trs` rows of X. Run 2's registered readouts use their own
    protocol with D3's restricted fit-val selection (their shuffles re-select, as registered); `reselect` (D4 step
    1, the real fit) re-picks the setting from the candidate's grid on the fit-val rows of that step (restricted to
    the true group); `param` (D4 step 1, the shuffles) fits at the real fit's setting."""
    from callosum.eval import e2_diag as dg
    D = C.D
    ent = D.t["entity"]
    keys = [C.rkey(i, s) for i in range(len(ent))]
    grp = dg.values_by_key(ent, keys, trs)
    vas = [i for i in D.pop(seed, va) if s < D.t["length"][i] and len(grp.get(keys[i], ())) >= 2]
    if kind.startswith("run2"):
        allowed_va = [grp.get(keys[i], []) for i in vas]
        if kind == "run2-mlp":
            p = dg.fit_mlp(X, ent, trs, va, seed, allowed_va=[grp.get(keys[i], []) for i in va],
                           allowed_tr=None)
        else:
            p = dg.fit_linear(X, ent, trs, dg.RUN2_LAMS)
        param, _ = dg.select(p, X, ent, vas, allowed_va)
        return p, param, "R4"           # read as a flat readout restricted to the group
    grid = None if reselect else ((st["param"] if param is None else param),)
    path, _, settings = fit_cand(C, seed, kind, X, trs, va, s, st.get("k"), grid)
    if reselect and len(settings) > 1:
        param, _ = dg.select(path, X, ent, vas, dg.group_sets(path.classes, dg.class_keys(path.classes, C.ckey(s)),
                                                               [keys[i] for i in vas]))
    else:
        param = settings[0]
    return path, param, kind


# ---------------------------------------------------------------- dry run (timing only)

DRY_ITERS = 20         # L-BFGS iterations per timed fit (amortises the first line search)
DRY_EPOCHS = 5         # MLP epochs per timed fit
# Assumed full-run costs for the projection (stated, conservative): L-BFGS iterations per fit at the 500 cap
# (run 2's protocol stopped at 13-76 in D7; the new readouts are unmeasured, so 150 and 500 bound them), MLP epochs
# per network (D6's early stops took tens of epochs; 60 assumed).
ASSUME = {"iters_flat": 80, "iters_new": 150, "iters_worst": 500, "mlp_epochs": 60}


def cmd_dryrun(a) -> int:
    """Seed 0, one grid value per candidate (R3 at k = 5), DRY_ITERS L-BFGS iterations / DRY_EPOCHS MLP epochs, on the
    full data: seconds per iteration (or epoch) per readout, then the projected total of `select` + `report`. Only
    timings are printed; no accuracy is computed."""
    from callosum.eval import e2_diag as dg
    LIMITS.update(max_iter=DRY_ITERS, mlp_epochs=DRY_EPOCHS)
    C = Ctx(a)
    D = C.D
    seed = a.seeds[0]
    tr, va = D.split[seed]
    per_iter: dict[str, float] = {}
    for cand, grid, k in (("R4", (dg.R4_LAMS[0],), None), ("R1", (dg.R1_LAMS[0],), None),
                          ("R2", (dg.R2_LAMS[0],), None), ("R3", (dg.R2_LAMS[0],), 5),
                          ("R2-MLP", (dg.MLP_WDS[0],), None)):
        with Stage(f"dry {cand} fit") as st:
            path, _, _ = fit_cand(C, seed, cand, D.X, tr, va, 0, k, grid)
        n = DRY_EPOCHS if cand == "R2-MLP" else max(1, list(path.iters.values())[0])
        per_iter[cand] = st.wall / n
    with Stage("dry run2-native fit") as st:
        p = dg.fit_linear(D.feat("native"), D.t["entity"], tr, (dg.RUN2_LAMS[0],), DRY_ITERS)
    per_iter["run2-native"] = st.wall / max(1, list(p.iters.values())[0])
    per_iter["run2-linear"] = per_iter["R4"]
    per_iter["run2-mlp"] = per_iter["R2-MLP"]
    nS = len(a.seeds)

    def proj(iters_new: int) -> dict:
        lin = lambda c, n_fits, it: per_iter[c] * it * n_fits      # noqa: E731
        sel = nS * (lin("R4", len(dg.R4_LAMS), ASSUME["iters_flat"]) + lin("R1", len(dg.R1_LAMS), iters_new)
                    + lin("R2", len(dg.R2_LAMS), iters_new) + lin("R3", len(dg.R3_KS) * len(dg.R2_LAMS), iters_new)
                    + per_iter["R2-MLP"] * ASSUME["mlp_epochs"] * len(dg.MLP_WDS))
        prim = max(per_iter[c] for c in ("R1", "R2", "R3"))           # the costliest possible primary
        rep_ = nS * (3 * prim * iters_new                                # D3: real + 2 shuffles at one setting
                     + 3 * len(dg.RUN2_LAMS) * ASSUME["iters_flat"] * (per_iter["run2-linear"] + per_iter["run2-native"])
                     + 3 * len(dg.MLP_WDS) * ASSUME["mlp_epochs"] * per_iter["run2-mlp"]
                     + (len(dg.R2_LAMS) + 2) * prim * iters_new)         # D4 step 1: real grid + 2 shuffles
        return {"select_h": round(sel / 3600, 2), "report_h": round(rep_ / 3600, 2),
                "total_h": round((sel + rep_) / 3600, 2)}
    out = {"seconds_per_iteration_or_epoch": {k: round(v, 3) for k, v in per_iter.items()}, "assumptions": ASSUME,
           "projection_wall_h_at_4_threads": {"typical": proj(ASSUME["iters_new"]),
                                              "worst_case_500_iters": proj(ASSUME["iters_worst"])}}
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    return 0


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev_dir = Path(os.environ.get("CALLOSUM_SCRATCH", "./scratch")) / "tier2" / "entity_vector"
    sel_json = str(ROOT / "experiments/tier2/entity_vector/protocol_select.json")
    for name in ("select", "select-amended", "report", "dryrun"):
        p = sub.add_parser(name)
        p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
        p.add_argument("--states", default=str(ev_dir / "states"))
        p.add_argument("--fits", default=str(ev_dir / "fits"))
        p.add_argument("--diag-states", default=str(_scratch() / "states"))
        p.add_argument("--data", default=str(ROOT / "data/tier2"))
        p.add_argument("--a", default=base.SPEC_A)
        p.add_argument("--run", default=base.RUN)
        p.add_argument("--print", action="store_true")
        p.add_argument("--select-json", default=sel_json)
        p.add_argument("--json", default={"select": sel_json, "dryrun": "",
                                          "select-amended": sel_json.replace(".json", "_amended.json"),
                                          "report": str(ROOT / "experiments/tier2/entity_vector/protocol.json")}[name])
    a = ap.parse_args(argv)
    prot = base._protected(a)
    need = prot + [Path(a.data) / f"{f}.jsonl" for f in (base.FIT_FILE, base.REP_FILE, "entities")]
    need += [Path(a.a) / "model.safetensors", Path(a.run) / "run_config.json"]
    if a.cmd == "report":
        need += [Path(a.diag_states) / f"{f}.pt" for f in (base.FIT_FILE, base.REP_FILE)]
    missing = [str(p) for p in need if not p.is_file()]
    if a.print:
        print(f"e2_protocol {a.cmd}: seeds={a.seeds} -> {a.json}" + (f" MISSING {missing}" if missing else ""))
        return 0
    if missing:
        print(f"e2_protocol: missing {missing}", file=sys.stderr)
        return 3
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    before = {str(p): base._sha(p) for p in prot}
    t0 = time.time()
    base._log(f"e2_protocol {a.cmd}: torch threads {torch.get_num_threads()}, OMP_NUM_THREADS "
              f"{os.environ.get('OMP_NUM_THREADS')}, CUDA_VISIBLE_DEVICES {os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    rc = {"select": cmd_select, "select-amended": cmd_select_amended, "report": cmd_report,
          "dryrun": cmd_dryrun}[a.cmd](a)
    after = {str(p): base._sha(p) for p in prot}
    base._log(f"e2_protocol {a.cmd}: exit {rc} after {(time.time() - t0) / 60:.1f} min; run 2 files unchanged: "
              f"{before == after}")
    return 8 if before != after else rc


if __name__ == "__main__":
    sys.exit(main())
