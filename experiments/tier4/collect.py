#!/usr/bin/env python3
"""collect.py - pull tier 4 results from dl385 and write the tables, plots and summary the README's Results
section and the G4 reading use (plan-adw-phase4-tier4 step 15).

    python3 experiments/tier4/collect.py [--pull] [--no-plots] [--pulled DIR]

--pull rsyncs the small files of $CALLOSUM_SCRATCH/tier4/ (results.jsonl, s_of_n.json, b_of_n8.json,
compose/*.json, compose/results.jsonl, runs/*/summary.json, runs/*/metrics.jsonl) into experiments/tier4/pulled/
(gitignored; what is committed is summary.jsonl, results.md and plots/). Every section tolerates missing inputs:
it prints what exists and names what is still pending.

Sections: specialists; S(N) and routers; landmarks (2- and 3-hop) and P0; composition accuracy per N under the
oracle and every trained router with the routing / handoff error split; AURC and risk-coverage (C6-tau against
C3-soft, C3-argmax and the generalist, paired CIs); the generalists' recall check (bar = specialist - 0.02), recall
against N and against GPU-h (G); S, G, b, K per N; the pre-registered predictions scored where the inputs exist.
Mean and range over seeds at N = 8; single seeds are labelled. Exit: 0 ok, 3 nothing pulled.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments" / "tier4"
PULLED = HERE / "pulled"
PLOTS = HERE / "plots"
NS = (2, 4, 8)
DOMAINS = 8
BAR_MARGIN = 0.02
C6_SCORE = "logp_sum"
SOFT_SCORE = "final_margin"
ROUTER_SEEDS = {2: [42], 4: [42], 8: [42, 43, 44]}
GEN_SEEDS = {2: [42], 4: [42], 8: [42, 43, 44]}
E_SEEDS = {2: [42], 4: [42, 43, 44], 8: [42, 43, 44]}  # the constant-epoch series: seeds 43-44 at N = 4 and 8 (Ender 2026-11-02)

PULL_INCLUDES = ["*/", "results.jsonl", "s_of_n.json", "b_of_n8.json", "compose/*.json", "compose/wu/*.json", "compose/spec_conf/*.json", "compose_u/*.json", "compose_u/wu/*.json", "compose/tsweep/*.json", "compose/c1calib_r_*.json", "compose_u/c1calib_r_*.json", "compose_u/spec_conf/*.json", "const_epoch.json", "compose/results.jsonl",
                 "runs/*/summary.json", "runs/*/metrics.jsonl", "runs/*/selected.json"]


def pull(pulled: Path) -> int:
    pulled.mkdir(parents=True, exist_ok=True)
    inc = " ".join(f"--include='{p}'" for p in PULL_INCLUDES)
    cmd = (f". scripts/remote/lib.sh && rh_resolve dl385 && rsync -a --prune-empty-dirs {inc} --exclude='*' "
           f"\"$RH_USER@$RH_IP:$RH_SCRATCH/tier4/\" '{pulled}/'")
    r = subprocess.run(["bash", "-c", cmd], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print(f"collect: pull failed rc={r.returncode}: {r.stderr[-400:]}", file=sys.stderr)
    return r.returncode


def _json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _jsonl(p: Path) -> list[dict]:
    try:
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    except OSError:
        return []


def fmt(x, nd=3) -> str:
    if x is None:
        return "-"
    if isinstance(x, (list, tuple)) and len(x) == 2:
        return f"[{x[0]:+.3f}, {x[1]:+.3f}]"
    return f"{x:.{nd}f}"


def mean_range(xs: list[float]) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    if len(xs) == 1:
        return f"{xs[0]:.3f} (1 seed)"
    return f"{sum(xs) / len(xs):.3f} [{min(xs):.3f}, {max(xs):.3f}] ({len(xs)} seeds)"


def md_table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


class Data:
    def __init__(self, pulled: Path, cdir: str = "compose"):
        self.p = pulled
        self.cdir = cdir  # "compose" (the original specialists) or "compose_u" (retrained with 3x unknown rows)
        self.results = _jsonl(pulled / "results.jsonl")
        self.s_of_n = _json(pulled / "s_of_n.json") or {}
        self.b = _json(pulled / "b_of_n8.json")
        self.summary = {d.name: _json(d / "summary.json") for d in sorted((pulled / "runs").glob("*"))
                        if (d / "summary.json").is_file()}
        self.pending: list[str] = []

    def compose(self, name: str) -> dict | None:
        d = _json(self.p / self.cdir / f"{name}.json")
        if d is None:
            self.pending.append(f"{self.cdir}/{name}.json")
        return d

    def acc(self, cond: str, split: str, seed=None, sub: str = "final") -> float | None:
        """The latest eval row of (condition, split[, seed]) scored on the run's `sub` directory (final/ unless an
        `eval ... --subdir last` row exists; rows without a checkpoint path count as final)."""
        cond = cond if sub == "final" else f"{cond}-{sub}"  # tier1_eval --subdir last -> condition "<cond>-last"
        rows = [r for r in self.results if r["condition"] == cond and r["split"] == split
                and (seed is None or r["seed"] == seed)]
        return rows[-1]["accuracy"] if rows else None

    def spec_level(self, k: int, file: str) -> float | None:
        return self.acc(f"specialist-d{k}", f"d{k}_{file}")


# ---------------------------------------------------------------- sections

def specialists(d: Data) -> str:
    rows = []
    for suffix in ("", "u"):
        for k in range(DOMAINS):
            s = d.summary.get(f"spec-d{k}{suffix}-tier4-s0") or {}
            cond = f"specialist-d{k}{suffix}"
            if not s and suffix:
                continue
            leak = [r["accuracy"] for r in d.results if r["condition"] == cond
                    and r["split"].endswith("_id_test") and not r["split"].startswith(f"d{k}_")]
            rows.append([f"d{k}{suffix}", fmt(d.acc(cond, f"d{k}_inline_test")), fmt(d.acc(cond, f"d{k}_id_test")),
                         fmt(d.acc(cond, f"d{k}_unknown_test")), fmt(max(leak) if leak else None),
                         s.get("steps_done", "-"), fmt(s.get("gpu_hours"), 3)])
    return "### Specialists (d{k}u = retrained with 3x unknown rows)\n\n" + md_table(
        ["domain", "inline_test", "id_test", "unknown_test", "leak max", "steps", "GPU-h"], rows)


def routers(d: Data) -> str:
    rows = []
    for n in NS:
        for s in ROUTER_SEEDS[n]:
            run = f"router-n{n}-tier4-s{s}"
            sm = d.summary.get(run)
            if not sm:
                d.pending.append(run)
                continue
            rows.append([n, s, "fp32" if not sm.get("fp16", True) else "-", sm["steps_done"], sm["stop_reason"],
                         sm["nonfinite"], fmt(sm["gpu_hours"]), fmt(d.acc(f"router-n{n}", f"n{n}_router_test", s))])
    s_of_n = d.s_of_n.get("s_of_n", {})
    lines = ["### Routers and S(N)", "", md_table(["N", "seed", "prec", "steps", "stop", "nonfinite", "GPU-h",
                                                   "router_test top-1 (all rows)"], rows), "",
             "S(N) = specialists d0..d(N-1) + router(N) s42: " + ", ".join(
                 f"S({n}) = {s_of_n.get(str(n), '-')}" for n in NS) + " GPU-h"]
    return "\n".join(lines)


def landmarks(d: Data) -> str:
    rows = []
    for n in NS:
        l2, l3 = d.compose(f"landmarks_n{n}"), d.compose(f"landmarks3_n{n}")

        def a(arm, f, src):
            if not src:
                return None
            v = src.get(f"{arm}|n{n}_{f}")
            return v["accuracy"] if v else None

        gate = (l2 or {}).get("gate", {})
        rows.append([n, f"{fmt(a('c6o', 'joint_test2', l2))} / {fmt(a('c6o', 'joint_test3', l3 or l2))}",
                     f"{fmt(a('c2', 'joint_test2', l2))} / {fmt(a('c2', 'joint_test3', l2))}",
                     f"{fmt(a('shuf', 'joint_test2', l2))} / {fmt(a('shuf', 'joint_test3', l3))}",
                     f"{fmt(a('c6', 'joint_test2', l2))} / {fmt(a('c6', 'joint_test3', l3))}",
                     f"{fmt(a('c3argmax', 'joint_test2', l2))} / {fmt(a('c3argmax', 'joint_test3', l3))}",
                     (l3 or {}).get("agreement_c3argmax_c6", (l2 or {}).get("agreement_c3argmax_c6", "-")),
                     "ok" if gate.get("ok") else str(gate.get("ok", "-"))])
    return "### Landmarks (oracle routing; test2 / test3) and P0\n\n" + md_table(
        ["N", "c6o", "C2", "shuffled", "C6", "C3-argmax", "C6 = C3-argmax", "P0"], rows)


def composition(d: Data) -> str:
    out = ["### Composition accuracy (joint_test2 / joint_test3 / confab)"]
    for n in NS:
        t = d.compose(f"T_n{n}")
        temp = t["T"] if t else None
        rows = []
        o = d.compose(f"oracle_n{n}")
        shuf = d.compose(f"shuf_n{n}")

        def accs(src, tag):
            if not src:
                return ["-"] * 3
            return [fmt((src["runs"].get(f"{tag}|n{n}_{f}") or {}).get("accuracy"))
                    for f in ("joint_test2", "joint_test3", "confab")]

        rows.append(["oracle", "C6 (= C6-tau's answers)", *accs(o, f"c6-oracle-n{n}"), "-", "-"])
        rows.append(["oracle", "C3-argmax", *accs(o, f"c3argmax-oracle-n{n}"), "-", "-"])
        rows.append(["oracle", f"C3-soft T={temp}", *accs(o, f"c3soft-t{temp:g}-oracle-n{n}" if temp else "x"),
                     "-", "-"])
        rows.append(["oracle", "shuffled writer (C6)", *accs(shuf, f"shuf-oracle-n{n}"), "-", "-"])
        if temp:
            rows.append(["oracle", "shuffled writer (C3-soft)", *accs(shuf, f"c3soft-t{temp:g}-shuf-oracle-n{n}"),
                         "-", "-"])
        for s in ROUTER_SEEDS[n]:
            rt = f"router-n{n}-tier4-s{s}"
            r = d.compose(rt)
            if not r:
                continue
            for arm, label in ((f"c6-{rt}-n{n}", "C6"), (f"c3soft-t{temp:g}-{rt}-n{n}" if temp else "x",
                                                       f"C3-soft T={temp}")):
                es = (r.get("error_split") or {}).get(f"{arm}|n{n}_joint_test2") or {}
                route = (r["runs"].get(f"{arm}|n{n}_joint_test2") or {}).get("route", {})
                rows.append([f"router s{s}", label, *accs(r, arm),
                             " / ".join(f"{h}:{v['top1']:.3f}" for h, v in route.items()) or "-",
                             f"handoff {fmt(es.get('handoff_error'))}, routing {fmt(es.get('routing_error'))}, "
                             f"share {fmt(es.get('routing_share_of_errors'))}" if es else "-"])
        out += ["", f"N = {n}" + (f" (C3-soft T = {temp}, by conf_val AURC)" if temp else ""), "",
                md_table(["routing", "arm", "test2", "test3", "confab", "router top-1 per hop (test2)",
                          "error split (test2)"], rows)]
    return "\n".join(out)


def _ci(rep: dict, a: str, b: str):
    return (rep.get("aurc_ci") or {}).get(f"{a} - {b}")


def aurc(d: Data) -> str:
    out = ["### AURC (lower is better) on confab, oracle routing: C6-tau against the composed arms and the generalist"]
    for n in NS:
        rc = d.compose(f"rc_oracle_n{n}")
        rows = []
        f = f"n{n}_confab"
        if rc and f in rc:
            rep = rc[f]
            cv = rep["curves"]
            for name, label in ((f"c6/{C6_SCORE}", "C6-tau (c6 / logp_sum)"),
                                (f"c6/{rep['best_score'].get('c6')}", "C6 best score"),
                                (f"c3soft/{SOFT_SCORE}", "C3-soft / final_margin"),
                                (f"c3soft/{rep['best_score'].get('c3soft')}", "C3-soft best score"),
                                (f"c3argmax/{rep['best_score'].get('c3argmax')}", "C3-argmax best score")):
                if name in cv:
                    rows.append([label, fmt(cv[name]["aurc"], 4), fmt(rep["aurc_ci"].get(name)),
                                 fmt(_ci(rep, name, f"c6/{C6_SCORE}")), fmt(rep["accuracy"].get(name.split("/")[0]))])
        gen = []
        for s in GEN_SEEDS[n]:
            c = d.compose(f"c1calib_n{n}_s{s}")
            if c and f in c["files"]:
                rep = c["files"][f]
                best = rep["best_generalist_score"]
                gen.append((s, rep["curves"][f"C1-CoT/{best}"]["aurc"], rep["curves"]["C1-CoT/final_logp_sum"]["aurc"],
                            _ci(rep, f"C1-CoT/{best}", f"c6/{C6_SCORE}"),
                            _ci(rep, "C1-CoT/final_logp_sum", f"c6/{C6_SCORE}"), rep["generalist_accuracy"], best))
        for s, ab, af, cib, cif, acc, best in gen:
            rows.append([f"C1-CoT 1.7B s{s} best ({best})", fmt(ab, 4), "-", fmt(cib), fmt(acc)])
            rows.append([f"C1-CoT 1.7B s{s} final_logp_sum", fmt(af, 4), "-", fmt(cif), fmt(acc)])
        egen = []
        for s in E_SEEDS[n]:
            ce = _json(d.p / d.cdir / f"c1calib_e_n{n}_s{s}.json")
            if ce and f in ce["files"]:
                rep = ce["files"][f]
                best = rep["best_generalist_score"]
                egen.append((s, rep["curves"][f"C1-CoT/{best}"]["aurc"], _ci(rep, f"C1-CoT/{best}", f"c6/{C6_SCORE}"),
                             rep["generalist_accuracy"], best))
                rows.append([f"C1-CoT 1.7B constant-epoch s{s} best ({best})", fmt(rep["curves"][f"C1-CoT/{best}"]["aurc"], 4),
                             "-", fmt(_ci(rep, f"C1-CoT/{best}", f"c6/{C6_SCORE}")), fmt(rep["generalist_accuracy"])])
                rows.append([f"C1-CoT 1.7B constant-epoch s{s} final_logp_sum", fmt(rep["curves"]["C1-CoT/final_logp_sum"]["aurc"], 4),
                             "-", fmt(_ci(rep, "C1-CoT/final_logp_sum", f"c6/{C6_SCORE}")), fmt(rep["generalist_accuracy"])])
        if len(egen) > 1:
            rows.append(["C1-CoT 1.7B constant-epoch best, mean over seeds", mean_range([g[1] for g in egen]), "-",
                         f"{sum(1 for g in egen if g[2] and g[2][0] > 0)} of {len(egen)} seeds off zero (C6-tau better)",
                         mean_range([g[3] for g in egen])])
        wu = _json(d.p / d.cdir / "wu" / f"rc_oracle_wu_n{n}.json")
        if wu and f in wu:
            rep = wu[f]
            for name, label in ((f"c6/{C6_SCORE}", "post hoc: C6-tau with a writer that may say unknown"),
                                (f"c6/{rep['best_score'].get('c6')}", "post hoc: same, best score")):
                if name in rep["curves"]:
                    rows.append([label, fmt(rep["curves"][name]["aurc"], 4), fmt(rep["aurc_ci"].get(name)), "-",
                                 fmt(rep["accuracy"].get("c6"))])
        if len(gen) > 1:
            rows.append(["C1-CoT 1.7B best, mean over seeds", mean_range([g[1] for g in gen]), "-",
                         "gap mean " + fmt(sum((g[3][0] + g[3][1]) / 2 for g in gen if g[3]) / max(1, len(gen)), 4),
                         mean_range([g[5] for g in gen])])
        out += ["", f"N = {n}", "", md_table(["curve", "AURC", "95 % CI", "paired diff vs C6-tau", "accuracy"], rows)
                if rows else f"N = {n}: pending"]
    return "\n".join(out)


def two_by_two(d: Data) -> str:
    """Ender 2026-11-02 (2): channel {text, soft} x gate {writer confidence, final reader margin} + combined gates, AURC
    on confab under the oracle at every N, with paired CIs against C6-tau (text / writer)."""
    out = ["### The 2x2 on confab (oracle routing): channel x gating signal, AURC (lower is better)"]
    for n in NS:
        rc = d.compose(f"rc_oracle_n{n}")
        f = f"n{n}_confab"
        if not rc or f not in rc:
            out.append(f"N = {n}: pending")
            continue
        rep = rc[f]
        cv, ci = rep["curves"], rep.get("aurc_ci", {})
        rows = []
        for arm, label in (("c6", "text (C6)"), ("c3soft", f"soft (C3-soft, T = {rep.get('T')})")):
            for s, gate in (("logp_sum", "writer confidence (logp_sum)"), ("final_margin", "final reader margin"),
                            ("final_logp", "final reader answer log-prob"), ("combo_logp", "combined: writer + reader log-prob"),
                            ("combo_rank", "combined: mean rank of writer logp_sum and reader margin")):
                k = f"{arm}/{s}"
                if k in cv:
                    rows.append([label, gate, fmt(cv[k]["aurc"], 4), fmt(ci.get(k)), fmt(ci.get(f"{k} - c6/{C6_SCORE}")),
                                 fmt(cv[k]["sel_acc"].get("0.8")), fmt(rep["accuracy"].get(arm))])
        out += ["", f"N = {n}", "", md_table(["channel", "gate", "AURC", "95 % CI", "paired diff vs C6-tau",
                                             "sel. acc. at 80 % coverage", "accuracy"], rows)]
    return "\n".join(out)


def recall(d: Data, plots: bool) -> tuple[str, dict]:
    """The generalists' recall check at the selected checkpoint, recall against N, and G from the eval curves."""
    bars = {f: {k: (d.spec_level(k, f) or 0) - BAR_MARGIN for k in range(DOMAINS)} for f in ("id_test", "inline_test")}
    rows, curves, g_of = [], {}, {}
    for cond, ns in (("c1cot17", NS), ("c1cot17r", NS), ("c1cot17e", NS), ("c1cot17ee", (2,)), ("c1cot4b", (8,))):
        for n in ns:
            for s in (GEN_SEEDS[n] if cond in ("c1cot17", "c1cot17r") else E_SEEDS[n] if cond == "c1cot17e" else [42]):
                run = f"{cond}-n{n}-tier4-s{s}"
                sm = d.summary.get(run)
                if not sm:
                    d.pending.append(run)
                    continue
                ids = [d.acc(f"{cond}-n{n}", f"d{k}_id_test", s) for k in range(n)]
                inl = [d.acc(f"{cond}-n{n}", f"d{k}_inline_test", s) for k in range(n)]
                fail = [f"d{k}" for k in range(n) if (ids[k] or 0) < bars["id_test"][k] or (inl[k] or 0) < bars["inline_test"][k]]
                # recall curve from metrics.jsonl: gpu-h per step from the summary
                mets = _jsonl(d.p / "runs" / run / "metrics.jsonl")
                hps = sm["gpu_hours"] / max(1, sm["steps_done"])
                curve = []
                for m in mets:
                    if "eval" in m:
                        e = m["eval"]
                        idv = [e.get(f"d{k}_id_test") for k in range(n)]
                        inv = [e.get(f"d{k}_inline_test") for k in range(n)]
                        if all(v is not None for v in idv):
                            ok = all(idv[k] >= bars["id_test"][k] and (inv[k] or 0) >= bars["inline_test"][k]
                                     for k in range(n))
                            curve.append((m["step"], m["step"] * hps, sum(idv) / n, min(idv),
                                          sum(v or 0 for v in inv) / n, ok))
                curves[run] = curve
                reached = [c for c in curve if c[5]]
                g = reached[0][1] if reached else None
                g_of[run] = g
                at = sm.get("at_gpu_hours")
                sel = ("gate " + ("ok" if sm.get("selected_gate_ok") else "miss")) if sm.get("selected_gate_ok") is not None else "joint_val"
                rows.append([cond, n, s, fmt(sm["gpu_hours"]), f"{sm['steps_done']} ({sel})", sm["stop_reason"],
                             fmt(d.acc(f"{cond}-n{n}", f"n{n}_joint_val", s)),
                             f"{fmt(min(x for x in ids if x is not None) if any(ids) else None)}-"
                             f"{fmt(max(x for x in ids if x is not None) if any(ids) else None)}",
                             f"{fmt(min(x for x in inl if x is not None) if any(inl) else None)}-"
                             f"{fmt(max(x for x in inl if x is not None) if any(inl) else None)}",
                             "pass" if not fail else "FAIL " + ",".join(fail),
                             fmt(g) if g else f"> {sm['gpu_hours']:.2f}",
                             (lambda v: f"{fmt(min(v))}-{fmt(max(v))}" if v else "-")(
                                 [x for x in (d.acc(f"{cond}-n{n}", f"d{k}_id_test", s, "last") for k in range(n)) if x is not None]),
                             (f"gpuh-{at['hours']:g}: id mean {sum(at['eval'].get(f'd{k}_id_test', 0) for k in range(n)) / n:.3f}"
                              if at and at.get("eval") else "-")])
    text = "### Generalist recall check (bar = specialist - 0.02 on id_test and inline_test, per domain)\n\n" + md_table(
        ["model", "N", "seed", "GPU-h", "steps", "stop", "joint_val", "id_test range", "inline range", "recall",
         "G (GPU-h to bar)", "last/ id_test range", "matched-budget ckpt"], rows)
    if plots and curves:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            PLOTS.mkdir(parents=True, exist_ok=True)
            fig, ax = plt.subplots(figsize=(6, 4))
            for run, curve in curves.items():
                if curve:
                    ax.plot([c[1] for c in curve], [c[2] for c in curve], marker="o", ms=3, label=f"{run} id mean")
            ax.axhline(sum(bars["id_test"].values()) / DOMAINS, ls="--", c="k", lw=0.8, label="bar (mean)")
            ax.set_xlabel("GPU-h"), ax.set_ylabel("id_test recall (mean over domains)"), ax.set_ylim(0, 1)
            ax.legend(fontsize=6), fig.tight_layout(), fig.savefig(PLOTS / "recall_vs_gpuh.png", dpi=130)
            fig, ax = plt.subplots(figsize=(5, 4))
            for cond in ("c1cot17", "c1cot4b"):
                xs, ys, lo = [], [], []
                for n in NS:
                    v = [d.acc(f"{cond}-n{n}", f"d{k}_id_test", s) for s in GEN_SEEDS[n] for k in range(n)]
                    v = [x for x in v if x is not None]
                    if v:
                        xs.append(n), ys.append(sum(v) / len(v)), lo.append(min(v))
                if xs:
                    ax.plot(xs, ys, marker="o", label=f"{cond} id_test mean"), ax.plot(xs, lo, ls=":", label=f"{cond} min")
            ax.axhline(sum(bars["id_test"].values()) / DOMAINS, ls="--", c="k", lw=0.8, label="specialists - 0.02")
            ax.set_xlabel("N"), ax.set_xticks(NS), ax.set_ylim(0, 1), ax.legend(fontsize=7), fig.tight_layout()
            fig.savefig(PLOTS / "recall_vs_n.png", dpi=130)
            text += f"\n\nPlots: `{PLOTS.relative_to(ROOT)}/recall_vs_n.png`, `recall_vs_gpuh.png`."
        except Exception as e:  # noqa: BLE001
            text += f"\n\n(plots skipped: {e})"
    return text, g_of


def breakeven(d: Data, g_of: dict) -> str:
    s_of_n = d.s_of_n.get("s_of_n", {})
    b = (d.b or {}).get("b")
    rows = []
    for n in NS:
        S = s_of_n.get(str(n))
        for cond in ("c1cot17", "c1cot17r", "c1cot17e", "c1cot17ee", "c1cot4b"):
            runs = [r for r in g_of if r.startswith(f"{cond}-n{n}-")]
            if not runs:
                continue
            gs = [g_of[r] for r in runs]
            K = Kp = None
            if all(g is None for g in gs):  # G is a lower bound (the bar was not reached): K and K' are upper bounds
                budget = max(d.summary[r]["gpu_hours"] for r in runs)
                G, note = None, f"> {budget:.2f} (bar not reached)"
                if b is not None and S is not None and budget > b:
                    K, Kp = f"< {S / (budget - b):.2f}", f"< {(S - budget) / (budget - b):.2f}"
            else:
                G = sum(g for g in gs if g) / len([g for g in gs if g])
                note = fmt(G)
                if b is not None and S is not None and G > b:
                    K, Kp = fmt(S / (G - b), 2), fmt((S - G) / (G - b), 2)
                elif b is not None and G <= b:
                    note += "; G <= b: K undefined (modular never pays off)"
            rows.append([n, cond, fmt(S), note, fmt(b), K or "-", Kp or "-"])
    return "### Break-even K = S / (G - b), K' = (S - G) / (G - b)\n\n" + md_table(
        ["N", "generalist", "S", "G", "b", "K", "K'"], rows) + (
        "" if b is not None else "\n\nb pending (stage upgrade4).")


def spec_conf(d: Data) -> str:
    rep = _json(d.p / d.cdir / "spec_conf" / "report.json")
    if not rep:
        d.pending.append(f"{d.cdir}/spec_conf/report.json")
        return "### Specialists' confidence, known against unknown subjects (AUC; bar 0.85)\n\npending"
    rows = []
    per = rep.get("specialists") or rep.get("per_specialist") or {}
    for k, v in (per.items() if isinstance(per, dict) else enumerate(per)):
        if isinstance(v, dict):
            aucs = v.get("auc") or {}
            best = v.get("best_score") or (max(aucs, key=aucs.get) if aucs else "-")
            rows.append([k, fmt(v.get("accuracy_id", v.get("accuracy"))), fmt(v.get("unknown_says_unknown", v.get("unknown_frac"))),
                         best, fmt(v.get("best_auc", aucs.get(best) if isinstance(best, str) else None)),
                         fmt(aucs.get("logp_sum")), "pass" if v.get("passes", v.get("pass")) else "FLAGGED"])
    text = "### Specialists' confidence, known against unknown subjects (AUC; bar 0.85 on the best score)\n\n"
    text += md_table(["specialist", "id_test acc", "says unknown", "best score", "AUC best", "AUC logp_sum", "verdict"], rows) if rows else json.dumps(rep)[:800]
    if "pooled_auc" in rep:
        text += f"\n\npooled AUC: {rep['pooled_auc']}; verdict: {rep.get('verdict')}"
    return text


def const_epoch(d: Data) -> str:
    ce = _json(d.p / "const_epoch.json")
    if not ce:
        d.pending.append("const_epoch.json (c1cot17e-n2 not landed)")
        return "### Constant-epoch series (Ender 2026-11-01)\n\npending: N = 2 to the bar, then E epochs at N = 4 and 8"
    n2 = ce["n2"]
    return (f"### Constant-epoch series (Ender 2026-11-01)\n\nN = 2 trained to the recall bar: stop {n2['stop_reason']}, "
            f"{n2['steps_done']} steps, {n2['gpu_hours']} GPU-h = G(2); E = {ce['E']} epochs over its rows, applied at N = 4 and 8 "
            f"with the joint chains capped at 1,540. The rows are in the recall table (c1cot17e) and the AURC tables.")


def upgrade(d: Data) -> str:
    """Step 14: the D0 v2 update event. Accuracy on chains through changed / unchanged D0 facts before the update
    (v1 specialists on v2 answers), after it (spec-d0v2, oracle) and with the refitted router; b = its cost."""
    rows = []
    for name, label in (("upgrade_pre_n8", "before update (v1 specialists, oracle)"),
                        ("upgrade_n8", "after update (spec-d0v2, oracle)"),
                        ("upgrade_router-n8v2-tier4-s42", "after update, refitted router")):
        rep = d.compose(name)
        if not rep:
            continue
        for key, s in sorted(rep["runs"].items()):
            tag, f = key.split("|", 1)
            rows.append([label, tag.split("-")[0] + (f" T={tag.split('-t')[1].split('-')[0]}" if "-t" in tag else ""),
                         f.replace("n8v2_joint_test2_", ""), fmt(s["accuracy"]), s["n"],
                         " / ".join(f"{h}:{v['top1']:.3f}" for h, v in (s.get("route") or {}).items()) or "-"])
    for run, label in (("spec-d0v2-tier4-s0", "spec-d0v2 one-hop"), ("spec-d0-tier4-s0", "spec-d0 (v1) one-hop")):
        for f in ("d0v2_changed_test", "d0v2_unchanged_test"):
            cond = "specialist-d0v2" if "v2" in run else "specialist-d0"
            a = d.acc(cond, f)
            if a is not None:
                rows.append([label, "-", f.replace("d0v2_", "").replace("_test", ""), fmt(a), "-", "-"])
    text = "### Domain update event (D0 v2: 10 % of D0's facts changed; step 14)\n\n" + (
        md_table(["system", "arm", "rows", "accuracy", "n", "router top-1"], rows) if rows else "pending")
    if d.b:
        text += (f"\n\nb = {d.b['b']:.3f} GPU-h (specialist retrain {d.b['parts'].get('specialist')}, router refit "
                 f"{d.b['parts'].get('router_refit')})")
    return text


def predictions(d: Data) -> str:
    """Score what can be scored automatically; the README's reading does the rest."""
    lines = ["### Pre-registered predictions, scored where inputs exist"]
    for n in NS:
        l2 = d.compose(f"landmarks_n{n}") or {}
        g = l2.get("gate", {})
        lines.append(f"- (P0) N = {n}: " + ("holds" if g.get("ok") else f"pending/failed {g}"))
    for n in NS:
        rc = d.compose(f"rc_oracle_n{n}")
        f = f"n{n}_confab"
        if rc and f in rc:
            rep = rc[f]
            soft = _ci(rep, f"c3soft/{SOFT_SCORE}", f"c6/{C6_SCORE}")
            lines.append(f"- (Q8) N = {n}: C3-soft/final_margin - C6-tau AURC = {fmt(soft)} "
                         + ("(C6-tau better, off zero)" if soft and soft[0] > 0 else
                            "(not off zero)" if soft and soft[0] <= 0 <= soft[1] else "(C3-soft better)" if soft else ""))
    gaps = {}
    for n in NS:
        for s in GEN_SEEDS[n]:
            c = d.compose(f"c1calib_n{n}_s{s}")
            f = f"n{n}_confab"
            if c and f in c["files"]:
                rep = c["files"][f]
                ci = _ci(rep, f"C1-CoT/{rep['best_generalist_score']}", f"c6/{C6_SCORE}")
                gaps.setdefault(n, []).append((s, ci))
                lines.append(f"- (Q1/Q2 input) N = {n} s{s}: C1-CoT best - C6-tau AURC = {fmt(ci)} "
                             + ("off zero, C6-tau better" if ci and ci[0] > 0 else "includes zero or C1 better")
                             + " (descriptive: the 1.7B failed the recall check)")
    if 8 in gaps:
        off = sum(1 for _, ci in gaps[8] if ci and ci[0] > 0)
        lines.append(f"- Null rule at N = 8: {off} of {len(gaps[8])} seeds have the gap's CI off zero"
                     + (" -> quality advantage scales (if 3 of 3)" if off == len(gaps[8]) == 3 else
                        " -> does not scale (null rule fires)" if len(gaps[8]) - off >= 2 else " (pending seeds)"))
    return "\n".join(lines)


def summary_rows(d: Data) -> list[dict]:
    """One row per condition x split with mean and range over seeds (results.jsonl)."""
    by = defaultdict(dict)
    for r in d.results:
        by[(r["condition"], r["split"])][r["seed"]] = r["accuracy"]
    out = []
    for (cond, split), seeds in sorted(by.items()):
        v = list(seeds.values())
        out.append({"condition": cond, "split": split, "n_seeds": len(v), "seeds": sorted(seeds),
                    "mean": round(sum(v) / len(v), 4), "min": min(v), "max": max(v)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--pulled", default=str(PULLED))
    a = ap.parse_args(argv)
    pulled = Path(a.pulled)
    if a.pull:
        pull(pulled)
    if not (pulled / "results.jsonl").is_file():
        print(f"collect: nothing at {pulled} (use --pull)", file=sys.stderr)
        return 3
    d = Data(pulled)
    rec, g_of = recall(d, not a.no_plots)
    parts = [specialists(d), routers(d), landmarks(d), composition(d), aurc(d), two_by_two(d), rec, const_epoch(d),
             spec_conf(d), upgrade(d), breakeven(d, g_of), predictions(d)]
    if (pulled / "compose_u").is_dir():
        du = Data(pulled, "compose_u")
        parts += ["## Retrained specialists (3x unknown rows; tier4/compose_u)", landmarks(du), composition(du),
                  aurc(du), two_by_two(du), spec_conf(du), predictions(du)]
        d.pending += du.pending
    pend = sorted(set(d.pending))
    text = "\n\n".join(parts) + ("\n\nPending inputs: " + ", ".join(pend) if pend else "\n\nAll inputs present.")
    (HERE / "results.md").write_text("# Tier 4 results (generated by collect.py)\n\n" + text + "\n")
    (HERE / "summary.jsonl").write_text("".join(json.dumps(r) + "\n" for r in summary_rows(d)))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
