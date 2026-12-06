#!/usr/bin/env python3
"""The central comparison (revision after audit 3, PI items 1-2, audit A-1): soft vs text under matched score
definitions, per evaluation population, from the exported per-item rows alone.

For every cell (channel x gating score) and population (mixed / known / unknown) it reports accuracy, AURC
(selective risk integrated over coverage), AUROC of the score for correctness (pairwise, half credit for ties) and
the errors among accepted answers at 80% coverage. Rows are sorted by descending score within an arm and population,
ties broken by item id (the production `rc.curve` stable sort over id-sorted rows); the script records whether a tie
straddles the 80% cutoff. Two policies are kept apart: the **mixed cutoff** (one threshold on the mixed population,
the single deployable policy; its accepted answers are also split by stratum) and the **population-specific
cutoffs** (each stratum thresholded on its own; a diagnostic that needs the stratum label).

Experiments: tier 4 confabulation split, oracle routing, both specialist sets, N = 2 / 4 / 8 (arms c3soft, c6);
tier 2 confab_fresh at the registered T = 0.5 and the exploratory T = 1.5; the 7B real-question test (P1, three
data seeds) under both registered scorings (S-paper, the primary unknown-aware one, and S-gold), with the curves and
rescoring of `scripts/analysis/verify_per_item.py` so that every definition matches the committed summaries.

Every number is descriptive, post hoc and conditional on the evaluated checkpoints: no new interval or p-value.
Existing registered / post hoc intervals are cited by artifact path. Self-check: each recomputed AURC and selective
accuracy at 80% coverage must equal the committed 4-dp summary (exit 3 otherwise). The PI's and audit 3's quoted
values are compared and the result recorded (`pi_audit_check`).

CPU only, standard library (no third-party package needed; numpy is not used):
    CUDA_VISIBLE_DEVICES= nice -n 15 python3 scripts/analysis/revision_2026_12_05b/central_comparison.py
Writes experiments/revision_2026_12_05b/central_comparison.json and central_comparison.out.txt (byte-stable).
Exit: 0 ok, 3 a recomputed value disagrees with a committed summary.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PER_ITEM = ROOT / "experiments/per_item"
OUT = ROOT / "experiments/revision_2026_12_05b"
COV = 0.8
POPS = ("mixed", "known", "unknown")


def _verifier():
    if "verify_per_item" in sys.modules:
        return sys.modules["verify_per_item"]
    spec = importlib.util.spec_from_file_location("verify_per_item", ROOT / "scripts/analysis/verify_per_item.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_per_item"] = mod
    spec.loader.exec_module(mod)
    return mod


v = _verifier()


def jnum(x):
    """JSON-safe float: the infinities as the export writes them."""
    if isinstance(x, float) and x in (float("inf"), float("-inf")):
        return "inf" if x > 0 else "-inf"
    return x


def auroc(score: list[float], correct: list[float]) -> float | None:
    """P(score of a correct row > score of a wrong row), ties counted 1/2 (audit 3 check_rank.py)."""
    pairs = sorted(zip(score, correct), key=lambda p: p[0])
    lower_wrong = conc = 0.0
    for _, grp in groupby(pairs, key=lambda p: p[0]):
        cnt = Counter(int(p[1]) for p in grp)
        conc += cnt[1] * (lower_wrong + cnt[0] / 2)
        lower_wrong += cnt[0]
    good = sum(int(c) for c in correct)
    bad = len(correct) - good
    return conc / (good * bad) if good and bad else None


def at_cov(score: list[float], correct: list[float], strata: list[str] | None) -> dict:
    """Errors among the first ceil(0.8 n) rows by descending score (stable over id order = ties by id)."""
    n = len(score)
    k = -(-4 * n // 5)
    order = sorted(range(n), key=lambda i: -score[i])
    acc = order[:k]
    err = sum(1 for i in acc if not correct[i])
    cut = score[order[k - 1]]
    tie = k < n and score[order[k]] == cut
    out = {"accepted": k, "of": n, "errors": err, "risk": err / k, "cutoff_score": jnum(cut),
           "tie_at_cutoff": tie, "rows_with_cutoff_score": sum(1 for s in score if s == cut)}
    sel = v.rc.at_cov(score, correct, COV)
    if abs(sel - (k - err) / k) > 1e-12:
        raise SystemExit(f"at_cov disagrees with rc.at_cov: {sel} vs {(k - err) / k}")
    if strata is not None:
        out["accepted_by_stratum"] = {
            s: {"accepted": sum(1 for i in acc if strata[i] == s),
                "errors": sum(1 for i in acc if strata[i] == s and not correct[i]),
                "of": sum(1 for x in strata if x == s)} for s in ("known", "unknown")}
    return out


def panel(score: list[float], correct: list[float], strata: list[str]) -> dict:
    res = {}
    for pop in POPS:
        idx = [i for i in range(len(score)) if pop == "mixed" or strata[i] == pop]
        s, c = [score[i] for i in idx], [correct[i] for i in idx]
        p = {"n": len(idx), "n_correct": int(sum(c)), "accuracy": sum(c) / len(c), "aurc": v.rc.aurc(s, c),
             "auroc_correct": auroc(s, c),
             "cov80": at_cov(s, c, [strata[i] for i in idx] if pop == "mixed" else None)}
        p["cov80"]["policy"] = ("mixed cutoff: one threshold on the mixed population (deployable)" if pop == "mixed"
                                else "population-specific cutoff (diagnostic; needs the stratum label)")
        res[pop] = p
    return res


class SelfCheck:
    def __init__(self):
        self.n, self.bad = 0, []

    def cmp(self, label: str, got: float, want: float) -> None:
        self.n += 1
        if abs(round(got, 4) - want) > 1e-6:
            self.bad.append(f"{label}: {got} vs {want}")


CHK = SelfCheck()


def check_cells(label: str, cells: dict, curves: dict, committed: dict) -> None:
    """committed: curve name -> {"aurc", "sel_acc": {"0.8"}} (4 dp)."""
    for name, cell in cells.items():
        want = committed[cell["curve"]]
        sc, c = curves[cell["curve"]]
        CHK.cmp(f"{label} {name} aurc", v.rc.aurc(sc, c), want["aurc"])
        CHK.cmp(f"{label} {name} sel_acc@0.8", v.rc.at_cov(sc, c, COV), want["sel_acc"]["0.8"])


# ---------------------------------------------------------------- tier 4
T4_CELLS = {"soft/reader": "c3soft/final_margin", "text/reader": "c6/final_margin",
            "soft/writer": "c3soft/logp_sum", "text/writer": "c6/logp_sum"}
T4_SUB = {"original": "compose", "retrained": "compose_u"}


def tier4(spec_set: str, n: int) -> dict:
    rel = f"tier4/{spec_set}/rc_oracle_n{n}.jsonl.gz"
    recs = v.chain_recs(v.read(PER_ITEM, rel))
    split = f"n{n}_confab"
    by = {a: recs[(split, a)] for a in ("c6", "c3argmax", "c3soft")}
    ids = sorted(set.intersection(*(set(r) for r in by.values())))
    cv = v.curves_for(by["c3soft"], ids, "c3soft") | v.curves_for(by["c6"], ids, "c6")
    strata = ["known" if by["c6"][i]["unknown_hop"] is None else "unknown" for i in ids]
    cells = {name: {"curve": k, **{"populations": panel(*cv[k], strata)}} for name, k in T4_CELLS.items()}
    committed_p = ROOT / "freeze/tier4" / T4_SUB[spec_set] / f"rc_oracle_n{n}.json"
    committed = json.loads(committed_p.read_text())[split]
    check_cells(f"tier4 {spec_set} N={n}", cells, cv, committed["curves"])
    CHK.cmp(f"tier4 {spec_set} N={n} n", len(ids), committed["n"])
    joins = {"differing_correct": sum(by["c6"][i]["correct"] != by["c3soft"][i]["correct"] for i in ids),
             "differing_writer_logp_sum": sum(by["c6"][i]["w_logp_sum"] != by["c3soft"][i]["w_logp_sum"] for i in ids),
             "n": len(ids)}
    fidelity = {}
    for sp in (f"n{n}_joint_test2", f"n{n}_joint_test3"):
        a = {arm: recs[(sp, arm)] for arm in ("c6", "c3soft")}
        jid = sorted(set(a["c6"]) & set(a["c3soft"]))
        fidelity[sp] = {"n": len(jid), **{f"accuracy_{'text' if arm == 'c6' else 'soft'}":
                                          sum(a[arm][i]["correct"] for i in jid) / len(jid) for arm in a}}
    fm = "experiments/revision_2026_12_05/fixed_margin_contrasts.json"
    fmv = json.loads((ROOT / fm).read_text())["sets"][spec_set][f"N={n}"][split]["paired"]
    return {
        "source": f"experiments/per_item/{rel}", "split": split, "routing": "oracle", "T_soft": by["c3soft"][ids[0]]["T"],
        "strata": "known = unknown_hop is null (every hop's subject known); unknown = one hop's subject is unknown "
                  "(the correct answer is 'unknown')",
        "cells": cells,
        "join_c6_vs_c3soft": joins,
        "known_answer_fidelity_joint_tests": fidelity,
        "existing_intervals": [
            {"what": "soft/reader - text/writer (C6-tau), AURC difference, registered Q8 comparison",
             "status": "registered", "artifact": str(committed_p.relative_to(ROOT)),
             "key": f"{split}.aurc_ci['c3soft/final_margin - c6/logp_sum']",
             "ci95": committed["aurc_ci"]["c3soft/final_margin - c6/logp_sum"]},
            {"what": "soft/reader - text/reader, AURC difference, reader margin held fixed", "status": "post hoc",
             "artifact": fm, "key": f"sets.{spec_set}.N={n}.{split}.paired['soft/reader - text/reader']",
             "diff": fmv["soft/reader - text/reader"]["diff"], "ci95": fmv["soft/reader - text/reader"]["ci95"]},
            {"what": "soft/writer - text/writer, AURC difference, writer score held fixed", "status": "post hoc",
             "artifact": fm, "key": f"sets.{spec_set}.N={n}.{split}.paired['soft/writer - text/writer']",
             "diff": fmv["soft/writer - text/writer"]["diff"], "ci95": fmv["soft/writer - text/writer"]["ci95"]}],
    }


# ---------------------------------------------------------------- tier 2
T2_CELLS = ("soft/reader", "text/reader", "soft/writer", "text/writer")


def tier2() -> dict:
    rel = "tier2/confab_fresh.jsonl.gz"
    rows = v.read(PER_ITEM, rel)
    subj = {r["id"]: r["subject"] for r in rows if r["arm"] == "text"}
    d = v.tier2_data(rows)
    ids = d["ids"]
    strata = [subj[i] for i in ids]
    committed_p = ROOT / "freeze/tier2/rescore_2x2.json"
    committed = json.loads(committed_p.read_text())["confab_fresh"]
    out = {}
    for t, status in ((0.5, "registered temperature (T = 0.5); C6-tau comparator added after registration"),
                      (1.5, "exploratory temperature (T = 1.5, chosen after seeing outcomes)")):
        cv = v.t2.curves_at(d, ids, d["soft"][t])
        cells = {name: {"curve": name, "populations": panel(*cv[name], strata)} for name in T2_CELLS}
        key = f"{t:g}"
        check_cells(f"tier2 T={key}", cells, cv,
                    {k: {"aurc": x["aurc"], "sel_acc": x["sel_acc"]} for k, x in committed["arms"][key]["curves"].items()})
        out[f"T={key}"] = {
            "source": f"experiments/per_item/{rel}", "split": "confab_fresh", "status": status,
            "strata": "known / unknown = the 'subject' field (was the person in any specialist's training data)",
            "cells": cells,
            "existing_intervals": [
                {"what": "soft/reader - text/writer (C6-tau), AURC difference",
                 "status": "registered pair and split; C6-tau comparator post registration" if t == 0.5 else "exploratory",
                 "artifact": str(committed_p.relative_to(ROOT)),
                 "key": f"confab_fresh.arms['{key}'].aurc_ci['soft/reader - text/writer']",
                 "ci95": committed["arms"][key]["aurc_ci"]["soft/reader - text/writer"]}]}
    return out


# ---------------------------------------------------------------- 7B
S7_CELLS = {"soft/reader": "soft/final_margin", "text/reader": "text/final_margin",
            "textwu/writer": "textwu/logp_sum", "text/writer": "text/logp_sum", "soft/writer": "soft/logp_sum"}


def scale7b() -> dict:
    out: dict = {}
    for seed in (0, 1, 2):
        rel = f"scale7b/p1/test-s{seed}.jsonl.gz"
        arms = {a: recs for (_, a), recs in v.chain_recs(v.read(PER_ITEM, rel)).items()}
        ids = sorted(set.intersection(*(set(arms[a]) for a in ("text", "textwu", "soft"))))
        strata = ["unknown" if arms["text"][i]["withheld"] else "known" for i in ids]
        committed_p = ROOT / f"experiments/scale7b/results/p1/curves-test-s{seed}.json"
        committed = json.loads(committed_p.read_text())
        for scoring in v.s7.SCORINGS:
            cv: dict = {}
            for a in ("text", "textwu", "soft"):
                cv |= v.curves_for(v.s7.rescore(arms[a], scoring), ids, a)
            cells = {name: {"curve": k, "populations": panel(*cv[k], strata)} for name, k in S7_CELLS.items()}
            want = {c["curve"]: {"aurc": c["aurc"], "sel_acc": c["sel_acc"]} for c in committed[scoring]["cells"].values()}
            check_cells(f"7B s{seed} {scoring}", cells, cv, want)
            out.setdefault(scoring, {})[f"s{seed}"] = {
                "source": f"experiments/per_item/{rel}", "n": len(ids), "cells": cells,
                "existing_intervals": [
                    {"what": "D = soft/reader - textwu/writer (the registered text bar), AURC difference",
                     "status": "registered", "artifact": str(committed_p.relative_to(ROOT)),
                     "key": f"{scoring}.D", "diff": committed[scoring]["D"]["diff"],
                     "ci95": committed[scoring]["D"]["ci"]}]}
    return {
        "pair": "P1 (Qwen2.5-7B-Instruct writer, Qwen3-8B reader), MuSiQue 2-hop held-out test, three data seeds",
        "strata": "known = the writer's supporting passage present; unknown = withheld (the 'withheld' field)",
        "scorings": {"paper": "S-paper (registered primary, unknown-aware): a withheld row is correct if the answer "
                              "is 'unknown' or matches gold; any other row if it matches gold",
                     "gold": "S-gold (registered second scoring): correct = matches gold; an explicit 'unknown' is "
                             "an abstention with every score -inf (ranked below every answered row, wrong if "
                             "accepted)"},
        "abstention_policies": {"textwu/writer": "text handoff where the writer may answer 'unknown' (the "
                                                 "registered text bar), gated on the writer's log-probability",
                                "text/*": "text handoff, writer cannot abstain", "soft/*": "soft handoff T = 8, K = 8"},
        "reading": "experiments/scale7b/results/p1/reading-p1.json",
        "by_scoring": out}


# ---------------------------------------------------------------- the PI's / audit's quoted values
def pi_audit_check(res: dict) -> list[dict]:
    t4 = res["tier4"]["retrained"]["N=8"]["cells"]
    t2 = res["tier2"]["T=1.5"]["cells"]
    sr, tr, tw = (t4[k]["populations"] for k in ("soft/reader", "text/reader", "text/writer"))
    items = []

    def add(what, source, expected, got, fmt):
        items.append({"quantity": what, "source_of_expected": source, "expected": expected,
                      "observed": fmt(got), "agree": fmt(got) == expected})

    cnt = lambda p: f"{p['cov80']['errors']}/{p['cov80']['accepted']}"  # noqa: E731
    for pop, s, t in (("mixed", "104/2400", "183/2400"), ("known", "74/1200", "22/1200"),
                      ("unknown", "41/1200", "289/1200")):
        add(f"tier 4 N=8 retrained, {pop}, errors at 80% coverage, soft/reader", "PI item 2; audit 3 §C", s, sr[pop], cnt)
        add(f"tier 4 N=8 retrained, {pop}, errors at 80% coverage, text/reader", "PI item 2; audit 3 §C", t, tr[pop], cnt)
    f4 = lambda x: f"{x:.4f}"  # noqa: E731
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    add("tier 4 N=8 retrained accuracy, soft", "PI item 2", "0.8863", sr["mixed"]["accuracy"], f4)
    add("tier 4 N=8 retrained accuracy, text", "PI item 2", "0.8027", tr["mixed"]["accuracy"], f4)
    add("tier 4 N=8 retrained AURC soft/reader", "PI item 2", "0.043", sr["mixed"]["aurc"], f3)
    add("tier 4 N=8 retrained AURC text/reader", "PI item 2", "0.064", tr["mixed"]["aurc"], f3)
    add("tier 4 N=8 retrained AUROC soft/reader", "PI item 2; audit A-1", "0.8186", sr["mixed"]["auroc_correct"], f4)
    add("tier 4 N=8 retrained AUROC text/reader", "PI item 2; audit A-1", "0.8638", tr["mixed"]["auroc_correct"], f4)
    add("tier 4 N=8 retrained AUROC text/writer (diagonal)", "audit 3 §C", "0.7330", tw["mixed"]["auroc_correct"], f4)
    add("tier 2 T=1.5 AUROC soft/reader", "audit A-1", "0.9240", t2["soft/reader"]["populations"]["mixed"]["auroc_correct"], f4)
    add("tier 2 AUROC text/writer", "audit A-1", "0.9797", t2["text/writer"]["populations"]["mixed"]["auroc_correct"], f4)
    j = res["tier4"]["retrained"]["N=8"]["join_c6_vs_c3soft"]
    add("tier 4 N=8 retrained, differing correctness flags c6 vs c3soft", "audit 3 §C", "439/3000",
        j, lambda x: f"{x['differing_correct']}/{x['n']}")
    add("tier 4 N=8 retrained, differing stored writer logp sums", "audit 3 §C", "1649/3000",
        j, lambda x: f"{x['differing_writer_logp_sum']}/{x['n']}")
    ties = [p for c in res["tier4"]["retrained"]["N=8"]["cells"].values() for p in c["populations"].values()
            if p["cov80"]["tie_at_cutoff"]]
    items.append({"quantity": "tier 4 N=8 retrained: any tie straddling an 80% cutoff (all cells, populations)",
                  "source_of_expected": "audit 3 §C ('no tie at any reported cutoff')", "expected": "none",
                  "observed": "none" if not ties else f"{len(ties)} ties", "agree": not ties})
    return items


# ---------------------------------------------------------------- text summary
def pct2(num: int, den: int) -> str:
    """A percentage from exact counts, rounded once to 2 dp, .5 up (appendix A.6)."""
    q = Fraction(100 * num, den)
    return f"{float(Fraction(math.floor(q * 100 + Fraction(1, 2)), 100)):.2f}%"


def fmt_pop(p: dict) -> str:
    c = p["cov80"]
    au = "-" if p["auroc_correct"] is None else f"{p['auroc_correct']:.4f}"
    return (f"acc {p['accuracy']:.4f}  AURC {p['aurc']:.4f}  AUROC {au}  err@80% {c['errors']}/{c['accepted']}"
            f" ({pct2(c['errors'], c['accepted'])}){'  TIE AT CUTOFF' if c['tie_at_cutoff'] else ''}")


def summary_lines(res: dict) -> list[str]:
    L = ["Central comparison (descriptive, post hoc, checkpoint-conditional; no new intervals).",
         "err@80% = errors among accepted answers at 80% coverage; mixed = one deployable cutoff, "
         "known/unknown = population-specific diagnostic cutoffs.", ""]

    def block(title, cells, names):
        L.append(title)
        for nm in names:
            for pop in POPS:
                L.append(f"  {nm:14s} {pop:8s} {fmt_pop(cells[nm]['populations'][pop])}")
        m = cells[names[0]]["populations"]["mixed"]["cov80"].get("accepted_by_stratum")
        if m:
            for nm in names:
                b = cells[nm]["populations"]["mixed"]["cov80"]["accepted_by_stratum"]
                L.append(f"  {nm:14s} mixed cutoff, accepted by stratum: known {b['known']['accepted']}/"
                         f"{b['known']['of']} ({b['known']['errors']} errors), unknown {b['unknown']['accepted']}/"
                         f"{b['unknown']['of']} ({b['unknown']['errors']} errors)")

    for s in ("retrained", "original"):
        for n in ("N=2", "N=4", "N=8"):
            r = res["tier4"][s][n]
            block(f"tier 4 {s} {n} confabulation, oracle routing (T_soft {r['T_soft']})", r["cells"],
                  ["soft/reader", "text/reader", "soft/writer", "text/writer"])
    for t in ("T=0.5", "T=1.5"):
        block(f"tier 2 confab_fresh {t}", res["tier2"][t]["cells"], list(T2_CELLS))
    for sc in ("paper", "gold"):
        for s in ("s0", "s1", "s2"):
            block(f"7B P1 test {s}, scoring {sc}", res["scale7b"]["by_scoring"][sc][s]["cells"], list(S7_CELLS))
    L.append("")
    L.append("PI / audit 3 quoted values:")
    for it in res["pi_audit_check"]:
        L.append(f"  {'ok  ' if it['agree'] else 'DIFF'} {it['quantity']}: expected {it['expected']}, "
                 f"observed {it['observed']}")
    L.append(f"self-check against committed summaries: {res['self_check']['compared']} values, "
             f"{len(res['self_check']['mismatches'])} mismatches")
    return L


def compute() -> dict:
    res = {
        "about": "Central comparison, revision 2026-12-05b (PI items 1-2, audit 3 A-1). Soft vs text under matched "
                 "score definitions, per population. Generated by "
                 "scripts/analysis/revision_2026_12_05b/central_comparison.py from experiments/per_item/ only; "
                 "committed summaries are read for the self-check and the cited intervals.",
        "status": "descriptive, post hoc, conditional on the evaluated checkpoints; no new interval or p-value. "
                  "Cells that are registered comparisons are named in each experiment's existing_intervals.",
        "definitions": {
            "cells": "channel/score: soft or text answers, gated on the final reader's top-1 minus top-2 logit margin "
                     "(reader) or on the writer's summed log-probability of the handed-off name (writer). "
                     "text/writer is C6-tau; at 7B textwu/writer is the registered text bar.",
            "aurc": "selective risk integrated over coverage (rows by descending score, ties by id); lower is better",
            "auroc_correct": "probability that a correct row outscores a wrong row under the cell's score, ties 1/2",
            "cov80": "first ceil(0.8 n) rows by descending score (ties by id); errors among them; "
                     "tie_at_cutoff = a row outside the accepted set has the cutoff score",
            "populations": "mixed = all rows; known / unknown = the strata (definition per experiment)"},
    }
    res["tier4"] = {s: {f"N={n}": tier4(s, n) for n in v.TIER4_NS} for s in ("retrained", "original")}
    res["tier2"] = tier2()
    res["scale7b"] = scale7b()
    res["pi_audit_check"] = pi_audit_check(res)
    res["self_check"] = {"against": "4-dp committed summaries (AURC and selective accuracy at 0.8 per cell)",
                         "compared": CHK.n, "mismatches": CHK.bad}
    return res


def main() -> int:
    res = compute()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "central_comparison.json").write_text(json.dumps(res, indent=1) + "\n")
    lines = summary_lines(res)
    (OUT / "central_comparison.out.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 3 if CHK.bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
