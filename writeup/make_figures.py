#!/usr/bin/env python3
"""Build the main paper's tables and figures from saved results only (no model loads, no GPU).

    python3 writeup/make_figures.py [--freeze DIR] [--out writeup/figures] [--print]

Inputs: the 2026-11-03 freeze (`--freeze`, default $CALLOSUM_FREEZE, else
/path/to/host-disk/backups/callosum/freeze-2026-11-03, else the subset in the repo's `freeze/`) for tiers 1, 2 and 4, and the repo for the C2C note's table
(`writeup/01-c2c-note.md` Section 4.1, itself sourced from `experiments/c2c/results.jsonl`, which holds the
post-freeze third seeds and L32-full). Outputs in --out:

  fig0_central.png/md           Figure 1 the central comparison: soft vs text under matched score definitions,
                                         per population (mixed / known / unknown): accuracy, AUROC, AURC and errors
                                         at 80% coverage; tier 4 N = 8, tier 2 T = 0.5 and 7B under both scorings
                                         (read from experiments/revision_2026_12_05b/central_comparison.json,
                                         recomputed from experiments/per_item/ and checked identical unless --stored)
  table1_c2c_decomposition.md   Table 3  (the note's Section 4.1 table; rows (c)-(g) are checked against the
                                         per-seed scores in experiments/c2c/equivalence.json)
  fig1_single_pass_probe.png/md Figure B1 tier 1 v4 ridge probes, prompt pass vs one writer step
  table2_patch_ladder.md        Table B1 tier 2 patch ladder (joint_ood_key)
  table3_tier2_2x2.md           Table 2  tier 2 channel x gate 2x2, AURC with person-clustered bootstrap CI; the
                                         registered T = 0.5 row first, the exploratory fitted-T row second
  fig2_tier4_aurc.png/md        Figure 2 tier 4 AURC across N, soft (final margin) vs C6-tau, both specialist sets;
                                         the data file adds the four fixed-gate cells and the fixed-gate contrasts
  fig3_tier4_accuracy.png/md    Figure 3 tier 4 2-hop test accuracy: composed text / soft against the evaluated
                                         generalist checkpoints, by N and (N = 8) by training cost, with each
                                         point's selection criterion and one-hop recall status
  table4_cost.md                Table B2 S, G, b, K and K' per N for both specialist sets (conditional cost model)

Three small inputs are not part of the 2026-11-03 freeze and are always read from the repo: the reduced
matched-budget 4B score and the seed-44 crossing rerun's run summary (both under `freeze/`, see
`freeze/README.md`) and `experiments/tier4/cross7000/c1calib_e_n8_s44_step7000.json`.

Display numbers follow the 2026-12-05 restructure of the manuscript (main paper: Figures 1-3, Tables 1-3; Appendix B:
Figure B1, Tables B1-B2); file names are unchanged. Every table carries a source line naming the file and key it
was read from. Table 2 (table3_tier2_2x2.md) and Figure 2 are
recomputed unrounded from `experiments/per_item/` (verify_per_item.py) and rounded once; --stored prints them
from the 4-dp summaries instead. Figures need matplotlib (the
c2c venv on dl385 has it); --no-plots writes the .md data tables only. Exit: 0 ok, 2 bad args, 3 input missing
or a cross-check between two sources failed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_FULL_FREEZE = Path("/path/to/host-disk/backups/callosum/freeze-2026-11-03")
# the full freeze where it exists; otherwise the subset committed under freeze/ (every file this script reads)
DEFAULT_FREEZE = Path(os.environ.get("CALLOSUM_FREEZE") or (_FULL_FREEZE if _FULL_FREEZE.is_dir() else ROOT / "freeze"))
NS = (2, 4, 8)
SETS = {"original": "compose", "retrained": "compose_u"}


def load(p: Path) -> dict:
    if not p.exists():
        sys.stderr.write(f"missing input: {p}\n")
        sys.exit(3)
    return json.loads(p.read_text())


def f3(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"


def ci(c: list[float] | None) -> str:
    return "-" if not c else f"[{c[0]:.3f}, {c[1]:.3f}]"


def sci(c: list[float] | None) -> str:
    """Interval of a difference: both ends signed."""
    return "-" if not c else f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def c4(c: list[float] | None) -> str:
    return "-" if not c else f"[{c[0]:.4f}, {c[1]:.4f}]"


# ---------------------------------------------------------------- unrounded values from the per-item rows
# The summaries store four decimals; printing three from them rounds twice (0.0695 -> 0.070 where the value is
# 0.069478). Table 3 and Figure 2 therefore recompute each AURC and interval from `experiments/per_item/` with
# `scripts/analysis/verify_per_item.py` (the original curves and bootstrap draws), round once, and check that the
# recomputation agrees with the committed 4-dp summary. --stored skips this and prints from the summaries.
PER_ITEM = ROOT / "experiments/per_item"
_VPI = None


def _vpi():
    global _VPI
    if _VPI is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("verify_per_item", ROOT / "scripts/analysis/verify_per_item.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.rc.round = lambda x, n=None: x  # rc.boot rounds its interval ends to 4 dp; keep them unrounded
        _VPI = mod
    return _VPI


def _check(label: str, got: float, stored: float) -> None:
    if abs(round(got, 4) - stored) > 1e-6:
        sys.stderr.write(f"per-item recomputation disagrees with the summary: {label} {got} vs {stored}\n")
        sys.exit(3)


def exact_tier2(fname: str, arm: str, cells: list[str], diff: str) -> dict:
    """Unrounded AURC and interval per cell of one Table 2 row (table3_tier2_2x2.md) (`arm` = "T*" or a fixed T)."""
    v = _vpi()
    calib = v.tier2_data(v.read(PER_ITEM, f"tier2/{v.t2.CALIB}.jsonl.gz"))
    data = calib if fname == v.t2.CALIB else v.tier2_data(v.read(PER_ITEM, f"tier2/{fname}.jsonl.gz"))
    ids = data["ids"]
    if arm == "T*":
        if fname == v.t2.CALIB:
            soft, _ = v.t2.cross_fit(data, ids)
        else:
            soft = data["soft"][v.t2.choose_t(calib, calib["ids"], set(data["soft"]) & set(calib["soft"]))]
    else:
        soft = data["soft"][float(arm) if not float(arm).is_integer() else int(float(arm))]
    cv = v.t2.curves_at(data, ids, soft)
    keys = [data["keys"][i] for i in ids]
    a, b = diff.split(" - ")
    boot = v.rc.boot({n: cv[n] for n in cells}, keys, [(a, b)], 1000)
    return {"aurc": {n: v.rc.aurc(*cv[n]) for n in cells}, "ci": boot}


def exact_tier4(spec_set: str, n: int, arms: list[str]) -> dict:
    """Unrounded AURC and interval for the two Figure 2 curves and their difference (oracle routing). `arms` are
    the summary's arms: the scored rows are those every arm answered, as in the summary."""
    v = _vpi()
    f = f"n{n}_confab"
    recs = v.chain_recs(v.read(PER_ITEM, f"tier4/{spec_set}/rc_oracle_n{n}.jsonl.gz"))
    by = {a: recs.get((f, a), {}) for a in arms}
    ids = sorted(set.intersection(*(set(r) for r in by.values())))
    keys = [by[arms[0]][i]["keys"] for i in ids]
    cv = v.curves_for(by["c3soft"], ids, "c3soft") | v.curves_for(by["c6"], ids, "c6")
    cells = {k: cv[k] for k in CELLS.values()}
    # the bootstrap draws do not depend on which curves or pairs are scored, so the extra cells and contrasts
    # leave the registered interval unchanged (checked against the summary by the caller)
    boot = v.rc.boot(cells, keys, [(SOFT, TEXT), *FIXED_GATE_PAIRS], 1000)
    return {"aurc": {k: v.rc.aurc(*c) for k, c in cells.items()}, "ci": boot, "n": len(ids)}


def rel(p: Path, freeze: Path) -> str:
    try:
        return "freeze/" + str(p.relative_to(freeze))
    except ValueError:
        return str(p.relative_to(ROOT))


# ---------------------------------------------------------------- Table 1
C2C = ROOT / "experiments/c2c"
MINUS = "\u2212"


def _round_once(x: Fraction, dp: int) -> Fraction:
    """Round an exact value once to `dp` decimals; .5 goes toward the larger value (appendix A.6)."""
    q = Fraction(10) ** dp
    return Fraction(math.floor(x * q + Fraction(1, 2))) / q


def _pp(x: Fraction, sign: bool = True) -> str:
    """Percentage points, two decimals, signed, with the typographic minus the note uses."""
    r = _round_once(x, 2)
    s = f"{abs(float(r)):.2f}"
    return (MINUS + s if r < 0 else ("+" + s if sign else s))


def _pct(x: Fraction) -> str:
    r = _round_once(100 * x, 0)
    return (MINUS if r < 0 else "") + f"{abs(int(r))}%"


def table1_rows() -> list[str]:
    """Every numeric cell of Table 1 from the C2C result files. Accuracies are stored as percentages of a known item
    count (MMLU-Redux 5,632, ARC-C 1,150), so each one is turned back into its integer count of correct items;
    gains and shares are exact fractions of those counts, rounded once."""
    res = [json.loads(ln) for ln in (C2C / "results.jsonl").read_text().splitlines() if ln.strip()]
    eq = json.loads((C2C / "equivalence.json").read_text())
    split = json.loads((C2C / "e_split.json").read_text())["pooled"]["all"]
    nitems = eq["n_items"]
    dss = ("mmlu-redux", "ai2-arc")

    def one(**kw) -> dict:
        hit = [d for d in res if all(d.get(k) == v for k, v in kw.items())]
        if len(hit) != 1:
            _fail(f"Table 3 (C2C): expected one row of experiments/c2c/results.jsonl with {kw}, found {len(hit)}")
        return hit[0]

    def count(acc: float, ds: str) -> int:
        # one item is more than 0.01 points (n < 10,000), so the stored 2-dp percentage fixes the count
        k = round(acc * nitems[ds] / 100)
        if f"{100 * k / nitems[ds]:.2f}" != f"{acc:.2f}":
            _fail(f"Table 3 (C2C): accuracy {acc} on {ds} is not a count of {nitems[ds]} items")
        return k

    def frac(k: int | Fraction, ds: str) -> Fraction:
        return Fraction(k) * 100 / nitems[ds]

    recv = {ds: count(one(approach="A", mode="receiver", tag="", dataset=ds, source_shuffle="none")["acc"], ds)
            for ds in dss}
    if any(recv[ds] != count(eq["arms"][ds]["receiver_acc"], ds) for ds in dss):
        _fail("Table 3 (C2C): the receiver in results.jsonl and in equivalence.json differ")
    fa = {ds: count(one(approach="A", mode="rosetta", tag="", dataset=ds, source_shuffle="none")["acc"], ds) for ds in dss}
    e_row = one(approach="E", mode="control", tag="shuf")
    fe = {ds: count(e_row["acc"][ds], ds) for ds in dss}
    two = one(approach="T", mode="control", measured_mode="two_stage")["delta_vs_A_two_stage"]
    lfull = {ds: count(one(approach="L", mode="receiver", tag="r32full-s42", dataset=ds)["acc"], ds) for ds in dss}
    gain_a = {ds: fa[ds] - recv[ds] for ds in dss}
    # 10% recipe: the three-seed mean count minus the receiver
    ten = {}
    for arm in ("C", "S", "N", "L768", "L32"):
        for ds in dss:
            seeds = eq["arms"][ds]["per_seed_acc"][arm]
            if len(seeds) != 3:
                _fail(f"Table 3 (C2C): {arm} on {ds} has {len(seeds)} seeds in equivalence.json, the table says 3")
            ten[(arm, ds)] = Fraction(sum(count(s, ds) for s in seeds), 3) - recv[ds]

    def pair(f) -> tuple[str, str]:
        return tuple(_pp(frac(f(ds), ds)) for ds in dss)

    rows = ["| component | how it is isolated | MMLU-Redux | ARC-C | share of the reference gain (MMLU / ARC) |",
            "|---|---|---|---|---|"]
    m, a = pair(lambda ds: gain_a[ds])
    rows.append(f"| (a) C2C gain over the receiver, released fuser, our harness | A {MINUS} receiver | {m} | {a} | "
                "100% (reference for (b)) |")
    m, a = pair(lambda ds: fa[ds] - fe[ds])
    sh = " / ".join(_pct(Fraction(fa[ds] - fe[ds], gain_a[ds])) for ds in dss)
    rows.append(f"| (b) item-level sharer content at test time | A {MINUS} E (one greedy run each) | {m} | {a} | {sh} |")
    pooled_share = _pct(Fraction(split["A_minus_E"]) / Fraction(split["A_minus_receiver"]))
    rows.append(f"| (b\u2032) same, pooled over {split['n']:,} items of all four sets, paired SE | A {MINUS} E, E split | "
                f"{_pp(Fraction(split['A_minus_E']))} ({_pp(Fraction(split['A_minus_E_se']), sign=False)}) pooled | | "
                f"{pooled_share} of {_pp(Fraction(split['A_minus_receiver']))} (derived) |")
    labels = {"C": "(c) C2C gain at 10% data, own fuser C (3 seeds)",
              "S": "(d) second model replaced by a copy of the receiver",
              "N": "(e) item-matched sharer caches removed from training",
              "L768": "(f) sharer and projector removed, parameter-matched LoRA r768 on the receiver",
              "L32": "(g) sharer and projector removed, LoRA r32 (4% of the projector)"}
    for arm, lab in labels.items():
        m, a = pair(lambda ds: ten[(arm, ds)])
        how = f"C {MINUS} receiver" if arm == "C" else f"{arm} {MINUS} receiver (3 seeds)"
        sh = ("100% (reference for (d)-(g))" if arm == "C" else
              " / ".join(_pct(ten[(arm, ds)] / ten[("C", ds)]) for ds in dss) + " (derived)")
        rows.append(f"| {lab} | {how} | {m} | {a} | {sh} |")
    rows.append(f"| (h) sharer removed from the text channel | T {MINUS} A two-stage (receiver writes its own text) | "
                f"{_pp(Fraction(str(two['mmlu-redux'])))} | {_pp(Fraction(str(two['ai2-arc'])))} | \u2014 |")
    m, a = pair(lambda ds: lfull[ds] - recv[ds])
    sh = " / ".join(_pct(Fraction(lfull[ds] - recv[ds], gain_a[ds])) for ds in dss)
    rows.append(f"| (i) sharer and projector removed at full data, LoRA r32 (1 seed) | L32-full {MINUS} receiver vs (a) | "
                f"{m} | {a} | {sh} (derived) |")
    return rows


def table1(out: Path) -> None:
    rows = table1_rows()
    # the companion note prints the same table; the generated rows must equal it character for character
    note = (ROOT / "writeup/01-c2c-note.md").read_text().splitlines()
    start = next(i for i, ln in enumerate(note) if ln.startswith("### 4.1"))
    in_note, began = [], False
    for line in note[start + 1:]:
        if line.startswith("|"):
            in_note.append(line)
            began = True
        elif began:
            break
    if in_note != rows:
        bad = [f"  note: {x}\n  made: {y}" for x, y in zip(in_note, rows) if x != y]
        _fail("Table 3 (C2C): generated rows differ from writeup/01-c2c-note.md Section 4.1:\n" + "\n".join(bad)
              + ("" if len(in_note) == len(rows) else f"\n  ({len(in_note)} rows in the note, {len(rows)} made)"))
    (out / "table1_c2c_decomposition.md").write_text(
        "**Table 3.** Where C2C's gain over the receiver comes from (MMLU-Redux / ARC-C). Rows (a)-(b) and (i): "
        "released fuser at full data; (c)-(g): the 10% recipe, reference gain = own fuser C.\n\n"
        + "\n".join(rows)
        + "\n\nSource: every number is computed from `experiments/c2c/results.jsonl` (receiver, released fuser A, "
        "eval-shuffled fuser E `tag shuf`, two-stage text T `delta_vs_A_two_stage`, full-data LoRA `tag r32full-s42`), "
        "`experiments/c2c/equivalence.json` (`arms.<set>.per_seed_acc`, three seeds per arm) and "
        "`experiments/c2c/e_split.json` (`pooled.all`, row (b')). Accuracies are converted back to counts of correct "
        "items (MMLU-Redux 5,632, ARC-C 1,150); gains and shares are exact ratios of those counts, rounded once. "
        "The generator stops unless the result equals the table in `writeup/01-c2c-note.md` Section 4.1 character "
        "for character. Row (h) is the stored two-decimal difference.\n")


# ---------------------------------------------------------------- Figure 1
def fig1(freeze: Path, out: Path, plt) -> None:
    p = freeze / "tier1/step_probe/a_step_probe_digits.json"
    d = load(p)
    by: dict[str, dict[int, dict]] = {}
    for r in d["ridge"]:
        by.setdefault(r["state"], {})[r["layer"] - 1] = r  # hidden_states[L] = output of block L-1
    blocks = sorted(by["key"])
    lines = ["**Figure B1 data.** Ridge probes on writer A's states, held-out keys of joint_ood_key "
             f"(n = {d['test_occurrences']} key occurrences; chance 0.10 per digit).", "",
             "| block | state | tens | units | value |", "|---|---|---|---|---|"]
    label = {"key": "prompt pass, key token", "t1": "after one writer step", "key+steps": "key + step states"}
    for s in ("key", "t1", "key+steps"):
        for b in blocks:
            r = by[s][b]
            lines.append(f"| {b} | {label[s]} | {f3(r['tens']['test'])} | {f3(r['units']['test'])} | "
                         f"{f3(r['value']['test'])} |")
    lines += ["", f"Source: `{rel(p, freeze)}` key `ridge` (test = held-out-key accuracy).",
              "Blocks 23-24 of the prompt-pass probe are in `experiments/tier1/README.md` "
              "\"Training-free pipeline\" only (console output, no JSON)."]
    (out / "fig1_single_pass_probe.md").write_text("\n".join(lines) + "\n")
    if plt is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for a, s, title in ((ax[0], "key", "Prompt pass (key token)"), (ax[1], "t1", "After one writer step")):
        a.plot(blocks, [by[s][b]["tens"]["test"] for b in blocks], "o-", label="tens digit (next token)")
        a.plot(blocks, [by[s][b]["units"]["test"] for b in blocks], "s-", label="units digit")
        a.axhline(0.10, ls=":", c="grey", lw=1, label="chance")
        a.set_title(title, fontsize=10)
        a.set_xlabel("writer block")
        a.set_xticks(blocks)
        a.set_ylim(0, 1.02)
    ax[0].set_ylabel("held-out-key probe accuracy")
    ax[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig1_single_pass_probe.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Table 2
def table2(freeze: Path, out: Path) -> None:
    p = freeze / "tier2/diag/ladder_ood.json"
    d = load(p)
    cells = ["exact/pad", "exact/names", "exact/drop", "mean/pad", "mean/names", "mean/drop", "mix/pad"]
    lines = [f"**Table B1.** Tier 2 patch ladder: B's 2-hop accuracy when a name is written into its prompt as "
             f"hidden states at layer L ({d['file']}, n = {d['n']}; codebook fit on {d['fit_rows']} rows). "
             f"Baselines on the same rows: no write {f3(d['none'])}, literal name as text {f3(d['literal'])}.", "",
             "| layer | " + " | ".join(cells) + " |", "|---" * (len(cells) + 1) + "|"]
    for r in d["rows"]:
        lines.append(f"| {r['layer']} ({r.get('tag', '')}) | " + " | ".join(f3(r.get(c)) for c in cells) + " |")
    lower = all(r[f"mean/{m}"] < r[f"exact/{m}"] for r in d["rows"] for m in ("pad", "names", "drop"))
    lines += ["", "exact = B's own states from the literal run: an oracle, not states produced by a deployable bridge; "
              "mean = class-mean codebook fit on the training rows; "
              + ("class averaging scored below the exact states at every tested layer and masking. " if lower else "")
              + "pad / names / drop = leading span tokens padded, kept, or masked.",
              f"Source: `{rel(p, freeze)}` key `rows`."]
    (out / "table2_patch_ladder.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table 3
def table3(freeze: Path, out: Path, exact: bool = True) -> None:
    p = freeze / "tier2/rescore_2x2.json"
    d = load(p)
    cells = [("text", "writer"), ("text", "reader"), ("soft", "writer"), ("soft", "reader")]
    lines = ["**Table 2.** Tier 2 2x2, channel x gating signal: AURC (area under the risk-coverage curve, selective "
             "risk; lower is better) with person-clustered bootstrap 95% CI. AURC is selective risk integrated over coverage: "
             "it combines accuracy with the score's ordering of errors, so between channels, whose answers differ, a lower "
             "AURC is not by itself better discrimination; it is not the reliability of a probability. text/writer is C6-tau. "
             "The first row uses the pre-registered soft-handoff temperature T = 0.5 and is listed first; the text/writer "
             "comparator (C6-tau) was added after the confirmation run. "
             "The exploratory row is not a registered comparison: its temperature T* is fitted without the "
             "scored rows, 2-fold cross-fit by person on confab_fresh, and the confab_fresh choice applied to "
             "joint_fresh_key. The last column is the paired difference soft/reader - text/writer (positive: text/writer "
             "has the lower AURC).", ""]
    status = {"0.5": "registered temperature (T = 0.5)",
              "T*": {"confab_fresh": "exploratory (cross-fitted T)",
                     "joint_fresh_key": "exploratory (T fitted on confab_fresh)"}}
    for fname in ("confab_fresh", "joint_fresh_key"):
        f = d[fname]
        ts = f["t_star"].get("folds") or [f["t_star"].get("t")]
        lines += [f"*{fname}* (n = {f['n']}; T* = {', '.join(str(t) for t in ts)})", "",
                  "| comparison | " + " | ".join(f"{c}/{g}" for c, g in cells) + " | soft/reader - text/writer |",
                  "|---" * 6 + "|"]
        for arm in ("0.5", "T*"):
            a = f["arms"].get(arm)
            if not a:
                continue
            names = [f"{c}/{g}" for c, g in cells]
            dname = "soft/reader - text/writer"
            if exact:
                e = exact_tier2(fname, arm, names, dname)
                for k in names:
                    _check(f"{fname} {arm} {k} aurc", e["aurc"][k], a["curves"][k]["aurc"])
                for k in [*names, dname]:
                    for x, y in zip(e["ci"][k], a["aurc_ci"][k]):
                        _check(f"{fname} {arm} {k} ci", x, y)
                aur, cis = e["aurc"], e["ci"]
            else:
                aur, cis = {k: a["curves"][k]["aurc"] for k in names}, a["aurc_ci"]
            row = [f"{aur[k]:.3f} {ci(cis.get(k))}" for k in names]
            diff = f"{aur['soft/reader'] - aur['text/writer']:+.3f} {sci(cis.get(dname))}"
            label = status[arm] if isinstance(status[arm], str) else status[arm][fname]
            lines.append(f"| {label} | " + " | ".join(row) + f" | {diff} |")
        lines.append("")
    lines.append(f"Source: `{rel(p, freeze)}` keys `<file>.arms.<T>.curves` and `.aurc_ci`"
                 + ("; each value recomputed unrounded from `experiments/per_item/tier2/` by "
                    "`scripts/analysis/verify_per_item.py` (same curves and bootstrap draws) and rounded once."
                    if exact else " (4-dp values rounded again to 3 dp)."))
    (out / "table3_tier2_2x2.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- tier 4 helpers
SOFT, TEXT = "c3soft/final_margin", "c6/logp_sum"
# the four fixed-gate cells: channel (text C6 / soft C3-soft) x gating score (writer log-probability / final reader margin)
CELLS = {"text/writer": TEXT, "text/reader margin": "c6/final_margin",
         "soft/writer": "c3soft/logp_sum", "soft/reader margin": SOFT}
# channel contrasts with the gating score held fixed (soft minus text)
FIXED_GATE_PAIRS = [(SOFT, "c6/final_margin"), ("c3soft/logp_sum", TEXT)]


def rc(freeze: Path, sub: str, n: int) -> tuple[dict, Path]:
    p = freeze / f"tier4/{sub}/rc_oracle_n{n}.json"
    return load(p)[f"n{n}_confab"], p


def fig2(freeze: Path, out: Path, plt, exact: bool = True) -> None:
    lines = ["**Figure 2 data.** Tier 4 AURC (area under the risk-coverage curve, selective risk; lower is better) on "
             "the confabulation set (3,000 chains), oracle routing: soft handoff gated by the final reader's margin "
             "against C6-tau (text gated by the writer's log-probability). AURC is selective risk integrated over "
             "coverage, combining accuracy with the score's ordering; it is not the reliability of a probability. Cell intervals are marginal; the last column "
             "is the paired interval. CI = person-clustered paired bootstrap, 1,000 draws.", "",
             "| set | N | soft/reader margin, AURC (selective risk) | C6-tau (text/writer), AURC (selective risk) | "
             "soft - C6-tau, paired CI |",
             "|---|---|---|---|---|"]
    cell_lines = ["", "**Fixed-gate cells (AURC, selective risk).** Channel x gating score on the same rows; four "
                  "decimals. The two right-hand columns are soft minus text with the gating score held fixed. The "
                  "fixed-reader-margin contrast is post hoc / exploratory (first computed by independent audit 2); it "
                  "is not a registered comparison.", "",
                  "| set | N | " + " | ".join(CELLS) + " | soft - text, reader margin fixed (post hoc) | "
                  "soft - text, writer score fixed |", "|---" * 8 + "|"]
    series: dict[str, dict[str, list]] = {}
    srcs = []
    for name, sub in SETS.items():
        for n in NS:
            r, p = rc(freeze, sub, n)
            srcs.append(rel(p, freeze))
            s, t = r["curves"][SOFT]["aurc"], r["curves"][TEXT]["aurc"]
            dname = f"{SOFT} - {TEXT}"
            cis = r["aurc_ci"]
            if exact:
                e = exact_tier4(name, n, list(r["accuracy"]))
                _check(f"{name} n{n} n", e["n"], r["n"])
                _check(f"{name} n{n} soft aurc", e["aurc"][SOFT], s)
                _check(f"{name} n{n} text aurc", e["aurc"][TEXT], t)
                for k in CELLS.values():
                    _check(f"{name} n{n} {k} aurc", e["aurc"][k], r["curves"][k]["aurc"])
                for k in (*CELLS.values(), dname, f"c3soft/logp_sum - {TEXT}"):
                    for x, y in zip(e["ci"][k], cis[k]):
                        _check(f"{name} n{n} {k} ci", x, y)
                s, t, cis = e["aurc"][SOFT], e["aurc"][TEXT], e["ci"]
                cell = {k: e["aurc"][k] for k in CELLS.values()}
            else:
                cell = {k: r["curves"][k]["aurc"] for k in CELLS.values()}

            pair = []
            for u, w in FIXED_GATE_PAIRS:
                iv = cis.get(f"{u} - {w}")
                pair.append(f"{cell[u] - cell[w]:+.4f} {c4(iv)}" if iv else f"{cell[u] - cell[w]:+.4f} (interval needs "
                            "the per-item rows)")
            cell_lines.append(f"| {name} | {n} | " + " | ".join(f"{cell[k]:.4f} {c4(cis.get(k))}" for k in CELLS.values())
                              + " | " + " | ".join(pair) + " |")
            dci = cis.get(dname)
            series.setdefault(name, {"soft": [], "text": [], "soft_ci": [], "text_ci": []})
            series[name]["soft"].append(s)
            series[name]["text"].append(t)
            series[name]["soft_ci"].append(cis.get(SOFT))
            series[name]["text_ci"].append(cis.get(TEXT))
            lines.append(f"| {name} | {n} | {s:.3f} {ci(cis.get(SOFT))} | "
                         f"{t:.3f} {ci(cis.get(TEXT))} | {sci(dci)} |")
    lines += cell_lines
    lines += ["", "Source: " + ", ".join(f"`{s}`" for s in srcs) + f"; curves `{SOFT}`, `{TEXT}`, `c6/final_margin`, "
              "`c3soft/logp_sum`"
              + ("; each value recomputed unrounded from `experiments/per_item/tier4/` by "
                 "`scripts/analysis/verify_per_item.py` (same curves and bootstrap draws) and rounded once."
                 if exact else " (4-dp values rounded again to 3 dp).")]
    (out / "fig2_tier4_aurc.md").write_text("\n".join(lines) + "\n")
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for name, ls in (("retrained", "-"), ("original", "--")):
        s = series[name]
        for key, mk, lab in (("soft", "o", "soft handoff"), ("text", "s", "C6-tau")):
            err = [[v - c[0] for v, c in zip(s[key], s[key + "_ci"])], [c[1] - v for v, c in zip(s[key], s[key + "_ci"])]]
            ax.errorbar(NS, s[key], yerr=err, fmt=mk + ls, capsize=3, label=f"{lab}, {name} set")
    ax.set_xscale("log", base=2)
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.set_xlabel("N specialists")
    ax.set_ylabel("AURC (lower is better)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(out / "fig2_tier4_aurc.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 0: the central comparison
CENTRAL = ROOT / "experiments/revision_2026_12_05b/central_comparison.json"
CENTRAL_SCRIPT = ROOT / "scripts/analysis/revision_2026_12_05b/central_comparison.py"
POPS = ("mixed", "known", "unknown")
# (key in the summary, legend label, colour, marker, hollow)
F0_SERIES = (("soft", "soft handoff, gated on the reader's margin", "#f47230", "o", False),
             ("text", "text handoff, gated on the reader's margin (same score)", "#257de0", "o", False),
             ("bar", "text, gated on the writer's score: C6-tau (tiers 2, 4); text-wu, writer may abstain (7B)",
              "#257de0", "s", True))


def _central(exact: bool) -> dict:
    """The committed summary; with the per-item rows present it is recomputed first and must be identical."""
    want = load(CENTRAL)
    if exact and CENTRAL_SCRIPT.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("central_comparison", CENTRAL_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        got = json.loads(json.dumps(mod.compute()))
        if got != want:
            sys.stderr.write(f"per-item recomputation disagrees with {rel(CENTRAL, ROOT)}\n")
            sys.exit(3)
    return want


def _f0_cells(c: dict) -> list[dict]:
    """One dict per figure row: label, and per series and population the values (7B: three seeds)."""
    t4 = c["tier4"]["retrained"]["N=8"]["cells"]
    t2 = c["tier2"]["T=0.5"]["cells"]
    s7 = c["scale7b"]["by_scoring"]
    rows = [{"label": "Tier 4, N = 8\nretrained, oracle routing\n(3,000 chains)",
             "cells": {"soft": [t4["soft/reader"]], "text": [t4["text/reader"]], "bar": [t4["text/writer"]]}},
            {"label": "Tier 2, T = 0.5\n(registered temperature)\n(2,000 questions)",
             "cells": {"soft": [t2["soft/reader"]], "text": [t2["text/reader"]], "bar": [t2["text/writer"]]}}]
    for sc, lab in (("paper", "7B, S-paper\n(primary, unknown-aware)"), ("gold", "7B, S-gold\n(unknown = abstention)")):
        seeds = [s7[sc][s]["cells"] for s in ("s0", "s1", "s2")]
        rows.append({"label": lab + "\n3 data seeds x 3,000",
                     "cells": {"soft": [x["soft/reader"] for x in seeds], "text": [x["text/reader"] for x in seeds],
                               "bar": [x["textwu/writer"] for x in seeds]}})
    return rows


F0_METRICS = (("accuracy", "Accuracy (all answers)", lambda p: p["accuracy"]),
              ("auroc", "AUROC, score vs correctness", lambda p: p["auroc_correct"]),
              ("aurc", "AURC (lower is better)", lambda p: p["aurc"]),
              ("risk80", "Error rate among accepted, 80% cov.", lambda p: p["cov80"]["risk"]))


def _cnt(p: dict) -> str:
    c = p["cov80"]
    return f"{c['errors']}/{c['accepted']} ({_pct2(c['errors'], c['accepted'])})"


def _pct2(num: int, den: int) -> str:
    r = _round_once(Fraction(100 * num, den), 2)
    return f"{float(r):.2f}%"


def fig0(out: Path, plt, exact: bool = True) -> None:
    c = _central(exact)
    t4 = c["tier4"]
    lines = ["**Figure 1 data (central comparison).** Soft against text handoff under matched score definitions, per "
             "evaluation population. Descriptive, post hoc and conditional on the evaluated checkpoints; no new "
             "interval or test. *Mixed* uses one 80%-coverage threshold on the whole population (a single deployable "
             "policy); *known* and *unknown* rows threshold each stratum on its own (population-specific cutoffs, a "
             "diagnostic that needs the stratum label). Rows are sorted by descending score, ties by item id. AURC is "
             "selective risk integrated over coverage; a lower AURC across channels does not by itself mean better "
             "discrimination of correct answers (compare the AUROC column).", "",
             "**Tier 4, N = 8, retrained specialists, oracle routing, confabulation set** (1,500 known + 1,500 "
             "unknown chains).", "",
             "| cell | population | accuracy | AUROC | AURC | errors among accepted at 80% coverage |",
             "|---|---|---|---|---|---|"]

    def row(name: str, cell: dict) -> list[str]:
        return [f"| {name} | {pop} | {p['accuracy']:.4f} | "
                f"{'-' if p['auroc_correct'] is None else format(p['auroc_correct'], '.4f')} | {p['aurc']:.4f} | "
                f"{_cnt(p)}{' (tie at cutoff, broken by id)' if p['cov80']['tie_at_cutoff'] else ''} |"
                for pop, p in cell["populations"].items()]

    names = {"soft/reader": "soft / reader margin", "text/reader": "text / reader margin",
             "soft/writer": "soft / writer score", "text/writer": "text / writer score (C6-tau)",
             "textwu/writer": "text-wu / writer score (registered text bar)"}
    for k in ("soft/reader", "text/reader", "soft/writer", "text/writer"):
        lines += row(names[k], t4["retrained"]["N=8"]["cells"][k])
    lines += ["", "Under the single mixed cutoff, accepted answers by stratum (accepted of 1,500; errors):", "",
              "| cell | known accepted | known errors | unknown accepted | unknown errors |", "|---|---|---|---|---|"]
    for k in ("soft/reader", "text/reader", "soft/writer", "text/writer"):
        b = t4["retrained"]["N=8"]["cells"][k]["populations"]["mixed"]["cov80"]["accepted_by_stratum"]
        lines.append(f"| {names[k]} | {b['known']['accepted']} | {b['known']['errors']} | {b['unknown']['accepted']} | "
                     f"{b['unknown']['errors']} |")
    lines += ["", "**Tier 4, other N and the original (pre-registered) specialist set**, reader margin on both "
              "channels: accuracy, AUROC, AURC and errors at 80% coverage, soft / text.", "",
              "| set | N | population | accuracy soft / text | AUROC soft / text | AURC soft / text | errors at 80%, "
              "soft / text |", "|---|---|---|---|---|---|---|"]
    for s in ("retrained", "original"):
        for n in NS:
            cs = t4[s][f"N={n}"]["cells"]
            for pop in POPS:
                a, b = cs["soft/reader"]["populations"][pop], cs["text/reader"]["populations"][pop]
                lines.append(f"| {s} | {n} | {pop} | {a['accuracy']:.4f} / {b['accuracy']:.4f} | "
                             f"{a['auroc_correct']:.4f} / {b['auroc_correct']:.4f} | {a['aurc']:.4f} / {b['aurc']:.4f} | "
                             f"{a['cov80']['errors']} / {b['cov80']['errors']} of {a['cov80']['accepted']} |")
    lines += ["", "**Tier 2, confab_fresh** (1,000 known + 1,000 unknown people). T = 0.5 is the registered "
              "temperature; T = 1.5 was chosen after outcomes were seen (exploratory).", "",
              "| T | cell | population | accuracy | AUROC | AURC | errors among accepted at 80% coverage |",
              "|---|---|---|---|---|---|---|"]
    for t in ("T=0.5", "T=1.5"):
        for k in ("soft/reader", "text/reader", "text/writer"):
            lines += [ln.replace("| ", f"| {t[2:]} | ", 1) for ln in row(names[k], c["tier2"][t]["cells"][k])]
    lines += ["", "**7B real questions (P1, MuSiQue 2-hop test), per data seed** (1,500 with the writer's passage + "
              "1,500 withheld). Both registered scorings: S-paper (primary; a withheld row is correct if answered "
              "'unknown') and S-gold (an 'unknown' is an abstention, ranked last and wrong if accepted). Text-wu is "
              "the registered text bar (the writer may answer 'unknown').", "",
              "| scoring | seed | cell | population | accuracy | AUROC | AURC | errors among accepted at 80% coverage |",
              "|---|---|---|---|---|---|---|---|"]
    for sc in ("paper", "gold"):
        for sd in ("s0", "s1", "s2"):
            for k in ("soft/reader", "text/reader", "textwu/writer"):
                lines += [ln.replace("| ", f"| S-{sc} | {sd} | ", 1)
                          for ln in row(names[k], c["scale7b"]["by_scoring"][sc][sd]["cells"][k])]
    lines += ["", "Existing intervals (not recomputed here): tier 4 registered soft/reader minus C6-tau and the post hoc "
              "fixed-score contrasts, `freeze/tier4/compose_u/rc_oracle_n8.json` and "
              "`experiments/revision_2026_12_05/fixed_margin_contrasts.json`; tier 2, `freeze/tier2/rescore_2x2.json`; "
              "7B D per seed and scoring, `experiments/scale7b/results/p1/curves-test-s{0,1,2}.json` and "
              "`reading-p1.json`.",
              f"Source: `{CENTRAL.relative_to(ROOT)}` (written by `{CENTRAL_SCRIPT.relative_to(ROOT)}` from `experiments/per_item/` "
              "with the definitions of `scripts/analysis/verify_per_item.py`); the figure generator recomputes it "
              "from the per-item rows when they are present and stops on any difference."]
    (out / "fig0_central.md").write_text("\n".join(lines) + "\n")
    if plt is None:
        return
    _plot_fig0(_f0_cells(c), out, plt)


def _plot_fig0(rows: list[dict], out: Path, plt) -> None:
    from matplotlib.lines import Line2D
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(len(rows), len(F0_METRICS), figsize=(11.6, 2.05 * len(rows) + 1.3), sharey=True)
    off = {"soft": 0.22, "text": 0.0, "bar": -0.22}
    for i, r in enumerate(rows):
        for j, (key, title, get) in enumerate(F0_METRICS):
            a = ax[i][j]
            hi = 0.0
            for yi, pop in enumerate(POPS):
                y = len(POPS) - 1 - yi
                vals = {s: [get(cell["populations"][pop]) for cell in r["cells"][s]] for s, *_ in F0_SERIES}
                ms = {s: sum(v) / len(v) for s, v in vals.items()}
                a.plot([ms["soft"], ms["text"]], [y + off["soft"], y + off["text"]], color="#b0b0b0", lw=1, zorder=1)
                for s, _, col, mk, hollow in F0_SERIES:
                    if len(vals[s]) > 1:
                        a.plot([min(vals[s]), max(vals[s])], [y + off[s]] * 2, color=col, lw=1.6, zorder=2)
                    a.scatter([ms[s]], [y + off[s]], marker=mk, s=34, facecolors="white" if hollow else col,
                              edgecolors=col, linewidths=1.3, zorder=3)
                    hi = max(hi, *vals[s])
                if i == 0 and key == "risk80":
                    for s in ("soft", "text"):
                        p = r["cells"][s][0]["populations"][pop]["cov80"]
                        a.annotate(f"{p['errors']}/{p['accepted']}", (ms[s], y + off[s]), xytext=(5, 0),
                                   textcoords="offset points", fontsize=6.5, color=ink, va="center")
            if key in ("accuracy", "auroc"):
                a.set_xlim(0, 1.02)
                if key == "auroc":
                    a.axvline(0.5, color=ink2, lw=0.7, ls=":", zorder=0)
            else:
                a.set_xlim(0, min(1.05, hi * 1.25 + 1e-9))
            a.set_ylim(-0.6, len(POPS) - 0.4)
            a.set_yticks(range(len(POPS)))
            a.set_yticklabels(list(reversed(POPS)))
            if i == 0:
                a.set_title(title, fontsize=8.5, color=ink, loc="left")
            if j == 0:
                a.set_ylabel(r["label"], fontsize=7.5, color=ink, rotation=0, ha="right", va="center", labelpad=8)
            a.grid(True, axis="x", color=grid, lw=0.6, zorder=0)
            a.set_axisbelow(True)
            a.tick_params(colors=ink2, labelsize=7)
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                a.spines[side].set_color("#b0b0b0")
    hs = [Line2D([], [], ls="", marker=mk, markersize=6, markerfacecolor="white" if hollow else col,
                 markeredgecolor=col, markeredgewidth=1.3, label=lab) for _, lab, col, mk, hollow in F0_SERIES]
    hs.append(Line2D([], [], color=ink2, lw=1.6, label="7B: marker = mean of 3 data seeds, line = their range"))
    fig.legend(handles=hs, fontsize=7.5, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.035),
               labelcolor=ink)
    fig.text(0.5, 0.008, "Mixed: one 80%-coverage threshold on all rows (deployable). Known / unknown: each stratum "
             "thresholded on its own (diagnostic; needs the stratum label). Descriptive, conditional on the checkpoints.",
             ha="center", fontsize=7, color=ink2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / "fig0_central.png", dpi=200)
    plt.close(fig)


GEN_ARMS = {"c1calib": "1.7B matched budget", "c1calib_r": "1.7B matched, recall-first", "c1calib_e": "1.7B constant epoch",
            "c1calib_4b": "4B"}
# compose-file arm -> training-run name in the recall table of experiments/tier4/results.md
GEN_RUNS = {"c1calib": "c1cot17", "c1calib_r": "c1cot17r", "c1calib_e": "c1cot17e", "c1calib_4b": "c1cot4b"}
# inputs that are not in the 2026-11-03 results freeze are always read from the repo's freeze/ directory
REPO_FREEZE = ROOT / "freeze"
# kept out of tier4/compose/: verify_per_item.py checks every compose/c1calib*.json against per-item rows, and
# this reduced file has none
MATCHED_4B = REPO_FREEZE / "tier4/reduced/c1calib_4b_gpuh_n8_s42.reduced.json"
CROSS_SUMMARY = REPO_FREEZE / "post_freeze/tier4/c1cot17e-n8-tier4-s44-cross7000.summary.json"
CROSS_EVAL = ROOT / "experiments/tier4/cross7000/c1calib_e_n8_s44_step7000.json"


def _fail(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.exit(3)


def recall_table() -> dict[tuple[str, int, str], dict[str, str]]:
    """The "Generalist recall check" table of experiments/tier4/results.md, keyed (run, N, seed)."""
    rm = (ROOT / "experiments/tier4/results.md").read_text()
    rows: dict[tuple[str, int, str], dict[str, str]] = {}
    for line in rm[rm.index("### Generalist recall check"):].splitlines()[1:]:
        if not line.startswith("|"):
            if rows:
                break
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if c[0] == "model" or not c[0].strip("-"):
            continue
        rows[(c[0], int(c[1]), c[2])] = {"gpu_h": c[3], "steps": c[4], "recall": c[9]}
    return rows


def recall_bar() -> dict[str, float]:
    """The one-hop recall bar (each specialist's id_test and inline_test accuracy minus 0.02), as configured."""
    y = (ROOT / "configs/tier4/c1cot4b-n8.yaml").read_text()
    bar = {m.group(1): float(m.group(2)) for m in re.finditer(r"\{file: (d\d_(?:id|inline)_test), accuracy: ([\d.]+)\}", y)}
    if len(bar) != 16:
        _fail(f"recall bar: expected 16 thresholds in configs/tier4/c1cot4b-n8.yaml, found {len(bar)}")
    return bar


def s_values(freeze: Path) -> dict:
    """S(N) for both specialist sets, with its parts (GPU-h)."""
    t4 = freeze / "tier4"
    s = load(t4 / "s_of_n.json")
    spec_u = [load(t4 / f"runs/spec-d{k}u-tier4-s0/summary.json")["gpu_hours"] for k in range(8)]
    out = {"spec_u": spec_u, "router": {n: s["router"][str(n)] for n in NS}, "S": {}, "spec": {}}
    for n in NS:
        out["S"][("original", n)] = s["s_of_n"][str(n)]
        out["S"][("retrained", n)] = sum(spec_u[:n]) + s["router"][str(n)]
        out["spec"][("original", n)] = sum(s["spec"][:n])
        out["spec"][("retrained", n)] = sum(spec_u[:n])
    return out


def fig3(freeze: Path, out: Path, plt) -> None:
    comp = freeze / "tier4/compose"
    sv = s_values(freeze)
    rt = recall_table()
    rows: list[dict] = []   # every plotted or tabulated point

    # ---- composed systems (text handoff C6 and soft handoff C3-soft), both specialist sets
    router_seeds: dict[int, set[str]] = {n: set() for n in NS}
    for name, sub in SETS.items():
        for n in NS:
            for router in ["oracle"] + [f"router-n{n}-tier4-s{s}" for s in (42, 43, 44)]:
                p = freeze / f"tier4/{sub}/rc_{router}.json" if router != "oracle" else freeze / f"tier4/{sub}/rc_oracle_n{n}.json"
                if not p.exists():
                    continue
                r = json.loads(p.read_text()).get(f"n{n}_joint_test2")
                if not r:
                    continue
                oracle = router == "oracle"
                seed = "-" if oracle else router.rsplit("-s", 1)[-1]
                if not oracle:
                    router_seeds[n].add(seed)
                cost = sv["spec"][(name, n)] if oracle else sv["S"][(name, n)]
                for arm, key in (("text (C6)", "c6"), ("soft (C3-soft)", "c3soft")):
                    rows.append({"group": f"composed {arm}", "set": name, "routing": "oracle" if oracle else "trained router",
                                 "arm": f"composed {arm}, {name}, {'oracle' if oracle else 'trained router'}",
                                 "n": n, "seed": seed, "acc": r["accuracy"][key], "rows": r["n"], "cost": f"{cost:.3f}",
                                 "x": cost, "crit": "specialists early-stopped at inline_test >= 0.95 and id_test >= 0.85 (cap 0.6 GPU-h); "
                                 + ("oracle routing (no router trained)" if oracle else "router seed as listed"),
                                 "recall": "n/a (sets the bar)", "src": rel(p, freeze)})

    # ---- generalists: one row per evaluated checkpoint
    counts: dict[str, dict[int, list[str]]] = {}
    used_runs: set[tuple[str, int, str]] = set()
    for p in sorted(comp.glob("c1calib*_n*_s*.json")):
        m = re.match(r"(c1calib(?:_[a-z0-9]+)?)_n(\d)_s(\d+)\.json", p.name)
        if not m or m.group(1) not in GEN_ARMS:
            continue
        key, n, seed = m.group(1), int(m.group(2)), m.group(3)
        summ = json.loads(p.read_text())
        r = summ["files"].get(f"n{n}_joint_test2")
        if not r:
            continue
        # the training run is the one the evaluation file names (its `run` field), not the arm's usual run: at N = 2
        # the constant-epoch file evaluates c1cot17ee (the rerun at E with a full schedule), not c1cot17e
        rm_ = re.fullmatch(r"(c1cot[0-9a-z]+)-n(\d)-tier4-s(\d+)", Path(summ.get("run", "")).name)
        if not rm_ or (int(rm_.group(2)), rm_.group(3)) != (n, seed):
            _fail(f"{p.name}: its run field does not name a generalist run at N = {n}, seed {seed}")
        run = rm_.group(1)
        if not run.startswith(GEN_RUNS[key]):
            _fail(f"{p.name}: run {run} is not of the {GEN_RUNS[key]} series")
        used_runs.add((run, n, seed))
        t = rt.get((run, n, seed))
        if t is None:
            _fail(f"no recall-table row for {run} N={n} seed {seed} in experiments/tier4/results.md")
        counts.setdefault(GEN_ARMS[key], {}).setdefault(n, []).append(seed)
        passed = "gate ok" in t["steps"]
        if key == "c1calib":
            crit = "matched budget S(N); checkpoint with the best joint_val"
        elif key == "c1calib_r":
            crit = "matched budget S(N); recall-first selection" + ("" if passed else " (bar never passed)")
        elif key == "c1calib_e":
            crit = ("constant epochs" + ("" if run == GEN_RUNS[key] else f" (run {run}: the rerun at the same epoch "
                                         "count with a full schedule)")
                    + "; recall-first selection" + ("" if passed else " (bar never passed)"))
        else:
            crit = "selected checkpoint (best joint_val) of the longer run"
        rows.append({"group": GEN_ARMS[key], "arm": GEN_ARMS[key], "n": n, "seed": seed, "acc": r["generalist_accuracy"],
                     "rows": r["n"], "cost": t["gpu_h"], "x": float(t["gpu_h"]), "crit": crit, "recall": t["recall"],
                     "src": rel(p, freeze)})

    # ---- the four N = 8 budget points (PI item 6): values re-read and cross-checked here
    bar = recall_bar()
    s4b = load(freeze / "tier4/runs/c1cot4b-n8-tier4-s42/summary.json")
    at = s4b["at_gpu_hours"]
    m4 = load(MATCHED_4B)
    full4 = comp / "c1calib_4b_gpuh_n8_s42.json"
    if full4.exists():   # the full freeze is present: the reduced copy must agree with it
        got = json.loads(full4.read_text())["files"]["n8_joint_test2"]
        if (got["n"], got["generalist_accuracy"]) != (m4["files"]["n8_joint_test2"]["n"],
                                                       m4["files"]["n8_joint_test2"]["generalist_accuracy"]):
            _fail(f"reduced matched-4B input disagrees with {full4}")
    missed = sorted({f.split("_")[0] for f, thr in bar.items() if at["eval"][f] < thr})
    if not missed:
        _fail("matched-budget 4B: expected a recall failure from the stored evaluation, found none")
    a = {"group": "4B", "arm": "4B, matched budget", "n": 8, "seed": str(m4["seed"]),
         "acc": m4["files"]["n8_joint_test2"]["generalist_accuracy"], "rows": m4["files"]["n8_joint_test2"]["n"],
         "cost": f"{at['gpu_hours']:.3f}", "x": at["gpu_hours"],
         "crit": f"matched budget: checkpoint saved at S(8) = {at['hours']} GPU-h (step {at['step']:,}), no selection",
         "recall": "FAIL " + ",".join(missed), "src": rel(MATCHED_4B, REPO_FREEZE), "tag": "a"}
    b = next(r for r in rows if r["group"] == "4B")
    if abs(float(b["cost"]) - s4b["gpu_hours"]) > 5e-4 or not b["recall"].startswith("FAIL"):
        _fail("4B selected checkpoint: results.md and the run summary disagree")
    b.update(arm="4B, selected checkpoint", tag="b",
             crit=f"selected checkpoint: best joint_val, step {s4b['selected_step']:,} of {s4b['steps_done']:,} "
                  f"in the {s4b['gpu_hours']:.1f} GPU-h run")
    ce = load(freeze / "tier4/runs/c1cot17e-n8-tier4-s44/summary.json")
    cs = load(CROSS_SUMMARY)
    cx = load(CROSS_EVAL)["files"]["n8_joint_test2"]
    if not (cs["selected_gate_ok"] is True and cs["seed"] == 44 and cs["steps_total"] == ce["steps_total"]):
        _fail("crossing rerun summary: not the seed-44 run or the recall bar was not passed")
    prorated = ce["gpu_hours"] * cs["steps_done"] / ce["steps_total"]
    c = {"group": "1.7B constant epoch", "arm": "1.7B constant epoch, first observed crossing", "n": 8, "seed": "44",
         "acc": cx["generalist_accuracy"], "rows": cx["n"],
         "cost": f"{prorated:.3f} prorated ({cs['gpu_hours']:.4f} measured in the rerun)", "x": prorated,
         "crit": f"first observed crossing of the recall bar on the monitored recall files: step {cs['steps_done']:,} "
                 f"of {ce['steps_total']:,} (evaluations every 1,000 steps); post hoc rerun",
         "recall": "pass", "src": str(CROSS_EVAL.relative_to(ROOT)), "tag": "c"}
    d = next(r for r in rows if r["group"] == "1.7B constant epoch" and r["n"] == 8 and r["seed"] == "44")
    if abs(float(d["cost"]) - ce["gpu_hours"]) > 5e-4 or d["recall"] != "pass" or ce["selected_gate_ok"] is not True:
        _fail("seed-44 endpoint: results.md and the run summary disagree")
    d.update(arm="1.7B constant epoch, selected endpoint", tag="d",
             crit=f"selected endpoint: recall-first selection, step {ce['selected_step']:,} of {ce['steps_total']:,} "
                  "(bar passed)")
    rows.insert(rows.index(b), a)
    rows.insert(rows.index(d), c)

    # ---- data file
    lines = ["**Figure 3 data.** Tier 4 2-hop test accuracy (joint_test2) against N and, at N = 8, against training "
             "cost. Composed = text handoff (C6) and soft handoff (C3-soft) over frozen specialists, both specialist "
             "sets, oracle and trained routing. Generalists = one row per evaluated checkpoint, with the rule that "
             "chose it; these are not all checkpoints of the generalist runs. Training GPU-h is the whole run that "
             "produced the row (composed: specialists plus router, S(N); oracle rows: specialists only), on RTX 6000 hardware (one card per run).",
             "", "**The four N = 8 budget points.**", "",
             "| point | checkpoint | 2-hop test | training GPU-h | selection criterion | one-hop recall bar | source |",
             "|---|---|---|---|---|---|---|"]
    for r in (a, b, c, d):
        lines.append(f"| ({r['tag']}) | {r['arm']}, seed {r['seed']} | {r['acc']:.4f} | {r['cost']} | {r['crit']} | "
                     f"{r['recall']} | `{r['src']}` |")
    r8 = [r for r in rows if r["n"] == 8 and r.get("routing") == "trained router"]
    for arm in ("text (C6)", "soft (C3-soft)"):
        for name in SETS:
            v = [r["acc"] for r in r8 if r["group"] == f"composed {arm}" and r["set"] == name]
            lines.append(f"| - | composed {arm}, {name} set, trained router, {len(v)} router seeds | "
                         f"{min(v):.4f}-{max(v):.4f} | {sv['S'][(name, 8)]:.3f} | none (one specialist seed per set) | "
                         "n/a (sets the bar) | rows below |")
    lines += ["", "**All rows.**", "",
              "| arm | N | seed | 2-hop test | n | training GPU-h | selection criterion | one-hop recall bar | source |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['n']} | {r['seed']} | {r['acc']:.4f} | {r['rows']} | {r['cost']} | {r['crit']} | "
                     f"{r['recall']} | `{r['src']}` |")
    recall_only = sorted(k for k in rt if k not in used_runs)
    if recall_only:
        lines += ["", "**Recall-only runs** (in the recall table of `experiments/tier4/results.md`, no 2-hop chain-test "
                  "file; not plotted):", "",
                  "| run | N | seed | training GPU-h | one-hop recall bar | 2-hop test |", "|---|---|---|---|---|---|"]
        lines += [f"| {k[0]} | {k[1]} | {k[2]} | {rt[k]['gpu_h']} | {rt[k]['recall']} | none evaluated |"
                  for k in recall_only]
    n_fail = sum(1 for r in rows if r["recall"].startswith("FAIL"))
    if [r["tag"] for r in rows if r["recall"] == "pass"] != ["c", "d"]:
        _fail("Figure 3: the generalist checkpoints passing the recall bar are no longer exactly points (c) and (d)")
    n_gen = sum(1 for r in rows if "set" not in r)
    gen_runs = ", ".join(f"{arm}: " + ", ".join(f"N = {n}: {len(s)} (seed{'s' if len(s) > 1 else ''} {', '.join(s)})"
                                               for n, s in sorted(by_n.items())) for arm, by_n in counts.items())
    lines += ["",
              f"Recall bar: every domain's one-hop id_test and inline_test at its specialist's accuracy minus 0.02 "
              f"(`configs/tier4/c1cot4b-n8.yaml` `early_stop`). **The one-hop recall files are monitored during "
              "training (evaluated every 1,000 steps) and are used in checkpoint selection** for the recall-first and "
              "constant-epoch runs; pass or FAIL above is read on those same files, not on an independent recall "
              f"replication. The specialists' own early stop also reads their one-hop test files (inline_test >= 0.95 and "
              f"id_test >= 0.85). {n_fail} of the {n_gen} generalist checkpoints listed fail the bar (hollow markers in the "
              "plot); the two that pass are both from constant-epoch seed 44.",
              "Independent seed counts. Specialists: one training seed per specialist set (seed 0). Routers: "
              + ", ".join(f"{len(router_seeds[n])} at N = {n}" for n in NS)
              + " (the spread of the trained-router rows is over router seeds only). Generalist training runs: "
              + gen_runs + ". Points (a) and (b) are two checkpoints of one 4B run; (c) and (d) are two checkpoints of "
              "one 1.7B run, (c) from a rerun to step 7,000 whose 350 logged loss values and seven evaluation results are "
              "identical to the original run's.",
              f"Costs. (a) {at['gpu_hours']} and (b) {s4b['gpu_hours']} GPU-h: `freeze/tier4/runs/c1cot4b-n8-tier4-s42/"
              f"summary.json` (`at_gpu_hours`, `gpu_hours`). (c) {prorated:.3f} = {ce['gpu_hours']} x "
              f"{cs['steps_done']:,} / {ce['steps_total']:,} prorated from the original run, as Table B2 uses; the rerun's "
              f"trainer measured {cs['gpu_hours']} (`{rel(CROSS_SUMMARY, REPO_FREEZE)}`). (d) {ce['gpu_hours']}: "
              "`freeze/tier4/runs/c1cot17e-n8-tier4-s44/summary.json`. Other generalist rows: GPU-h and recall from the "
              "\"Generalist recall check\" table of `experiments/tier4/results.md`. Composed rows: "
              "`freeze/tier4/s_of_n.json` and `freeze/tier4/runs/spec-d{0..7}u-tier4-s0/summary.json`.",
              f"The matched-budget 4B value is read from `{rel(MATCHED_4B, REPO_FREEZE)}`, a reduced copy of the "
              "freeze's `tier4/compose/c1calib_4b_gpuh_n8_s42.json` (see `freeze/README.md`)."]
    (out / "fig3_tier4_accuracy.md").write_text("\n".join(lines) + "\n")
    if plt is None:
        return
    _plot_fig3(rows, out, plt)


# fixed categorical order (colour follows the arm); the marker shape repeats the identity, the fill carries recall
_F3_STYLE = {"composed text (C6)": ("#257de0", "o"), "composed soft (C3-soft)": ("#f47230", "o"),
             "1.7B matched budget": ("#00b894", "v"), "1.7B matched, recall-first": ("#f2a600", "^"),
             "1.7B constant epoch": ("#ee7fac", "D"), "4B": ("#008a17", "P")}
_F3_JITTER = {"composed text (C6)": -0.10, "composed soft (C3-soft)": -0.06, "1.7B matched budget": -0.02,
              "1.7B matched, recall-first": 0.02, "1.7B constant epoch": 0.06, "4B": 0.10}


def _plot_fig3(rows: list[dict], out: Path, plt) -> None:
    from matplotlib.lines import Line2D
    ink, ink2 = "#191919", "#666666"
    pts = [r for r in rows if r.get("routing") != "oracle"]   # oracle rows are in the data file only
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True, gridspec_kw={"width_ratios": [1, 1.45]})

    def draw(a, r, x):
        col, mk = _F3_STYLE[r["group"]]
        if r.get("set") == "retrained":
            mk = "s"
        hollow = r["recall"].startswith("FAIL")
        a.scatter([x], [r["acc"]], marker=mk, s=44, facecolors="white" if hollow else col, edgecolors=col,
                  linewidths=1.4, zorder=3)

    for r in pts:
        draw(ax[0], r, r["n"] * 2 ** _F3_JITTER[r["group"]])
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(NS)
    ax[0].set_xticklabels([str(n) for n in NS])
    ax[0].set_xlabel("N specialists", color=ink2)
    ax[0].set_ylabel("2-hop test accuracy", color=ink2)
    ax[0].set_title("Selected checkpoints, by N (trained routing)", fontsize=10, color=ink, loc="left")

    tagged = {r["tag"]: r for r in pts if r.get("tag")}
    for u, v in (("a", "b"), ("c", "d")):   # two checkpoints of one training run
        ax[1].plot([tagged[u]["x"], tagged[v]["x"]], [tagged[u]["acc"], tagged[v]["acc"]], color="#b0b0b0", lw=1,
                   ls="--", zorder=1)
    for r in pts:
        if r["n"] == 8:
            draw(ax[1], r, r["x"])
    note = {"a": ("4B, matched budget", (0.55, -0.012), "left"), "b": ("4B, selected checkpoint", (0.5, -0.17), "right"),
            "c": ("1.7B s44, first observed\nrecall crossing", (-0.2, -0.075), "right"),
            "d": ("1.7B s44, selected endpoint", (0.9, -0.045), "left")}
    for t, (lab, (dx, dy), ha) in note.items():
        r = tagged[t]
        ax[1].annotate(f"({t}) {lab}\n{r['acc']:.3f} at {r['x']:.2f} GPU-h", (r["x"], r["acc"]),
                       xytext=(r["x"] + dx, r["acc"] + dy), fontsize=7.5, color=ink, ha=ha, va="top",
                       arrowprops={"arrowstyle": "-", "color": ink2, "lw": 0.6})
    ax[1].set_xlabel("training GPU-h of the run behind the point (RTX 6000, one card per run)", color=ink2)
    ax[1].set_title("N = 8: accuracy against training cost", fontsize=10, color=ink, loc="left")
    ax[1].set_xlim(0, 9.6)
    for a in ax:
        a.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
        a.set_axisbelow(True)
        a.tick_params(colors=ink2, labelsize=8)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color("#b0b0b0")

    def handle(label, col, mk, hollow=False):
        return Line2D([], [], ls="", marker=mk, markersize=6.5, markerfacecolor="white" if hollow else col,
                      markeredgecolor=col, markeredgewidth=1.4, label=label)

    n8 = [r for r in pts if r["n"] == 8]
    rs = len({r["seed"] for r in n8 if "set" in r})
    hs = [handle(f"composed text (C6), trained router ({rs} router seeds at N = 8, 1 at N = 2, 4)", "#257de0", "o"),
          handle(f"composed soft (C3-soft), trained router ({rs} router seeds at N = 8, 1 at N = 2, 4)", "#f47230", "o"),
          handle("  square = retrained specialist set, circle = original (1 specialist seed per set)", ink2, "s")]
    for g in ("1.7B matched budget", "1.7B matched, recall-first", "1.7B constant epoch", "4B"):
        k = len({r["seed"] for r in n8 if r["group"] == g})
        hs.append(handle(f"{g} generalist ({k} training seed{'s' if k > 1 else ''} at N = 8)", *_F3_STYLE[g]))
    hs.append(handle("hollow = fails the one-hop recall bar; filled generalist = passes", ink2, "D", hollow=True))
    fig.legend(handles=hs, fontsize=7.5, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.045),
               labelcolor=ink)
    fig.text(0.5, 0.012, "One-hop recall files are monitored during training and used in checkpoint selection. "
             "Selection criteria per point: data file. Composed systems' cost is S(8), specialists plus router.",
             ha="center", fontsize=7, color=ink2)
    fig.tight_layout(rect=(0, 0.25, 1, 1))
    fig.savefig(out / "fig3_tier4_accuracy.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Table 4
def table4(freeze: Path, out: Path) -> None:
    t4 = freeze / "tier4"
    sv = s_values(freeze)
    bn = load(t4 / "b_of_n8.json")
    b, bp = bn["b"], bn["parts"]
    spec_u = sv["spec_u"]
    ce = load(t4 / "runs/c1cot17e-n8-tier4-s44/summary.json")
    cs = load(CROSS_SUMMARY)
    lines = ["**Table B2.** Conditional cost model, not a measured comparison of updates. S = specialists + router "
             "(measured). b = one specialist retrain + router refit (measured once, at N = 8). G = GPU-h of the "
             "generalist's original training run on the unchanged domains, to the recall bar or in full; **no generalist "
             "adaptation to changed facts was measured in this record** (a later, separate follow-up is noted under Limitations), so the generalist side assumes a full rebuild at cost G per "
             "change. K = S / (G - b): changes after which the modular route is cheaper when the generalist's first "
             "build is sunk. K' = (S - G) / (G - b): the same when both systems are built from scratch (zero or "
             "negative: the modular build is already no dearer before any change). GPU-h on RTX 6000 hardware (one card per run).", "",
             "| N | specialist set | S | G | b | K, G to the bar | K, G whole run | K', G to the bar | K', G whole run |",
             "|---|---|---|---|---|---|---|---|---|"]
    g8 = None
    rm = (ROOT / "experiments/tier4/results.md").read_text()
    m = re.search(r"\| 8 \| c1cot17e \| [\d.]+ \| ([\d.]+) \|", rm)
    if m:
        g8 = float(m.group(1))
        prorated = ce["gpu_hours"] * cs["steps_done"] / ce["steps_total"]
        if abs(round(prorated, 3) - g8) > 1e-9:
            _fail(f"G(8): results.md gives {g8}, the prorated run summary gives {prorated}")
    for n in NS:
        for name in SETS:
            sv_n = sv["S"][(name, n)]
            if n == 8 and g8:
                gw = ce["gpu_hours"]
                lines.append(f"| {n} | {name} | {sv_n:.3f} | {g8:.3f} to the bar (prorated); {gw:.3f} whole run (constant "
                             f"epoch s44) | {b:.3f} | {sv_n / (g8 - b):.2f} | {sv_n / (gw - b):.2f} | "
                             f"{(sv_n - g8) / (g8 - b):.2f} | {(sv_n - gw) / (gw - b):.2f} |")
            else:
                lines.append(f"| {n} | {name} | {sv_n:.3f} | not reached (lower bound) | {b:.3f} (assumed, from N = 8) | "
                             "upper bound only | - | upper bound only | - |")
    if g8 is None:
        _fail("G(8): no c1cot17e N = 8 row in the break-even table of experiments/tier4/results.md")
    g_meas = cs["gpu_hours"]   # the reconstructed trajectory's measured GPU-h to the first observed crossing
    k_meas = {name: sv["S"][(name, 8)] / (g_meas - b) for name in SETS}
    kp_meas = {name: (sv["S"][(name, 8)] - g_meas) / (g_meas - b) for name in SETS}
    lines += ["", f"Retrained specialists: {', '.join(f'{x:.3f}' for x in spec_u)} GPU-h (sum {sum(spec_u):.3f}); "
              f"the router is shared by both sets. G at N = 8 is the one generalist run that reached the bar "
              f"(`c1cot17e-n8-tier4-s44`, {ce['gpu_hours']:.3f} GPU-h total, {ce['steps_done']} steps); the other "
              "seeds and N give G as a lower bound (`experiments/tier4/results.md` break-even table).",
              f"G to the bar = {g8:.3f} is prorated, {ce['gpu_hours']:.3f} x {cs['steps_done']:,} / {ce['steps_total']:,} "
              f"(the step of the first observed crossing on the monitored recall files); the reconstructed trajectory "
              f"(rerun to step {cs['steps_done']:,}) measured {cs['gpu_hours']} GPU-h; with that G, K to the bar is "
              f"{k_meas['original']:.2f} (original) / {k_meas['retrained']:.2f} (retrained) and K' "
              f"{kp_meas['original']:.2f} / {kp_meas['retrained']:.2f}. b was measured at N = 8 only "
              f"(one changed domain: specialist retrain {bp['specialist']} + router refit {bp['router_refit']} GPU-h); the "
              "N = 2 and N = 4 rows "
              "use that value as an assumed common b. The measured update is the modular one; the generalist "
              "figures model a rebuild from the original unchanged-domain run and are not an observed update cost.",
              "Sources: `freeze/tier4/s_of_n.json`, `freeze/tier4/b_of_n8.json`, "
              "`freeze/tier4/runs/spec-d{0..7}u-tier4-s0/summary.json`, "
              "`freeze/tier4/runs/c1cot17e-n8-tier4-s44/summary.json`, "
              f"`{rel(CROSS_SUMMARY, REPO_FREEZE)}`, `experiments/tier4/results.md` (G)."]
    (out / "table4_cost.md").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    ap.add_argument("--out", type=Path, default=ROOT / "writeup/figures")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--print", action="store_true", help="show inputs and outputs, write nothing")
    ap.add_argument("--stored", action="store_true",
                    help="Table 2 (table3_tier2_2x2.md) / Figure 2 from the 4-dp summaries (rounds twice) instead of "
                         "recomputing from "
                         "experiments/per_item/ (a few CPU-minutes)")
    a = ap.parse_args(argv)
    if not a.freeze.is_dir():
        sys.stderr.write(f"freeze dir not found: {a.freeze}\n")
        return 2
    if a.print:
        print(f"freeze {a.freeze}\nout {a.out}")
        return 0
    plt = None
    if not a.no_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt  # noqa: F811
        except ImportError:
            sys.stderr.write("matplotlib not found: writing data tables only\n")
    a.out.mkdir(parents=True, exist_ok=True)
    exact = not a.stored and PER_ITEM.is_dir()
    fig0(a.out, plt, exact)
    table1(a.out)
    fig1(a.freeze, a.out, plt)
    table2(a.freeze, a.out)
    table3(a.freeze, a.out, exact)
    fig2(a.freeze, a.out, plt, exact)
    fig3(a.freeze, a.out, plt)
    table4(a.freeze, a.out)
    print("wrote", ", ".join(sorted(p.name for p in a.out.iterdir())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
