#!/usr/bin/env python3
"""Build the main paper's tables and figures from saved results only (no model loads, no GPU).

    python3 writeup/make_figures.py [--freeze DIR] [--out writeup/figures] [--print]

Inputs: the 2026-11-03 freeze (`--freeze`, default $CALLOSUM_FREEZE, else
/path/to/host-disk/backups/callosum/freeze-2026-11-03, else the subset in the repo's `freeze/`) for tiers 1, 2 and 4, and the repo for the C2C note's table
(`writeup/01-c2c-note.md` Section 4.1, itself sourced from `experiments/c2c/results.jsonl`, which holds the
post-freeze third seeds and L32-full). Outputs in --out:

  table1_c2c_decomposition.md   Table 1  (copied from the note's Section 4.1; the note cites each cell)
  fig1_single_pass_probe.png/md Figure 1 tier 1 v4 ridge probes, prompt pass vs one writer step
  table2_patch_ladder.md        Table 2  tier 2 patch ladder (joint_ood_key)
  table3_tier2_2x2.md           Table 3  tier 2 channel x gate 2x2, AURC with person-clustered bootstrap CI
  fig2_tier4_aurc.png/md        Figure 2 tier 4 AURC across N, soft (final margin) vs C6-tau, both specialist sets
  fig3_tier4_accuracy.png/md    Figure 3 tier 4 2-hop test accuracy across N: composed vs every generalist seed
  table4_cost.md                Table 4  S, G, b, K per N for both specialist sets, and the update event

Every table carries a source line naming the file and key it was read from. Figures need matplotlib (the
c2c venv on dl385 has it); --no-plots writes the .md data tables only. Exit: 0 ok, 2 bad args, 3 input missing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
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


def rel(p: Path, freeze: Path) -> str:
    try:
        return "freeze/" + str(p.relative_to(freeze))
    except ValueError:
        return str(p.relative_to(ROOT))


# ---------------------------------------------------------------- Table 1
def table1(out: Path) -> None:
    note = (ROOT / "writeup/01-c2c-note.md").read_text().splitlines()
    start = next(i for i, ln in enumerate(note) if ln.startswith("### 4.1"))
    rows, began = [], False
    for line in note[start + 1:]:
        if line.startswith("|"):
            rows.append(line)
            began = True
        elif began:
            break
    (out / "table1_c2c_decomposition.md").write_text(
        "**Table 1.** Where C2C's gain over the receiver comes from (MMLU-Redux / ARC-C). Rows (a)-(b) and (i): "
        "released fuser at full data; (c)-(g): the 10% recipe, reference gain = own fuser C.\n\n"
        + "\n".join(rows)
        + "\n\nSource: `writeup/01-c2c-note.md` Section 4.1 (each cell cites `experiments/c2c/results.jsonl`).\n")


# ---------------------------------------------------------------- Figure 1
def fig1(freeze: Path, out: Path, plt) -> None:
    p = freeze / "tier1/step_probe/a_step_probe_digits.json"
    d = load(p)
    by: dict[str, dict[int, dict]] = {}
    for r in d["ridge"]:
        by.setdefault(r["state"], {})[r["layer"] - 1] = r  # hidden_states[L] = output of block L-1
    blocks = sorted(by["key"])
    lines = ["**Figure 1 data.** Ridge probes on writer A's states, held-out keys of joint_ood_key "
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
    lines = [f"**Table 2.** Tier 2 patch ladder: B's 2-hop accuracy when a name is written into its prompt as "
             f"hidden states at layer L ({d['file']}, n = {d['n']}; codebook fit on {d['fit_rows']} rows). "
             f"Baselines on the same rows: no write {f3(d['none'])}, literal name as text {f3(d['literal'])}.", "",
             "| layer | " + " | ".join(cells) + " |", "|---" * (len(cells) + 1) + "|"]
    for r in d["rows"]:
        lines.append(f"| {r['layer']} ({r.get('tag', '')}) | " + " | ".join(f3(r.get(c)) for c in cells) + " |")
    lines += ["", "exact = B's own states from the literal run; mean = class-mean codebook (the bridge's ceiling); "
              "pad / names / drop = leading span tokens padded, kept, or masked.",
              f"Source: `{rel(p, freeze)}` key `rows`."]
    (out / "table2_patch_ladder.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table 3
def table3(freeze: Path, out: Path) -> None:
    p = freeze / "tier2/rescore_2x2.json"
    d = load(p)
    cells = [("text", "writer"), ("text", "reader"), ("soft", "writer"), ("soft", "reader")]
    lines = ["**Table 3.** Tier 2 2x2, channel x gating signal: AURC (lower is better) with person-clustered "
             "bootstrap 95% CI. text/writer is C6-tau. T* is chosen on a calibration criterion without the scored "
             "rows (2-fold cross-fit by person on confab_fresh); T = 0.5 is the pre-registered value.", ""]
    for fname in ("confab_fresh", "joint_fresh_key"):
        f = d[fname]
        ts = f["t_star"].get("folds") or [f["t_star"].get("t")]
        lines += [f"*{fname}* (n = {f['n']}; T* = {', '.join(str(t) for t in ts)})", "",
                  "| T | " + " | ".join(f"{c}/{g}" for c, g in cells) + " | soft/reader - text/writer |",
                  "|---" * 6 + "|"]
        for arm in ("T*", "0.5"):
            a = f["arms"].get(arm)
            if not a:
                continue
            row = [f"{a['curves'][f'{c}/{g}']['aurc']:.3f} {ci(a['aurc_ci'].get(f'{c}/{g}'))}" for c, g in cells]
            diff = ci(a["aurc_ci"].get("soft/reader - text/writer"))
            lines.append(f"| {arm} | " + " | ".join(row) + f" | {diff} |")
        lines.append("")
    lines.append(f"Source: `{rel(p, freeze)}` keys `<file>.arms.<T>.curves` and `.aurc_ci`.")
    (out / "table3_tier2_2x2.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- tier 4 helpers
SOFT, TEXT = "c3soft/final_margin", "c6/logp_sum"


def rc(freeze: Path, sub: str, n: int) -> tuple[dict, Path]:
    p = freeze / f"tier4/{sub}/rc_oracle_n{n}.json"
    return load(p)[f"n{n}_confab"], p


def fig2(freeze: Path, out: Path, plt) -> None:
    lines = ["**Figure 2 data.** Tier 4 AURC on the confabulation set (3,000 chains), oracle routing: soft handoff "
             "gated by the final reader's margin against C6-tau (text gated by the writer's log-probability). "
             "CI = person-clustered paired bootstrap.", "",
             "| set | N | soft | C6-tau | soft - C6-tau |", "|---|---|---|---|---|"]
    series: dict[str, dict[str, list]] = {}
    srcs = []
    for name, sub in SETS.items():
        for n in NS:
            r, p = rc(freeze, sub, n)
            srcs.append(rel(p, freeze))
            s, t = r["curves"][SOFT]["aurc"], r["curves"][TEXT]["aurc"]
            dci = r["aurc_ci"].get(f"{SOFT} - {TEXT}")
            series.setdefault(name, {"soft": [], "text": [], "soft_ci": [], "text_ci": []})
            series[name]["soft"].append(s)
            series[name]["text"].append(t)
            series[name]["soft_ci"].append(r["aurc_ci"].get(SOFT))
            series[name]["text_ci"].append(r["aurc_ci"].get(TEXT))
            lines.append(f"| {name} | {n} | {s:.3f} {ci(r['aurc_ci'].get(SOFT))} | "
                         f"{t:.3f} {ci(r['aurc_ci'].get(TEXT))} | {ci(dci)} |")
    lines += ["", "Source: " + ", ".join(f"`{s}`" for s in srcs) + f"; curves `{SOFT}`, `{TEXT}`."]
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


GEN_ARMS = {"c1calib": "1.7B matched budget", "c1calib_r": "1.7B matched, recall-first", "c1calib_e": "1.7B constant epoch",
            "c1calib_4b": "4B"}


def fig3(freeze: Path, out: Path, plt) -> None:
    comp = freeze / "tier4/compose"
    lines = ["**Figure 3 data.** Tier 4 2-hop test accuracy (joint_test2) across N. Composed = text handoff (C6), "
             "original specialist set; generalists = each checkpoint selected by its run's rule, one point per seed.",
             "", "| arm | N | seed | 2-hop test | n | source |", "|---|---|---|---|---|---|"]
    pts: dict[str, list[tuple[int, float]]] = {}
    for name, sub in SETS.items():
        for n in NS:
            for router in ["oracle"] + [f"router-n{n}-tier4-s{s}" for s in (42, 43, 44)]:
                p = freeze / f"tier4/{sub}/rc_{router}.json" if router != "oracle" else freeze / f"tier4/{sub}/rc_oracle_n{n}.json"
                if router != "oracle" and n != 8 and not router.endswith("s42"):
                    continue
                if not p.exists():
                    continue
                r = json.loads(p.read_text()).get(f"n{n}_joint_test2")
                if not r:
                    continue
                arm = f"composed C6, {name}, {'oracle' if router == 'oracle' else 'trained router'}"
                acc = r["accuracy"]["c6"]
                pts.setdefault(arm, []).append((n, acc))
                lines.append(f"| {arm} | {n} | {router.rsplit('-s', 1)[-1] if router != 'oracle' else '-'} | "
                             f"{acc:.4f} | {r['n']} | `{rel(p, freeze)}` |")
    for p in sorted(comp.glob("c1calib*_n*_s*.json")):
        m = re.match(r"(c1calib(?:_[a-z0-9]+)?)_n(\d)_s(\d+)\.json", p.name)
        if not m or m.group(1) not in GEN_ARMS:
            continue
        n, seed = int(m.group(2)), m.group(3)
        r = json.loads(p.read_text())["files"].get(f"n{n}_joint_test2")
        if not r:
            continue
        acc = r["generalist_accuracy"]
        pts.setdefault(GEN_ARMS[m.group(1)], []).append((n, acc))
        lines.append(f"| {GEN_ARMS[m.group(1)]} | {n} | {seed} | {acc:.4f} | {r['n']} | `{rel(p, freeze)}` |")
    lines += ["", "`c1calib_4b_gpuh` (the 4B at matched GPU-h) is excluded from the figure; it is in "
              "`freeze/tier4/compose/c1calib_4b_gpuh_n8_s42.json`."]
    (out / "fig3_tier4_accuracy.md").write_text("\n".join(lines) + "\n")
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    markers = iter("os^vDPX*<>")
    for arm, xs in pts.items():
        jitter = {"1.7B matched budget": -0.06, "1.7B matched, recall-first": -0.03, "1.7B constant epoch": 0.03, "4B": 0.06}
        ax.scatter([x * (2 ** jitter.get(arm, 0)) for x, _ in xs], [y for _, y in xs], marker=next(markers),
                   s=22, label=arm, alpha=0.85)
    ax.set_xscale("log", base=2)
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.set_xlabel("N specialists")
    ax.set_ylabel("2-hop test accuracy")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(out / "fig3_tier4_accuracy.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Table 4
def table4(freeze: Path, out: Path) -> None:
    t4 = freeze / "tier4"
    s = load(t4 / "s_of_n.json")
    b = load(t4 / "b_of_n8.json")["b"]
    spec_u = [load(t4 / f"runs/spec-d{k}u-tier4-s0/summary.json")["gpu_hours"] for k in range(8)]
    ce = load(t4 / "runs/c1cot17e-n8-tier4-s44/summary.json")
    lines = ["**Table 4.** Break-even K = S / (G - b): builds after which the modular route is cheaper. S = specialists + "
             "router, G = generalist GPU-h to the recall bar, b = one specialist retrain + router refit. GPU-h on one "
             "RTX 6000. K (whole run) charges that generalist run in full, the cost of its reported chain accuracy.", "",
             "| N | specialist set | S | G | b | K | K (whole run) |", "|---|---|---|---|---|---|---|"]
    g8 = None
    rm = (ROOT / "experiments/tier4/results.md").read_text()
    m = re.search(r"\| 8 \| c1cot17e \| [\d.]+ \| ([\d.]+) \|", rm)
    if m:
        g8 = float(m.group(1))
    for n in NS:
        router = s["router"][str(n)]
        so = s["s_of_n"][str(n)]
        su = sum(spec_u[:n]) + router
        for name, sv in (("original", so), ("retrained", su)):
            if n == 8 and g8:
                lines.append(f"| {n} | {name} | {sv:.3f} | {g8:.3f} to the bar; {ce['gpu_hours']:.3f} whole run (constant epoch "
                             f"s44) | {b:.3f} | {sv / (g8 - b):.2f} | {sv / (ce['gpu_hours'] - b):.2f} |")
            else:
                lines.append(f"| {n} | {name} | {sv:.3f} | not reached (lower bound) | {b:.3f} | upper bound only | - |")
    lines += ["", f"Retrained specialists: {', '.join(f'{x:.3f}' for x in spec_u)} GPU-h (sum {sum(spec_u):.3f}); "
              f"the router is shared by both sets. G at N = 8 is the one generalist run that reached the bar "
              f"(`c1cot17e-n8-tier4-s44`, {ce['gpu_hours']:.3f} GPU-h total, {ce['steps_done']} steps); the other "
              "seeds and N give G as a lower bound (`experiments/tier4/results.md` break-even table).",
              "Sources: `freeze/tier4/s_of_n.json`, `freeze/tier4/b_of_n8.json`, "
              "`freeze/tier4/runs/spec-d{0..7}u-tier4-s0/summary.json`, `experiments/tier4/results.md` (G)."]
    (out / "table4_cost.md").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    ap.add_argument("--out", type=Path, default=ROOT / "writeup/figures")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--print", action="store_true", help="show inputs and outputs, write nothing")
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
    table1(a.out)
    fig1(a.freeze, a.out, plt)
    table2(a.freeze, a.out)
    table3(a.freeze, a.out)
    fig2(a.freeze, a.out, plt)
    fig3(a.freeze, a.out, plt)
    table4(a.freeze, a.out)
    print("wrote", ", ".join(sorted(p.name for p in a.out.iterdir())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
