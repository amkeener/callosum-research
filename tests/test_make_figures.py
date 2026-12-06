"""The display generator and the versioned inputs under freeze/: the public rebuild completes, the committed data
files are what it writes, and Figure 3 carries the budget points, costs, criteria and recall status."""
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "writeup/figures"


def _load():
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "writeup/make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_figures"] = mod
    spec.loader.exec_module(mod)
    return mod


mf = _load()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One rebuild from the public subset, tables only, from the stored 4-dp summaries (no per-item recomputation)."""
    out = tmp_path_factory.mktemp("figures")
    assert mf.main(["--freeze", str(ROOT / "freeze"), "--out", str(out), "--no-plots", "--stored"]) == 0
    return out


def test_freeze_readme_states_the_number_of_inputs_present():
    files = [p for p in (ROOT / "freeze").rglob("*") if p.is_file() and p.name != "README.md"]
    readme = (ROOT / "freeze/README.md").read_text(encoding="utf-8")
    m = re.search(r"\((\d+) input files", readme)
    assert m and int(m.group(1)) == len(files)
    counts = [int(x) for x in re.findall(r"^\| `[^|]*\| (\d+) \|", readme, flags=re.M)]
    assert sum(counts) + 2 == len(files)          # the table of unchanged copies, plus the two listed separately
    public = (ROOT / "scripts/release/README.public.md")
    if public.is_file():
        assert f"the {len(files)} versioned summaries" in public.read_text(encoding="utf-8")


def test_freeze_inputs_are_not_git_ignored():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    files = [str(p.relative_to(ROOT)) for p in (ROOT / "freeze").rglob("*") if p.is_file()]
    r = subprocess.run(["git", "check-ignore", "--no-index", *files], cwd=ROOT, capture_output=True, text=True)
    assert r.stdout.strip() == "", f"ignored freeze inputs: {r.stdout}"


def test_freeze_inputs_carry_no_later_thread_material_or_queue_ids():
    for p in (ROOT / "freeze").rglob("*.json"):
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"(?i)\be3[bc]\d?\b|\blora[ ]acquisition\b|/home/|gpuq|\b20\d{12}-[0-9a-f]{4}\b", text), p


def test_tables_rebuilt_from_the_public_subset_match_the_committed_ones(built):
    # Table 3 and Figure 2 are committed from the per-item recomputation; --stored rounds twice, so they are
    # compared by the slower reproduction run, not here.
    for name in ("fig0_central.md", "fig1_single_pass_probe.md", "table1_c2c_decomposition.md",
                 "table2_patch_ladder.md", "fig3_tier4_accuracy.md", "table4_cost.md"):
        assert (built / name).read_bytes() == (FIG / name).read_bytes(), name


def _row(text: str, start: str) -> list[str]:
    line = next(ln for ln in text.splitlines() if ln.startswith(start))
    return [c.strip() for c in line.strip().strip("|").split("|")]


def test_figure3_lists_the_four_budget_points_with_cost_criterion_and_recall(built):
    t = (built / "fig3_tier4_accuracy.md").read_text(encoding="utf-8")
    a, b, c, d = (_row(t, f"| ({k}) |") for k in "abcd")
    assert (a[2], a[3]) == ("0.6810", "2.108") and a[4].startswith("matched budget") and a[5].startswith("FAIL")
    assert (b[2], b[3]) == ("0.9885", "9.000") and b[4].startswith("selected checkpoint") and b[5].startswith("FAIL")
    assert c[2] == "0.8880" and c[3].startswith("1.716 prorated (1.7251 measured")
    assert c[4].startswith("first observed crossing") and c[5] == "pass"
    assert (d[2], d[3]) == ("0.9535", "2.819") and d[4].startswith("selected endpoint") and d[5] == "pass"
    assert "monitored during training" in t and "used in checkpoint selection" in t
    assert "every generalist checkpoint" not in t
    assert "Routers: 1 at N = 2, 1 at N = 4, 3 at N = 8" in t and "one training seed per specialist set" in t
    assert "18 of the 20 generalist checkpoints listed fail the bar" in t


def test_table4_states_the_conditional_model_and_both_scenarios(built):
    t = (built / "table4_cost.md").read_text(encoding="utf-8")
    assert "no generalist adaptation to changed facts was measured in this record" in t
    assert "(S - G) / (G - b)" in t and "assumed, from N = 8" in t and "2.819 x 7,000 / 11,500" in t and "1.7251" in t
    orig = _row(t, "| 8 | original |")
    assert orig[2] == "2.107" and orig[4] == "0.485" and orig[5:] == ["1.71", "0.90", "0.32", "-0.30"]
    assert _row(t, "| 8 | retrained |")[5:] == ["2.08", "1.10", "0.69", "-0.11"]
    assert "K to the bar is 1.70 (original) / 2.07 (retrained)" in t   # with the measured G = 1.7251


def test_table3_leads_with_the_registered_row_and_labels_the_exploratory_one(built):
    lines = (built / "table3_tier2_2x2.md").read_text(encoding="utf-8").splitlines()
    rows = [ln for ln in lines if ln.startswith(("| registered", "| exploratory"))]
    assert [r.split("|")[1].strip() for r in rows] == [
        "registered temperature (T = 0.5)", "exploratory (cross-fitted T)",
        "registered temperature (T = 0.5)", "exploratory (T fitted on confab_fresh)"]
    assert "+0.125 [+0.105, +0.146]" in rows[0] and "-0.015 [-0.033, +0.001]" in rows[1]


def test_figure2_data_says_aurc_and_carries_the_fixed_gate_cells(built):
    t = (built / "fig2_tier4_aurc.md").read_text(encoding="utf-8")
    assert "selective risk" in t and "calibration" not in t.lower()
    assert "| text/writer | text/reader margin | soft/writer | soft/reader margin |" in t
    assert len([ln for ln in t.splitlines() if ln.startswith(("| original |", "| retrained |"))]) == 12


def test_missing_input_stops_with_exit_3(tmp_path):
    sub = tmp_path / "freeze"
    shutil.copytree(ROOT / "freeze", sub)
    (sub / "tier4/runs/spec-d0u-tier4-s0/summary.json").unlink()
    with pytest.raises(SystemExit) as e:
        mf.table4(sub, tmp_path)
    assert e.value.code == 3


def test_table1_is_computed_from_the_c2c_results_and_equals_the_note():
    rows = mf.table1_rows()
    note = (ROOT / "writeup/01-c2c-note.md").read_text(encoding="utf-8")
    assert all(r in note for r in rows) and len(rows) == 12
    assert "| +2.42 | +9.30 | 65% / 111% (derived) |" in rows[8]     # exact 9.3043 from item counts, not 9.31


def test_table2_does_not_call_the_exact_states_a_bridge_ceiling(built):
    t = (built / "table2_patch_ladder.md").read_text(encoding="utf-8")
    assert "ceiling" not in t and "an oracle, not states produced by a deployable bridge" in t


def test_every_compose_generalist_summary_has_per_item_rows():
    # verify_per_item.py globs freeze/tier4/compose/c1calib*.json and stops (exit 3) on one without per-item rows
    per_item = ROOT / "experiments/per_item/tier4/generalist"
    for p in (ROOT / "freeze/tier4/compose").glob("c1calib*.json"):
        assert (per_item / f"{p.stem}.jsonl.gz").is_file(), p.name


def test_figure3_pairs_each_generalist_point_with_its_own_run():
    # c1calib_e_n2_s42.json evaluates c1cot17ee-n2 (0.706 GPU-h), not c1cot17e-n2 (3.000 GPU-h, no chain-test file)
    t = (FIG / "fig3_tier4_accuracy.md").read_text(encoding="utf-8")
    row = _row(t, "| 1.7B constant epoch | 2 | 42 |")
    assert (row[3], row[5]) == ("0.9789", "0.706") and "c1cot17ee" in row[6] and row[7] == "FAIL d0,d1"
    assert _row(t, "| c1cot17e | 2 | 42 |")[3:] == ["3.000", "FAIL d0,d1", "none evaluated"]


def test_every_spliced_generated_block_matches_its_figure_file_in_04_or_05():
    # Generated blocks are spliced under their marker in the main paper (04) or, after the 2026-12-05 trim, in the
    # methods appendix (05); each must appear exactly once across the two and equal the committed generated file.
    texts = [(ROOT / f"writeup/{n}").read_text(encoding="utf-8")
             for n in ("04-main-paper.md", "05-methods-appendix.md")]
    expected = ("fig0_central.md", "table1_c2c_decomposition.md", "table2_patch_ladder.md",
                "table3_tier2_2x2.md", "table4_cost.md")
    # The public export strips HTML comments from writeup/*.md (build_public.py), markers included: there each
    # generated block must still appear exactly once, without its marker.
    marked = any("<!-- generated by writeup/make_figures.py:" in t for t in texts)
    for name in expected:
        marker = f"<!-- generated by writeup/make_figures.py: figures/{name}; do not hand-edit -->\n"
        block = (marker if marked else "") + (FIG / name).read_text(encoding="utf-8")
        assert sum(t.count(block) for t in texts) == 1, name
    if marked:
        spliced = {m for t in texts
                   for m in re.findall(r"generated by writeup/make_figures.py: figures/(\S+); do not", t)}
        assert spliced == set(expected)


def test_central_comparison_reproduces_the_pi_and_audit_values():
    c = json.loads(mf.CENTRAL.read_text(encoding="utf-8"))
    assert c["pi_audit_check"] and all(x["agree"] for x in c["pi_audit_check"])
    assert c["self_check"]["mismatches"] == [] and c["self_check"]["compared"] > 100
    p = c["tier4"]["retrained"]["N=8"]["cells"]
    assert [p[k]["populations"][q]["cov80"]["errors"] for k in ("soft/reader", "text/reader")
            for q in ("mixed", "known", "unknown")] == [104, 74, 41, 183, 22, 289]
    assert not any(x["cov80"]["tie_at_cutoff"] for cell in p.values() for x in cell["populations"].values())


def test_figure0_data_labels_the_two_policies_and_the_registered_7b_scorings(built):
    t = (built / "fig0_central.md").read_text(encoding="utf-8")
    assert "single deployable" in t and "diagnostic that needs the stratum label" in t
    assert "| soft / reader margin | mixed | 0.8863 | 0.8186 | 0.0433 | 104/2400 (4.33%) |" in t
    assert "| text / reader margin | mixed | 0.8027 | 0.8638 | 0.0644 | 183/2400 (7.63%) |" in t
    assert "| text / reader margin | known | 0.9593 | 0.7680 | 0.0216 | 22/1200 (1.83%) |" in t
    assert "S-paper" in t and "S-gold" in t and "/" + "home/" not in t and "/" + "srv/" not in t  # split: the exporter forbids these literals


@pytest.mark.skipif(not (ROOT / "experiments/per_item").is_dir(), reason="per-item rows not present")
def test_central_comparison_is_recomputed_identically_from_the_per_item_rows():
    spec = importlib.util.spec_from_file_location("central_comparison", mf.CENTRAL_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert json.loads(json.dumps(mod.compute())) == json.loads(mf.CENTRAL.read_text(encoding="utf-8"))
