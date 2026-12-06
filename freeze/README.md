# Freeze subset (2026-11-03)

*Display numbers follow the manuscript as restructured on 2026-12-05: main paper Figures 1-3 and Tables 1-3,
Appendix B Figure B1 and Tables B1-B2. Earlier public snapshots used the numbering of the 2026-12-03 text.*

The result summaries that `writeup/make_figures.py` reads to build every figure and table in
`writeup/04-main-paper.md` and its Appendix B (`writeup/05-methods-appendix.md`). The paper's "Source:" lines name these paths. Only the files the figure script opens
are here (51 input files, about 2.5 MB); checkpoints, datasets and per-item prediction files are not.

## Files

49 files are copied from the project's 2026-11-03 results freeze (private git `2939f7b95702`), at the same relative
paths:

| path | files | used by |
|---|---|---|
| `tier1/step_probe/a_step_probe_digits.json` | 1 | Figure B1 |
| `tier2/diag/ladder_ood.json` | 1 | Table B1 |
| `tier2/rescore_2x2.json` | 1 | Table 2 |
| `tier4/s_of_n.json`, `tier4/b_of_n8.json` | 2 | Table B2, Figure 3 (costs) |
| `tier4/compose/rc_oracle_n{2,4,8}.json`, `tier4/compose_u/rc_oracle_n{2,4,8}.json` | 6 | Figure 2, Figure 3 |
| `tier4/compose/rc_router-n{2,4}-tier4-s42.json`, `rc_router-n8-tier4-s{42,43,44}.json`, and the same under `tier4/compose_u/` | 10 | Figure 3 |
| `tier4/compose/c1calib{,_r,_e,_4b}_n{N}_s{seed}.json` | 18 | Figure 3 (generalist checkpoints) |
| `tier4/runs/spec-d{0..7}u-tier4-s0/summary.json` | 8 | Table B2, Figure 3 (retrained specialists' GPU-h) |
| `tier4/runs/c1cot17e-n8-tier4-s44/summary.json` | 1 | Table B2, Figure 3 (the one generalist run that reached the recall bar) |
| `tier4/runs/c1cot4b-n8-tier4-s42/summary.json` | 1 | Figure 3 (the 4B run: GPU-h of the matched-budget and the selected checkpoint, and the matched-budget recall evaluation) |

In the private repository these 49 files are byte-identical to the results freeze. Twenty of them record a run
directory (the 18 `c1calib*.json` files, `tier1/step_probe/a_step_probe_digits.json` and
`tier2/diag/ladder_ood.json`); in the public copy the export's path rule replaces the host's scratch path in that
field with `./scratch`. No number is changed.

Two files are not unchanged copies:

| path | what it is | provenance |
|---|---|---|
| `tier4/reduced/c1calib_4b_gpuh_n8_s42.reduced.json` | The 4B generalist evaluated at the matched training budget (the checkpoint saved at S(8) = 2.1074 GPU-h): per evaluation file, `n` and `generalist_accuracy` only. | Reduced from the results freeze's `tier4/compose/c1calib_4b_gpuh_n8_s42.json` (sha256 `f0284092499d26beb58c01f126acdfbabde91b5e3b7fee30367bbd8a9dec0b97`), keeping the fields the figure script reads. The file's own `_provenance` key repeats this. It sits outside `tier4/compose/` because `scripts/analysis/verify_per_item.py` checks every `compose/c1calib*.json` against per-example rows, which this evaluation does not have. |
| `post_freeze/tier4/c1cot17e-n8-tier4-s44-cross7000.summary.json` | Run summary of the 2026-11-28 rerun of constant-epoch seed 44 to step 7,000 (the first observed crossing of the recall bar): `gpu_hours` 1.7251, `selected_gate_ok` true. Its evaluation is `experiments/tier4/cross7000/c1calib_e_n8_s44_step7000.json`. | Copied unchanged from the run's scratch directory (`tier4/runs/c1cot17e-n8-tier4-s44-cross7000/summary.json`, sha256 `247e851461fdd280b0831d0a222ed1fc8a36ec6245a15c6f3344ab264b4d9c06`). It postdates the 2026-11-03 freeze and is not in it. |

Earlier public snapshots stated 48 files but tracked 39: the nine `tier4/runs/*/summary.json` files then in the
subset were excluded by a `runs/` ignore rule, so the cost table (now Table B2) could not be rebuilt from a public checkout. The rule now
has an exception for `freeze/tier4/runs/`.

## Inputs outside this directory

The figure script also reads these tracked files of the repository (all exported with it):

- `experiments/c2c/results.jsonl`, `experiments/c2c/equivalence.json`, `experiments/c2c/e_split.json`: every number
  of Table 3 (the C2C decomposition), computed from item counts; `writeup/01-c2c-note.md` Section 4.1 is read only to assert that the
  generated table equals the note's.
- `experiments/per_item/tier2/{confab_fresh,joint_fresh_key}.jsonl.gz` and
  `experiments/per_item/tier4/{original,retrained}/rc_oracle_n{2,4,8}.jsonl.gz`, through
  `scripts/analysis/verify_per_item.py`: Table 2 and Figure 2 recomputed unrounded.
- `experiments/revision_2026_12_05b/central_comparison.json`: Figure 1 and Table 1 (the central comparison) and the
  Figure 1 data of Appendix B.10; recomputed from `experiments/per_item/` by
  `scripts/analysis/revision_2026_12_05b/central_comparison.py` when the rows are present, and checked for identity.
- `experiments/tier4/cross7000/c1calib_e_n8_s44_step7000.json`: Figure 3 point (c), the seed-44 evaluation at
  step 7,000.
- `experiments/tier4/results.md` ("Generalist recall check" and break-even tables): GPU-h and recall status of the
  generalist rows in Figure 3, and G for Table B2 (checked against the run summaries above).
- `configs/tier4/c1cot4b-n8.yaml` (`early_stop`): the 16 one-hop recall thresholds.

## Rebuild

Rebuild the tables (and the plots, with matplotlib installed):

    python3 writeup/make_figures.py --freeze freeze --out writeup/figures

Table 2, Figure 2 and the Figure 1 data are recomputed from `experiments/per_item/` on the way (about a minute of CPU); the script
stops with exit code 3 if an input is missing or a recomputed value disagrees with its stored summary.

Later results (2026-11-04 onward) are under `experiments/`, next to the README that reports them.
