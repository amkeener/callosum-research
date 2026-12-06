# Callosum

Code, configs, synthetic data samples and result summaries for two write-ups:

- *Most of Cache-to-Cache's gain is fine-tuning: capacity controls for KV-cache fusion, and what a single latent
  pass carries* (`writeup/01-c2c-note.md`).
- The main paper, *When Do Soft Handoffs Help? Confidence, Fidelity, and Selective Risk in Language Model
  Composition* (`writeup/04-main-paper.md`, with its methods appendix and Appendix B in
  `writeup/05-methods-appendix.md` and its claim-to-evidence matrix in `writeup/06-claim-evidence.md`). The 2026-12-03 public freeze carried it under an earlier title, before the 2026-12-05 restructure.

The question: can frozen specialist LLMs joined by a narrow channel replace one larger generalist trained on the
union of their data? The pre-registered plan, with its hypotheses, conditions C1-C8 and gates G0-G4, is
`Callosum Project Plan.md`. Each tier's results and decisions are in `experiments/<tier>/README.md`.

**Status and provenance.** Three dates matter here.

- *2026-11-03, results freeze.* The result summaries behind the figures and tables (`freeze/`) come from the
  project's results freeze of that date, plus one later run summary that `freeze/README.md` identifies as
  post-freeze. Runs after the freeze are recorded in their tier READMEs with their dates; those submitted through
  2026-11-30 are also in a separate post-freeze ledger in `experiments/gpu_hours.md`.
- *2026-12-03, historical public freeze.* The first public state of this repository is preserved unchanged under
  the tag `public-freeze-2026-12-03`. It no longer receives changes.
- *2026-12-05, revision.* This version revises that release after independent audits of the manuscript and the
  export. It corrects wording, methods descriptions and documentation, and adds analyses that are CPU computations
  on rows and summaries that already existed, labelled post hoc where they appear. Dated correction sections in the
  papers record what changed and from which version; registered verdicts and historical readings are kept as
  written.

Later work on representation repair and on LoRA factual acquisition is written up separately and is not part of
this repository.

## Layout

```
callosum/        package: models/ bridge/ train/ data/ eval/
configs/         one YAML per condition x tier x k; run name = condition-tier-k-seed
data/            generator manifests and small samples of each synthetic tier
experiments/     per-tier READMEs, launch scripts, stage logs, result JSONL summaries
  c2c/           the Cache-to-Cache reproduction and capacity controls (patches against thu-nics/C2C)
tests/           CPU-safe unit tests; CUDA tests are marked `cuda` and skipped without a GPU
scripts/dl385/   environment bootstrap, fp16 smoke test, diagnostic probes cited in the READMEs
scripts/remote/  rsync + ssh helpers for a remote GPU host (copy hosts.example.yaml to hosts.yaml)
scripts/analysis/ the analysis scripts the papers name (bootstrap intervals, equivalence, per-item export)
freeze/          the result summaries behind the figures and tables of the main paper and its appendix (2026-11-03 freeze subset)
writeup/         the two papers, the methods reference and appendix, figures and their generator
```

## Checking the numbers

- Figures and tables: `python3 writeup/make_figures.py --freeze freeze --out writeup/figures` rebuilds them from
  the 51 versioned summaries in `freeze/` (listed with their provenance in `freeze/README.md`) and from the
  tracked files under `experiments/` and `configs/` that `freeze/README.md` lists (Table 3, the C2C decomposition, is computed from
  `experiments/c2c/` and checked against the C2C note's table). It needs Python 3.10 or later (standard library
  only), and matplotlib for the four plots (without matplotlib it writes the data tables only). Table 2, Figure 2 and the Figure 1 data are recomputed from the per-example files on the way (about
  a minute of CPU). The script stops with exit code 3 if an input is missing or a recomputed value disagrees with
  its stored summary. The eight `.md` tables and data files are reproduced byte for byte; the PNG files are
  byte-identical only under the same matplotlib version and fonts (3.11.2 here).
- Selective-prediction (AURC) results from per-example predictions: `experiments/per_item/` holds compact
  per-example files for tier 2, tier 4, the tail diagnostic and the 7B check;
  `python3 scripts/analysis/verify_per_item.py` recomputes the AURC values, paired differences and bootstrap
  intervals from those files alone and compares them with the committed summaries
  (`experiments/per_item/README.md`). It needs the Python standard library only, no GPU, and takes about ten
  CPU-minutes (`--jobs 4` to spread it over cores).
- GPU-hours: `experiments/gpu_hours.md`, with runs after the 2026-11-03 freeze in a separate measured ledger.
- Which claims were pre-registered: `writeup/05-methods-appendix.md`, A.7; each claim's evidence and status:
  `writeup/06-claim-evidence.md`.

## What these checks establish, and what they do not

- **Numerical reproduction, not experimental replication.** The commands above recompute the displays, the AURC
  values, paired differences and bootstrap intervals from the published summaries and per-example rows. They check
  the arithmetic and the reporting given the trained models' outputs. They are not an independent replication of
  the experiments: nothing is retrained or re-run, checkpoint and score choices are taken as recorded, and the
  bootstrap draws condition on the supplied predictions. Retraining the specialists, bridges or generalists needs
  the GPU environment below and the data generators in `callosum/data/`, and was not part of these checks.
- **Rows versus summaries.** Per-example rows are public for tier 2, tier 4, the tail diagnostic and the 7B check
  (`experiments/per_item/`, hashes in `MANIFEST.json`); results computed from them can be recomputed. Other
  results, including the C2C tables, some inputs of Figure 3 and the tier 1 numbers, are public only as summaries
  (`freeze/`, the JSON files under `experiments/`, and tables in the run records): the displays regenerate from
  them, but the summaries cannot be re-derived here.
- **Private-only provenance and missing artifacts.** Checkpoints, full generations, raw training logs and the
  host's queue records are not public; neither are some per-example files, listed in `experiments/per_item/README.md`
  under "What is not included" (for example the test rows of the tier 4 temperature extension, the n-best
  per-candidate posterior, some selection sweeps and the trained-router n-best rows). Some early prompt-position
  probes survive only as tables in the run log. Where a paper or run record cites the private results freeze, a
  private commit or a queue record, that source is private provenance: the public repository carries the summary
  it supports, or says that the input is not public. The same holds for drafting and planning files that the run records
  and papers cite but this repository does not carry: build plans under `specs/plan/` (`plan-adw-*`), working notes
  under `research/`, the drafting outline and writer brief (`writeup/00-outline.md`, `writeup/02-writer-brief.md`)
  and host notes (`CLAUDE.md`). The two earlier claim-to-evidence matrices (2026-12-04 and 2026-12-05) are also
  private; `writeup/06-claim-evidence.md` states their mapping and each finding's final disposition. Each such pointer records where a decision or fact was first written; the public
  source of the fact is the run record, configuration or summary beside it.
- **Test suite and git.** `pytest -m "not cuda"` is meant to run in a git checkout of this repository. In an
  archive without git metadata the numerical commands above still work, the tier 1 data test reads the shipped
  manifest instead of the committed one, and the check that no `freeze/` input is git-ignored is skipped.

## Hardware and environment

The GPU work ran on Quadro RTX 6000 cards (24 GB, Turing, no bf16) in one host with two such cards. GPU-hours are
card-hours, one card per recorded job; some jobs overlapped across the two cards. The total through the 2026-11-03
results freeze is about 318 GPU-h, of which about 106 are measured and the rest README figures, derived values and
one residual; about 78 more are recorded through 2026-11-30, and some spend is unmetered or later
(`experiments/gpu_hours.md`; main paper, "Models and compute"). Turing has no bf16, so published bf16 recipes were
adapted, and precision differs by recipe (`writeup/05-methods-appendix.md`, A.2): the specialists and the N = 8
router trained in pure fp32; the N = 2 and 4 routers, full fine-tunes, kept fp32 master weights under fp16
autocast with a GradScaler; bridges, gates, LoRA generalists and the C2C projectors and LoRAs trained fp32
parameters on a frozen fp16 model with a GradScaler and no autocast. The host is called `dl385` in scripts and
logs, and the dev laptop is called `yoga`. In logs and READMEs, `~/callosum`, `./scratch` (the run scratch, `$CALLOSUM_SCRATCH`) and `/path/to/...` stand for
the original host paths.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pytest -m "not cuda"
```

`scripts/dl385/bootstrap-env.sh` builds the GPU environment (torch 2.9.1+cu128) and `scripts/dl385/smoke_fp16.py`
is the G0 hardware check.

## Licence

Apache-2.0 (`LICENSE`). The C2C patches under `experiments/c2c/` apply to thu-nics/C2C, which keeps its own licence.

This repository is a one-way export of a private working repository; each commit names its source commit.
