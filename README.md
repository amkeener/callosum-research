# Callosum

Code, configs, synthetic data samples and result summaries for two write-ups:

- *Most of Cache-to-Cache's gain is fine-tuning: capacity controls for KV-cache fusion, and what a single latent
  pass carries* (`writeup/01-c2c-note.md`; arXiv id to follow).
- The main paper on composing frozen specialist language models through a narrow channel versus one generalist
  (`writeup/04-main-paper.md`; arXiv id to follow).

The question: can frozen specialist LLMs joined by a narrow channel replace one larger generalist trained on the
union of their data? The pre-registered plan, with its hypotheses, conditions C1-C8 and gates G0-G4, is
`Callosum Project Plan.md`. Each tier's results and decisions are in `experiments/<tier>/README.md`.

**Status: frozen.** This repository is frozen at this state as of 2026-12-03 and will not receive further results.
Later work on representation repair and on LoRA factual acquisition is being written up separately and is not part
of this repository.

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
freeze/          the result summaries behind every figure and table in the main paper (2026-11-03 freeze)
writeup/         the two papers, the methods reference and appendix, figures and their generator
```

## Checking the numbers

- Figures and tables: `python3 writeup/make_figures.py --freeze freeze --out writeup/figures` rebuilds them from
  the summaries in `freeze/`.
- Calibration results from per-example predictions: `experiments/per_item/` holds compact per-example files for
  tier 2, tier 4, the tail diagnostic and the 7B check; `python3 scripts/analysis/verify_per_item.py` recomputes
  the AURC values, paired differences and bootstrap intervals from those files alone and compares them with the
  committed summaries (`experiments/per_item/README.md`).
- GPU-hours: `experiments/gpu_hours.md`, with runs after the 2026-11-03 freeze in a separate measured ledger.
- Which claims were pre-registered: `writeup/05-methods-appendix.md`, A.7.

## Hardware and environment

Everything ran on one Quadro RTX 6000 (24 GB, Turing: no bf16, so every recipe is fp16 with GradScaler and fp32
bridge weights) in about 318 GPU-hours. The host is called `dl385` in scripts and logs, and the dev laptop is called
`yoga`. In logs and READMEs, `~/callosum`, `./scratch` (the run scratch, `$CALLOSUM_SCRATCH`) and `/path/to/...` stand for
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
