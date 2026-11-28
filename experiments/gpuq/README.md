# GPU queue jobs (dl385, from 2026-11-28)

Every Callosum GPU job on dl385 goes through the host's GPU queue (owner, 2026-11-28); nothing starts a GPU
process directly. The queue sets `CUDA_VISIBLE_DEVICES` to one card's uuid (or both for `--lanes all`), so these
scripts never set it and always use `cuda` / `cuda:0`. PATH is minimal there: each script sources
`scripts/remote/env.sh` (venv, `HF_HOME`, scratch) itself.

    Q=<the host's gpu_queue.py>
    python3 $Q submit --lane 0 --project callosum --class normal --nice 10 --after <id> --est-min <min> \
        --name <name> --cwd ~/callosum -- bash experiments/gpuq/<job>.sh
    python3 $Q status

| job | lane | est. | what |
|---|---|---|---|
| `cross7000.sh` | one | 60 min | resume the N = 8 constant-epoch seed-44 rerun to step 7,000 (`--stop-step`), then its eval and the generalist calibration of `last/` |
| `entropy_diag.sh` | one | 60 min | soft-handoff entropy-against-identity diagnostic (c3soft `--soft-mode tailperm` / `tailflat`), N = 2, 4, 8, retrained specialists |
| `c2c_seed.sh N 43` etc. | one | 14 h | one extra seed of a C2C capacity control (N, C, L768) with its evals |
| `scale7b_probe_pilot.sh` | one | 80 min | 7B scale check: fp16 / memory / throughput probe of both models, then the 200-row pilot and the budget projection (exit 6 fp16 failed, 8 over 24 GPU-h) |
| `scale7b_cal.sh p1` | one | 90 min | 7B scale check: calibration split, T* / K* selection and the preconditions (exit 4 void, 5 prompts not frozen, 9 T* at the grid's top); needs the prompt freeze committed first |
| `scale7b_test.sh` | all | 330 min | 7B scale check: test split, data seeds 0 1 2, writer on `cuda:0` and reader on `cuda:1`; curves and the reading (exit 4 unless cal passed). One lane works at about 600 min |
| `scale7b_p2.sh` | all | 150 min | 7B scale check: the replication pair's cal and test seed 0 (exit 4 unless P1's cal and its own pass). One lane works at about 270 min |

The four `scale7b_*` jobs run in that order, each `--after` the one before; each takes `--print` (no GPU). Run book
and pre-registration: `experiments/scale7b/README.md`.
