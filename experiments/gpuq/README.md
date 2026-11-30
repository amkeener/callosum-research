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
| `inhibit_landmarks.sh` | one | 20 min | two-way inhibition (tier 2, A2 / B2 from the freeze, eval only): R0 / R-hide / text / each part alone on the selection split, R0 against the frozen C3-soft landmarks, the Q-gates (exit 4 Part R void, 5 only Q-d failed: Part P void, 6 landmarks not reproduced, 8 pre-registration not committed) |
| `inhibit_select.sh` | one | 30 min | two-way inhibition: T, (k, tau) per gate, lam on the selection split -> `experiments/tier2/inhibition/select.json` (exit 4 unless the landmark job left Part R open); commit that file before the test |
| `inhibit_test.sh` | one | 60 min | two-way inhibition: every Part R and Part P arm on the test splits, three derangement seeds, the analysis and the reading (exit 4 void, 5 select.json missing or not committed) |
| `inhibit_tier4_p.sh` | one | 30 min | two-way inhibition: tier 4 N = 2 replication of Part P on both specialist sets (orig, u) |
| `nbest_pre.sh` | one | 15 min | n-best whole candidates (E1, tier 4, retrained specialists, eval only): beam candidates on the validation splits, N = 2, 4, 8, and the precondition -> `experiments/tier4/nbest_pre.json` (exit 4 the precondition fails: E1 void) |
| `nbest.sh` | one | 200 min | n-best whole candidates: the paper's arms, nbest-k1 / marginal / embed / text at k = 2, 3 and the shuffled-alternatives controls (seeds 0 1 2) under oracle routing, then the trained routers on confab, then the analysis -> `experiments/tier4/nbest.json` (exit 4 unless `nbest_pre.sh` passed, 5 the 300 min budget was reached: resubmit to resume) |
| `reciprocal_pre.sh` | one | 8 min | reciprocal handoff (A to B to A, tier 4 N = 2 three-hop chains, both specialist sets, oracle routing, eval only): the integrity unit and the precondition arms on the 3-hop validation rows -> `experiments/tier4/reciprocal_pre.json` (exit 4 the preconditions fail: void; 7 an identity arm does not reproduce its reference) |
| `reciprocal.sh` | one | 15 min | reciprocal handoff: the integrity unit against the frozen predictions, then every per-handoff arm and the shuffled controls (seeds 0 1 2) on `n2_joint_test3`, then the analysis -> `experiments/tier4/reciprocal.json` (exit 4 unless `reciprocal_pre.sh` passed, 5 the 90 min budget was reached: resubmit, 7 integrity) |

The four `scale7b_*` jobs run in that order, each `--after` the one before; each takes `--print` (no GPU). Run book
and pre-registration: `experiments/scale7b/README.md`.

The four `inhibit_*` jobs run in that order (each takes `--print`, no GPU): select `--after` landmarks; the selection
file is committed before `inhibit_test.sh` is submitted (it exits 5 otherwise). Pre-registration and run log:
`experiments/tier2/README.md` ("Two-way inhibition").

`nbest.sh` runs `--after` `nbest_pre.sh` (each takes `--print`, no GPU). Pre-registration:
`experiments/tier4/README.md` ("N-best whole candidates").

`reciprocal.sh` runs `--after` `reciprocal_pre.sh` (each takes `--print`, no GPU). Pre-registration:
`experiments/tier4/README.md` ("Reciprocal handoff (A to B to A)").
