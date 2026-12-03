# GPU queue jobs (dl385, from 2026-11-28)

Every Callosum GPU job on dl385 goes through the host's GPU queue (owner, 2026-11-28); nothing starts a GPU
process directly. The queue sets `CUDA_VISIBLE_DEVICES` to one card's uuid (or both for `--lanes all`), so these
scripts never set it and always use `cuda` / `cuda:0`. PATH is minimal there: each script sources
`scripts/remote/env.sh` (venv, `HF_HOME`, scratch) itself.

    gpuq submit --lane 0 --project callosum --class normal --nice 10 --after <id> --est-min <min> \
        --name <name> --cwd ~/callosum -- bash experiments/gpuq/<job>.sh
    gpuq status          # gpuq wait <id>, gpuq cancel <id>

`gpuq` (`~/.local/bin/gpuq`) is the queue's one-file client, the entry point tooling's
`docs/gpu-queue-contract.md` gives other projects (2026-12-02; earlier notes called a tooling worktree's
`gpu_queue.py` by path, and that worktree is gone). The client finds the server through
`~/.local/state/gpu-queue/server`. If `gpuq status` says "server unavailable", that file points at a deleted
checkout: tooling reinstalls the client (`gpu_queue.py install-client`); Callosum does not edit it. The client has no
`--lanes all`, so a two-lane job (`scale7b_test.sh`, `scale7b_p2.sh`) calls the server itself:
`python3 "$(cat ~/.local/state/gpu-queue/server)" submit --lanes all --project callosum ...`. Never `--preempt`.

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
| `entity_vector_pre.sh` | one | 30 min | one vector per entity (E2, tier 2, A2 / B2 / C3-soft from the freeze; only small maps are fitted, fp32): A2's single-pass states on joint_train / joint_val_key, the ridge maps and the identity probe per fit seed 0 1 2, the precondition -> `experiments/tier2/entity_vector/pre.json` (exit 4 the precondition fails: E2 void) |
| `entity_vector.sh` | one | 120 min | E2: the MLP per seed, the landmarks (argmax 0.953, C3-soft 0.944 on joint_fresh_key; exit 6 on a miss), every arm and the shuffled-state controls on joint_fresh_key / confab_fresh / joint_val_key, the writer timing at batch 128, the analysis -> `experiments/tier2/entity_vector/summary.json` (exit 4 unless `entity_vector_pre.sh` passed, 5 the 180 min budget was reached: resubmit) |
| `e2_steps.sh` | one | 15 min | E2 diagnostics D4 (tier 2, A2 from the freeze, eval only, fp16): teacher-forced on the true bridge name, the final-norm state after 0..3 name tokens and the residual entering layers 7 / 14 / 21 at step 0, on joint_train / joint_val_key -> `$CALLOSUM_SCRATCH/tier2/entity_vector_diag/states/` (exit 7 step 0 does not match run 2's cache; 124 the 30 min hard stop). The analysis (`tier2_e2_diag.py steps`) is CPU work, run after the job outside the queue |
| `cache_reuse.sh` | one | 120 min | cache reuse between same-base specialists (E3, tier 4 N = 8, retrained specialists + base, eval only): every arm at L = 200 / 800 / 2000, passage seeds 0 1 2, prefill timing, then the analysis -> `experiments/tier4/cache_reuse.json` (exit 3 input missing, 5 the 220 min budget was reached: resubmit, 8 pre-registration not committed) |

The four `scale7b_*` jobs run in that order, each `--after` the one before; each takes `--print` (no GPU). Run book
and pre-registration: `experiments/scale7b/README.md`.

The four `inhibit_*` jobs run in that order (each takes `--print`, no GPU): select `--after` landmarks; the selection
file is committed before `inhibit_test.sh` is submitted (it exits 5 otherwise). Pre-registration and run log:
`experiments/tier2/README.md` ("Two-way inhibition").

`nbest.sh` runs `--after` `nbest_pre.sh` (each takes `--print`, no GPU). Pre-registration:
`experiments/tier4/README.md` ("N-best whole candidates").

`reciprocal.sh` runs `--after` `reciprocal_pre.sh` (each takes `--print`, no GPU). Pre-registration:
`experiments/tier4/README.md` ("Reciprocal handoff (A to B to A)").

`entity_vector.sh` runs `--after` `entity_vector_pre.sh` (each takes `--print`, no GPU): `gpuq submit --lane 0
--project callosum --class normal --nice 10 --est-min 30 --name entvec-pre ... -- bash experiments/gpuq/entity_vector_pre.sh`,
then the same with `--after <its id> --est-min 120 --name entvec` for `entity_vector.sh`. Pre-registration:
`experiments/tier2/README.md` ("Entity vector (E2)").

`cache_reuse.sh` (E3, cache reuse between same-base specialists; `gpuq submit --lane 0 --project callosum --class normal
--nice 10 --est-min 120 --name cachereuse ... -- bash experiments/gpuq/cache_reuse.sh`; budget 2 GPU-h, hard
stop 4): N = 8 retrained specialists and the base, WikiText-103 passages of 200 / 800 / 2000 tokens, every arm,
passage seeds 0 1 2 and the reader's prefill timing, then the analysis -> `experiments/tier4/cache_reuse.json`
(exit 3 an input is missing, e.g. WikiText-103 not in the HF datasets cache; 5 the 220 min budget was reached:
resubmit to resume; 8 the pre-registration is not committed). Takes `--print` (no GPU). Pre-registration:
`experiments/tier4/README.md` ("Cache reuse (E3)").

`e2_steps.sh` (E2 diagnostics D4; `gpuq submit --lane 0 --project callosum --class normal --nice 10 --est-min 15
--name e2steps ... -- bash experiments/gpuq/e2_steps.sh`; budget 0.15 GPU-h, hard stop 0.5): takes `--print` (no
GPU), which also prints the CPU analysis command to run once the states exist. Pre-registration:
`experiments/tier2/README.md` ("E2 diagnostics (descriptive)").
