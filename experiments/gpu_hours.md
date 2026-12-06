# GPU-hours: the single table (frozen 2026-11-03)

One source for the paper's cost numbers. Every row cites the file and line it came from; numbers are marked
**m** (measured: a trainer `gpu_hours` / `gpu_hours_train` field or an eval row's `gpu_hours`), **p** (README
prose, itself usually a copy of a trainer field, sometimes a chain's wall-clock), **d** (derived here from recorded
rates or counts; the arithmetic is in the row), or **e** (an estimate from a stage-file header or plan, used only
where nothing else exists). Measured beats prose where both exist; disagreements are noted in the row. GPU-h is
wall-clock on one RTX 6000 as the trainer records it (`callosum/train/budget.py`, "wall-clock x 1 GPU",
`specs/plan/completed/plan-adw-phase1-tier1-bridge.md:171`); phase 0 uses the C2C harness's own timing.

Not in this table: CPU work (data generation, the E split re-analysis, collect scripts), llama judge time, and
anything run on yoga.

## 1. Cached vs uncached paths: what the words mean here

The distinction is the **writer-step KV cache** in the composed model, not the HF model cache on NVMe and not tier
3's SigLIP feature cache (`scripts/dl385/_tier3_cache_features.py`, a different thing). Definition, quoted:

- `callosum/bridge/composed.py:69-70`:
  `self.step_kv_cache = True  # token steps reuse the prompt pass's KV cache (one 1-token forward per step);`
  `# False = the reference path that re-runs the whole prefix every step`
- `callosum/eval/tier1_eval.py:165-166`: `--no-step-cache`, help text "writer steps re-run each prefix (the
  pre-2026-10-28 path) instead of reusing the prompt cache"; the eval row carries `"step_cache": not a.no_step_cache`
  (`tier1_eval.py:269`). `scripts/dl385/_tier2_pipeline.py:41,59,62` has the same switch (condition suffix `-nocache`).
- Introduced by commit `83a3dbd` (2026-10-28 16:02 UTC): `experiments/tier1/README.md:1337-1349` ("Efficiency pass"):
  "Token writer steps now reuse the prompt pass's KV cache (`ComposedModel.step_kv_cache`, one 1-token forward per
  step instead of re-running each prefix; reference path kept) ... `write_all` 4.32 -> 1.89 s (2.29x) [T = 1]; ...
  14.56 -> 4.96 s (2.94x) [T = 4] ... Tier 2 configs set `eval_batch: 512`; tier 1 numbers stay as recorded.
  Continuous steps are not cached yet."
- `experiments/tier2/README.md:49-57`: "Every tier 2 run uses the cached step path (token and, from 2026-10-29,
  continuous steps reuse the prompt KV cache) and eval batch 512; tier 1 numbers came from the uncached path, so
  GPU-hours do not compare across tiers unadjusted." The equivalence check (`stages/cache_check.txt`, 2026-10-29
  06:42 UTC): accuracy identical or within 0.0011 on every checked arm; predictions differ on 1-38 rows of 1788-2000
  (fp16 near-ties).

So: **uncached** = every tier 1 writer-step arm (phase 1b, all trained before or during 2026-10-28, continuous steps
never cached at tier 1); **cached** = every tier 2 step run (trained C3 and the training-free C3-soft / argmax /
C6 evals); **n/a** = runs with no writer steps (specialists, generalists, LoRA controls, single-pass bridges, the C2C
harness, tier 3), and tier 4's composition evals, which decode through `callosum/eval/chain.py:191`
(`past_key_values=cache, use_cache=True`, HF's own generation cache; the `step_kv_cache` switch is not on that path).

What the adjustment is worth, and what is missing (`writeup/00-outline.md:152-170`): the only measured speed-ups are
on `write_all` (2.29x at T = 1, 2.94x at T = 4); **no end-to-end training epoch was re-timed on the cached path**,
so the uncached tier 1 step arms carry a bound, not an adjusted number (c3steptf 0.82 GPU-h uncached; >= 0.35 if the
writer pass were the whole step (Corrected 2026-12-04 (crosswalk, chunk B): first printed >= 0.36; 0.8208 / 2.29 = 0.358, and a lower bound is rounded down), `00-outline.md:160`). No row below is converted; the path column says which side of
the line a number sits on, and the cost claims in the write-up use no step-path arm (the break-even numbers are
single-pass bridges, specialists and generalists, `00-outline.md:166-168`).

A record gap worth knowing: **no row in the committed `results.jsonl` files carries the `step_cache` flag.** The
tier 1 file (gitignored, `.gitignore:72`; last row 2026-10-26T20:35Z) predates the flag and holds no phase 1b
rows; the tier 2 file (9 rows, 2026-10-29T04:02Z, the specialist A evals) was written by the train loop's eval, not
`tier1_eval.py`. The path assignments above therefore rest on dates and the READMEs, not on the flag.

## 2. The table

Path: **U** = uncached step path, **C** = cached step path, **n/a** = no writer steps / other code path. Basis: m / p / d / e as above.

| phase | item | runs x seeds | GPU-h each | total GPU-h | path | basis | source |
|---|---|---|---|---|---|---|---|
| **0 C2C** | A: released fuser, eval only (receiver, sharer, rosetta, rosetta `include_response`, two_stage; 4 / 4 / 4 / 3 / 3 sets) | 18 evals | 0.06-12.42 | 26.513 | n/a | m | `experiments/c2c/results.jsonl` rows `approach: A` (gap row 26.513) |
| 0 | T: self two-stage eval (3 sets) | 3 evals | 0.60 / 9.40 / 1.54 | 11.539 | n/a | m | `results.jsonl` `T control` |
| 0 | E: eval-time shuffled sharer, released fuser (4 sets) | 4 evals | 0.07-1.73 | 2.931 | n/a | m | `results.jsonl` `E control` |
| 0 | C: 10 % fp16 projector retrain | 1 x 2 (s42, s43) | 12.15 / 12.1 | 24.25 | n/a | p | `experiments/c2c/README.md:418,441` |
| 0 | C: rosetta evals (3 sets per seed) | 6 evals | | 2.157 | n/a | m | `results.jsonl` `C gap` rows |
| 0 | S: self-fusion (0.6B copy as sharer) | 1 x 2 | 12.57 / 11.81 | 24.38 | n/a | p | `README.md:229-231` |
| 0 | S: evals | 6 evals | | 2.251 | n/a | m | `results.jsonl` `S control` rows |
| 0 | N: train-time shuffled sharer | 1 x 1 (s42) | 11.6 | 11.6 | n/a | p | `README.md:388` |
| 0 | N: evals | 3 evals | | 1.099 | n/a | m | `results.jsonl` `N control` |
| 0 | L768: rank-768 LoRA on the receiver | 1 x 2 | 7.42 / 7.42 | 14.84 | n/a | p | `README.md:283` |
| 0 | L768: evals (merged, receiver mode) | 6 evals | | 1.725 | n/a | m | `results.jsonl` `L control r768` |
| 0 | L32: rank-32 LoRA | 1 x 2 | 7.67 / 6.92 | 14.59 | n/a | p | `README.md:306` |
| 0 | L32: evals | 6 evals | | 1.716 | n/a | m | `results.jsonl` `L control r32` |
| 0 | L32-full: r32 at 500k samples, preemptible, **not finished** (stopped by the 2026-10-30 reboot, not restarted); Corrected 2026-12-04 (crosswalk, chunk H): stale, the run was resumed and finished on 2026-11-05 (`c2c/README.md` "L32-full result"); its spend is still unrecorded | 1 x 1 | est. ~72 at completion | **unknown spent** | n/a | e | `README.md:366-367`; `writeup/01-c2c-note.md:423` |
| 0 | L32-full step-178 curve evals (3 sets) | 3 evals | | not recorded | n/a | - | `experiments/c2c/raw/L-receiver-*-r32full-step178/*_summary.json` (no `gpu_hours` field) |
| 0 | incident: S s42 + s43 died at the step-100 save (NameError, perf patch v2) | 2 | 6.5 | 13.0 lost | n/a | p | `README.md:489-491` |
| 0 | incident: N `--source-shuffle batch` identity run, stopped after 25 min | 1 | 0.4 | 0.4 lost | n/a | d (25 min) | `README.md:376-384` |
| 0 | incident: ceval two_stage killed for A and T (4254 and 2028 of 12342 items at 6-7 s/item) | 2 | 7.7 / 3.7 | 11.4 lost | n/a | d (items x 6.5 s) | `README.md:252-256` |
| 0 | probes: memory probe (batch 16/8/4/2 OOM), perf probes (4 x 3-step at ~232 s/step), py-spy | ~6 | ~0.2 | ~0.8 | n/a | d (rough) | `README.md:406-411,452-470,475-486` |
| 0 | E split by answer length (CPU re-analysis) | - | 0 | 0 | n/a | p | `README.md:514` |
| **1 tier 1** | G0(a) CUDA tests + fp16 smoke (chain `g0`, 15:00-15:11 UTC) | 1 | 0.18 | 0.18 | n/a | d (wall) | `experiments/tier1/README.md:8-13` |
| 1 | G0(b) C3 k=16 on two base 0.6B (`g0b`) | 1 x 1 | 0.161 | 0.161 | n/a | m (0.1606) | `README.md:16`; `experiments/tier1/summary.jsonl` `g0b` |
| 1 | debug probes: `debug_fp16*`, `debug_memo`, `debug_memo100`, `probe` (step 12) | ~6 | minutes-1 h | **not recorded** | n/a | - | `experiments/tier1/stages/debug_*.txt`, `probe.txt` |
| 1 | `debug_memo_v7` memorisation probes | 1 chain | | ~0.8 | n/a | e | `stages/debug_memo_v7.txt:4` |
| 1 | specialist A, attempt 1 (fp16, killed at step ~8000 of 9360) | 1 | | **not recorded** | n/a | - | `README.md:19-21` |
| 1 | specialist A, attempt 2 (fp32, killed at step 2400, 1.06 s/step) | 1 | 0.71 | 0.71 | n/a | d (2400 x 1.06 s) | `README.md:22-23` |
| 1 | specialist A (2k keys, v3) | 1 x 1 | 0.146 | 0.146 | n/a | m (0.1455) | `README.md:39`; `results.jsonl` `specialist-a` |
| 1 | specialist B, attempt 1 (OOM in pre-flight) | 1 | ~0 | ~0 | n/a | p | `README.md:44-45` |
| 1 | specialist B, attempt 2 (stopped at step 4000) | 1 | 0.98 | 0.98 | n/a | d (4000 x 0.88 s/step from attempt 3) | `README.md:69-70,84` |
| 1 | specialist B, attempt 3 (data v3, 10 epochs) | 1 x 1 | 1.91 | 1.91 | n/a | m (1.9103) | `README.md:84` |
| 1 | specialist B, attempt 4 (data v4; the B used by every later arm) | 1 x 1 | 1.04 | 1.04 | n/a | m (1.0446) | `README.md:113` |
| 1 | C6 text baselines (two eval chains, v3 and v4) | 2 evals | ~0.08 | ~0.1 | n/a | p ("about 5 min") | `README.md:90,110` |
| 1 | specialist A-inline (v4) | 1 x 1 | 0.27 | 0.27 | n/a | m (0.2678) | `README.md:210` |
| 1 | decisive arms: C3 k=16, shuffled C3, C7 (3 epochs) | 3 x 3 | 0.12 / 0.12 / 0.16 | 1.23 | n/a | m (0.1245 / 0.1246 / 0.1619) | `README.md:144`; `summary.jsonl` `c3`, `c3shuf`, `c7` |
| 1 | C3 k=16 at 20 epochs (`c3long`) | 1 x 1 | 0.84 | 0.84 | n/a | m (0.8383) | `README.md:196` |
| 1 | `c3_fixed`: C3 + shuffled on the standardised bus | 2 x 1 | ~0.12 | ~0.25 | n/a | d | `README.md:227-235`; `results.jsonl` `c3` s42 second row 0.1248 |
| 1 | `c3_diag`: c3xfer, c3xfer-lowlr, c3lr | 3 x 1 | 0.053 / 0.053 / 0.127 | 0.23 | n/a | m | `summary.jsonl` `c3xfer`, `c3xfer-lowlr`, `c3lr` |
| 1 | `c3_mix` chain: c3xfer-long, c3mix, c3shufmix (+ one overflowed 40-epoch run) | 3 x 1 (+1 failed) | 0.20 / 0.49 / 0.49 | ~1.4 | n/a | p (m 1.19 + failed run) | `README.md:251-256`; `summary.jsonl` |
| 1 | `c3_v2` chain: c3v2, c3shufv2 (+ C7, probes) | 2-3 x 1 | 0.45 / 0.46 | ~1.6 | n/a | p (m 0.91 + rest) | `README.md:409`; `summary.jsonl` |
| 1 | `c3_aux` aux-only check (c3aux + forced evals) | 1 x 1 | 0.159 | 0.3 | n/a | p (m 0.1591) | `README.md:491` |
| 1 | activation / cross-depth / class-mean patching probes, v2 ladder and overfit diagnostics (forward-only) | ~6 | minutes | **not recorded** | n/a | - | `README.md:298,536,562`; `stages/c3v2_*.txt` |
| 1 | v7 specialists attempt 1 (A-inline 30 ep, B v7) | 2 x 1 | 0.86 / 0.50 | 1.4 | n/a | p (m 0.8589 / 0.4992) | `README.md:661-666` |
| 1 | v7 specialists attempt 2 (A-inline lr 1e-5) + text channels | 1 x 1 | 0.13 | ~0.4 | n/a | p / e | `README.md:699-700`; `stages/specialists_v7b.txt:2` |
| 1 | `c3_v7` part 1 (probes, training-free pipeline, c3cbaux 0.134, first C3 overflowed fp16) | chain 18:38-19:53 UTC | | ~1.25 | n/a | d (wall) | `README.md:706`; `summary.jsonl` `c3cbaux` |
| 1 | `c3_v7b`: c3shufv4, c3v4, c7v3 | 3 x 1 | 0.46 / 0.46 / 0.54 | 1.6 | n/a | p (m 1.45) | `README.md:757,772`; `summary.jsonl` |
| 1 | `c3_v7c`: c3v4e, c3v4nc, c3v4st, two-stage, eval shuffle, probes | 3 x 1 | 0.45 / 0.45 / 0.46 | 1.5 | n/a | p (m 1.36) | `README.md:800` |
| 1 | `c3_v7d`, `c3_v7e` probes (forward-only, ~10 min each) | 2 | ~0.17 | ~0.33 | n/a | e | `stages/c3_v7d.txt:2`, `c3_v7e.txt:3` |
| 1 | `c3_v7f`: pure codebook write (c3cbaux forced modes + arm) | 1 x 1 | | 0.6 | n/a | p | `README.md:899` |
| 1 | *anchor:* "Tier-1 GPU-h used: ~18.6" at 2026-10-25 22:15 UTC (sum of the rows above through `c3_v7b` = 18.3) | | | 18.6 | | p | `README.md:798` |
| 1 | `closure_1`: c3shufal, c3al, c3alst s42 + probes | 3 x 1 | 0.43 | 1.3 | n/a | p (m 1.29) | `README.md:937,944`; `summary.jsonl` |
| 1 | `closure_2`: c3shufal s43-44, c3al s43-44, c7v3 s43-44, c7al s42-44, eval shuffles | 10 runs | 0.43 / 0.43 / 0.54 / 0.53 | 4.7 incl. evals | n/a | p (m train 4.39) | `README.md:995,1003-1006,1034-1040` |
| 1 | `closure_3` + `closure_3b`: C1 budget (i) s42-44, C1 budget (ii) s42 (`c1b`), memory probe | 4 runs | 0.43 x 3 / 1.60 | 3.1 | n/a | p (m 0.4301 / 1.6001) | `README.md:1023,1041-1042` |
| 1 | incident: NVMe filled 16:35-19:30 UTC 2026-10-26; c1b died at step ~5760, resumed from checkpoint-5000 (budget clock restored, so the redone 760 steps are **not** in c1b's 1.60) | 1 | | **not quantified** | n/a | - | `README.md:1023`; `stages/closure_3b.txt:1-3` |
| 1 | `closure_5`: C8 BTX merge | 1 x 1 | 0.42 | 0.6 | n/a | p (m 0.4189) | `README.md:1043`; `stages/closure_5.txt` |
| 1 | `c1_lr` diagnostic: LoRA r256 on a_train, 3 lrs | 3 x 1 | 0.25 | 0.75 | n/a | p | `README.md:1106-1110` |
| 1 | `c1_rerun`: c1lr budget (i) s42-44, c1blr budget (ii) s42, c1memo-lr2e4 | 5 runs | 0.43 x 3 / 1.60 / 0.25 | 3.14 | n/a | p (stage: 3.1) | `README.md:1113-1127`; `stages/c1_rerun.txt:3` |
| 1 | `c1blr_seeds`: c1blr s43-44 | 1 x 2 | 1.60 | 3.2 | n/a | p | `README.md:1137`; `stages/c1blr_seeds.txt:2` |
| 1 | H2 wide arm `h2_wide`: c3alw s42-44 + c3shufalw s42 | 4 runs | 0.51 | 2.0 | n/a (single pass) | p | `README.md:1387,1392` |
| **1b writer steps** | `step_probe` (training-free go/no-go) | eval | | 0.1 | U | p ("5 minutes of card time") | `README.md:1426,1473` |
| 1b | `step_check` (untrained step bridge, G0 on steps) | eval | | ~0.05 | U | e | `stages/step_check.txt:2` |
| 1b | `step_arms` s42: c3step 0.82, c3alv4 0.44 (no steps), c3shufstep 0.82, c7v4 0.55 (no steps) | 4 x 1 | see item | 2.63 | U (c3step, c3shufstep); n/a (c3alv4, c7v4) | p (chain "~2.6") | `README.md:1476,1484-1490` |
| 1b | `step_seeds`: c3step s43-44, c3shufstep s43-44 | 2 x 2 | 0.82 | 3.28 | U | d (4 x 0.82; stage est. 2.4) | `README.md:1486,1537-1539`; `stages/step_seeds.txt:2` |
| 1b | `step_seeds5`: c3step s45-46 | 1 x 2 | 0.82 | 1.64 | U | d (stage est. 1.7) | `README.md:1559-1570`; `stages/step_seeds5.txt:1` |
| 1b | `step_tf`: c3steptf s42-46 + c3shufsteptf s42 | 6 runs | 0.82 | 4.92 | U | p ("0.82 GPU-h each") | `README.md:1541-1550` |
| 1b | `step_cont` first attempt: c3shufctf s42 (raw feed) clean, c3ctf s42 non-finite after teacher forcing | 2 x 1 | ~1.2 | 2.4 | U | p | `README.md:1288-1291` |
| 1b | `step_rest`: c7vb (C7 at budget ii) 1.60, c3steptf1 s42-46 (5 x 0.82), v4 text landmarks | 6 runs + evals | | 5.8 | U (c3steptf1); n/a (c7vb) | p | `README.md:1229,1247` |
| 1b | `step_cont2` + `step_cont3`: c3ctf s42-46 (1.20-1.22 each), c3shufctf s42 (normed feed) | 6 runs | 1.22 / 1.2 | 7.3 train | U (continuous, never cached at tier 1) | p | `README.md:1316-1326,1331` |
| 1b | `step_cache` efficiency pass (equivalence + timing, eval batch check) | eval | | 0.1 | both (the check itself) | p | `README.md:1337` |
| 1b | `kv_handoff` (LatentMAS-style KV handoff, training-free) | eval | | 0.05 | n/a | p | `README.md:1351` |
| 1b | `t2_regress`, `l32_checkpoint`, `l32_partial` (side-file evals) | 3 evals | minutes | **not recorded** | C (t2_regress) / n/a | - | `stages/t2_regress.txt`, `l32_*.txt` |
| **2 tier 2** | specialists A, B | 2 x 1 | 0.34 / 1.37 | 1.71 | n/a | p (m A 0.3369) | `experiments/tier2/README.md:62-70`; `experiments/tier2/summary.jsonl` |
| 2 | step probe (go/no-go, training-free) | eval | | **not recorded** | C | - | `stages/step_probe.txt` |
| 2 | C3 `c3step`, five seeds (`controls` + `c3`) | 1 x 5 | 0.355-0.362 | 1.80 | C | p | `README.md:145-146`; `Callosum Project Plan.md:124` |
| 2 | shuffled control `c3shufstep` s42-44 | 1 x 3 | ~0.37 | 1.10 | C | p | `Callosum Project Plan.md:124` |
| 2 | evals to 2026-10-29 (landmarks, C6, pipeline, distractor splits) | many | | ~1.5 | C | p | `Callosum Project Plan.md:124` |
| 2 | diagnosis (`diag`: patch ladder, head accuracy; eval only) | ~15 evals | | ~0.5-1 | C | e | `stages/diag.txt:1` |
| 2 | A2 (s0), B2 (confirmation specialists) | 2 x 1 | 0.340 / 1.516 | 1.856 | n/a | p | `README.md:621` |
| 2 | A2 seed 1 (`a2seed`) | 1 x 1 | ~0.34 | ~0.34 | n/a | d (by analogy with A2 s0) | `README.md:358` (no hours stated) |
| 2 | training-free fix arm: `softtf` design runs (two, the first discarded for the hide-gate bug), `confirm`, `calib` (C6-tau, risk-coverage), `hidegate`, `cache_check`, `b3regress`, `rescore_2x2` | ~40 evals | | **not recorded** | C | - | `README.md:233-260,355-372,421-468`; `stages/softtf.txt`, `confirm.txt`, `calib.txt`, `cache_check.txt` |
| 2 | two-gate H3: h3c3 s42-44 | 1 x 3 | 0.083 | 0.25 | C | p | `README.md:648` |
| 2 | two-gate H3: h3c5 s42-44, h3shuf s42 | 1 x 3 + 1 | ~0.083 | ~0.33 | C | d (same recipe as h3c3; hours not stated) | `README.md:421-440` |
| 2 | h3c3half s42 (half-open write gate) | 1 x 1 | ~0.083 | ~0.08 | C | d | `README.md:492-501` |
| 2 | H3 balanced arm: h3c3bal s42-44 + h3shufbal s42 | 1 x 3 + 1 | 0.125-0.127 | ~0.50 | C | p | `README.md:648,655` |
| 2 | B3 (round-trip specialist, failed its gate) | 1 x 1 | 2.47 | 2.47 | n/a | p | `README.md:512` |
| 2 | B3r (retrain, early stop at step 1500) | 1 x 1 | 0.466 | 0.466 | n/a | p | `README.md:520` |
| 2 | C1 at budget (ii), one-step (`c1bsoft`) s42 | 1 x 1 | 1.860 | 1.86 | n/a | p | `README.md:620-622` |
| 2 | C1-CoT at budget (ii) s42-44 | 1 x 3 | 1.86 | 5.58 | n/a | p | `README.md:569,579,665` |
| 2 | C1-CoT calibration (`c1calib`), tier 2 2x2 re-score (`_tier2_rescore_2x2.py`) | evals | | **not recorded** | C | - | `README.md:590-605`; `experiments/tier4/README.md:255-262` |
| 2 | planned, **no record of a run**: C7, C8 (`baselines.txt`), c3wide / C4 (`h2.txt`), tier 2 c3ctf (`ctf.txt`), tap sweep (`taps.txt`), c3dis / c5dis (`h3.txt`, superseded) | - | - | 0 (assumed not run) | - | - | stage files exist; no README numbers; G2 criterion 3 superseded (`README.md:614`) |
| **3 tier 3** | SigLIP pass-1 feature cache (`_tier3_cache_features.py`) | 1 | | **not recorded** | n/a | - | `stages/stage1a.txt:7,11`; plan est. 2 (`specs/plan/plan-adw-phase3-tier3-vision.md:250`) |
| 3 | C2 landmarks (plain, slotted, slotted + hide 1), c2hid at lr 0 | evals | | small, in "landmarks" below | n/a | p | `experiments/tier3/README.md:17,22-24,98-111` |
| 3 | C7 blind control, 2-epoch s42 | 1 x 1 | 0.43 | 0.43 | n/a | p | `README.md:18` |
| 3 | C8-LLaVA, 2-epoch s42 | 1 x 1 | 0.954 | 0.954 | n/a | p | `README.md:19` |
| 3 | learned blank placeholder | 1 x 1 | 0.03 | 0.03 | n/a | p | `README.md:66` |
| 3 | C7 blind control, 4-epoch s42 | 1 x 1 | 0.93 | 0.93 | n/a | p | `README.md:111` |
| 3 | C8-LLaVA, 4-epoch s42 (attribute bar +21.1) | 1 x 1 | 1.998 | 1.998 | n/a | p | `README.md:98` |
| 3 | incident: dl385 reboot 08:01 UTC 2026-10-30 interrupted C8 at checkpoint-4000 of 5124, resumed | 1 | | **not quantified** | n/a | - | `stages/stage1a2.txt:1-2` |
| 3 | *anchor:* "about 4.5 GPU-h spent (C7 0.93, C8 2.0, earlier 2-epoch runs 1.4, blank 0.03, landmarks)" | | | 4.5 | | p | `README.md:111` |
| **4 tier 4** | specialists d0-d7 (B3r recipe, fp32, early stop) | 8 x 1 | 0.117-0.264 | 1.404 | n/a | m | `experiments/tier4/pulled/runs/spec-d{0..7}-tier4-s0/summary.json`; `README.md:24-35`; `results.md:5-14` |
| 4 | specialists retrained with 3x unknown rows, d0u-d7u | 8 x 1 | 0.116-0.437 | 1.859 | n/a | m | `pulled/runs/spec-d{0..7}u-tier4-s0/summary.json`; `results.md:15-22` |
| 4 | routers N = 2, N = 4 (fp16) | 2 x 1 | 0.059 / 0.203 | 0.261 | n/a | m | `pulled/runs/router-n{2,4}-tier4-s42/summary.json`; `results.md:28-29` |
| 4 | router N = 8, fp16 run gone non-finite at step 3440 (incident; discarded) | 1 x 1 | 0.703 | 0.703 lost | n/a | m | `pulled/runs/router-n8-tier4-s42-nonfinite-20261101T104113Z/summary.json`; `README.md:55-59` |
| 4 | routers N = 8, fp32, s42-44 | 1 x 3 | 0.703-0.704 | 2.111 | n/a | m | `pulled/runs/router-n8-tier4-s4{2,3,4}/summary.json`; `results.md:30-32` |
| 4 | *derived budget line:* S(2) / S(4) / S(8) = 0.5548 / 1.0796 / 2.1074 | | | (inside the rows above) | | m | `pulled/s_of_n.json`; `results.md:34` |
| 4 | matched-budget 1.7B generalists `c1cot17` n2, n4 s42; n8 s42-44 | 5 runs | 0.555 / 1.080 / 2.107 x 3 | 7.957 | n/a | m | `pulled/runs/c1cot17-n*-tier4-s4*/summary.json`; `results.md:202-206` |
| 4 | constant-epoch 1.7B `c1cot17e` n2 s42 (cap 3.0), n4 s42-44, n8 s42-44 | 7 runs | 3.000 / 1.37-1.41 / 2.82-2.94 | 15.768 | n/a | m | `pulled/runs/c1cot17e-*/summary.json`; `results.md:207-213` |
| 4 | constant-epoch rerun at E, `c1cot17ee` n2 s42 | 1 x 1 | 0.706 | 0.706 | n/a | m | `pulled/runs/c1cot17ee-n2-tier4-s42/summary.json`; `results.md:214` |
| 4 | 4B LoRA `c1cot4b` n8 s42 (9 GPU-h cap, matched-budget save at S(8)) | 1 x 1 | 9.000 | 9.000 | n/a | m | `pulled/runs/c1cot4b-n8-tier4-s42/summary.json`; `results.md:215` |
| 4 | update event: spec-d0v2 0.4646 + router N = 8 refit 0.0204 = **b = 0.485** | 2 | | 0.485 | n/a | m | `pulled/b_of_n8.json`; `results.md:257` |
| 4 | preflights (37 runs; the 8 constant-epoch preflights cost 0.12-0.23 each, the rest ~0.0007) | 37 | 0.0004-0.2275 | 1.088 | n/a | m | `pulled/runs/*-preflight/summary.json` |
| 4 | *measured training total* (every `summary.json` above, 75 files) | 75 | | **41.34** | | m | sum of `pulled/runs/*/summary.json` `gpu_hours` |
| 4 | evals: landmarks (2-hop, 3-hop rerun), compose and compose_u (T grids, routers, shuffled), spec_conf, calib (14 generalist calibrations), T sweep to 3-4, upgrade evals, C7 timing | ~60 calls | | **not instrumented**; residual to the README's "about 60" is ~17 | n/a (chain.py HF cache) | d | `README.md:458-460`; `callosum/eval/chain.py:191`; `pulled/compose/` |
| 4 | incidents: two stale-detector kills (2026-11-01 18:20 and 23:55 UTC), one full NVMe (2026-11-02 06:39 UTC) | 3 | | ~1.5 idle | n/a | p | `README.md:460`; `stages/after_calib4.txt:1,6`; `stages/rest4b.txt:1-2` |
| 4 | recall-first re-selection rerun `c1cot17r` n2, n4 s42, n8 s42-44 (+ calibrations), launched 2026-11-03 04:22 UTC | 5 runs | | ~8 est., **pending; not in `pulled/`** | n/a | e | `README.md:430-440`; `stages/recall_select4.txt:1-2` |
| 4 | *anchor:* "Spend: about 60 GPU-h against the plan's 45" | | | 60 | | p | `README.md:458-460` |

## 3. Totals against each plan's budget

| phase / tier | total GPU-h (this table) | of which measured (m) | plan budget | where the budget line is | notes |
|---|---|---|---|---|---|
| 0 C2C (phase 0) | **165** = 89.7 training (p) + 49.9 evals (m) + 25.5 incidents and probes (d); L32-full excluded | 49.9 | plan-01: 11-25 (B dropped); capacity controls: 29-43; README 2026-10-19: "remaining ~70-100" | `specs/plan/completed/plan-01-phase0-c2c-repro.md:68-76`; `plan-adw-phase0-capacity-controls.md:90-96`; `experiments/c2c/README.md:143` | ~12 GPU-h per 10 % seed against the plan's 1-2 (`README.md:412`); evals at batch 1 are a third of the phase |
| 1 tier 1 (incl. closure and C1 reruns) | **37.5** = 20.7 to `c3_v7f` (README anchor 18.6 + v7c/d/e/f) + 16.8 closure and C1 work | ~14 (rows with `gpu_hours_train`) | 35 (plan), +10 overrun approved 2026-10-25; closure plan +9.7 | `plan-adw-phase1-tier1-bridge.md:198-209,309-310`; `plan-adw-phase1-closure-g1.md:144-152` | the three C1 budget-(ii) seeds (4.8) and the lr diagnostics (3.9) are post-G1 review work |
| 1b writer steps + H2 wide | **30.3** (24.1 of it on the uncached step path) | 0 (no committed rows) | 7.2 | `plan-adw-phase1b-writer-steps.md:210-212` | 4.2x the plan: five seeds per bimodal arm (x3 arms), the continuous-step rerun (2.4 + 7.3), C7 at budget (ii) |
| 2 tier 2 | **20.6** + unrecorded evals (training-free arms, calibration, cache check) | 0.34 (A) | 60 (project plan), tier-2 plan est. 64.5, 2026-10-29 projection 33-37 | `Callosum Project Plan.md:122-134`; `specs/plan/plan-adw-phase2-tier2-data.md:111-130` | under budget because the fix arm is training-free (C3-soft 0 GPU-h); C1 arms are 7.4 of the 20.6 |
| 3 tier 3 | **4.5** (README) / 4.34 itemised | 0 | 59 (retired) -> 15 cap (Ender 2026-10-31) | `specs/plan/plan-adw-phase3-tier3-vision.md:248-266`; `experiments/tier3/README.md:85-89` | cut at precondition (b); no C3 line ran |
| 4 tier 4 | **~60** (README) = 41.34 measured training + ~1.5 idle + ~17 evals (residual, not instrumented); rerun pending (~8) | 41.34 | 45 (plan); revised estimate 27 after f = 0.7 and 4B s42 only | `specs/plan/completed/plan-adw-phase4-tier4.md:43,352-420`; `experiments/tier4/README.md:458-460` | causes per the G4 section: constant-epoch series ~14 (measured 15.8 + 0.9 preflights), retrained specialists and re-evaluation ~4 (measured 1.86 + evals), T sweep and 4B calibration 0.5, incidents 1.5 |
| **grand total** | **~318 GPU-h** (165 + 37.5 + 30.3 + 20.6 + 4.5 + 60), excluding L32-full's unknown spend and the pending tier 4 rerun | ~106 | plan sum ~195 (25 + 43 + 35 + 10 + 9.7 + 7.2 + 60 + 15 + 45, taking the later of each revision) | | phase 0 alone is 52 % of the total; the write-up's cost claims (`00-outline.md:131-170`) use 0.13-2.1 GPU-h rows from tiers 1, 2 and 4 |

**Addendum (2026-11-09), after the freeze, not in the total:** tier 4 rerun 8.1 GPU-h; free-form E split 3.5 h wall-clock; L32-full finished 2026-11-05, spend unrecorded; S s44 and L32 s44 trained 2026-11-06 / 07, hours unrecorded.

*Corrected 2026-12-05 (independent audit 2, Thread 1 item 1 and the plan-sum discrepancy): the grand-total row above is unchanged. Its "plan sum ~195" does not equal the components it prints: 25 + 43 + 35 + 10 + 9.7 + 7.2 + 60 + 15 + 45 = 249.9. Budgets were revised during the work and some lines may overlap, so neither 195 nor 249.9 is established as a unique plan total; no comparison of actual spend with a plan sum should be quoted until a non-overlapping phase-by-phase budget is reconciled. The actual components add to 317.9 as stated, of which about 106 is measured. The ~318 is an estimate through 2026-11-03; the two later entries in this file (the 8.1 GPU-h tier 4 rerun and the 69.32 of queued jobs from 2026-11-28 to 11-30) make a scoped subtotal of 77.42, and work outside both totals exists (the unqueued attempt below, the free-form E split's wall-clock, unmetered L32-full and early evaluation time, and jobs after 2026-11-30).*

## Post-freeze ledger, 2026-11-28 onward (not in the 318 GPU-h total)

Every job here ran through the host GPU queue on one card. **Measured** = wall-clock the job held its card, from
the creation time of its queue log to the queue's `ended` stamp (`~/.local/state/gpu-queue/{logs,done}/`); a
queue estimate (`est_min`) is never used as a figure. Hours include model loading and failed attempts. Every
job submitted up to 2026-11-30 08:00 UTC is listed.

| job (queue id) | what | exit | measured h |
|---|---|---|---|
| `20261128053120-c8d2` | tier 4 generalist seed 44 evaluated at the crossing step 7,000 (`cross7000.sh`) | 0 | 0.85 |
| `20261128053121-2f96` | tier 4 entropy-vs-identity diagnostic, eval only (`entropy_diag.sh`) | 0 | 0.57 |
| `20261128061928-279e` | C2C control N, seed 43 (train + evals) | 0 | 12.29 |
| `20261128061928-84f4` | 7B probe and pilot | 0 | 0.30 |
| `20261128165532-2ad6` | 7B P1 `cal`, first grid (T* at the grid top, exit 9 by design) | 9 | 0.94 |
| `20261128175345-28a5` | 7B P1 `cal`, T = 4, 6 (launch fault) | 7 | 0.01 |
| `20261128175849-fbd6` | 7B P1 `cal`, T = 4, 6 (T* at the grid top again) | 9 | 0.27 |
| `20261128181722-f80e` | 7B P1 `cal`, T = 8 .. 24 (final selection) | 0 | 0.43 |
| `20261128181722-f095` | 7B P1 held-out `test`, 3 data seeds | 0 | 5.98 |
| `20261128181722-f19b` | 7B P2 `cal` (void at P-a, exit 4 by design) | 4 | 0.67 |
| `20261129012752-7982` | C2C control N, seed 44, crashed (evals on the wrong card, out of memory) | 1 | 0.37 |
| `20261129022409-1826` | 7B reader-size ladder, four rungs (cal + test, 3 data seeds each) | 0 | 9.90 |
| `20261129032303-8ce4`, `-78e6` | two-way inhibition: landmarks and Q-gates, selection | 0 | 0.08 |
| `20261129122511-119f` | two-way inhibition: held-out test, Parts R and P | 0 | 0.15 |
| `20261129122511-d536`, `20261129122512-484c` | two-way inhibition: tier 4 peer replication, orig and u | 0 | 0.13 |
| `20261128172702-5edc` | C2C fuser C, seed 44 (train + evals) | 0 | 11.90 |
| `20261128172702-5a11` | C2C control L768, seed 44 (train + evals) | 0 | 8.42 |
| `20261129122512-d1f4` | C2C control N, seed 44 (train + evals) | 0 | 13.15 |
| `20261130022458-9abc`, `-d68a` | N-best whole candidates (E1): precondition, then every arm at N = 2, 4, 8 | 0 | 2.78 |
| `20261130073610-8f81`, `-d43d` | reciprocal handoff (A to B to A): preconditions, then every arm, both specialist sets | 0 | 0.15 |
| **total** | | | **69.32** |

By experiment: 7B scale check 8.60 (against a plan of about 17, hard stop 24) plus its reader-size ladder 9.90
(planned at about 5); C2C seeds 46.13; tier 4 follow-ups 1.42; two-way inhibition 0.36;
N-best 2.78 (against a plan of about 3, hard stop 6); reciprocal handoff 0.15 (plan about 0.5, hard stop 2).

The paper's "1.7 GPU-h to the recall bar" for the seed-44 generalist (1.7251) is **derived**, not a job in this
table: it is that run's training time up to step 7,000, read from the original training log; the 0.85 h job above
only re-evaluated the saved checkpoint.

*Corrected 2026-12-04 (crosswalk, chunk D): the paragraph above is wrong on both counts. 1.7251 is `gpu_hours` in the **rerun's** own `summary.json` (`tier4/runs/c1cot17e-n8-tier4-s44-cross7000`). `cross7000.sh` trains (`--resume-from auto --stop-step 7000`): the rerun trained steps 0-4,000 in an earlier attempt (run directory created 2026-11-28 04:08 UTC) that is not in this ledger, and the 0.85 h job resumed from its checkpoint-4000, trained to step 7,000 and then evaluated; the trainer's clock accumulates across the resume. The paper's G(8) = 1.716 is derived pro rata from the original run (7,000 / 11,500 x 2.819 GPU-h, `experiments/tier4/collect.py`); 1.73 is the rerun's measured time. That attempt ran outside the GPU queue (the queue's first `cross7000` record is 05:19 UTC, skipped), so its card time is not in this ledger.*

*Estimated 2026-12-04 (PI request): the unqueued attempt held its card about **1.03 h** (wall-clock from the creation of `$CALLOSUM_SCRATCH/logs/tier4-cross7000-train.out`, 2026-11-28 04:08:49 UTC, to its last write, 05:10:26 UTC; it reached step 4,320 and was stopped). Training time from the logged `s_per_step` is 0.82 h for steps 0-4,000; steps 4,000-4,320 were redone by the queued job. With it, post-freeze spend through 2026-11-30 is 69.32 + 1.03 = 70.35 GPU-h in this period, plus the 8.1 GPU-h tier 4 rerun of the addendum: about 78 GPU-h. The same method (queue `started` to `ended`) reproduces this ledger's 69.32. Jobs submitted after 2026-11-30 belong to later work and are not in this file.*

*Corrected 2026-12-05 (independent audit 2, Thread 1 items 1, 2 and 18, and A31-112):*
- *Card time, not elapsed time.* Each job above held one card, but the host has two and some jobs overlapped: on
  2026-11-28 the C2C control N seed 43 and the 7B P1 held-out test ran at the same time on different cards (the 7B
  job loaded both of its models on its one card). The 69.32 is a sum of card-hours. The 7B check's planned
  two-card schedule is not evidence of two-card spend.
- *Scoped subtotal.* 69.32 here plus the 8.1 GPU-h tier 4 rerun of the addendum is 77.42 GPU-h. With the unqueued
  attempt estimated above it is about 78. Neither figure covers work after 2026-11-30.
- *Seed 44 at the crossing step.* The first table row's "evaluated at the crossing step" describes a job that
  resumed training from step 4,000 to 7,000 and then evaluated (see the 2026-12-04 correction above). Two figures
  for the same milestone coexist and mean different things: 1.725 GPU-h is the reconstructed trajectory's own
  trainer clock; 1.716 is prorated from the original run (2.819 x 7,000 / 11,500) and is the value the break-even
  table uses. Both round to about 1.7.
- *Cache reuse (E3), after this file's cutoff.* The registered estimate was about 2 GPU-h with a hard stop of 4. The
  queue records give 185.87 minutes for the completed job and 4.35 minutes for an earlier attempt that was
  terminated: 190.22 minutes, about 3.17 card-hours, above the estimate and under the hard stop. An estimate and a
  measured use are different quantities. This time is outside the 2026-11-30 subtotal and is not added to it here.*

Reconciliation checks: the tier 1 rows through `c3_v7b` sum to 18.3 against the README's running "~18.6" at that
point (`experiments/tier1/README.md:798`); the tier 3 rows sum to 4.34 against "about 4.5" (`tier3/README.md:111`);
the tier 4 measured 41.34 + 1.5 idle leaves 17.2 for evals against the README's "about 60" (`tier4/README.md:458`),
a plausible figure for ~60 compose / calibration calls on 2,000-row splits but not a measured one. Phase 0's 49.93
eval total equals the sum of the collector's `gap` / `control` rows (A 26.513, T 11.539, E 2.931, and so on).

## 4. Rows that could not be filled from the sources

1. **L32-full (phase 0)**: GPU-h spent before the 2026-10-30 reboot. No repo file records the stop step or elapsed
   time (`writeup/01-c2c-note.md:423`: "no repo file records the stop or the last checkpoint"). Needs the run's
   `training_state.pt` / log on dl385 (`./scratch/c2c/ckpt/...r32full...`).
2. **L32-full step-178 curve evals**: three receiver-mode evals; the raw summaries carry no `gpu_hours`
   (`experiments/c2c/raw/L-receiver-*-r32full-step178/`). By analogy with the L evals, ~0.85.
3. **Tier 1 specialist A attempt 1** (fp16, killed at step ~8000): no time recorded (`tier1/README.md:19-21`); the
   killed B attempt 2 and A attempt 2 are derived from steps x s/step, not measured.
4. **Tier 1 debug and probe stages** (`debug_fp16*`, `debug_memo*`, `probe`, `c3v2_ladder`, `c3v2_overfit`, the
   patching probes, `c3_v7d/e`, `t2_regress`, `l32_*`): forward-only or minutes each; no hours recorded. Together
   likely 1-2 GPU-h.
5. **Tier 1 phase 1b rows have no measured `gpu_hours_train` in the repo**: `experiments/tier1/results.jsonl`
   (gitignored) ends 2026-10-26T20:35Z and `summary.jsonl` lists no `c3step*`, `c3ctf*`, `c3alw*`, `c1lr`, `c1blr`,
   `c7vb` condition. The per-run numbers here are README prose (0.82, 1.20-1.22, 0.51, 0.43, 1.60); a `collect.py
   --pull` on dl385 would turn them into measured rows.
6. **Tier 1 step arms on the cached path**: the adjustment the outline asks for (`writeup/00-outline.md:160-162,217`)
   does not exist: no c3steptf or c3ctf epoch was re-timed cached, and no tier 2 c3step was timed uncached.
7. **NVMe-fill redo in `closure_3b`** (tier 1): the ~760 steps of c1b redone after checkpoint-5000 are outside the
   run's 1.60 (budget clock restored); the lost card time is not recorded.
8. **Tier 2 training-free evals** (design runs, confirmation, C6-tau and risk-coverage, hide-gate readouts, the
   cache check, B3 regression, the 2x2 re-score, C1-CoT calibration): no hours anywhere; the plan's "evals ~1.5"
   covers only work to 2026-10-29. Also A2 seed 1, h3c5 x3, h3shuf and h3c3half have no stated hours (derived here
   from their twins).
9. **Tier 2 arms with stage files but no results** (C7, C8, c3wide / C4, tier 2 c3ctf, tap sweep, c3dis / c5dis):
   assumed not run (0 GPU-h). If any ran, its hours are in `$CALLOSUM_SCRATCH/tier2/runs/*/summary.json` on dl385.
10. **Tier 3 feature cache and landmarks**: no hours; the README's "about 4.5" absorbs them (0.16 unitemised).
    The reboot-interrupted C8 run's lost time is not quantified.
11. **Tier 4 evals**: `_tier4_compose.py`, `_tier4_c1_calib.py`, `_tier4_spec_conf.py` and the risk-coverage scripts
    write no `gpu_hours`; the ~17 GPU-h in the table is the residual between the README's "about 60" and the
    measured 41.34 + 1.5 idle, not a measurement. The README's own breakdown (14 + 4 + 0.5 + 1.5 over 45 = 65) is
    also rounded.
12. **Tier 4 recall-first rerun** (`c1cot17r`, 5 runs + 10 calibrations, ~8 GPU-h est.): launched 2026-11-03 04:22
    UTC, outcome pending; not in `experiments/tier4/pulled/runs/`. When it lands, `collect.py --pull` adds the
    measured rows and tier 4's total moves to ~68.
13. **Idle and incident time generally**: only tier 4 (1.5) and phase 0 (13.0 + 0.4 + 11.4) have numbers; tier 1's
    NVMe fill, tier 3's reboot and the many pre-flight failures (rc 4, rc 8) are recorded as events, not hours.
