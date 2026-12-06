# Tier 1 (key arithmetic) — phase 1 runs

Plan: `specs/plan/plan-adw-phase1-tier1-bridge.md`. Data: `configs/data/tier1.yaml` (plan-03),
regenerated on dl385 by every chain and checked against `data/tier1/manifest.json`.
Launch: `scripts/remote/run.sh --bg dl385 'bash experiments/tier1/chain.sh --stages experiments/tier1/stages/<x>.txt'`;
each chain claims the card from the preemptible L32-full run and releases it on exit.

## G0 (2026-10-24, chain `g0`, 15:00-15:11 UTC)

- **G0(a) on real weights:** two Qwen3-0.6B in fp16 on the RTX 6000, bus at init: B composed with
  A gives logits identical to B alone (`torch.equal`) and token-identical greedy generations on 48
  tier 1 prompts, for narrow, wide and nogate (`tests/test_tier1_cuda.py`, 3 passed).
- `scripts/dl385/smoke_fp16.py`: all checks passed.
- **G0(b) passes** (chain `g0b_specialists`, 15:18-15:28 UTC): C3 k=16 on two base Qwen3-0.6B
  (`configs/tier1/c3-tier1-k16-base.yaml`, s42), 936 steps at batch 128, **0 non-finite, loss
  scale 65536 throughout**, 0.161 GPU-h, peak 12.0 GB. Gates opened (|g| mean per tap 0.61 /
  0.79 / 1.00 at the end); loss 4.40 → 1.65; joint accuracy 0 (base models know no keys and the
  bridge cannot supply them: expected for a plumbing run).
- **Specialist A, attempts 1-2 failed (not a precision problem).** Attempt 1 (fp16 autocast +
  GradScaler, killed at step ~8000 of 9360): loss flat at 1.40-1.45, a_id_test 0.1 %, and the loss
  scale fell 65536 → 0 (every step overflowing from step ~4000; a separate long-run fp16 problem
  of full fine-tuning, relevant to C1). Attempt 2 (fp32, killed at step 2400 = 7.7 epochs): loss flat
  at 1.42, a_train (trained phrasings) 0.2 %, a_id_test 0.5 %, 1.06 s/step. 1.42 is the loss of
  the right format with digits at chance (" ddd<eos>": three digits at ln 10 each over five tokens),
  so the model learned the format and the digit marginals but none of the 10k key -> value
  mappings. Debug probes (`scripts/dl385/_overfit_probe.py`): 64 rows overfit in 40 steps in fp32 and,
  after 4 scale-calibration skips, in fp16, so the code path is sound; the open question is the
  recipe or the task at 10k keys. Probe `debug_memo`: 1000 keys, lr 1e-4 vs 3e-4, 1000 steps.
- **Memorisation probe (1000 keys, 4000 rows, batch 128, fp32, `stages/debug_memo.txt`).**
  a_train / a_id_test at steps 250 / 500 / 750 / 1000 (8 / 16 / 24 / 32 epochs):
  lr 1e-4 0.854/0.860, 0.992/0.992, 1.000/1.000, 1.000/1.000; lr 3e-4 0.000/0.002, 0.000/0.000,
  0.002/0.002, 0.076/0.056. The higher LR lengthens the pre-memorisation plateau; lr 1e-4 kept.
  For the deferred 10k-key rerun, try lr 3e-5 as well as more epochs.
  **Decision (Andrew): 2000 keys** (plan-03 deviation 5), 10k deferred in the project plan.

## Specialists (chain `specialists`, 2026-10-24)

- **Specialist A** (`configs/tier1/specialist_a.yaml`, 2k keys, fp32, batch 128, lr 1e-4): early
  stop at step 500 (8 epochs), 0.146 GPU-h, peak 17.9 GB. a_id_test (held-out phrasing, all 2k
  keys) **0.965**: held-out keys 0.975 (n=400), joint-train keys 0.9625 (n=1600)
  (`scripts/dl385/_heldout_recall.py`). Joint splits 0.000-0.001, B splits 0.000-0.0005. Bar
  (≥ 0.95 overall and on held-out keys) met.
- Check 3 (100 keys, same recipe): a_train and a_id_test 1.000 by step 250.
- **Specialist B**: attempt 1 OOM in pre-flight (fp32 at batch 128 on ~40-token rows); rerun at
  batch 64.

### What fixed specialist A (for the write-up)

**The fix was the key count: 10k → 2k (plan-03 deviation 5).** Not a data bug: each key has one
value in every file, the loss covers value + eos only, the key is fully visible, nothing is
truncated (checks 1-2). Not the exposure count as such: the failed 10k run and the successful runs
had about the same exposures per key (10k: 7.7 epochs ≈ 31 per key over 4 phrasings, at chance;
1000 keys: 8 epochs ≈ 32, 0.85; 2k keys: 8 epochs ≈ 32, 0.965). At a fixed number of exposures per
key the pre-memorisation plateau gets longer as the number of keys grows, and at 10k it outlasted
the 7.7 epochs we ran. Not precision: fp32 plateaued exactly like fp16 (the fp16 loss-scale
collapse is a separate long-run problem). **The 10k-key setting failed** (loss 1.42 = right
format, digits at chance; a_train 0.2 % after 7.7 epochs, in fp16 and fp32); whether ~100
exposures per key or a lower LR (3e-5; at 1000 keys 3e-4 plateaued far longer than 1e-4) would
break it is untested and deferred (project plan, after phase 2).

### The held-out split works as intended

A recalls the 400 held-out keys (0.975) no worse than the 1600 joint-train keys (0.9625). Held-out
keys never appear in any joint training row, so C7 (and any bridge acting as capacity) has no route
to their values; A is the only place they exist. **C3 on `joint_ood_key` can therefore only score
by carrying A's values through the bridge.** That comparison (C3 vs C7 vs shuffled on
joint_ood_key) is the result phase 1 exists to produce.

### Specialist B, attempt 2 (stopped at step 4000, 2026-10-24 20:03 UTC)

fp32, batch 64, lr 1e-4, operands in [0, 999], |intermediate| ≤ 1e6. b_id_test / b_train every
500 steps: 0.313/0.303, 0.357/0.370, 0.376/0.378, 0.388/0.427, 0.407/0.455, 0.421/0.494,
0.428/0.503, 0.443/0.550: about +0.015 per 500 steps on held-out expressions while b_train rose
twice as fast (memorising expressions, not learning arithmetic); extrapolates to ≈ 0.55 at the
7810-step cap, below 0.7, so stopped rather than extended. Breakdown on b_id_test at step 4000
(`scripts/dl385/_b_breakdown.py`): only + / - 0.846, has // 0.525, has % 0.260, **has * 0.034**;
1-4-digit answers 0.29-0.73, **5-6-digit 0.02-0.04**; n_ops 1/2/3 0.68/0.32/0.13. Multiplying
3-digit operands is what a 0.6B model does not learn here. **Fix: fewer digits (plan-03
deviation 6):** values and literals in [0, 99], |intermediate| ≤ 1e4, nesting depth and operators
unchanged (OOD template axis intact); `reject_degenerate` also rejects a node value of 1 (with
small operands `a // b` = 1 was 9-11 % of OOD-template answers). C2 check: every joint split
≤ 0.006 for majority / random / oracle-a / oracle-b. A retrains on the new values.
- **Specialist B attempt 3** (data v3: operands [0, 99], |intermediate| ≤ 1e4; batch 64, fp32):
  7810 steps (10 epochs), 1.91 GPU-h, peak 15.7 GB, 0 non-finite. **b_id_test 0.668**, below the
  0.90 bar. Held-out curve 0.644 / 0.654 / 0.666 / 0.666 / 0.661 / 0.678 / 0.671 / 0.682 / 0.682
  at steps 3500-7500 while b_train went 0.737 -> 0.998: B memorises its training rows and stops
  generalising at about 0.68. b_ood_template 0.0325 (no template transfer). Joint splits
  0.0025-0.049 (C2 rows). Per the slope rule this is a shrink-the-task case, not more epochs.

## C6 baselines with B attempt 3 (chain `baselines`, 2026-10-24, eval only, about 5 min)

| mode | joint_id_test | joint_ood_template | joint_ood_key | joint_ood_both |
|---|---|---|---|---|
| c6o (oracle: true values, B only) | 67.6 | 30.7 | **68.1** | 32.2 |
| c6s (A's recalled values substituted) | 61.7 | 28.5 | 62.3 | 30.3 |
| c6b (scripted "K = v." context) | 0.6 | 4.1 | 0.7 | 5.0 |
| c6a (A writes free text, 64 tokens) | 0.5 | 3.4 | 0.3 | 4.1 |
| C2 (specialist B alone) | 0.45 | 4.2 | 0.25 | 4.9 |

- The ceiling on `joint_ood_key` is 68.1, equal to B's own b_id_test (66.8): the ceiling is set by B's
  arithmetic, not by the joint format. c6s/c6o = 0.91, close to A recall squared (0.965^2 = 0.93).
- c6b and c6a sit at C2: B cannot use values given as context text; it uses them only as literals.

## Data v4 (plan-03 deviation 7, 2026-10-24, Andrew)

n_ops_train [1, 2], n_ops_ood [3, 4], `*` only in single-operator expressions. b_id_test mix:
1-op 1079 (389 with `*`), 2-op 532. Joint C2 baselines ≤ 0.007. B retrains via
`experiments/tier1/stages/specialists_v4.txt`. The attempt 3 run is kept as `spec-b-tier1-s0-data-v3`.

## Specialist B attempt 4 and C6 on data v4 (chain `specialists_v4`, 2026-10-25)

- **Specialist B** (data v4, batch 64, fp32): early stop at step 5000 (in-loop b_id_test 0.906),
  1.04 GPU-h, peak 14.0 GB, 0 non-finite. Final eval **b_id_test 0.8985** (n=2000, binomial SE 0.007,
  so within 1 SE of the 0.90 bar). Curve 0.689 / 0.772 / 0.804 / 0.827 / 0.846 / 0.867 / 0.872 /
  0.885 / 0.894 / 0.906 at steps 500-5000, b_train tracking it (0.948 at 5000): no memorisation gap.
  By shape: 1-op without `*` 0.968, 1-op `*` 0.815, 2-op 0.818. b_ood_template 0.036.
- A re-evaluated on the v4 joint splits: ≤ 0.002 everywhere.

| mode | joint_id_test | joint_ood_template | joint_ood_key | joint_ood_both |
|---|---|---|---|---|
| c6o (oracle: true values, B only) | 97.6 | 43.1 | **97.6** | 43.5 |
| c6s (A's recalled values substituted) | 90.0 | 39.7 | 89.2 | 40.7 |
| c6b (scripted "K = v." context) | 1.1 | 6.1 | 0.8 | 7.5 |
| c6a (A writes free text) | 0.7 | 4.3 | 0.5 | 5.8 |
| C2 (specialist B alone) | 0.6 | 6.0 | 0.3 | 7.0 |

The oracle ceiling (97.6) is above b_id_test because joint expressions are keys-only and the
values are in [0, 99]. c6s/c6o = 0.91 ≈ A recall squared.

## Pre-registered ordering for the decisive arms (written 2026-10-25, before any result)

On `joint_ood_key` (keys never seen in joint training; only A knows their values):
C7 ≈ shuffled C3 ≈ C2 ≈ 0.3 (within about 1 pt of each other). C3 k=16 > shuffled C3 and > C7 by
more than the seed range and the key-clustered CI if communication works; reported as a fraction of
the c6o ceiling (97.6), with c6s (89.2) as the text-pipeline reference. On `joint_id_test` C7 may be
well above 0 (it can memorise train-key values from joint data), so that split does not decide.
Step 18 stop rule: C3 within the seed range of shuffled C3 or of C7 on `joint_ood_key` = G1 fails
on its decisive comparison.

## Decisive arms (chain `decisive`, 2026-10-25): no arm learned the joint task

`python3 experiments/tier1/collect.py --pull --diff c3:16 c3shuf:16 c3:16 c7`. Cells: mean over
seeds 42-44 [min, max] (key-clustered 95 % CI). 936 steps each (3 epochs of joint_train, batch 128),
C3 0.12 GPU-h, C7 0.16 GPU-h, 0 non-finite, scale 65536 throughout.

| condition | joint_ood_key | joint_id_test | joint_ood_template | b_id_test |
|---|---|---|---|---|
| C3 k=16 (`configs/tier1/c3-tier1-k16.yaml`, 22.1M = 1.86 % of 2N) | 0.7 [0.6, 0.7] (0.2-1.2) | 0.6 [0.5, 0.8] | 3.0 [2.5, 4.2] | 2.9 [2.1, 4.1] |
| C3, eval-time shuffle (s42) | 0.9 (0.2-1.7) | 0.7 | 2.7 | 2.8 |
| shuffled C3 k=16 | 0.7 [0.5, 0.8] (0.3-1.5) | 0.6 [0.4, 0.8] | 2.9 [2.3, 3.7] | 3.9 [1.8, 7.6] |
| C7 LoRA on B (11.4M) | 0.8 [0.8, 0.8] (0.2-1.5) | 0.4 [0.3, 0.4] | 5.7 [5.3, 5.9] | 13.6 [13.2, 13.8] |
| C2 (specialist B) | 0.3 | 0.6 | 5.9 | 89.8 |
| c6o ceiling / c6s | 97.5 / 89.2 | 97.5 / 90.0 | 43.1 / 39.6 | — |

Paired diffs on joint_ood_key: C3 - shuffled -0.1 pts (CI -0.5 to +0.4); C3 - C7 -0.1 (-0.9 to
+0.6). Pre-registered ordering: C7 ≈ shuffled ≈ C2 held; C3 > 0 did not. By the step-18 rule
this is a G1 failure on the decisive comparison, but the cause is that nothing trained:

- Loss for C3 and C7 alike falls to about 1.35 by step 60 and sits at 1.29-1.31 to step 936, the
  same pre-memorisation plateau specialist A showed at 10k keys (1.42). Predictions collapse to
  common answers (" 108", " 100", " 10").
- C7 also failed on joint_id_test (0.4): LoRA on B could not memorise the train keys' values from
  joint rows either, so the plateau is the joint task at 3 epochs, not the bridge alone.
- Both wreck B on its own task (C3 2.9, C7 13.6 vs 89.8): the training mix is joint_train only, so
  nothing rewards leaving B's arithmetic intact or closing the gates on B-only prompts.

## Why the decisive arms failed (2026-10-25; `scripts/dl385/_bridge_loss_diag.py`, `_tap_probe.py`)

Two independent faults, each sufficient. Measured on the trained C3 k=16 s42 bridge (128 joint_train
rows, dl385 CPU) and on specialist A (2000 keys; ridge probes fit on the 1600 joint-train keys, scored
on the 400 held-out keys; logit lens = A's own final norm + lm_head).

1. **The bus was content-blind (bridge bug).** Qwen3-0.6B's residual stream has 1-4 massive-activation
   dims: max |h| 8.3k (A) / 11.1k (B) against a median |h| of 0.3-6. Writer and Reader fed that raw
   stream to a per-token `nn.LayerNorm`; after it the top-3 dims hold 45-74 % of the vector's energy at
   slots 0-1. Cosine between the **latents of different prompts: 0.999-1.000**; between the reader's
   residual adds: 1.000; |delta| / |h| = 0.95-0.99 at every slot; gates saturated at -1 by step 40.
   Loss: B alone 5.54 -> trained bridge 1.295 -> trained bridge with a deranged writer 1.294. The
   bridge adds one prompt-independent vector as large as B's state at three layers, B emits the
   marginal answer distribution (the 1.3 plateau) and loses its own task; every bridge weight stayed at
   init scale for 936 steps because its inputs were constant. Fix: `Standardize` in
   `callosum/bridge/bus.py` ((h - mu) / sd per dim, buffers calibrated on the first forward, saved
   with the bridge; the gate reads the standardised state; `standardize: false` = the old path).
   Tests: `tests/test_bus.py` (raw path cosine > 0.99 vs < 0.9 standardised).
2. **A holds no value where a prompt-only bridge taps it (design).** First-digit probe accuracy on
   held-out keys (chance ~0.12; positive control: answer position, layer 28, recall format = 0.96,
   lens 0.92): at the **key token 0.09-0.17 at all 29 layers** in every format; at the last prompt
   token (":") <= 0.25 even at layer 28; the value appears only at the answer position (the first
   target token) and only from layer 22 up (0.23 -> 0.96). In a joint expression A retrieves at most
   one value there (0.16-0.25). Taps at blocks 7 / 14 / 21 on A's prompt read key identity, never a
   value. The 20-epoch C3 run agrees: joint_ood_key 0.002-0.012 through step 4500.
   Implication: the writer must tap where A retrieves (late blocks, the position where A would emit),
   and A must be made to retrieve at the key positions; the two-pass design allows A taps and B taps
   at different depths. Decision pending (Andrew).

**C3 k=16 at 20 epochs** (`configs/tier1/c3long-tier1-k16.yaml`, s42, 6240 steps, 0.84 GPU-h, old
raw-LayerNorm bus): joint_ood_key 0.004-0.014 and joint_id_test 0.002-0.008 at every eval from step
500 to 6000, loss 1.26 at the end. More steps do not move the content-blind bridge; C7 at 20 epochs
was skipped (Andrew). Its final eval failed on a data race (`a_inline_test` not yet generated) and is
re-run in the next chain.

**Fix 1 check (chain `a_inline` cmd-1, 2026-10-25):** the standardised C3 k=16 bridge on 32
joint_train rows (`scripts/dl385/_bridge_overfit.py 1e-3 150 32 ... cuda`) reaches loss 0.0004 at
step 80 and 0.0000 from step 110; the raw-LayerNorm bridge never left 1.3 on 40k rows. The gradient
path through the bus works once the inputs carry content.

## Specialist A with inline recall and its probe (chain `a_inline`, 2026-10-25)

- **spec-a-inline-tier1-s0** (`configs/tier1/specialist_a_inline.yaml`; a_train + a_inline_train,
  fp32, batch 128): early stop at step 1000 (0.27 GPU-h). a_id_test **0.9965**, a_inline_test
  (held-out context) **0.9975**, a_train 0.996. Joint and B splits ≤ 0.007.
- **Tap probe** (`scripts/dl385/_tap_probe.py`, first digit of the value at the key's last token,
  held-out keys, chance ~0.12). Probe layer L = output of block L-1.

| probe layer (block) | 22 (21) | 23 (22) | 24 (23) | 25 (24) | 26 (25) | 27 (26) | 28 (27) |
|---|---|---|---|---|---|---|---|
| recall @key | 0.22 | 0.33 | 0.48 | 0.62 | 0.71 | 0.92 | 1.00 |
| joint, key first @key | 0.22 | 0.32 | 0.49 | 0.63 | 0.73 | 0.92 | 0.99 |
| joint, key second @key | 0.23 | 0.32 | 0.46 | 0.60 | 0.68 | 0.89 | 0.98 |
| QA-trained A, any format @key | 0.09-0.17 at every layer |

  Blocks 7 / 14 / 21 (the old taps) stay at chance; the value is retrieved at the key token from block
  ~23 and is complete at 26-27. Tap choice: A blocks **[27, 26, 25]** feeding B's slots at 7 / 14 / 21
  (best A block into B's earliest slot). Bridge configs (`c3*`, `c4`, `c5`, k sweep) and the C6
  baselines stage now use spec-a-inline; C7 is unchanged (no A).

## C3 k=16 s42 on both fixes (chain `c3_fixed`, 2026-10-25): still the marginal floor

Standardised bus, A = spec-a-inline tapped at 27 / 26 / 25, B at 7 / 14 / 21, 936 steps, lr 1e-4.
joint_ood_key **0.9** (shuffled 0.55, eval-shuffle 0.45), joint_id_test 0.65, b_id_test 5.2. Loss
5.83 -> 1.29 by step 180, then 1.25-1.35 to the end (the shuffled run ends at 1.316). Gates s0 +0.37,
s1 +0.97, s2 -0.56. The old C3/shuffled run dirs are kept as `*-rawbus-oldA`. Both fixes hold at the
component level (overfit to 0 on 32 rows; digit at the key token 0.99), so what remains is finding the
content solution on 40k rows: next, a transport-only task (`c3xfer`: bridge trained on a_train, B
answers A's recall questions; a_id_test = transport accuracy) and the joint task at lr 1e-3.

## Transport-only task and learning rate (chain `c3_diag`, 2026-10-25)

| run | data | lr | steps | result |
|---|---|---|---|---|
| c3xfer (bridge on a_train, B answers A's questions) | a_train | 1e-3 | 620 (10 ep) | **a_id_test 0.014 / 0.042 / 0.134 / 0.196 at steps 125-500, final 0.2755**; loss 1.55 -> 0.55, still falling |
| c3xfer-lowlr | a_train | 1e-4 | 620 | a_id_test 0.01; loss flat at 1.18 |
| c3lr (joint task) | joint_train | 1e-3 | 936 | joint_ood_key 0.007, loss flat at 1.3; gates s1, s2 at -1 |

The bus carries a value from A to B and generalises to a held-out phrasing, but only at lr 1e-3 (the
decisive recipe's 1e-4 does not move the bridge) and slowly. 0.2755 exceeds a tens-digit-only channel
(about 0.19), so the units digit transfers too. The joint task stacks arithmetic on an unreliable
channel and does not take off in 936 steps. Next (`c3_mix`): the transport ceiling at 40 epochs, and
the mixed recipe (a_train_seen + joint_train, lr 1e-3, 10 epochs) with its shuffled control.

## Transport ceiling and the mixed recipe (chain `c3_mix`, 2026-10-25, 09:30-10:55 UTC, ~1.4 GPU-h)

The first launch of this chain died: the 40-epoch transport run at lr 1e-3 overflowed fp16 inside B
(loss scale 65536 -> 128 by step 420 -> 0 by step 820, loss NaN, chain aborted rc=8; dir kept as
`c3xfer-tier1-k16-long-s42-nan-unbounded`). The reader's `Out` had grown until its residual add
overflowed B's forward. Fix `ec7d343`: each writer's contribution is RMS-normalised per token and
multiplied by a learned scalar `a` (init 1), so |delta| <= sum_w |a| sqrt(d) whatever `Out` does
(`test_residual_add_is_bounded_whatever_out_does`). Every run below uses the bounded add; the
10-epoch c3xfer row from `c3_diag` (unbounded) is kept for comparison.

| run | data | epochs | a_id_test | b_id_test | joint_id_test | joint_ood_key | loss (start -> end) |
|---|---|---|---|---|---|---|---|
| c3xfer (unbounded, `c3_diag`) | a_train | 10 | **27.6** | 0.4 | 0.4 | 0.5 | 1.55 -> 0.55 |
| c3xfer-long (bounded) | a_train | 40 | **16.5** | 59.6 | 0.8 | 0.4 | 1.59 -> 1.19 flat to step 1220 -> 0.72, still falling |
| c3shufmix (control) | a_train_seen + joint_train | 10 | 1.5 | 15.3 | 0.5 | 0.9 | 1.31 flat |
| c3mix | a_train_seen + joint_train | 10 | 5.3 | 8.5 | 1.1 | 0.9 | 1.30 -> 1.18 |
| c3mix, eval-time shuffle | | | 1.1 | 7.6 | 0.4 | 0.6 | |
| c6o ceiling | | | | | 97.5 | 97.5 | |

Numbers are 2000-row accuracies in %, one seed (s42); ranges in `summary.jsonl`. Curves: c3xfer-long
a_id_test (500 rows) 0.022 / 0.016 / 0.020 / 0.016 / 0.024 / 0.050 / 0.086 / 0.132 / 0.146 at steps
250-2250; c3mix a_id_test 0.010 -> 0.062 rising, joint_id_test 0.004 -> 0.012, joint_ood_key 0.004-0.012.
Gates saturated in all three runs (|g| 0.86-1.0); learned scales `a` 1.25-1.43 (from 1.0); no
non-finite step.

Reading:
- **The mixed recipe does not rescue the joint task** at one seed: c3mix = shuffled on joint_ood_key
  (0.9 vs 0.9) and joint_id_test (1.1 vs 0.5), i.e. about 1 % of the c6o ceiling. Its loss sits 0.13
  below the shuffled control (1.18 vs 1.31) and its a_id_test rises (5.3 vs 1.5), so the bus carries
  something, but the arithmetic-on-the-transported-value step does not take off in 3620 steps.
- **The bound costs transport speed.** The unbounded 10-epoch run reached 27.6 % with loss falling
  from step 1; the bounded 40-epoch run sat at loss 1.19 for 1200 steps and ended at 16.5 %, still
  rising. With |delta| per dim at rms `a` ~ 1.3 against B's non-massive dims (median |h| 0.3-6), the
  bridge's signal is small and `a` moves at lr 1e-3 per step at most. The bound also protects B:
  b_id_test 59.6 (bounded) vs 0.4 (unbounded) under the same transport data, which never shows B its
  own task.
- A bus.pt saved before `ec7d343` has no `scales` and does not load into the current `Bus`
  (`load_bridge_state` treats only missing `.std.` keys as legacy); the 10-epoch c3xfer checkpoint is
  therefore history, not re-evaluable, unless that loader is extended.

Open before the next GPU hour (Andrew's call, plan deviation 4): (a) scale the bounded add in h
units, e.g. `c <- a * sd_dim * c / rms(c)` with `sd` from the Standardize buffers (or its median
across non-massive dims) so the initial signal is comparable to the stream, or init `a` larger; (b)
whether lr 1e-3 + mixed data becomes the grid recipe at all given c3mix = shuffled; (c) whether to
spend the remaining ~6 GPU-h on a transport curve (does a_id_test keep rising past 40 epochs?) or on a
B-side probe (where does B read the value from when it is given in text, and can the bus write there?).

## Activation patching: can a frozen B integrate operands delivered as hidden states? (2026-10-25, Andrew's design; `scripts/dl385/_patch_probe.py`)

No training. B runs on the c6o literal prompt ("What is 7 - (50 - 62)?") and its layer-L states at
the value tokens are copied into B's run on the key prompt ("What is K0714 - (K1261 - K0961)?") at the
key-token positions; B then generates. This is the ceiling for a bridge that writes the perfect
delta at that layer and those positions. Qwen3 splits " K0714" into ` K` `0` `7` `1` `4` and " 62"
into ` ` `6` `2`. Two alignments: **tail** = the value digits land on the last key digits, the three
leading key tokens keep their key-run states; **pad** = as tail, and the leading key tokens get the
literal run's state of the space before the value (the whole key span is overwritten). 1000 rows of
joint_ood_key, B = spec-b-tier1-s0, fp16, greedy.

| layer (= block output) | tail | pad |
|---|---|---|
| none (key prompt) | 0.003 | |
| literal (c6o) | 0.972 | |
| 0 (embeddings) | 0.006 | **0.886** |
| 1 (block 0) | 0.048 | 0.907 |
| 2 (block 1) | 0.050 | 0.919 |
| 3 (block 2) | 0.058 | 0.932 |
| 4 (block 3) | 0.060 | **0.949** |
| 6 (block 5) | 0.064 | 0.917 |
| 8 (block 7) = bus tap 1 | 0.063 | **0.861** |
| 10 (block 9) | 0.076 | 0.817 |
| 12 (block 11) | 0.079 | 0.784 |
| 15 (block 14) = bus tap 2 | 0.083 | **0.774** |
| 18 (block 17) | 0.051 | 0.516 |
| 22 (block 21) = bus tap 3 | 0.011 | **0.017** |
| 25 (block 24) | 0.010 | 0.015 |

Reading:
- **Integration is possible at the current taps, and well into the middle of B.** Replacing the key
  span's states with number states recovers 89-98 % of the literal ceiling from the embeddings
  through block 7 (tap 1: 0.861) and 80 % at block 14 (tap 2: 0.774); the operand is still usable
  when it first appears at block 17 (0.516) and useless at block 21 (tap 3: 0.017). So the frozen B
  does not need the operand from layer 0; the mid-layer channel is viable. The third tap is dead
  weight for this task.
- **Only a full-span rewrite works.** Patching the digit positions alone, leaving ` K` `0` `7` as
  key-run states in front of them, scores 0.05-0.08 everywhere. B reads the operand from the whole
  number span, and residual key-token states beside the digits break it. A bridge therefore has to
  rewrite every key-token position (five tokens per key, three keys per item), not add a hint at one.
- What that says about the bridge as built: the reader adds `g * a * c / rms(c)` at every position
  with `a` ~ 1.3 and |g| <= 1, on top of the key-run state. Replacing a key token's state needs a
  delta of the state's own size and sign (-h_key + h_number), i.e. an interpolating write
  (h <- (1 - m) h + m c) or at least a delta in h units, concentrated on the key span. The bounded
  additive write cannot do that, and the unbounded one did it everywhere at once (b_id_test 0.4).

### What the trained bridge actually delivers to B (`scripts/dl385/_bridged_probe.py`, c3xfer-tier1-k16-long-s42)

Ridge probe (lambda by 5-fold CV on 80 % of the keys, scored on the other 20 %) for the key's value
(100 classes, chance 0.01) and its first digit (chance ~0.1) on B's state right after the bus read at
each tap, at the last key token and at the last prompt token. Bus off = plain B; shuf = A sees the
next row's prompt. a_id_test is the task this bridge trained on.

| split | B tap | pos | value off / on / shuf | first digit off / on / shuf |
|---|---|---|---|---|
| a_id_test | block 7 (slot 0, from A block 27) | key / last | 0.01 / 0.01 / 0.01 | 0.12 / 0.12 / 0.12 · 0.11 / 0.13 / 0.13 |
| a_id_test | block 14 (slot 1, from A block 26) | key / last | 0.00 / 0.00 / 0.00 | 0.10 / 0.12 / 0.10 · 0.09 / 0.12 / 0.11 |
| a_id_test | block 21 (slot 2, from A block 25) | key | 0.01 / **0.03** / 0.01 | 0.12 / **0.46** / 0.10 |
| a_id_test | block 21 | last | 0.01 / 0.02 / 0.01 | 0.12 / **0.50** / 0.12 |
| joint_ood_key | blocks 7, 14, 21 | key, last | 0.00-0.03 everywhere | 0.06-0.14 everywhere; 0.21 at block 21 last (on) |

Where the bus writes (bus on, a_id_test): mean |gate| 1.00 at every position and every tap (0.84-0.90
at non-key prompt tokens of block 21); rms(delta)/rms(h) 0.43-0.47 at key tokens, 0.19-0.31 at the
other prompt tokens, 0.28-0.37 at the last token. The write is everywhere and nearly uniform; the
gate does not select positions.

Reading, together with the patching table:
- **The value arrives only at block 21, the one tap where B cannot use it.** After 40 epochs of
  transport practice the first digit is decodable at block 21 (0.46-0.50) and nothing is decodable
  at blocks 7 and 14, although patching shows those are the layers where a rewritten key span is
  integrated (0.86 / 0.77). The transport task (answer = the value) is solved most cheaply by
  injecting the value next to the output, so that is what the bridge learned; "transport practice"
  teaches late injection, which arithmetic cannot consume. Mixed data cannot fix a bridge that has
  already settled on slot 2.
- The write is uniform over positions at full gate, with |delta| about a third of |h| at typical
  tokens. Replacing the key span (what patching says is needed) needs |delta| ~ |h| at the five key
  tokens and ~0 elsewhere.
- For held-out keys (joint_ood_key) nothing is decodable anywhere, including block 21: the bridge's
  partial channel does not generalise across keys at this point.

Implications for the next bridge run (for Andrew; nothing launched):
1. Drop the block-21 tap (or all late B taps) so the bridge has no late shortcut: B taps in
   [3, 7, 14], A taps stay late (27, 26, 25).
2. Write in h units at the key span with a gate able to overwrite: h <- (1 - m) h + m c with
   m = sigmoid-style in [0, 1] from the standardised h and c (zero-init still gives identity), c scaled
   per dim by the Standardize sd. Keep the signed [-1, 1] gate for the inhibition story or report
   the change as a deviation.
3. Train on joint_train (+ a_train_seen if wanted) only; evaluate joint_id_test, joint_ood_key, and
   the same two probes on the result.

## Recipe v2 (plan deviations 4-5): pre-registered before any result (Andrew, 2026-10-25)

Configs `c3v2-tier1-k16.yaml`, `c3shufv2-tier1-k16.yaml`, `c7v2-tier1-lora.yaml`; stage `c3_v2`.
Span-masked interpolating write in h units (m in [0, 1], identity off the key span), B taps 3 / 7 / 14,
A taps 27 / 26 / 25, lr 1e-3, 10 epochs, joint loss only; a_id_test is a probe metric; b_id_test is
the interference guard (B-only items carry no key span, so the bridge is the identity on them by
construction: expected 0.90 = B alone; a drop means the span detection fires where it should not);
metrics.jsonl logs m on the span (`span_mean`) and the unmasked gate off the span (`off_mean`) per
tap: expected m near 1 on the span at blocks 3 and 7 and the off-span gate irrelevant; off-span m
drifting to 1 would mean the write is becoming an overwrite again.

Prediction: joint_id_test rises a lot, probably past 0.5 within the first few epochs (the bridge only
has to map A's value representation to B's for keys it sees). joint_ood_key is the real test: its
400 held-out keys never appear in bridge training, so a score there means the A -> B map generalises
across keys rather than memorising them, which is what distinguishes a channel from capacity.
Expected well below id and clearly above shuffled if the map is close to linear; near shuffled if the
bridge has to learn each key separately. The ratio ood / id is the number to watch (tier 1's H2
abstraction claim). The number that decides G1 is joint_ood_key for C3 against both shuffled and C7
on this identical recipe. Ceiling for reporting: block-3 patching (0.949) times A's recall per key,
so joint_ood_key around 0.85-0.90 is full marks, not 0.97.

## Recipe v2 result (chain `c3_v2`, 2026-10-25 11:41-13:19 UTC, ~1.6 GPU-h): the prediction failed

| condition (s42, 2000 rows, %) | joint_id_test | joint_ood_key | b_id_test | a_id_test |
|---|---|---|---|---|
| c3v2 | 0.8 | 0.7 | 89.8 | 0.9 |
| c3shufv2 | 0.7 | 0.7 | 89.8 | 0.9 |
| c7v2 (LoRA, lr 1e-3) | NaN from step ~1100 (fp16 loss scale -> 0); 0.2-0.4 at steps 500-1000 | | 0.4-8.2 | |
| c6o | 97.5 | 97.5 | | |

joint_id_test did not rise (pre-registered: past 0.5 within a few epochs); C3 = shuffled on every
split; b_id_test 89.8 = B alone, so the span mask does keep the bridge off B's own items (point 3 held).
C7 v2 overflowed at lr 1e-3 (the chain aborted there: the eval-time shuffle and the probe stage did not
run; both were run by hand below). Loss 3.8 -> 1.3 by step 300 and flat after, identical in C3 and
shuffled.

**Gate dynamics (metrics.jsonl `span_mean` / `off_mean`, identical in c3v2 and c3shufv2):** slot 0
(block 3) m on the span 0.55 at step 20, 0.77 at 40, 1.00 from step 60 on, off-span gate 0.95; slots 1
and 2 (blocks 7, 14) m = 0.00 from step 20 to the end. One slot won the race in 60 steps and the other
two died (clamp(tanh) gives no gradient once the pre-activation is negative).

**What the block-3 write contains (`_bridged_probe.py`, `_bridge_loss_diag.py` on c3v2):**
- ridge probe on B's post-read state at the key span: value 0.00-0.02, first digit 0.08-0.13 (chance)
  on joint_id_test and joint_ood_key, bus on = off = shuffled; rms(delta)/rms(h) 2.03 on the span,
  0.00 everywhere else (the write is where it should be, and it is a full replacement);
- loss on 64 joint rows: B alone 5.425, trained bridge 1.312, deranged writer 1.312;
- slot 0 writer latents: cosine 0.998 across prompts; slots 1 and 2 writers 0.09 (content-bearing,
  but their readers are dead). The standardised, LayerNormed inputs differ across prompts (xcos
  0.15), so the collapse is learned, not inherited from massive activations this time.

So the bridge converged to "replace every key span with one constant state": that alone takes B from
loss 5.4 to the marginal floor 1.3, and the content-bearing solution is not reachable from there by
the answer loss. Nothing in the write form stops the channel from carrying content: the same bridge
overfits 32 joint rows to loss 0.004 in 190 steps (`stages/c3v2_overfit.txt`).

**Row-count ladder (`stages/c3v2_ladder.txt`, lr 1e-3, batch 128, 400 steps, loss at the end):**

| rows | epochs | loss | active slot(s), m on span / off |
|---|---|---|---|
| 32 | 190 (full batch) | 0.004 | |
| 256 | 200 | 1.14 (floor 1.33 to step 240, then falling) | s0 0.63 / 0.36, s1 0.65 / 0.39, s2 0.97 / 0.83 |
| 1024 | 50 | 1.31 | s1 1.00 / 0.86; s0, s2 dead |
| 4096 | 12.5 | 1.33 | s0 0.99 / 1.00, s2 1.00 / 0.94; s1 dead |

The constant-erase attractor wins already at 256 rows; which slot does the erasing is arbitrary.
Memorisation of a few dozen rows is the only regime where the answer loss alone teaches content.

Reading: integration is possible (patching), the channel can carry content (32-row overfit, c3xfer
transport), the write lands where it should (probe), and the answer loss still does not find the
content-bearing solution because a content-free erase is a far closer minimum. This is an
optimisation obstacle of the frozen-reader setting, not a transport or integration failure. The G1
ordering pre-registered for v2 (C3 > shuffled, C7 on joint_ood_key) is unresolved, not negative: the
arm never left the floor on joint_id_test either.

Candidate next step (for Andrew; nothing launched): a dense channel target from the patching
experiment. B on the literal prompt gives, for every training row, the block-3 state the write should
produce at the key span (right-aligned value digits, the space token's state on the leading key
tokens); add lambda * ||c_h - h_literal||^2 on the span to the answer loss (one extra no-grad B forward
per step, ~+30 %). It is per-row, so the constant erase is no longer a minimum; the joint_train keys'
values are already in A, held-out keys are never shown, so joint_ood_key stays a clean test of
whether the learned A -> B map generalises across keys (the H2 question). Deviation to record:
privileged supervision of the bridge from the reader's own states at training time only. An
aux-only variant (no CE) first is a 10-minute transport check: ridge decodability at the span and
joint accuracy follow directly. C7 v2 needs lr 3e-4 (LoRA overflows in fp16 at 1e-3) when the recipe
is settled.

## Recipe v3 (dense channel target, plan deviations 6-7): pre-registered before any result (Andrew, 2026-10-25)

Target: B's block-3 / 7 / 14 states on the literal prompt at the key span (patching alignment `pad`),
regressed per dim in standardised units by each slot's write; the shuffled arm gets the identical
target. Stage `c3_aux` first: aux-only (ce_weight 0, 3 epochs) then `_forced_write_eval.py` writes the
bridge's content into B with m = 1 on the span. **Pass: forced-write joint_id_test >= 0.47** (half the
block-3 ceiling 0.949); a low MSE without it is not a pass. On pass, stage `c3_v3`: c3shufv3, c3v3,
c7v3 (lr 3e-4), c3v3st (target for 5 epochs then end loss only), eval-time shuffle and both probes on c3v3.

Predictions: shuffled climbs on joint_id_test (memorising key -> state through B's own key tokens),
floor on joint_ood_key. **G1 is read on joint_ood_key only**: C3 separating from shuffled and C7 there
is communication; full marks ~0.85-0.90. Two-stage: joint_ood_key holding after epoch 5 means the
end-loss landscape has the solution and from-scratch training cannot reach it; decaying back to the
erase solution means the channel is stable only under supervision. If the aux check fails, the G1
outcome stands as written above (integration possible, channel able to carry content, end-task
gradient through a frozen reader unable to connect the two).

## Aux-only check (chain `c3_aux`, 2026-10-25 13:5x-14:20 UTC, 0.3 GPU-h): **fail**, and why

| | result |
|---|---|
| aux MSE per dim (standardised), 3 epochs | 1.02 -> 0.40 (still falling slowly: 0.45 at step 500) |
| forced write (m = 1 on the span), joint_id_test / joint_ood_key | **0.0055** / 0.0070 (criterion >= 0.47) |
| learned gate (ce_weight 0: never trained) | m = 0 everywhere after step 20 |
| residual at block 3 / 7 / 14 (`_aux_residual.py`, 512 rows) | 0.53 / 0.36 / 0.34 overall; **value digits 1.20 / 0.76 / 0.69**, leading key tokens (target = the space's state) 0.12 / 0.11 / 0.13 |
| target per-token rms (sd units) | 0.90 +- 0.26 (0.57-2.09); the write's rms is one scalar per slot, 0.66-0.72 |
| ridge probe on the write at the last digit (value / first digit) | 0.01-0.05 / 0.11-0.17, seen and held-out keys alike |

The bridge fitted the constant part of the target (62 % of the pairs are leading tokens whose target is
the state of a space) and learned nothing about the digits in 936 steps: digit MSE 1.2 is worse than
writing zero (the target's variance, 0.81). The write carries no value, even for training keys.

**How exact the write would have to be (`_patch_probe.py --noise`, `--pca`, 500 rows):**

| block-3 patch with | joint_ood_key | block-7 patch with | joint_ood_key |
|---|---|---|---|
| exact literal states | 0.946 | exact | 0.848 |
| per-dim noise 0.2 sd (MSE 0.04) | 0.038 | noise 0.2 | 0.092 |
| noise 0.3 (MSE 0.09) | 0.016 | noise 0.3 | 0.030 |
| noise >= 0.45 | <= 0.006 | noise >= 0.45 | <= 0.016 |
| top-4 PCs of the span states | 0.006 | PCA 4 | 0.010 |
| PCA 16 | 0.040 | PCA 16 | 0.020 |
| PCA 64 | 0.204 | PCA 64 | 0.340 |
| PCA 256 | 0.846 | PCA 256 | 0.822 |

B integrates a number only from a state that is right to within ~0.1 sd per dimension across a few
hundred dimensions: a 256-dimensional projection of its own literal states still works, 64 does not,
and isotropic noise of 0.2 sd destroys it. The number representation B's arithmetic reads is
high-dimensional and precise, not a few value directions.

**Reading (the G1 outcome, as pre-registered for a failed aux check):** integration is possible
(patching 0.95 at block 3), the channel can carry content (c3xfer transport, 32-row overfit), the
write lands where it should (span mask), and the end-task gradient through the frozen reader
converges to a content-free erase. Supervising the write directly toward the states B needs did not
change that within the budget, because those states must be reproduced to ~0.1 sd across hundreds of
dimensions from a 16 x 512 latent channel, and after three epochs the bridge had not started to fit the
digit positions. Whether 30-40 epochs would (c3xfer's transport took that long to reach 16-27 % on a
far easier target) is the one open question; it costs ~2 GPU-h per arm and the precision requirement
argues against it.

Not launched: stage `c3_v3` (shuffled / C3 / C7 / two-stage), pending Andrew's call on the failed check.

## Cross-depth handoff without a bridge (Andrew's test, 2026-10-25; `scripts/dl385/_cross_patch.py`)

A's late key-span states (A-inline, blocks 24 / 26 / 27, where A holds the value at the key token) are
written into B's block 3 at the same positions, either copied directly or through a ridge-fitted linear
map (standardised per dim, lambda by held-out MSE) trained on 800 joint_train items (9270 span pairs)
toward B's own literal-prompt states at the patching alignment. The fit never sees a held-out key.

| A layer | ridge lambda | held-out MSE per dim (sd units) | mean-only baseline |
|---|---|---|---|
| block 24 | 1000 | 0.683 | 0.968 |
| block 26 | 1000 | 0.676 | 0.968 |
| block 27 | 1000 | 0.668 | 0.968 |

| handoff into B block 3 (1000 rows) | joint_ood_key | joint_id_test |
|---|---|---|
| A block 24, direct / linear | 0.005 / 0.009 | 0.007 / 0.014 |
| A block 26, direct / linear | 0.008 / 0.009 | 0.005 / 0.011 |
| A block 27, direct / linear | 0.004 / 0.009 | 0.007 / 0.010 |

Floor everywhere. A linear map from A's value-bearing state to B's number state explains about 30 % of
the target variance (MSE 0.67 against 0.97) and the tolerance table says the write must be within ~0.04;
the two models' bases are not aligned enough at these depths for a linear handoff, so the bridge gets no
useful initialisation from it and the LatentMAS-style handoff baseline is itself at the floor. Together
with the aux-only check this bounds what any channel must do here: a non-linear map, precise to ~0.1 sd
across a few hundred dimensions, learned from the answer loss or from the dense target.

## Class-mean patching (Andrew's test, 2026-10-25; `scripts/dl385/_classmean_patch.py`): B's number state is mostly a codebook

B's block-3 literal states averaged over 800 joint_train items per class and written into the key span
of the test prompts with the key's TRUE digits (codebook side only; A decodes the first digit at 0.99).
Coarse classes: (offset from the span end, digit) for digit positions and (offset) for the leading
tokens, 23 classes; fine: the same keyed also by the key's index in the expression, 69 classes.

| classes | joint_ood_key | joint_id_test |
|---|---|---|
| coarse (23) | 0.658 | 0.650 |
| fine (69) | **0.706** | **0.713** |
| exact literal states (ceiling) | 0.946 | |

Two thirds to three quarters of the ceiling from a fixed vector per (key index, offset, digit): the
channel reduces to about 13 bits per key plus a little context, and the ridge result above measured the
wrong thing (a piecewise-constant target is not a linear function of A's state). The dense target is
therefore restructured as a codebook (recipe v4, below) rather than the raw literal states.

## Recipe v4 (codebook target, plan deviation 10): pre-registered before any result (2026-10-25)

Stage `c3_v4`: aux-only codebook check (3 epochs, ce_weight 0) with the forced-write eval first, **pass =
forced-write joint_id_test >= 0.47** (the codebook ceiling itself is 0.71); then c3shufv4, c3v4, c7v3
(lr 3e-4), c3v4st (codebook target for 5 epochs then end loss), eval-time shuffle and both probes on c3v4.
Predictions unchanged from v3: shuffled climbs on joint_id_test by memorisation and sits at the floor on
joint_ood_key; **G1 is read on joint_ood_key only**; C3 separating from shuffled and C7 there is
communication; full marks are now the codebook ceiling, ~0.70, not 0.95. Two-stage reading as before.
If the aux-only check fails here too, the negative closes with the complete dissection (integration
possible, value present in A, basis misaligned, B's state a codebook, end-task gradient collapses to erase,
codebook regression not fitted in budget) and the explicit discrete-bottleneck bridge is the follow-on.

## Training-free pipeline and what A actually exposes (2026-10-25; `_tf_pipeline.py`, `_a_value_probe.py`)

**Pipeline** (Andrew's arm c9tf): ridge-decode each key's value from A's block-27 state at the key's last
token (fit on 800 joint_train items, 1854 key occurrences), write the fine codebook with the decoded
digits into B's block 3, generate.

| split | A decode (100-class value) | pipeline | codebook with true digits |
|---|---|---|---|
| joint_ood_key | **0.040** | 0.009 | 0.706 |
| joint_id_test | 0.703 | 0.324 | 0.713 |

The codebook side behaves (0.324 ~ 0.71 x 0.70^(keys per item)); the decode does not generalise to
held-out keys. **Why:** ridge probes on A's states, lambda by key-grouped CV on training keys, scored
on the held-out keys of joint_ood_key:

| A layer | position | tens | units | value | tens by key index 1 / 2 / 3 |
|---|---|---|---|---|---|
| block 23 | key last token | 0.35 | 0.13 | 0.01 | 0.26 / 0.29 / 0.17 |
| block 25 | key last token | 0.59 | 0.11 | 0.02 | 0.55 / 0.53 / 0.34 |
| block 26 | key last token | 0.78 | 0.12 | 0.05 | 0.77 / 0.76 / 0.58 |
| block 27 | key last token | **0.90** | **0.14** | 0.07 | 0.90 / 0.88 / 0.76 |
| blocks 23-27 | token after the key | 0.11-0.17 | 0.10-0.11 | 0.01-0.02 | |

A-inline recalls a value as two digit tokens: the tens digit is decided at the key token (it is the next
token A would emit; the probe reads it at 0.90 for keys A never saw in this format), the units digit is
computed one generation step later and **does not exist anywhere in A's prompt-only pass** (chance at
every layer and position). A prompt-only latent channel from this A can therefore carry the first digit
of a held-out key's value and nothing else, whatever the bridge, and arithmetic on a two-digit value
with one digit missing scores at the floor. This explains every joint_ood_key result above, and
c3xfer's 16-28 % on *seen* keys (tens from A, units memorised through B's own key tokens).

Consequences, for Andrew:
- `c3_v4` is not launched: with the units digit absent from the writer's states, its joint_ood_key
  ceiling is ~0 by construction, and joint_id_test would measure memorisation only.
- The finding is general for latent bridges that read a writer's prompt-only pass (C2C, LatentMAS
  style): the states carry what the writer would emit *next*, not its whole answer. Letting A generate
  before writing turns the channel into text (C6).
- A tier 1 where the latent channel can succeed needs the value to be decided at the key token: data v7
  with single-digit values (0-9), or a single-token value vocabulary. With one digit per key the
  codebook write carries ~3.3 bits per key, k = 1 latent per key is the narrow channel in its sharpest
  form, and the pre-registered comparison (C3 vs shuffled vs C7 on joint_ood_key) is finally testable.

## Data v7: single-digit values (plan-03 deviation 9; Andrew, 2026-10-25) and the v7 pre-registration

The A-side probe above is the headline finding and the reason for v7: a latent channel read from the
writer's prompt pass carries at most the writer's next-token decision. A-inline recalls "42" as two
tokens and decides only the "4" at the key token; the "2" is computed one step later and is at chance in
every prompt-only state. Tier 1 therefore tests **single-token transfer**: values 0-9 (`value_max: 9`),
B's literals 0-19, `//` and `%` dropped from B's extra operators, b_train 16000 (the 0-9 expression
space is small). 2000 keys over 10 values; joint answers take 60 distinct values with "12" at 4.7 %, so
**the marginal floor is ~0.05**. Specialists A-inline and B and the C6 baselines are retrained (chain
`specialists_v7`); old run dirs are `*-v4data` on dl385; results rows carry the data hash.

Pre-registered, before any v7 result:
- c6o is confirmed first; it is the text ceiling. Patching with B's own literal states gives the latent
  ceiling at block 3; class-mean patching gives the codebook fraction f (one digit per key, so a single
  class per key now).
- A's probe on held-out keys should decode the value at ~0.90 at block 27 (it is the next token).
- Training-free pipeline (arm c9tf): about 0.90^(keys per item) x f on joint_ood_key. The trained
  bridge must beat it.
- Decisive arms (chain `c3_v7`, s42 first): c3shufv4 (shuffled writer: decodes a random digit, floor
  ~0.05 on joint_ood_key, may climb on joint_id_test by memorising key -> digit through B's key tokens),
  c3v4 (codebook write, k = 3 = one digit slot per key, digit CE + answer CE), c7v3 (LoRA on B, lr 3e-4),
  c3v4e (codebook write, end loss only), c3v2 (generic interp bridge, k 16, end loss only: does the erase
  collapse recur when the target is possible?), c3v4st (two-stage). **G1 is read on joint_ood_key:**
  C3 above both shuffled and C7 is communication; C3 near the training-free pipeline means the
  bridge learned the decode and the lookup and nothing more; above it, the context correction earned
  something; the ceiling is the block-3 patch. Three seeds follow for whatever separates.

## v7 specialists, attempt 1 (chain `specialists_v7`, 2026-10-25 15:40-17:0x UTC, 1.4 GPU-h): A did not memorise

| run | result |
|---|---|
| spec-a-inline (v7, lr 1e-4, fp32, 30 epochs = 3270 steps) | loss 0.90 from step 20 to the end; a_id_test 0.131, a_inline_test 0.128, a_train 0.124 (chance over 10 values is 0.10); 0.86 GPU-h |
| spec-b (v7 first cut: literals 0-19, no `//` `%`, 16k rows, 10 epochs) | b_train 1.00, **b_id_test 0.787** (gate 0.90), c6o on v7 joint **0.650 / 0.670** (id / ood_key); 0.50 GPU-h |
| c6s / c6b / c6a with that A and B | 0.07 / 0.03 / 0.01 (A at chance) |

B: the 0-19 literal space holds ~9k non-degenerate 1-2-op expressions, so 16k rows x 10 epochs
memorised the table instead of learning arithmetic. Fix: B's data settings go back to v4's
(literals 0-99, `//` `%`, 50k rows); the b files are then byte-identical to v4's (sha d178b530a1d4)
and the v4-trained B (b_id_test 0.8985, c6o 0.975 on v4 joint) is reused; only keys and the a / joint
files are v7. The 0-19 B is kept as `spec-b-tier1-s0-v7lit19`.

A: the same recipe memorised 2k keys with 100 values in 8 epochs (a_id_test 0.9965) and sits at
the marginal (CE ~0.9 = digit at chance + eos) for 30 epochs with 10 values. The pre-memorisation
plateau (README, "What fixed specialist A") is longer here, not shorter. Probes before retraining
(`stages/debug_memo_v7.txt`, QA-only A): 500 keys at lr 1e-4, and 2000 keys at lr 3e-5 and 1e-5
(at 1000 keys in v4, 3e-4 lengthened the plateau relative to 1e-4). The plateaued run is kept as
`spec-a-inline-tier1-s0-v7-plateau`.

### v7 specialists, attempt 2: what breaks A's plateau, and c6o on v7

Memorisation probes (`stages/debug_memo_v7.txt`, QA-only A, fp32, batch 128; a_id_test / a_train):

| keys | lr | step 250 | 500 | 750 | 1000 | 1250 |
|---|---|---|---|---|---|---|
| 500 | 1e-4 | plateau (loss 0.76-0.77 to step 1000) | | | | |
| 2000 | 3e-5 | 0.09 / 0.10 | 0.11 / 0.10 | 0.64 / 0.63 | 0.98 / 0.98 | 1.00 / 1.00 |
| 2000 | 1e-5 | 0.12 / 0.12 | **0.96 / 0.97** | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |

With 10 values the plateau is an lr problem: the lower the lr, the sooner it breaks (the opposite
direction from what 1000 keys x 100 values suggested in v4, where 3e-4 was slower than 1e-4 and 1e-4
was fine). `specialist_a_inline.yaml` now uses lr 1e-5 (chain `specialists_v7b`: A, then c6s / c6b / c6a).
**c6o on v7 joint with the v4 B: joint_id_test 0.966, joint_ood_key 0.956** (ood_template 0.467,
ood_both 0.456): the text ceiling for the v7 arms. `c3_v7` is queued behind `specialists_v7b` with a
guard that aborts unless A-inline's a_id_test on the current data is >= 0.95.

**v7 specialists, attempt 2 (chain `specialists_v7b`, 2026-10-25 18:25-18:37 UTC):** A-inline at lr 1e-5
early-stopped at step 500 (0.13 GPU-h): **a_id_test 0.992, a_inline_test 0.995**, a_train 1.00; joint
splits 0.004-0.006 (A alone cannot do the arithmetic). B = the v4 B (b_id_test 0.8985). Text channels on
v7 joint: c6o 0.966 / 0.956, **c6s 0.944 / 0.952** (A's recalled values substituted into the expression),
c6b 0.015 / 0.017, c6a 0.020 / 0.010 (id / ood_key). The v7 decisive chain `c3_v7` passed the A guard and
started 18:37 UTC.

## v7 results, part 1 (chain `c3_v7`, 2026-10-25 18:38-19:53 UTC): the training-free channel works, the first C3 overflowed

**A on v7 (held-out keys, key-grouped CV; `_a_value_probe.py`):** the value is the next token now, and
it is in A's prompt-only pass: 0.98 at block 27, 0.81 at block 26, 0.46 at block 25 (the token after the
key: 0.65 at block 27). The v4 "tens only" result was the two-token problem, as predicted.

**B ceilings on v7 joint_ood_key (1000 rows; `_patch_probe.py`, `_classmean_patch.py`):**

| write into B | block 3 | block 7 | block 14 |
|---|---|---|---|
| B's own literal states (pad alignment) | **0.771** | 0.426 | 0.129 |
| fine codebook, true digits (41 classes) | **0.766** | 0.440 | 0.104 |
| coarse codebook (14 classes) | 0.676 | 0.384 | 0.080 |
| none / literal prompt (c6o) | 0.011 / 0.953 | | |

Single-digit spans sit worse in B than two-digit ones did (0.77 vs 0.95 at block 3: four space-states
and one digit is a shape B never saw), and the codebook *is* the block-3 ceiling: the context remainder
that gave v4 a 0.71 -> 0.95 gap is gone. Blocks 7 and 14 are poor places to write for this task.

**Training-free pipeline (arm c9tf; `_tf_pipeline.py`, 2000 rows):** ridge decode of the value from A's
block-27 state at the key token (training keys only; held-out decode **0.981**), codebook write into B's
block 3 with the decoded digit: **joint_ood_key 0.745**, joint_id_test 0.726 (codebook with true digits
0.773 / 0.737). A ~3.3-bit-per-key channel with no training takes B from 0.011 to 0.745 on keys A never
saw in this format; C7 cannot score here at all. This is the number the trained bridge has to beat, and
it is 97 % of the block-3 ceiling.

**Aux-only codebook check (c3cbaux, 3 epochs, digit CE only):** digit CE 0.145 (digits predicted), but
the forced write with all three taps on gave 0.131 / 0.059 (id / ood). Writing codebook means at blocks 7
and 14 as well is what breaks it (their own ceilings are 0.44 and 0.10); the per-slot forced eval is in
the resumed chain.

**Decisive arms, first pass (s42):**

| arm | step 500 | step 1000 | end |
|---|---|---|---|
| c3shufv4 (shuffled writer, identical recipe) | id 0.102 / ood 0.062 | 0.114 / 0.062 | 0.110 / 0.062; gates s0 1.0, s1 0.0, s2 1.0 |
| **c3v4 (codebook write, k = 3)** | **id 0.434 / ood 0.284** | 0.390 / 0.264 | fp16 overflow from step ~600 (scale -> 0), NaN; chain aborted (rc 8) |

b_id_test 0.916 in both (= B alone on v7 b files; the span mask keeps the bridge off B's items). C3 was
4.6x the shuffled control on joint_ood_key at step 500 and falling when the unbounded context correction
blew up, exactly as the unbounded Out had in c3_mix. Fix `7e5b3b5`: the correction is soft-bounded to
4 sd per dimension (tanh); zero init unchanged. Resumed chain `c3_v7b`: per-slot forced evals on the
aux check, shuffled (rerun on the bounded form), C3, C7 (lr 3e-4), c3v4e (end loss only, codebook
write), c3v2 (generic bridge, end loss only), c3v4st (two-stage), eval-time shuffle and probes on C3.
Reporting ceiling for v7: block-3 patch 0.771; training-free pipeline 0.745; floor 0.05.

Early taps do not raise the v7 ceiling: patching B's own literal states at the embeddings / block 0 / 1 / 2
gives 0.765 / 0.795 / 0.797 / **0.815** (pad; tail 0.007-0.011 everywhere), against 0.771 at block 3. The
~0.8 cap comes from the span shape (four space-states and one digit), not from the depth, so the B taps
stay at 3 / 7 / 14 and the reporting ceiling is 0.77-0.82.

## v7 results, part 2 (chain `c3_v7b`, 2026-10-25 20:30-22:07 UTC, 1.6 GPU-h): the bridge communicates, and loses to the training-free channel

Bounded correction (`CORR_CAP` 4 sd, `7e5b3b5`): no overflow in any arm (scale held at 32768, two
skipped steps in 3120). Single seed (s42), joint_id_test / joint_ood_key on 2000 rows; b_id_test 0.916
for every bridge arm (= B alone).

| arm | step 500 | 1000 | 1500 | 2000 | 2500 | 3000 | final eval (id / **ood_key**) | gates at the end (block 3 / 7 / 14: span mean, frac on) |
|---|---|---|---|---|---|---|---|---|
| c3shufv4 (shuffled writer) | .110 / .066 | .068 / .062 | .106 / .076 | .110 / .066 | .112 / .068 | .106 / .074 | 0.095 / **0.079** | 0.12, 0.55 / 0.41, 0.38 / 0.59, 0.87 |
| **c3v4 (codebook write, k = 3, digit CE + answer CE)** | .170 / .102 | .154 / .088 | .476 / .244 | .724 / .350 | .772 / .368 | .804 / .370 | **0.793 / 0.351** | **0.44, 0.37** / 1.0, 0.80 / 1.0, 0.87 |
| c7v3 (LoRA on B, lr 3e-4, rank-matched) | .114 / .064 | .224 / .058 | .754 / .060 | .890 / .044 | .958 / .050 | .992 / .066 | 0.992 / **0.070** | - |

Other splits: c3v4 a_id_test 0.33 (B answers A's recall items through the bridge; shuffled 0.08);
c7v3 a_id_test 0.0075 and **b_id_test 0.042**: the LoRA that memorises the 1600 training keys destroys
B's own arithmetic (0.916 -> 0.042), so C7 is not a composition at all, it is a retrained B.
Fine: c3v4 ran 3120 steps at 0.53 s/step (0.47 GPU-h); its first 1000 steps sit at the floor and the climb
starts between steps 1000 and 1500, the same shape the overflowed run showed before step 600 was a false
start.

**Reading against the pre-registration (joint_ood_key):** c3v4 0.351 is 4.4x the shuffled control (0.079)
and 5x C7 (0.070), both at the ~0.05-0.08 floor: **the trained bridge communicates about held-out keys**
(single seed; three seeds and the k sweep follow). It is **half the training-free pipeline (0.745)** and
45 % of the block-3 ceiling (0.771). In the pre-registered vocabulary this is below "learned the decode
and the lookup and nothing more": a bridge trained end to end on the same taps, with the same codebook
and A's value exposed at 0.98, does worse than ridge + lookup. Where the loss goes: the slot that writes
into block 3, the only tap whose ceiling is high (0.77; blocks 7 and 14: 0.44 / 0.10), ends with the
*weakest* gate (span mean 0.44, on for 37 % of span tokens) while the two deep slots saturate at 1.0.
Gradient reaches the deep taps more easily and the optimiser spends the capacity where the ceiling is
low. The id / ood gap (0.79 vs 0.35) says a good part of the in-distribution score is key -> digit
memorisation on top of the channel (B's span states carry the key identity to the reader's query).

**Per-slot forced write on the aux-only run (c3cbaux; digit CE 0.145):** learned gate 0.0085 / 0.0080;
forced m = 1 on slot 0 (block 3) only: 0.023 / 0.0225; slots 0 and 1: 0.032 / 0.0275 (id / ood). So the
"blocks 7 / 14 break it" explanation of part 1 is wrong: forcing the block-3 write alone, with the digit
head at CE 0.145, does not reproduce the 0.766 the same codebook gives when patched directly. Open:
the forced write and `_classmean_patch.py` differ in something other than the digit (soft vs argmax
codebook mix, the standardisation round trip, or the write at every span token vs the aligned
positions). `_forced_write_eval.py --slots 0` and `_bridged_probe.py` on c3v4 are in chain `c3_v7c`.

Chain `c3_v7b` died at the c3v4e preflight (`fe70fa9`: a write codebook with the aux target off had no
literal alignment to build its codebook from). Chain `c3_v7c` (22:15 UTC) runs the two end-loss arms,
the two-stage arm, eval-time shuffle and the two c3v4 probes. Tier-1 GPU-h used: ~18.6.

## v7 results, part 3 (chain `c3_v7c`, 2026-10-25 22:15-23:50 UTC, 1.5 GPU-h): the digit target is what finds the channel

Same recipe and taps as c3v4 (s42; joint_id_test / **joint_ood_key**, 2000 rows; b_id_test 0.8985 on
the full split for every bridge arm, 0.916 on the 500-row in-training sample):

| arm | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | final (id / **ood_key**) | end gates (block 3 / 7 / 14 span mean) |
|---|---|---|---|---|---|---|---|---|
| c3v4e (codebook write, **end loss only**) | .006 / .004 | .014 / .012 | .012 / .012 | .012 / .012 | .012 / .012 | .012 / .012 | 0.011 / **0.010** | 0.59 / 0.0 / 0.0 |
| c3v4st (digit CE for epochs 0-4, **end loss only from step 1580**) | .098 / .070 | .462 / .196 | .686 / .202 | .742 / .236 | .782 / .312 | .774 / .318 | 0.796 / **0.303** | 0.60 / 0.0 / 1.0 |
| c3v2 (generic interp bridge, k 16, end loss only) | .100 / .066 | .104 / .062 | .110 / .060 | .120 / .082 | .116 / .068 | .126 / .068 | 0.099 / **0.098** | 0.98 / 1.0 / 0.0 |
| c3v4, **eval-time shuffled writer** (trained bridge, A sees another item) | | | | | | | 0.064 / **0.075** | |

Reference: c3v4 0.793 / 0.351; shuffled 0.095 / 0.079; training-free 0.726 / 0.745; floor ~0.05.

- **End loss alone does not find the channel, on either architecture.** c3v4e sits *below* the marginal
  floor at 0.01 for 3000 steps: the block-3 gate opens to 0.59 and writes something that erases B's
  digit (the erase attractor of recipe v2, now with a target that is known to be possible), while the
  deep gates stay shut. c3v2 (k 16, generic write) stays at the floor with blocks 3 and 7 fully open.
- **Once the digit target has placed the solution, the end loss keeps and improves it.** c3v4st loses
  the teacher at step 1580 with ood_key 0.20 and climbs to 0.32 over the next 1500 end-loss-only steps
  (c3v4, with the teacher on throughout, 0.35). The end-loss landscape contains the channel; gradient
  descent from the zero-gate start cannot reach it. This is the pre-registered "holding" outcome.
- **The trained bridge is reading A, not memorising B's keys.** Deranging the writer at eval drops
  c3v4 to 0.064 / 0.075 (= the shuffled-trained control), so the 0.79 in-distribution score comes from
  A's states. The id / ood gap (0.79 vs 0.35) is then the digit head's decode of A's state generalising
  to held-out keys at ~0.4 where ridge over the same block-27 states generalises at 0.98: the
  cross-attention reader (d_bus 512, 8 heads, trained end to end with a 1600-key table) overfits the
  training keys' A-states where a 1024 -> 10 linear map does not. (The bridged-state probe on c3v4,
  chain `c3_v7d`, measures this directly.)
- c3v4st's digit-CE value after the switch (24, unused) shows the digit head drifts freely once
  unsupervised while the answer accuracy holds: B does not need calibrated digit logits, only the
  codebook mix they select.

**Where this leaves G1 on v7 (single seed):** communication is real (C3 0.35 vs shuffled 0.08 and C7
0.07) but *every* positive C3 number needed the digit-level teacher, and the best trained channel is
half of the training-free decode + lookup (0.745) that uses the same A state, the same codebook and
no gradient. The bridge's own contribution over the lookup (the context correction) is negative so
far. Three seeds of c3v4 and the k sweep are the pre-registered follow-on for "C3 separates from
shuffled"; a bridge arm that could plausibly beat 0.745 is a linear (ridge-like) digit head on the
block-27 state, or the training-free decoder as the digit head's initialisation.

**c3v4 probes (chain `c3_v7d`, 2026-10-26 00:00 UTC; `_bridged_probe.py` now passes slot ids):** ridge
decode of the value from B's states (key-grouped CV on 800 rows, 1000 scored), bus off / on / shuffled:

| B state | joint_id_test off / **on** / shuf | joint_ood_key off / **on** / shuf |
|---|---|---|
| block 3, key token | 0.09 / **0.47** / 0.11 | 0.15 / **0.24** / 0.10 |
| block 7, key token | 0.07 / **0.47** / 0.12 | 0.10 / **0.38** / 0.10 |
| block 14, key token | 0.08 / **0.55** / 0.09 | 0.07 / **0.35** / 0.13 |
| block 14, last token | 0.12 / **0.50** / 0.11 | 0.13 / **0.37** / 0.08 |

Where the bus writes (bus on, mean |gate| / rms(delta)/rms(h)): block 3 0.45 / **49.5**, block 7 1.00 /
**35.5**, block 14 1.00 / 1.02 on key tokens; exactly 0 elsewhere (the span mask holds). Forced m = 1 on
slot 0 alone (blocks 7 / 14 off): 0.033 / 0.0295 (learned gates 0.793 / 0.351).

Reading: the trained "codebook write" is not a codebook write. At blocks 3 and 7 the delta is 35-50x
the RMS of B's own state, which only the correction term can produce (the codebook means are B's own
states, RMS ~1x; `CORR_CAP` is 4 sd *per dimension*, and B's block-3 states have a few massive-
activation dimensions whose calibrated sd is huge). The value is decodable from B's states on held-out
keys at 0.24-0.38 after the write, which is the whole story of joint_ood_key 0.35: what the bus puts
into B carries the digit at about that rate, B then does its part (c6o-level) on what it gets. The
deep slots (ceilings 0.44 / 0.10 for a clean write) end up carrying as much as block 3 because the
correction, not the codebook, is doing the writing; turning the deep slots off and pushing block 3 to
m = 1 destroys B (0.03). The remaining question, why the *pure* codebook write (aux-only run, corr = 0)
also scores 0.02 where the direct patch of the same means scores 0.77, is run as `_codebook_write_check.py`
(chain `c3_v7e`): forced slot-0 write with the trained soft mix, a hard one-hot of the digit head's
argmax, the true class one-hot, and the true class with the correction zeroed; the last should equal the
patch.

## The codebook write was never a codebook write (chain `c3_v7e`, 2026-10-26 00:10 UTC; `_codebook_write_check.py`)

Forced m = 1 on slot 0 (blocks 7 / 14 off), 2000 rows, joint_id_test / joint_ood_key:

| run | learned gates | soft (as trained) | hard (argmax one-hot) | oracle (true digit) | **oracle, correction zeroed** |
|---|---|---|---|---|---|
| c3cbaux (aux only, digit CE 0.145) | 0.009 / 0.008 | 0.023 / 0.022 | 0.024 / 0.022 | 0.023 / 0.024 | **0.738 / 0.773** |
| c3v4 (digit CE + answer CE) | 0.793 / 0.351 | 0.033 / 0.029 | 0.033 / 0.029 | 0.033 / 0.029 | **0.738 / 0.773** |

The bus's codebook path with the true digit and no correction equals the direct class-mean patch
(0.766 on 1000 rows); the write mechanism, the slot ids, the standardise round trip are all right. And
**any trained correction destroys it**, oracle digits or not. Cause: the correction is bounded to 4 sd
per dimension in the reader's standardised units, and B's calibrated per-dim sd at block 3 is 58 rms,
1870 max (mu up to 375): Qwen3's massive-activation dimensions. A correction of 0.1 z in such a dim is
~190 in B's units, in the dimensions B's number state cannot tolerate (noise 0.2 sd per dim already
gave 0.04 on v4). The aux-only run's correction was trained at all (weights rms 0.011 from a zero
init with the answer CE off) because slot 0's write changes B's blocks 7 and 14, hence slots 1 and 2's
queries and their digit CE. The trained c3v4 therefore never used the codebook: its block-3 and block-7
writes are 35-50x B's RMS, pure correction, and its 0.351 is what B can recover from a brute-force
overwrite that the deep slots learned to read back.

**Plan deviation 11 (`bus.corr_cap: 0`, condition c3v4nc, chain `c3_v7f`):** the correction is removed;
the write is the codebook mean the digit head selects. Pre-registered before the result: the arm's
joint_ood_key is bounded above by the oracle (0.773) times the digit head's held-out accuracy; the
check's new `soft-nocorr` / `hard-nocorr` modes on c3cbaux give that number for an aux-only-trained
head before the arm trains. Prediction: c3v4nc beats c3v4 (0.351) and, if the digit head generalises
like the ridge decoder (0.98), reaches ~0.75 = the training-free pipeline; the gap between them is
then exactly the cross-attention digit head's generalisation against a linear probe on A's block-27
state. Below 0.5 means the head overfits the 1600 training keys and the linear head is the next arm.

## v7 results, part 4 (chain `c3_v7f`, 2026-10-26 00:25-01:00 UTC, 0.6 GPU-h): the pure codebook write, trained end to end, is worse than the aux-only head

**Check modes (forced m = 1 on slot 0, correction zeroed; id / ood_key):** what each trained digit head
delivers through the pure codebook write: c3cbaux (aux only, 3 epochs) soft **0.556 / 0.400**, hard
0.525 / 0.382; c3v4 soft 0.198 / 0.163, hard 0.095 / 0.110; oracle 0.738 / 0.773. The aux-only head
alone, forced through the right slot, already beats every trained bridge on held-out keys (0.40 vs
c3v4's 0.351), and it is 52 % of the oracle: the cross-attention digit head generalises to held-out
keys at about half the rate of a ridge probe on A's block-27 state (0.98).

**c3v4nc (plan deviation 11: codebook write, no correction, digit CE + answer CE, s42):**

| step | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | final (id / **ood_key**) | end: digit CE / answer CE | gates 3 / 7 / 14 |
|---|---|---|---|---|---|---|---|---|---|
| c3v4nc | .090 / .078 | .056 / .070 | .072 / .086 | .098 / .110 | .110 / .112 | .172 / .152 | 0.164 / **0.152** | 0.505 / 0.958 | 1.0 / 0.0 / 0.5 |

Trainable 11.07 M (0.93 % of 2N; c3v4 15.8 M with the correction). The pre-registered prediction
(> 0.351, ~0.75 if the head generalised) **failed**: 0.152, above the floor and the shuffled control
(0.079) but below c3v4 and far below the aux-only head's 0.40. The digit CE ends at 0.505 where the
aux-only run reached 0.145 in a third of the steps: the answer CE, back-propagated through the softmax
mix into the same logits, fights the digit target (B's answer is best served by some mixture of class
means, not by the right one-hot, when the head is uncertain), and the block-14 slot, whose clean-write
ceiling is 0.10, opens to 0.5 and writes codebook means B cannot use there. Nothing overflowed.

**Where tier 1 stands after v7 (all s42, joint_ood_key):** floor 0.05; shuffled 0.079; C7 0.070;
end-loss-only bridges 0.010-0.098; c3v4nc 0.152; **c3v4 0.351** (correction brute force); two-stage
0.303; aux-only head forced through the pure write 0.400; **training-free ridge + lookup 0.745**;
oracle through the bus 0.773; patch ceiling 0.771-0.815; text (c6o) 0.956. Every number the bridge
earns on held-out keys came from the digit-level teacher, and the best trained bridge is half the
training-free channel. The loss is located: the bus's write side is exact (oracle = patch), B's side
is exact (patch = ceiling), the gap is **the reader's decode of A's state generalising to unseen keys**
(0.40-0.55 of oracle for a cross-attention head over 3 latents vs 0.98 for a linear map on A's state
at the aligned token). Candidate next arm, already named as the fallback in plan deviation 10: a linear
digit head on the writer's standardised state at the reader's own position (A and B tokenise the same
prompt, so the key token is at the same index in both; no attention, no latents; the bottleneck is the
11-way digit per span token, ~3.5 bits), trained with digit CE and answer CE, gate learned. That is the
ridge probe as a bridge; if it reaches ~0.75 the composition works with a channel of a few bits per
key and the Perceiver bus was the wrong reader for this writer. Decision with Andrew (G1).

## Phase 1 closure, chain 1 (chain `closure_1`, 2026-10-26 06:58-08:29 UTC, 1.3 GPU-h): the aligned linear reader

**C3 = c3al by the pre-registered threshold: joint_ood_key 0.7115 (s42, 2000 rows; 0.724 on the 500-row
training eval), above the 0.70 line.** Config `configs/tier1/c3al-tier1-k1.yaml` (plan deviation 12: `bus.read:
aligned`, `mode: wide`, `write: codebook`, `corr_cap: 0`; the writer's per-token latent at B's own position goes
through a 512x11 digit head, the write is the codebook mean the softmax selects, the gate is the span-masked
clamp(tanh), zero-init). Trainable 3.21 M total, 1.60 M in B's loss path (0.13 % of 2N; c3v4 15.8 M), 3120 steps,
0.43 GPU-h, peak 10.2 GB, no overflow.

| arm (s42) | 500 | 1000 | 1500 | 2000 | 2500 | 3000 | final id / **ood_key** / b_id | end: digit CE / answer CE | gates 3 / 7 / 14 |
|---|---|---|---|---|---|---|---|---|---|
| c3shufal (shuffled writer) | .052 / .062 | .054 / .068 | .060 / .062 | .056 / .068 | .054 / .066 | .058 / .072 | 0.056 / **0.0565** / 0.8985 | 0.822 / 1.865 | 0.92 / 0.44 / 0.68 |
| **c3al** (digit CE + answer CE) | .622 / .600 | .738 / .714 | .738 / .718 | .740 / .722 | .742 / .718 | .738 / .724 | 0.7355 / **0.7115** / 0.8985 | 1.5e-5 / 0.256 | **1.0 / 0.0 / 0.0** |
| c3alst (digit CE only for epochs 0-4) | .008 / .006 | .008 / .006 | .008 / .006 | .832 / .580 | .858 / .626 | .858 / .620 | 0.8795 / **0.593** / 0.8985 | 1.3e-3 / 0.084 | 1.0 / 1.0 / 0.2 |

Reading, clause by clause:
- **Composition works with a few-bit channel.** c3al reaches 0.7115 on keys A never saw in the joint format
  against the training-free ridge + codebook pipeline's 0.745 and the oracle-through-the-bus 0.773: the trained
  bridge is now 92 % of the oracle where c3v4 (the cross-attention reader) was 45 %. The channel is one 11-way
  digit per span token (~3.5 bits), and the bridge learned it in 500 steps (0.60 at step 500, flat from 1000).
  The Perceiver bus was the wrong reader for a writer that exposes one token: the same writer, the same codebook
  write, the same losses, read linearly at the aligned position, doubles held-out accuracy.
- **Shuffled control at the floor:** 0.0565 (pre-registered <= 0.10). Its gates open (0.92 / 0.44 / 0.68) on a
  writer that carries nothing; joint_id_test stays at the floor too, so B did not memorise key -> digit through
  its own tokens in 10 epochs.
- **Interference nil:** b_id_test 0.8985 for every arm, identical to B alone (the gate is span-masked, the write
  is a mean of B's own states). a_id_test ~0.09 is B answering A's format and is not a reader metric.
- **Taps:** only the block-27 -> 3 slot opens (1.0); slots 26 -> 7 and 25 -> 14 stay at exactly 0.0 as predicted
  from their clean-write ceilings (0.44 / 0.10). No `taps_b: [3]` fallback needed.
- **Two-stage (c3alst) is worse on held-out keys (0.593) and better in-distribution (0.8795).** While the
  answer CE is off, the digit head converges on the teacher but the gate never opens (nothing pushes m above 0
  without the answer loss; the eval sits at 0.008 / 0.006 for 5 epochs, below B alone's ~0.05 on these splits,
  as c3v4e did at 0.011 / 0.010 — why a closed gate scores below B alone is not understood). When the answer CE arrives at epoch 5 it opens
  all three slots (1.0 / 1.0 / 0.2) within one eval window; the block-7 and block-14 writes help on seen keys
  (B's own number state gets the digit at three depths, id 0.88 > oracle 0.738) and hurt on unseen keys, where
  those heads' decode of A is weaker than slot 0's. The id/ood split moves in opposite directions, so the gain is
  not transfer. C3 is c3al; the plan's "0.50-0.70 partial" clause would have applied to c3alst alone.

**Check and probe on c3al (`_codebook_write_check.py` forced m = 1 on slot 0, `_bridged_probe.py`; the check
crashed in the chain on `corr is None` under `corr_cap 0`, fixed and rerun by hand).** joint_id_test: learned
0.736, soft 0.736, hard 0.736, oracle 0.738 (the -nocorr columns are identical, there is no correction). The
trained head is the oracle on seen keys: forcing the gate changes nothing (it is already 1.0 on the span and 0
elsewhere), hardening the softmax changes nothing (the logits are one-hot; digit CE 1.5e-5), and the right
digit's codebook mean gets 0.738 = the patch. joint_ood_key: learned 0.711 = soft = hard, oracle 0.773: on held-out keys the whole gap to the oracle is the digit head decoding A wrong on 8 % of keys (probe 0.92), and nothing else. Bridged probe (value / digit decodable
from B's states, bus off / on / shuffled): at the key token 0.09 / **1.00** / 0.12 on id and 0.15 / **0.92** / 0.11
on ood_key at block 3, and the same 1.00 / 0.92 at blocks 7 and 14 (the write propagates); at the last token B
holds the value on by block 7 (0.98 id, 0.91 ood). The write lands only where it should: mean |gate| 1.00 and
rms(delta)/rms(h) 1.03 at key tokens of the block-3 slot, 0.00 everywhere else and at the other two slots. So on
held-out keys the reader decodes A's digit at 0.92 (ridge probe 0.98) and B answers at 0.7115 against the oracle's
0.773: the remaining gap is 0.08 of decode plus B's own ceiling, no longer the reader.

**Pre-registered consequences applied.** C3 = c3al for chains 2-4 (shuffled c3shufal and c3al s43-44, c7v3
s43-44, c7al s42-44 at the aligned bus's rank, eval-time shuffle per C3 seed). The contingent matched-GPU-hour C7
(c7v3long) is **dropped**: it was for the case where C3 trains longer than the data-matched C7, and c3al takes 0.43
GPU-h against c7v3's 0.54, so the data-matched C7 already had more compute than C3 and a 0.43 h C7 would be a weaker
one. C1 budgets: (i) 0.43 GPU-h (= C3) s42-44, (ii) 0.43 + 0.13 (A) + 1.04 (B) = 1.60 GPU-h s42 (`c1b`).


## Phase 1 closure, chain 2 (chain `closure_2`, 2026-10-26 08:36-13:34 UTC, ~4.7 GPU-h incl. evals): three seeds

**C3 (c3al) joint_ood_key 0.731 [0.6975, 0.784] over s42-44; shuffled writer (c3shufal) 0.065 [0.0565, 0.0705];
C7 at matched data (c7v3) 0.070 [0.067, 0.0725].** Configs `configs/tier1/c3al-tier1-k1.yaml`,
`c3shufal-tier1-k1.yaml`, `c7v3-tier1-lora.yaml`, `c7al-tier1-lora.yaml`. Rows in `results.jsonl`; key-clustered CIs
from `collect.py`. Majority answer on joint_ood_key is 0.052 (committed v7 data), so shuffled and C7 sit at the
answer-prior floor.

| condition (s42 / s43 / s44) | joint_ood_key | joint_id_test | b_id_test | train GPU-h | trainable |
|---|---|---|---|---|---|
| **c3al** (C3) | 0.7115 / 0.6975 / 0.784 → **0.731** | 0.7355 / 0.8915 / 0.889 → 0.839 | 0.8985 (all) | 0.43 | 1.60 M |
| c3al, eval-time shuffle | 0.059 [0.058, 0.059] | 0.058 [0.051, 0.065] | 0.8985 | — | — |
| c3shufal (shuffled, trained) | 0.0565 / 0.069 / 0.0705 → 0.065 | 0.056 / 0.068 / 0.070 | 0.8985 | 0.43 | 1.60 M |
| c7v3 (LoRA on B, matched data, 15.8 M) | 0.070 / 0.067 / 0.0725 → 0.070 | 0.9915 / 0.994 / 0.9915 → 0.992 | 0.0425 / 0.0415 / 0.0535 | 0.54 | 15.8 M |
| c7al (LoRA on B, rank matched to c3al) | 0.0625 / 0.068 / 0.070 → 0.067 | 0.555 / 0.545 / 0.606 → 0.569 | 0.093 / 0.089 / 0.097 | 0.53 | 1.89 M |

Reading:
- **C3 > shuffled and > C7 on held-out keys by ~0.66, against seed ranges of 0.09 (C3) and 0.014 / 0.0055.** Every
  C3 seed is above every control seed by > 0.62. Eval-time shuffle on the trained C3 drops it to 0.059: the
  accuracy is carried by the writer's content for the right row, not by the reader.
- **C7 memorises, C3 composes.** c7v3 gets 0.992 on keys seen in joint_train and the prior on unseen keys; C3 gets
  0.84 / 0.73. The OOD-key split is the one that separates "communication" from "B learned the key table".
- **Interference: C3 nil, C7 total.** b_id_test 0.8985 for every C3 and shuffled seed (= B alone); C7's LoRA on B
  takes B's literal arithmetic to 0.04-0.10. That is the H3 reading in one column.
- s42 has the lowest joint_id_test (0.7355 vs 0.89): its training eval plateaued at 0.74 from step 1000 while s43 /
  s44 kept rising; the held-out split does not show the same gap (0.71 / 0.70 / 0.78).


## Phase 1 closure: the G1 decision (chain `closure_3`, 2026-10-26 13:39-20:03 UTC, interrupted 16:35-19:30 by the NVMe filling, c1b resumed from checkpoint-5000 UTC, ~3.1 GPU-h; `closure_5` C8 post-G1)

**G1: H1 holds on tier 1. C3 (c3al) joint_ood_key 0.731 [0.6975, 0.784] over s42-44 against C7 0.070 [0.067, 0.0725]
and C1 0.079 [0.0765, 0.082] at matched GPU-hours (budget i) and 0.0845 at budget (ii); C3's interference on
the reader's own task is 0.000 (b_id_test 0.8985 = B alone, every seed) against C1's degradation of −0.886 on
A-only (a_id_test 0.99 → 0.104) and −0.12 on B-only (0.8985 → 0.779).** Produced by `configs/tier1/c3al-tier1-k1.yaml`,
`c7v3-tier1-lora.yaml`, `c1-tier1-lora.yaml`, `c1b-tier1-lora.yaml`, `c8-tier1-btx.yaml`; rows in `results.jsonl`,
aggregates with key-clustered 95 % CIs in `summary.jsonl` (`collect.py --pull`).

*Note 2026-12-04 (crosswalk, chunks D, F, I): the committed `summary.jsonl` `specialist-b` rows (b_id_test 0.7865, `gpu_hours_train_mean` 0.4992) come from the discarded v7 first-cut B (literals 0-19, kept as `spec-b-tier1-s0-v7lit19`), not from the B every tier 1 bridge used (`spec-b-tier1-s0`, b_id_test 0.8985, 1.0446 GPU-h; archive `tier1/results.jsonl` and `runs/*/summary.json`). The file also has no `c1lr`, `c1blr` or phase 1b (`c3step*`, `c3ctf*`) rows; those numbers are in the archive's raw `results.jsonl` and this README. The data file is left as it is.*

### The table (mean over seeds [seed min, max], (key-clustered 95 % CI); n = 2000 rows per split)

| condition | seeds | joint_ood_key | joint_id_test | b_id_test | a_id_test | train GPU-h | trainable (% of 2N) |
|---|---|---|---|---|---|---|---|
| **C3 = c3al** (aligned linear digit reader, codebook write) | 3 | **0.731** [0.6975, 0.784] (0.688-0.776) | 0.839 [0.7355, 0.8915] (0.805-0.867) | 0.8985 [0.8985, 0.8985] | n/a (B reads) | 0.43 | 1.60 M (0.135 %) |
| c3al, eval-time shuffled writer | 3 | 0.059 [0.058, 0.059] (0.047-0.073) | 0.058 [0.051, 0.065] | 0.8985 | n/a | — | — |
| c3shufal (shuffled writer, trained) | 3 | 0.065 [0.0565, 0.0705] (0.051-0.083) | 0.065 [0.056, 0.070] | 0.8985 | n/a | 0.43 | 1.60 M (0.135 %) |
| C7 = c7v3 (LoRA on B, matched data; rank matched to the 15.8 M codebook bus) | 3 | 0.070 [0.067, 0.0725] (0.056-0.086) | 0.992 [0.9915, 0.994] | 0.046 [0.0415, 0.0535] | 0.010 | 0.54 | 15.8 M (1.32 %) |
| c7al (LoRA on B, rank matched to c3al) | 3 | 0.067 [0.0625, 0.070] (0.053-0.082) | 0.569 [0.545, 0.606] | 0.093 [0.089, 0.097] | 0.061 | 0.53 | 1.89 M (0.159 %) |
| C1 budget (i) = c1 (LoRA r256 on Qwen3-1.7B, a+b+joint train, 0.43 GPU-h = C3) | 3 | 0.079 [0.0765, 0.082] (0.060-0.100) | 0.089 [0.085, 0.0945] | 0.779 [0.772, 0.785] | 0.104 [0.093, 0.112] | 0.43 | 279 M (23.4 %) |
| C1 budget (ii) = c1b (same, 1.60 GPU-h = C3 + specialist A + specialist B) | 1 | 0.0845 (0.061-0.113) | 0.0895 (0.065-0.118) | 0.8515 (0.836-0.867) | 0.112 (0.098-0.126) | 1.60 | 279 M (23.4 %) |
| C8 = c8 (BTX merge: A/B MLP experts, averaged shared weights, token routers trained on joint_train; post-G1) | 1 | 0.041 (0.025-0.060) | 0.0285 (0.015-0.046) | 0.5875 (0.567-0.609) | 0.005 (0.002-0.008) | 0.42 | 57.4 k (0.005 %) |
| *landmark:* shuffled floor (answer prior 0.052; c3shufv4 0.079) | — | 0.065-0.079 | | | | | |
| *landmark:* training-free ridge + codebook (`_tf_pipeline.py`, no training) | — | 0.745 | | 0.8985 | | 0 | 0 |
| *landmark:* oracle digits through the bus (codebook write of the true digit) | — | 0.773 | | | | 0 | 0 |
| *landmark:* patch ceiling (class-mean patch at B block 3) | — | 0.77-0.82 | | | | 0 | 0 |
| **C2** = specialists, no bridge (route to the better of A-inline alone / B alone = B) | 1 | 0.029 | 0.025 | 0.8985 | 0.99 (A) | 0 | 0 |
| **C6** = c6s (text channel: A generates each key's value, B reads it as text; `c6` stage, 2026-10-25) | 1 | **0.952** | 0.944 | 0.8985 | n/a | 0 | 0 |
| *landmark:* c6o (oracle text: the true value pasted into B's prompt) | — | 0.956 | 0.966 | | | 0 | 0 |
| *reference:* specialist A-inline alone / specialist B alone | 1 | 0.004 / 0.029 | 0.006 / 0.025 | 0.0175 / 0.8985 | 0.99 / 0.0025 | 0.13 / 1.04 | full FT |

### The decision rule, clause by clause (project plan "Decision rule")

1. **C3 beats C7 on joint accuracy by more than the seed range.** On the pre-declared decisive split
   (joint_ood_key: held-out keys, which C7 cannot score and a bridge can only score by reading A) C3 − C7 =
   0.661 against a C3 seed range of 0.087 and a C7 range of 0.0055; every C3 seed exceeds every C7 seed by > 0.62,
   and the CIs (0.688-0.776 vs 0.056-0.086) do not touch. Holds. On joint_id_test the clause as literally written
   **fails**: c7v3 scores 0.992 against C3's 0.839, because the LoRA on B memorises the 2k-key table from
   joint_train (its b_id_test falls to 0.046 doing so). That split measures table lookup, not composition; the
   write-up reports both numbers and uses the held-out-key split as the H1 reading, as the closure plan pre-registered.
2. **C3 beats C1 on joint accuracy by more than the seed range.** Budget (i): C3 − C1 = 0.652 on joint_ood_key
   (C1 range 0.0055) and 0.750 on joint_id_test (C1 0.089 [0.085, 0.0945]); C1 at C3's compute has not learned the
   task on either split. Budget (ii), 3.7× the compute: joint_ood_key 0.0845 and joint_id_test 0.0895, so C3 − C1 = 0.647 / 0.750. Holds on both splits at both budgets.
3. **C3's interference is smaller in magnitude than C1's degradation on A-only versus a pure-A specialist.**
   C3's reader is B and its own task is b_id_test: 0.8985 on every C3 seed, every shuffled seed and under eval-time
   shuffle = B alone (0.8985), interference 0.000 [0, 0]. A is never written to (it is the writer; a_id_test on the
   composed model is B answering A's prompts and is reported for completeness). C1's A-only degradation is
   0.99 → 0.104 [0.093, 0.112] at budget (i) (0.112 at budget ii), B-only 0.8985 → 0.779. |0.000| < |−0.886|. Holds.

G1 as written also asks C3 > C2: 0.731 against 0.029 (the better specialist alone; A alone 0.004). Holds.

**The text channel beats the latent bridge on this tier, by about 0.22.** C6 (A generates the value, B reads it as text,
no parameter trained) scores 0.952 on held-out keys; the latent channel's ceiling is the codebook oracle 0.773 and C3
lands at 0.731. H1 compares C3 with C1, C2 and C7 and holds; the modularity-versus-text question, which is the one the
field asks (C2C's headline is latent > text), comes out for text on tier 1. The reason is the write side: the class-mean
codebook at B block 3 loses 0.18 against the same digit as text (oracle 0.773 vs c6o 0.956), and the read side is
already at the probe. Whether writer steps close that gap is phase 1b's question, with C6 as the bar.

**G1 verdict (Andrew, 2026-10-27, after the C1 rerun below): passed on the pre-registered criterion, not supported at
matched total compute.** C3 > C1 at matched bridge-training hours (budget (i), 3 seeds each, no overlap). With the
specialists' training charged to the bridge (budget (ii)), a 279M LoRA generalist reaches 0.752 [0.665, 0.797] against
the bridge's 0.731 [0.698, 0.784], and is still improving at the cut. The surviving claim is marginal: composing
existing specialists through a 1.6M bridge recovers 0.73 on held-out keys for 0.43 GPU-h, versus <= 0.08 for any
capacity-matched alternative at that cost. The text channel (0.952) beats both. H1 as a quality claim is unsupported
at equal total compute; the modularity argument reduces to cost and upgradeability, as the plan's null-result clause
anticipated (project plan: "If a generalist wins at equal compute, the argument for modular systems reduces to
upgradeability and cost, not quality"). Clause 2 above is superseded at budget (ii) by the rerun rows.

**C1's number is "failed to train", not "beaten", until the recipe is checked.** c1 / c1b sit at a_id_test 0.10 = chance
over the ten values after 1.2 / 4.7 epochs of the a + b + joint mix (eval every 1000 steps, flat from the first eval;
train loss noisy at 0.35-0.59, b_id_test climbing to 0.86), so the 1.7B LoRA learned B's arithmetic and not one key,
on seen keys included. That is the pre-memorisation plateau specialist A showed (README "Memorisation probe": a higher
lr lengthens it, 3e-4 was 10x slower than 1e-4 at 1000 keys, and the v7 A needed 1e-5); C1 ran at lr 2e-4 with no lr
check, on a mix where a_train is 8 % of the rows. Loss is on answer tokens only and the LoRA covers all seven
projections (`lora_match.QWEN3_TARGETS`), so those are not it. The clause-2 reading above therefore stands only as
"C1 at this recipe"; a reviewer will put c7v3's 0.992 on joint_id_test next to C1's 0.089 and ask. Pre-registered
diagnostic (`stages/c1_lr.txt`, configs `c1memo-lr{2e5,5e5,1e4}-tier1-lora.yaml`, 2026-10-27): the same LoRA on
a_train alone at lr 2e-5 / 5e-5 / 1e-4, 8 epochs; a_id_test >= 0.95 at some lr means C1 reruns at that lr at both budgets
(3 seeds at (i)) before the write-up, none means C1 cannot learn the table under this LoRA at matched compute and the
closure number stands with that caveat.

*Diagnostic result (2026-10-27 06:34 UTC): the LoRA memorises the table at every lr tried.* a_id_test on a_train alone
(8000 rows, batch 64, 125 steps per epoch), eval every 250 steps:

| lr | step 250 (2 ep) | 500 (4 ep) | 750 (6 ep) | 1000 (8 ep) | GPU-h |
|---|---|---|---|---|---|
| 2e-5 | 0.118 | 0.168 | 0.912 | 0.998 | 0.25 |
| 5e-5 | 0.108 | 0.272 | 1.000 | 1.000 | 0.25 |
| 1e-4 | 0.124 | 0.454 | 1.000 | 1.000 | 0.25 |

So the plateau is 4-6 epochs long and barely lr-dependent in this range; c1 saw 1.2 epochs of the mix and c1b 4.7,
both inside it. Per the pre-registration C1 reruns at 1e-4 (the fastest) at both budgets: `stages/c1_rerun.txt` =
`c1lr` (budget (i) 0.43 GPU-h, s42-44) and `c1blr` (budget (ii) 1.60 GPU-h, s42), plus the missing control
`c1memo-lr2e4` (the closure lr on a_train alone, 1000 steps): if 2e-4 also memorises by step 1000 the lr was never the
problem and the rerun tests whether the a + b + joint mix (a_train 8 % of rows, so 4.7 epochs of the mix = 4.7 passes
over the table, interleaved with 92 % arithmetic) is what C1 cannot learn in 1.60 h; if 2e-4 plateaus, the lr was.
Either way the matched-compute C1 number is the rerun's, and the caveat becomes "C1 needs >= 6 passes over the table,
which budget (i) does not buy" only if c1blr memorises and c1lr does not.

*`c1_rerun` landed (2026-10-27 ~17:00 UTC).* **The lr was the problem, and at budget (ii) a retuned C1 beats C3.**

| run | lr | budget | seeds | joint_ood_key | joint_id_test | a_id_test | b_id_test | joint_ood_template |
|---|---|---|---|---|---|---|---|---|
| c1memo-lr2e4 (a_train only, 1000 steps, control) | 2e-4 | 0.25 h | 1 | 0.0385 | 0.036 | ~0.09 (plateau at every eval) | 0.011 | 0.0385 |
| c1lr, budget (i) | 1e-4 | 0.43 h | 3 | 0.0775 / 0.082 / 0.0865 | 0.0905 / 0.0875 / 0.0915 | 0.099 / 0.1075 / 0.111 | 0.869 / 0.8735 / 0.862 | 0.23 / 0.242 / 0.258 |
| **c1blr, budget (ii)** | 1e-4 | 1.60 h | 1 | **0.7965** | **0.9815** | 0.979 | 0.9155 | 0.424 |
| C3 = c3al (for reference) | | 0.43 h | 3 | 0.731 [0.6975, 0.784] | 0.839 | n/a | 0.8985 | |

The control settles it: at lr 2e-4 the LoRA on a_train alone is still at chance after 8 epochs, where every lr <= 1e-4
had memorised by 6, so the closure C1 runs were on the long-plateau side of the lr knee (the same knee specialist A
showed). At lr 1e-4 and budget (i) (1920 steps, 1.2 epochs of the mix) C1 is still inside the plateau on three seeds:
a_id_test 0.10, joint_ood_key 0.08, the closure number reproduced. At budget (ii) (7180 steps, 4.7 epochs) the
1.7B LoRA memorises the table from step ~3000 (a_id_test 0.18 → 0.678 → 0.928 → 0.97 → 0.98 at 3k / 4k / 5k / 6k / 7k)
and composes on held-out keys as it does so (joint_ood_key 0.05 → 0.122 → 0.362 → 0.658 → 0.718 → 0.7965 final), while
keeping B's arithmetic (b_id_test 0.9155, above specialist B's 0.8985) and scoring 0.9815 on seen keys. One seed;
s43-44 launched (`stages/c1blr_seeds.txt`, 3.2 GPU-h) because the number is now load-bearing.

What this does to the G1 reading. Clause "C3 beats C1" holds at budget (i) = C3's own training hours (0.08 vs 0.731,
three seeds each) and **fails at budget (ii)** = C3 + specialist A + specialist B (0.7965 vs 0.731, one seed so far,
above c3al's seed max 0.784 and CI 0.688-0.776). Budget (ii) is the honest total cost of the modular system, so the
claim that survives is the narrower one: a 1.60 M-parameter bridge recovers 0.731 of a composition that a 279 M LoRA
on a 1.7B needs 3.7x the GPU-hours and the specialists' data to reach 0.80; the generalist is not beaten, it is
slower and 175x larger in trainable parameters. The interference contrast moves the other way: c1blr's b_id_test
0.9155 beats B's own 0.8985, so the one-model route costs nothing on the arithmetic at this scale. The text channel
(0.952, no training) still beats both. Andrew decides the G1 wording; nothing in the closure table changes except the
C1 rows, which now read "lr 2e-4, failed to train" with these rows beside them.

*`c1blr_seeds` landed (2026-10-27 21:11 UTC): three seeds at budget (ii).* c1blr joint_ood_key **0.7965 / 0.665 / 0.794**,
mean **0.752 [0.665, 0.7965]**; joint_id_test 0.9815 / 0.9775 / 0.9925; a_id_test 0.979 / 0.975 / 0.9875; b_id_test
0.9155 / 0.9135 / 0.9065; joint_ood_template 0.424 / 0.403 / 0.43. Against c3al 0.731 [0.6975, 0.784] the seed ranges
overlap (s43 sits inside C3's range, s42 and s44 above its max), so at budget (ii) C1 is **matched, not beaten and not
beating**: mean +0.021 for C1, inside both ranges. All three seeds were still climbing at the budget cut (a_id_test
crossed 0.9 between steps 4000 and 5000, joint_ood_key 0.65-0.80 at step 7000 of 7180), so budget (ii) is
compute-limited for C1 and more hours would put it above C3. The G1 clause reads: C3 beats C1 at budget (i) (three
seeds each, no overlap); at budget (ii) the two are within seed range of each other, with C1 at 175x the trainable
parameters and 3.7x the hours. Wording of the gate is Andrew's.

H2 (some k < 64 matches full width) is not tested in phase 1: every surviving arm carries one 11-way digit per span
token (~3.5 bits), the k sweep was dropped when the Perceiver reader lost to the aligned one (closure plan budget note),
and the width question is re-posed in the phase 1b plan with T writer steps as the second axis. A tier 1 k sweep would
not have tested it either: the wide arm C4 trains end to end, and end-to-end training on this task collapsed to erase
(c3v4 0.351, the `write: add` arms at the floor); C4 failing would make "narrow beats wide" hold for the wrong reason.
If H2 is tested, the wide arm gets the same dense target the narrow arm got, or H2 is reported untested and moves to
tier 2. H3 (C3 vs C5) is not
run on tier 1; the C7 column (B's own arithmetic 0.8985 → 0.046 after the LoRA) is the nearest interference contrast.

### What the result is, and what it is not

- **A prompt-pass latent channel carries the writer's next-token decision, and that is all it carries.** On v7
  (single-digit values) A-inline's next token at the key *is* the value, so a 1-digit channel solves the task; on v4
  (two-digit values) the units digit was at chance in every prompt-only state (README "Training-free pipeline and what
  A actually exposes"). The positive result is a composition result with a few-bit channel, not a wide-bus result.
- **The learned bridge equals the training-free pipeline, so training contributed nothing beyond a linear decode
  and a fixed codebook.** Ridge + codebook with no training scores 0.745 on keys A never saw in the joint format; the
  trained bridge lands inside its CI (0.731, CI 0.688-0.776). Combined with the earlier finding that end-task training
  on a generic bus collapses to erase (c3v4 0.351; `write: add` at the floor), the claim about learning is: a generic
  bridge did not find the channel; a channel with the right structure (one ~3.5-bit decision per span token, read at
  the aligned position, written as a class mean) carries held-out keys at near the codebook ceiling whether it is fitted
  by ridge or by gradient. That is the contribution, not "our bridge beats baselines": it says what the channel has to
  be. What the gradient version adds is that gates start at zero (G0 identity at step 0) and the whole thing is one
  differentiable module.
- **The Perceiver bus was the wrong reader for a writer that exposes one token.** c3v4 (cross-attention reader,
  k = 3 latents) reached 0.351 on the same writer and data; the aligned linear digit head reached 0.731 with a third of
  the parameters in B's loss path. Position alignment (A and B tokenise and left-pad the same prompt) made a
  linear read possible; a general bridge cannot assume it, and phase 1b's step channel has to re-earn it.
- **C7 and C1 are not weak baselines, they are the wrong shape for the task.** C7 at any rank scores the floor on
  held-out keys by construction (B never sees A). C1 at matched compute is a 1.7B model asked to memorise 2k keys
  and learn arithmetic from scratch in 0.43 GPU-h; the specialists themselves took 0.13 + 1.04 GPU-h, so budget (ii)
  gives C1 everything the composed system consumed, and it still scores the floor on both joint splits (0.0845 / 0.0895) while recovering B's arithmetic to 0.8515 and leaving A's key table at 0.112: in 1.6 GPU-h the 1.7B relearns arithmetic and memorises no keys. C8 (BTX merge, routers only, 0.42 GPU-h) is worse still: averaging the non-MLP weights of two specialists fine-tuned apart destroys A's table (a_id_test 0.005) and half of B (0.5875), and the routers (57 k parameters) cannot repair that, so joint_ood_key 0.041 is the floor. A merge is not a composition; the specialists' knowledge lives in weights that averaging erases.
- Parameter matching: c7al's LoRA rank was set by `match_bus` to c3al's total bus count (1.89 M vs 1.60 M; C3's
  count includes the writer side that only A's states pass through, ~0.5 M per slot in B's loss path). Both C7
  matches (1.89 M and 15.8 M) score the floor on held-out keys, so the match does not move the decision.

## Phase 1b scope after the G1 verdict (Andrew, 2026-10-27): what runs, what is skipped and why

**Run.** (1) Writer steps with the gate fix: done, `c3steptf` five seeds, opened 5 of 5 at 0.49-0.564 (above). (2) The
wide arm for H2, below. The plan's step 13 (b) (continuous-thought step with a trainable adapter, Coconut-style) and
(c) (KV-cache handoff, LatentMAS-style, training-free) are neither of those; they wait on a direct yes or no.

**Skipped on tier 1, with the reason.**
- *C5 / H3 (inhibition ablation).* Interference is zero by construction with span-masked writes (b_id_test 0.8985 on
  every bridge seed = B alone), and the interpolating gate m in [0, 1] cannot express suppression. There is nothing for
  an inhibition ablation to measure here. H3 is redesigned for tier 2, where the bridge writes at positions B also
  uses for its own task.
- *Any further k sweep.* The channel is a ~10-bit codebook (one 11-way digit per span token) that already sits at its
  oracle (c3al 0.731 vs oracle digits through the bus 0.773); sweeping the latent count below or above that measures
  nothing.
- *More C3 or C1 seeds.* Both numbers are load-bearing and already have three; the conclusion is a tie at budget (ii),
  and more seeds will not turn a tie into a win.

### Review flags (Andrew, 2026-10-28) and what answers them

1. *Held-out templates at 0.31-0.34 for every opened step seed.* Already answered by rows in `results.jsonl`: specialist
   B alone scores **0.0325** on `b_ood_template` and 0.042 on `joint_ood_template` (3-4-operator expressions; B trained on
   1-2), the text channel scores **c6o 0.3065 / c6s 0.2845** on `joint_ood_template` (data/tier1), c3al 0.414, the step
   arms 0.33-0.34. The ceiling on that split is B's arithmetic on new templates, not the channel; the bridge is at or
   above text there. The v4 text numbers on the same split are appended to `step_cont.txt` (eval only) so the v4 table
   has them beside the step arms. Consequence for H2: the OOD reading on tier 1 is `joint_ood_key`; the template axis is
   a specialist-B limit and is reported as such.
2. *Setup vs realised design.* Fixed in the findings doc (C3 row rewritten; "realised design" line after the table).
3. *The teacher-forcing cost.* `c3steptf1` (force for ONE epoch of ten), five seeds, in `step_cont.txt`; best-slot gate
   per seed is in the table above (the forced seeds' max slot gate is 0.73-0.99, the opened zero-init seeds' 1.0).
4. *C7 at budget (ii).* `c7vb` (c7v3 at `--budget-gpu-hours 1.60`), one seed, in `step_cont.txt`. By construction its
   `joint_ood_key` stays at the floor (the LoRA on B never sees A, and held-out keys never appear in joint_train), so the
   row is there to give both controls the honest budget, not because the number can move.
5. *Housekeeping.* Doc and tab renamed; "Running now" header re-dated.

#### Answers landed (chain `step_rest`, 2026-10-28 07:51-13:59 UTC, 5.8 GPU-h)

**Flag 3, the teacher-forcing cost.** One forced epoch (`c3steptf1`) against two (`c3steptf`), five seeds each, v4
`joint_ood_key`:

| forced epochs | s42 | s43 | s44 | s45 | s46 | mean [min, max] | joint_id_test | opened |
|---|---|---|---|---|---|---|---|---|
| 2 (c3steptf) | 0.5315 | 0.49 | 0.564 | 0.5215 | 0.5225 | **0.526 [0.49, 0.564]** | 0.69-0.70 | 5/5 |
| 1 (c3steptf1) | 0.37 | 0.4935 | 0.5435 | 0.407 | 0.533 | **0.469 [0.37, 0.5435]** | 0.654-0.695 | 5/5 |
| 0 (c3step, zero-init) | 0.6375 | 0.013 | 0.6155 | 0.4135 | 0.5915 | 0.454 [0.013, 0.6375] | — | 4/5 |

Less forcing is worse and wider, not better: the one-epoch arm loses 0.06 on the mean and doubles the spread, with
two seeds (42, 45) at 0.37-0.41 and three at the two-epoch level. So the 0.1 gap between the forced arm and the best
zero-init seeds is not an artefact of forcing for too long that a shorter schedule would recover; it is the price of
opening every seed. Ranking by mean over five seeds: two forced epochs 0.526 > one 0.469 > zero-init 0.454 (whose mean
is pulled down by the closed seed). The forced two-epoch recipe stays the phase 1b C3 number and the tier 2 recipe.
Templates 0.31-0.33 as every other step arm (B's limit).

**Flag 4, C7 at budget (ii).** `c7vb` s42 (c7v3 trained to 1.60 GPU-h, 40 epochs): joint_ood_key **0.084**,
joint_id_test 0.999, b_id_test 0.0225, joint_ood_template 0.1535, 15.8 M params. Against c7v3 at 0.43 GPU-h: 0.070 /
0.992 / 0.046. Four times the budget moves the held-out-key number by 0.014 (inside the seed noise of the controls), as
the by-construction note above said; both capacity-matched controls now have the honest budget.

**Flag 1, the text channel on v4 held-out templates.** On `data/tier1_v4` (the data the step arms train on): c6o
`joint_ood_template` **0.431**, c6s **0.4265**; `joint_ood_key` 0.9755 for both. Beside the v4 step arms (0.31-0.34)
and B alone (0.036 on `b_ood_template`), the text channel is 0.10 above the step bridge on new templates and 0.45
above it on held-out keys. On v3 data the order was reversed (text 0.31 / 0.28, c3al 0.41); the v4 text landmarks
are the right comparison for the step arms and the gap on templates is now in text's favour, with B's arithmetic on
3-4-operator expressions still the ceiling for both (c6o is the oracle digit in B's prompt and scores 0.43, so 0.57 of
that split is lost inside B after a perfect handoff).

### Phase 1b: continuous steps, plan step 13 (b) (pre-registered 2026-10-28, before `step_cont` ran)

The landed writer-steps arm scaffolds A's extra step with a token (A's argmax digit is fed back; the bus reads the
state after it). (b) removes the discretisation: the fed item is A's post-norm last-layer state at the key through a
trainable d x d adapter (identity init; Coconut's feed is the state verbatim, LatentMAS's realignment is the identity
for tied-embedding Qwen3-0.6B), the step forward keeps the graph so the adapter trains through the reader's digit CE
and answer CE, and nothing else changes (`c3ctf` = c3steptf + `step_mode: continuous`; 1.60 M + 1.05 M adapter
parameters). Shuffled control `c3shufctf` first, then five seeds, per-seed reporting, `joint_ood_key`.

Predictions. The comparison is against the scaffolded arm's five seeds (0.5315 / 0.49 / 0.564 / 0.5215 / 0.5225).
(i) c3ctf within the scaffolded range on every seed = latent steps carry multi-token content without text; tier 2
proceeds with continuous steps as a research arm beside the scaffolded one. (ii) c3ctf at the floor (within 0.05 of
c3shufctf) on every seed with the gate open = the text scaffold was doing the work: the single-pass limit extends to
latent steps, and tier 2's channel is the scaffolded step (A's own decoding). (iii) In between, or bimodal across seeds
= the adapter is the bottleneck (reported per seed; a second arm with the adapter pre-fitted by ridge to the digit
embedding would be the follow-up, not run without a decision). My expectation: (ii) or the low end of (iii). The step
probe showed the state after one *token* step carries the units digit at 0.917; a continuous thought has never been
probed for content (LatentMAS never measures it), and A was fine-tuned to decode digits, not to read its own states.

**(c) KV-cache handoff (LatentMAS), yes as one deterministic run, after (b).** Two rows, both training-free, both on v4
`joint_ood_key` / `joint_id_test`: (c1) LatentMAS as published, one cache: A's prompt pass (and m in {0, 1, 2} latent
steps with the identity realignment and the norm rescale) leaves its per-layer K/V, which are prepended to B's cache
before B reads its prompt (`methods/latent_mas.py` `run_batch`, `latent_only` / `sequential_info_only` semantics);
LatentMAS has one model for all agents, so this is A's own K/V read by B's weights. (c2) The plan's variant, A's
last-layer states re-encoded through B's own K/V projections at every layer, is a different mechanism and gets its
own row only if (c1) is not at the floor. Expected: the floor (the cross-depth residual handoff landed there; A and B
share an ancestor but not weights).

#### (b) first attempt failed numerically (chain `step_cont`, 2026-10-28 05:14-07:44 UTC, 2.4 GPU-h): fixed, relaunched

`c3shufctf` s42 ran clean (joint_ood_key 0.009, joint_id 0.0055, b_id 0.8985: the floor for the continuous arm).
`c3ctf` s42 trained normally under teacher forcing (loss 0.6-1.3, digit CE 0.004 by step 300, slot-0 gate 0.93-0.95;
256-row eval at step 500: joint_id_test 0.686, **joint_ood_key 0.10**, a_id 0.0) and went non-finite within 20 steps of
the switch-off at step 624 (epoch 2): answer CE 1.1 → 6.9, digit CE 0.004 → 4.5 (= chance over 69 classes), grad norm
0.04 → 13-66, GradScaler to 1e-28, 1439 non-finite steps, final evals 0.0. Cause, measured on A: the post-norm final state
has norm 105-160 per position against a mean input-embedding norm of 0.94, so the identity-fed thought was ~100x any
token embedding, dominated A's residual stream from the first block (the step state was then the prompt state again,
which is what the 0.10 held-out digit read says), and the first large adapter update after the switch-off pushed the
fp16 forward over. Coconut feeds the raw state into a model it trains end to end (GPT-2, where the two scales roughly
agree); LatentMAS feeds frozen Qwen models and rescales the state to the mean embedding norm for exactly this reason.
Fix (`bus.step_feed_norm: embed`, default; the failed run is `none`; commit `cb903e8`): h_prev is rescaled to the
writer's mean input-embedding norm before the identity-initialised adapter. 120-step smoke (`c3ctf-smoke-tier1-k1.yaml`,
batch 32, teacher forcing off at step 50): finite through the switch-off, 0 non-finite, 1 skipped step. The
pre-registration stands (identity init, same read-out); the deviation is the feed scale, recorded here before
`step_cont2` (c3shufctf s42, c3ctf s42-46, ~7 GPU-h) ran. The rest of `step_cont.txt` (c7vb, c3steptf1 x5, text
landmarks) runs as `step_rest.txt` ahead of it; both queued behind the lock at 07:51 / 08:0x UTC. A continuous step
costs 1.39 s/step against 0.59 for a token step (the graph is kept through A's 28 blocks; peak 19 GB).

*Relaunch bookkeeping (14:00 UTC).* `step_cont2` skipped both s42 runs because their `final/` existed (the chain's
skip rule did not look at `summary.json`), re-evaluated the non-finite c3ctf s42 at 0.0 and the raw-feed control, and
went on to c3ctf s43 under the fix. The two raw-feed run dirs are moved aside (`*-rawfeed`, `*-rawfeed-nonfinite`;
the record of the failure, not deleted), `chain.sh` now skips only a run whose summary has zero non-finite steps and
moves a non-finite one aside itself, and `step_cont3.txt` (c3shufctf s42, c3ctf s42 under the fix) is queued behind
`step_cont2`. `collect.py` takes the latest row per (condition, seed, split), so the stale 14:0x rows are superseded
when the reruns land; until then the s42 rows in `results.jsonl` are the raw-feed ones.

#### (b) result (chains `step_cont2` s43-46, 14:03-19:12 UTC, and `step_cont3` s42 + control, -21:47 UTC; 7.3 GPU-h train): **(iii), close to (i)**

| seed | c3ctf joint_ood_key | c3steptf joint_ood_key | c3ctf joint_id | c3ctf ood_template | c3ctf ood_both | GPU-h (ctf / steptf) |
|---|---|---|---|---|---|---|
| 42 | 0.527 | 0.5315 | 0.694 | 0.331 | 0.309 | 1.22 / 0.82 |
| 43 | 0.449 | 0.49 | 0.621 | 0.2965 | 0.258 | 1.22 / 0.82 |
| 44 | 0.479 | 0.564 | 0.6755 | 0.32 | 0.277 | 1.20 / 0.82 |
| 45 | 0.516 | 0.5215 | 0.677 | 0.324 | 0.276 | 1.21 / 0.82 |
| 46 | 0.526 | 0.5225 | 0.6955 | 0.336 | 0.30 | 1.20 / 0.82 |
| mean [range] | **0.4994 [0.449, 0.527]** | 0.526 [0.49, 0.564] | 0.6726 | 0.3215 | 0.284 | |
| c3shufctf s42 (normed feed) | 0.008 | — | 0.007 | 0.0665 | 0.09 | 1.20 |

All five seeds open, finite (0 non-finite steps) and far above the floor (c3shufctf 0.008 with the normed feed);
b_id 0.8985 on every seed (no cost to B). Three seeds inside the scaffolded range (s42, s45, s46), two below it (s43,
s44), so by the pre-registered wording this is (iii), not (i): the continuous thought carries the multi-token content
without text, at ~0.027 lower mean and a lower floor of the range, for 1.48x the GPU-hours (1.39 vs 0.59 s/step). (Corrected 2026-12-04 (crosswalk, chunk B, H): first printed 1.47x; the five reported seeds' mean train GPU-h are c3ctf 1.2109 and c3steptf 0.8208, ratio 1.4753. The s/step pair in the parenthesis gives 2.36 and does not reproduce that ratio; it is left as recorded.) My
expectation ((ii) or low (iii)) was wrong: the latent step is not the bottleneck the single-pass limit suggested. The
recovery after teacher forcing switches off (s43 evals 0.13 → 0.03 → 0.12 → 0.26 at steps 500-2000) says the adapter
re-learns its feed once the true digit is gone, and training stops while it is still climbing. Consequence for tier 2: the scaffolded step stays the channel (equal or better, cheaper); continuous steps are a research arm
only where text has no tokens to scaffold with (tier 3 vision). The ridge-prefitted adapter follow-up is not run.

#### Efficiency pass (2026-10-28; chain `step_cache`, 21:47-21:52 UTC, ~0.1 GPU-h)

Persistence mode on (dl385). Token writer steps now reuse the prompt pass's KV cache (`ComposedModel.step_kv_cache`,
one 1-token forward per step instead of re-running each prefix; reference path kept; commit `83a3dbd`). GPU check
(`scripts/dl385/_step_cache_check.py`, fp16, 1024 held-out rows, batch 128): T=1 step tokens agree 2363/2363,
`write_all` 4.32 → 1.89 s (2.29x); T=4 (tier 2's step count) 9427/9452 = 0.9974 agree (fp16 argmax near-ties; a
flipped token changes every later state of that row, hence the large max |diff|; mean rel 0.004), 14.56 → 4.96 s
(2.94x). Step-bridge check through the cached path (`step_probe/step_bridge_check-cached.json`): raw step/key
states give the identical probe accuracies (units 0.9163, tens 0.8960, to 4 digits); through the init bus slot 0
units 0.913 / tens 0.886 vs 0.908 / 0.893 uncached (within one SE at n = 2307; the probe fit differs, the states
do not). Eval batch (`train.eval_batch`), c3steptf s42 on joint_ood_key + joint_id_test: 128 → 0.531 / 0.697 in
32.4 s, 512 → 0.5315 / 0.6975 in 24.6 s (recorded 0.5315 / 0.6975; one row each moves at 128 under the cached fp16
path). Tier 2 configs set `eval_batch: 512`; tier 1 numbers stay as recorded. Continuous steps are not cached yet.

#### (c) KV-cache handoff result (chain `kv_handoff`, 2026-10-28 07:45-07:48 UTC, 0.05 GPU-h): **the floor, as predicted**

| condition | joint_ood_key | joint_id_test | b_id_test |
|---|---|---|---|
| self-check B→B, m=0, keep all (1000 rows) | 0.004 | — | **0.898** (B alone 0.8985: lossless) |
| LatentMAS A→B, m=0, keep all (A's prompt K/V before B's prompt) | 0.005 | 0.0045 | 0.837 |
| LatentMAS A→B, m=2, keep all | 0.0055 | 0.0045 | — |
| LatentMAS A→B, m=2, keep latent (only the two thought positions) | 0.0035 | 0.0045 | — |

Rows `latentmas-*` in `results.jsonl` (`callosum/eval/kv_handoff.py`, A = `spec-a-inline-tier1-s0-v4data`, B =
`spec-b-tier1-s0`, v4 data, identity realignment + norm rescale as `_build_latent_realign_matrix`). The self-check
reproduces B exactly, so the cache plumbing is right; A's K/V read by B's weights carries nothing B can use (0.005 =
B alone on joint, 0.0045 in distribution), with or without latent steps, and prepending A's whole prompt cache costs B
0.06 on its own task (0.837 vs 0.898: the first-order interference a cache handoff has that a gated bridge does not).
The (c2) variant (A's states through B's K/V projections) is not run: the literal method is at the floor, as the
pre-registration required for skipping it. Published training-free latent handoffs assume one model; across two
fine-tunes of one base they are at chance here.

### H2 on tier 1: the wide arm (pre-registered 2026-10-27, before `h2_wide` ran)

The real question: the codebook write caps at the oracle 0.773 because class means drop context, while patching B's
exact literal states reaches 0.946 (`_patch_probe`, block 3). A wide arm that regresses the full span state could in
principle close that gap. Arm `c3alw` (`configs/tier1/c3alw-tier1-k1.yaml`): c3al plus a bounded correction on top of
the codebook mean, write_p = codebook[digit_p] + 1.0 sd x tanh(Linear(z_p, latent_p)), trained with the digit CE, the
answer CE and per-dim MSE between the corrected write and B's literal state at the span (`aux.literal_weight 1.0`,
the dense target the narrow arm never had a way to use). Same data, taps, lr, 10 epochs and 0.43 GPU-h as c3al; three
seeds plus the shuffled control `c3shufalw` (`stages/h2_wide.txt`, ~1.7 GPU-h). The patch probe's noise rows set the
bar: B integrates a number only from a state within ~0.1 sd per dimension (PCA 256 of its own states works, 64 does
not), so the correction has to generalise a ~256-dimensional residual to unseen keys from a 2k-key table.

Prediction (Andrew's expectation, shared): it will not; the context correction in the codebook arms learned nothing
beyond the lookup (c3v4's unbounded correction was negative, c3al dropped it). Read-out: joint_ood_key inside or below
c3al's seed range [0.6975, 0.784] means narrow keeps H2 on tier 1 and tier 2 may assume narrowness; every seed above
0.784 with c3shufalw at the floor means wide wins H2 on tier 1, which tier 2 must then not assume away. The held-out
`lit_mse` (logged per step on training keys only; the eval has no literal target) is reported beside the accuracy.

#### H2 wide arm result (chain `h2_wide`, 2026-10-28 02:56-05:12 UTC, 2.0 GPU-h): **narrow keeps H2, by more than predicted**

**c3alw joint_ood_key 0.3665 / 0.2995 / 0.3745 (s42-44), mean 0.347 [0.2995, 0.3745], against c3al's 0.731 [0.6975,
0.784]; c3shufalw 0.082.** Below c3al's range on every seed, so the pre-registered read-out is "narrow keeps H2 on tier 1".
The arm is not at the floor (0.35 vs 0.08 shuffled), it is a worse channel than the lookup it was built on. 6.33 M
trainable (0.53 % of 2N, 4x c3al's 1.60 M); 0.51 GPU-h per seed. Rows in `results.jsonl` (`c3alw`, `c3shufalw`).

| arm | joint_ood_key | joint_id_test | joint_ood_template | b_id_test | train `lit_mse` (sd² per dim, end) |
|---|---|---|---|---|---|
| c3al (narrow, pure lookup) | 0.731 [0.6975, 0.784] | 0.839 | 0.414 | 0.8985 | — |
| c3alw (wide, lookup + bounded correction) | **0.347 [0.2995, 0.3745]** | **0.998** | 0.438 [0.432, 0.447] | 0.8985 | 0.055-0.072 |
| c3shufalw | 0.082 | 0.0925 | 0.2505 | 0.8985 | — |

The mechanism is in the trajectories (`metrics.jsonl`, 256-row evals every 500 steps). c3al is flat: joint_ood_key
0.60/0.70/0.80 at step 500 → 0.72/0.72/0.79 at step 3000, joint_id_test 0.74-0.89 and never higher, because a class
mean cannot memorise a key. c3alw peaks at step 500 (0.788 / 0.562 / 0.622, s42 inside c3al's range) and then falls
every 500 steps to 0.38 / 0.29 / 0.41 while joint_id_test climbs to 0.996 and the training `lit_mse` to 0.05-0.07
(train CE 3e-4 to 1e-3). The bounded correction (1.0 sd per dim, 1024 dims) is enough capacity to encode the training
key itself on top of its class, and the literal-state target on 2k keys rewards exactly that: the per-key residual of
B's own state is key-specific, so regressing it is memorisation by construction, and held-out keys get a correction
fitted to other keys. Width bought in-distribution exactness (0.998 vs 0.839) at the price of transfer; this is the
H2 statement (narrowness as a regulariser) in its direct form, not the "wide ≈ narrow" tie the pre-registration treated
as the likely outcome. Early stopping on joint_ood_key would recover ~0.6-0.79 but selects on the test split and is not
reported; a held-out-key *validation* split is a tier 2 data requirement (plan `plan-adw-phase2-tier2-data.md`,
pre-registration template) so that the fair wide arm there can be early-stopped legitimately.

What this does and does not settle. It settles that, on tier 1 with this dense target, the wide channel loses on
held-out keys at matched everything (data, taps, lr, epochs, seeds), so tier 2 may assume narrowness as the default
and runs its fair wide arm as a check, not as the main condition. It does not settle whether a wide channel with a
*generalising* dense target (a target that depends on the value, not the key: e.g. B's literal state averaged over
keys with the same value, which is the codebook again) could beat the lookup; on tier 1 that collapses to the narrow
arm. Held-out templates are unchanged (0.44 vs 0.41, B's limit, see the review flags above).

### Next
G1 passed on the pre-registered criterion, unsupported at matched total compute (verdict above) → phase 1b (`specs/plan/plan-adw-phase1b-writer-steps.md`): writer token steps so that a multi-token
answer (tier 2 entity names) can cross; its go/no-go (`step_probe`, training-free on v4) ran in the same chain and is
reported under "Phase 1b". L32-full released (`preempt.sh unhold`) after `closure_5`.


## Phase 1b: writer steps, training-free (chain `step_probe`, 2026-10-26 20:03-20:08 UTC, 0.1 GPU-h): **go**

**Units digit from A's step-1 state on held-out keys: 0.917 (pre-registered go ≥ 0.5, predicted ≥ 0.70); training-free
step pipeline on v4 joint_ood_key 0.656 (go ≥ 0.25, predicted 0.30-0.45); oracle digits through the v4 codebook 0.706;
C6-step (A's two argmax digits as text in B's prompt) 0.958; c6o 0.972.** Scripts `scripts/dl385/_a_step_probe.py`,
`_tf_step_pipeline.py`; stage `experiments/tier1/stages/step_probe.txt`; JSON under `$CALLOSUM_SCRATCH/tier1/step_probe/`.
A = `spec-a-inline-tier1-s0-v4data` (values 0-99), B = `spec-b-tier1-s0`, data `data/tier1_v4` (manifest committed),
1000 rows per split, decoders fit on 1854 training-key occurrences (1087 keys), tested on 2307 held-out-key occurrences.

Step probe (ridge, grouped CV in parentheses; `digits` and `free` step vocabularies give identical numbers because A's
argmax at the key token is a digit for 100 % of occurrences):

| layer | state | tens | units | value (100-way) |
|---|---|---|---|---|
| 28 (block 27) | key token | 0.898 (0.878) | 0.137 (0.101) | 0.066 (0.055) |
| 28 (block 27) | **step 1** | 0.964 (0.972) | **0.917 (0.910)** | 0.406 (0.345) |
| 28 (block 27) | key + step concat | 0.949 (0.961) | 0.897 (0.887) | 0.342 (0.269) |
| 27 (block 26) | step 1 | 0.928 (0.944) | 0.830 (0.801) | 0.357 (0.288) |
| 26 (block 25) | step 1 | 0.912 (0.918) | 0.600 (0.560) | 0.270 (0.245) |

A's own argmax on held-out keys: digit at the key token 1.000, = tens 0.911 (0.997 for values ≥ 10; single-digit values
have no tens), step-1 argmax = units 0.994 (0.997 given the tens), greedy text = value 0.993.

Pipeline (tens ridge at the key token, units ridge at step 1, both layer 28 λ = 1000; fine v4 codebook of 69 classes at
B block 3 from `_classmean_patch.fit_means`; B generates):

| split | tens | units | value | A text | **pipeline** | A-argmax → codebook | oracle (true digits → codebook) | **C6-step** | c6o |
|---|---|---|---|---|---|---|---|---|---|
| joint_ood_key | 0.898 | 0.917 | 0.883 | 0.993 | **0.656** | 0.699 | 0.706 | **0.958** | 0.972 |
| joint_id_test | 0.932 | 0.956 | 0.920 | 0.988 | **0.681** | 0.693 | 0.713 | 0.951 | 0.978 |

Reading, against the pre-registration:
- **Go on every clause.** Key argmax is a digit (1.0 ≥ 0.8) and the tens digit (0.911 ≥ 0.7); units from the step-1
  state 0.917 ≥ 0.5 (predicted ≥ 0.70); pipeline 0.656 ≥ 0.25 (predicted 0.30-0.45, beaten because the per-digit
  decode is 0.90 / 0.92 rather than the 0.90 × 0.7 assumed and the value is right for 0.883 of key occurrences).
- **The step state carries exactly the next decision, again.** Prompt-only (key token) the units digit is at chance
  (0.137) in every layer, as on v7's predecessor runs; one greedy step later it is 0.917. The multi-step latent
  channel is the single-pass channel applied T times: one next-token decision per step, nothing more. The design
  table's option (a) (token steps, states read) is confirmed and (b) (continuous thought) is not needed for the content.
- **The write side is now the ceiling, not the read side.** Oracle digits through the two-digit codebook reach only
  0.706 while the same digits as text reach 0.972: the 69-class class-mean codebook at B block 3 loses 0.27 on
  two-digit values (v7's one-digit codebook lost 0.18: oracle 0.773 vs text 0.956). The pipeline sits at 93 % of its
  oracle. Phase 1b's bridge work is on the write (multi-token write into B, or a deeper / learned codebook), not on
  decoding A.
- **C6-step = c6o within 0.014**: A's two argmax digits pasted as text are as good as the true value. The pre-registered
  "latent adds nothing over A's text" comparison for the trained C3-step arm is therefore against 0.958, and a latent
  arm that lands near its oracle (0.706) will be reported as 0.25 below the text channel on this tier, as the plan says.
- Budget: the whole measurement took 5 minutes of card time against the 0.3 GPU-h planned.


## Phase 1b results, seed 42 (chain `step_arms`, 2026-10-26 21:26 - 2026-10-27 00:21 UTC, ~2.6 GPU-h): the step channel carries two-digit values

**C3-step (c3step: the c3al recipe on v4 two-digit values with `writer_steps: 1`) joint_ood_key 0.6375, joint_id_test
0.6975; the same reader without steps (c3alv4) 0.003 / 0.006; shuffled writer with steps (c3shufstep) 0.0055 / 0.007;
C7 on v4 (c7v4) 0.0075 / 0.322. b_id_test 0.8985 for every bridge arm.** Configs `configs/tier1/c3step-tier1-k1.yaml`,
`c3alv4-tier1-k1.yaml`, `c3shufstep-tier1-k1.yaml`, `c7v4-tier1-lora.yaml`; rows in `results.jsonl`. Seeds 43-44
(`stages/step_seeds.txt`) are running; the three-seed table with key-clustered CIs replaces this one when they land.

| arm (s42, data v4, n = 2000 per split) | joint_ood_key | joint_id_test | b_id_test | train GPU-h | trainable |
|---|---|---|---|---|---|
| **c3step** (C3 + 1 writer step; units read from the step state, tens from the key state) | **0.6375** | 0.6975 | 0.8985 | 0.82 | 1.60 M (0.135 %) |
| c3alv4 (same reader, no steps: the single-pass channel on two-digit values) | 0.003 | 0.006 | 0.8985 | 0.44 | 1.60 M |
| c3shufstep (shuffled writer, with steps) | 0.0055 | 0.007 | 0.8985 | 0.82 | 1.60 M |
| c7v4 (LoRA on B, 15.8 M, v4 joint_train) | 0.0075 | 0.322 | 0.0595 | 0.55 | 15.8 M |
| *landmark:* training-free step pipeline (ridge tens at key, ridge units at step 1, codebook) | 0.656 | 0.681 | | 0 | 0 |
| *landmark:* A-argmax digits → codebook / oracle digits → codebook | 0.699 / 0.706 | | | 0 | 0 |
| *landmark:* C6-step (A's two argmax digits as text) / c6o | **0.958** / 0.972 | | | 0 | 0 |

Reading:
- **The step channel works and the single-pass channel does not, on the same reader.** c3alv4 is c3step with
  `writer_steps: 0`: identical bus, codebook, losses and data, and it scores the floor (0.003) because the units digit is
  in no prompt-pass state of A (step probe: 0.137). Adding one greedy step moves it to 0.6375. The shuffled control
  with steps stays at the floor, so the step states carry the right row's content and nothing the reader could learn
  from its own tokens.
- **Learned = training-free again.** 0.6375 against the pipeline's 0.656 and the codebook oracle 0.706: as on v7, the
  gradient-fitted bridge lands at the ridge + codebook number, and the gap to the oracle is decode (A-argmax →
  codebook 0.699) plus the codebook's own loss.
- **Text still wins, by 0.32.** C6-step 0.958 against 0.6375. The step channel closed the single-pass gap (0.003 →
  0.64) but not the text gap; the write (69-class class-mean codebook at B block 3, oracle 0.706) is the ceiling, as the
  step probe predicted. Phase 1b's remaining work is on the write side, and the modularity-versus-text question stays
  with text on tier 1.
- **C7 on 100 values memorises less** (joint_id_test 0.322 vs 0.992 on v7's ten values) and still scores the floor on
  held-out keys; its b_id_test falls to 0.06 as before.
- joint_ood_template 0.3425 (v7 c3al: not scored): the step channel transfers to unseen expression templates at about
  half its in-template rate; reported, not pre-registered.


## Phase 1b: the gate-opening bimodality (2026-10-27, pre-registered before `step_seeds` finished)

**c3step s43 is landing at the floor with the channel content present: its block-27 → 3 span gate went to 0.03 by step
100 and stayed at 0.02 (s42: 0.76 at step 500, 1.0 from 700), while its digit CE converged to 0.011 (s42 0.16 at the same
step) and its answer CE stayed at 5.6.** The gate is `m = clamp(tanh(s), 0, 1)` with s zero-initialised: the gradient on
s is proportional to how much the current write would help, the digit head is random for the first few hundred steps,
so the write is wrong, opening hurts, s is pushed negative, and below 0 the clamp passes no gradient, so the gate is dead
for the rest of training. Whether a seed escapes depends on whether the head became useful before s crossed 0: an
ordering trap in the optimisation, not a property of the channel (the head reaches the teacher in both seeds). This
touches the writer-steps arm only; the G1 pass is the single-token c3al arm, whose three seeds all opened (gates 1.0).

Pre-registered fix, option 1 of three (Andrew): **teacher-forced write** (`aux.teacher_force_epochs: 2`, config
`c3steptf-tier1-k1.yaml`): for epochs 0-1 the true digit selects the codebook entry (the head still trains on its CE), the
gate learns to open on correct content from step 1, and the step-0 identity is unchanged; predicted digits from epoch 2.
Fallback, option 3: `gate_bias_init: 0.05` (`c3stepg-tier1-k1.yaml`, m0 ≈ 0.05 on the span, above the dead zone, at the
cost of the exact step-0 identity), run only if the teacher-forced arm fails to open 5 / 5. Option 2 (a gate warm-up
schedule) is not run: it opens the gate on wrong content.

Reporting rule for a bimodal outcome: per-seed numbers and the fraction of seeds that opens, not mean and range; **five
seeds** on both the zero-init arm (`step_seeds5.txt` adds s45-46) and the teacher-forced arm (`step_tf.txt`, s42-46, plus
a shuffled control with the same schedule). Predictions: zero-init opens about half its seeds (observed 1 of 2); the
teacher-forced arm opens 5 of 5 (span gate > 0.9 on slot 0 by step 1000) and lands at 0.60-0.66 per seed on v4
joint_ood_key; the shuffled teacher-forced control scores high during its forced epochs and the floor at the end.

*`step_seeds` landed (2026-10-27 05:35 UTC), zero-init arm so far:* c3step s42 **0.6375** (opened), s43 **0.013** (closed),
s44 **0.6155** (opened): 2 of 3 open; joint_id_test 0.6975 / 0.0165 / 0.699; b_id_test 0.8985 all three. Shuffled
c3shufstep s42-44 joint_ood_key 0.0055 / 0.003 / 0.0025. s45-46 (`step_seeds5`) and the teacher-forced arm are queued.

*`step_tf` landed (2026-10-27 11:58 UTC), teacher-forced arm, five seeds (joint_ood_key / joint_id_test / joint_ood_template,
b_id_test 0.8985 throughout, 0.82 GPU-h each):*

| seed | c3steptf joint_ood_key | joint_id_test | joint_ood_template | slot gates at end (s0 / s1 / s2) |
|---|---|---|---|---|
| 42 | **0.5315** | 0.6975 | 0.3305 | 0.99 / 0.00 / 0.31 |
| 43 | **0.49** | 0.69 | 0.3345 | 0.56 / 0.61 / 0.00 |
| 44 | **0.564** | 0.703 | 0.3355 | 0.73 / 0.60 / 0.30 |
| 45 | **0.5215** | 0.6955 | 0.3255 | 0.61 / 0.62 / 0.41 |
| 46 | **0.5225** | 0.70 | 0.33 | 0.76 / 0.59 / 0.34 |
| c3shufsteptf 42 | 0.007 | 0.007 | 0.0745 | 0.86 / 0.99 / 0.04 |

Opened **5 of 5** (slot-0 span gate 0.52-0.93 by step 100, every seed, s43 included): the first prediction holds. The
second ("0.60-0.66 per seed") **fails**: 0.49-0.564, i.e. 0.06-0.15 below the zero-init seeds that opened (0.6375,
0.6155), with joint_id_test the same (0.69-0.70 vs 0.6975-0.699). The gate pattern is the visible difference: zero-init
settles one slot at 1.0; the forced write leaves two or three slots half open (0.3-0.76) and they stay there after the
switch (answer CE spikes to 5.4 at step 700 when predicted digits replace the teacher, recovers to ~1.1-1.2 by 1500,
the same level as zero-init's, but held-out accuracy does not catch up). The shuffled control ends at the floor with
its gates open (0.86 / 0.99): forcing opens the gate whether or not the channel carries anything, so the control is
doing its job; the prediction "high during the forced epochs" was unobservable, evaluation never teacher-forces. The
`c3stepg` fallback is not run. Not run either, recorded as the next question: whether the 0.1 is the multi-slot
settlement (force one epoch instead of two, or report the best slot alone).

*`step_seeds5` landed (2026-10-27 13:46 UTC): the zero-init arm at five seeds.* c3step joint_ood_key / joint_id_test /
joint_ood_template, slot gates at end (s0 / s1 / s2):

| seed | joint_ood_key | joint_id_test | joint_ood_template | gates |
|---|---|---|---|---|
| 42 | **0.6375** | 0.6975 | 0.3425 | 1.0 / 0 / 0 |
| 43 | **0.013** | 0.0165 | | 0.02 / 0 / 0 (closed) |
| 44 | **0.6155** | 0.699 | | 1.0 / 0 / 0 |
| 45 | **0.4135** | 0.6325 | 0.3115 | 0.11 / 1.0 / 0 (opened on slot 1, block 26, by step 300) |
| 46 | **0.5915** | 0.692 | 0.341 | 1.0 / 0 / 0 (s0 0.52 at step 100, 1.0 from 1000) |

Opens **4 of 5**, with three outcomes rather than two: slot 0 at 1.0 (0.59-0.64, three seeds), slot 1 at 1.0 instead
(0.41, one seed), nothing (0.013, one seed). The prediction "about half" was pessimistic on the fraction and missed
the third mode. Against the teacher-forced arm (5 of 5 at 0.49-0.564): forcing trades the best outcome (0.64) for no
failures; the medians are 0.5915 (zero-init) and 0.5225 (forced). Reported per seed, as pre-registered; neither arm
gets a mean-and-range row. The arm that goes forward as the phase 1b C3 number is the forced one, because its outcome
does not depend on the seed; the zero-init arm's best seeds are reported beside it as the ceiling the same reader
reaches when slot 0 opens.
