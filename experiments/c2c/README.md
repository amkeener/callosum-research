# C2C reproduction (Phase 0, gate G0)

Reproduces paper Table 4 (Qwen3-0.6B receiver + Qwen2.5-0.5B-Instruct sharer) from
`thu-nics/C2C` on the RTX 6000. Plan: `specs/plan/completed/plan-01-phase0-c2c-repro.md`.
Research note: `research/2026-10-17-c2c-repository.md`.

**Errata (2026-11-04, found while finishing the C2C note; sections below kept as written):**
- C s43 ARC-C is **49.83** (raw summary accuracy 0.49826, `results.jsonl` L11), not 49.65. So the "C mean" ARC
  is 49.44 [49.04, 49.83], not 49.35 [49.04, 49.65]. The S and L768 ARC deltas follow `results.jsonl` control-agg
  rows (−1.44, +0.61), not the −1.35 and +0.70 below. No pass/fail verdict changes.
- The 10 % recipe runs **192** optimizer updates (49,075 / 256; C s42's train.log ends at 192/192), not 195.
- The MMLU-Redux single-run SE is **0.64-0.66** (binomial at n = 5632), not ~0.9.
- (2026-11-09, note review) Identical recovers **85-90 %** of C2C's gain (85 / 85 / 90 / 85 from Table 4 and Table 6), not
  85-95 %. E's "inside one SE" used the unpaired SE: with the paired SE from `e_split.json`, ARC A − E is +0.87 (0.44),
  2.0 SE. "≲ 1 pt of a 9-15 pt gain" is not a bound, and the released fuser's gain range is 7.83-14.61; use the estimates
  (pooled +0.18, SE 0.12). The paper's 5.35 gap averages four benchmarks; over our three it is 5.18. Observed gain order
  is not the reverse of headroom. N's 51,059 hook calls = 49,075 micro-steps + 1,984 across 4 validation passes
  (train.log; 496 per pass by arithmetic).
- L32-full stopped at step 1202 of 1929 on 2026-10-30. Its `preemptible.sh` loop was preempted and never came back.
  Resumed 2026-11-04 04:40 UTC from checkpoint-1202.

Everything heavy runs on dl385 via `scripts/remote/run.sh`; C2C lives in its own clone and
venv under `./scratch/{C2C,c2c-venv}` and is never imported by `callosum/`.

| File | Purpose |
|---|---|
| `setup_venv.sh` | clone at pinned commit, apply `fp16.patch`, venv (torch 2.6.0 cu124, transformers 4.52.4), downloads |
| `fp16.patch` | Turing fix: frozen models fp16, projector fp32, cast at the fuse point, GradScaler, anomaly detection off, CLI overrides for seed/batch/accum/max_steps/wandb |
| `make_eval_config.py` | one evaluator YAML per (mode, dataset) from the shipped `unified_eval.yaml` |
| `eval_released.sh` | modes x datasets with done-markers; writes `meta.json` per job |
| `dump_gates.py` | per-layer key/value gate logits of a fuser checkpoint |
| `train.sh` | fp16 training wrapper; exit 8 on overflow threshold |
| `patch_perf.py` | removes per-micro-step host syncs (projector capture block in training, per-step loss `.item()`); trainer was launch-bound at batch 1 |
| `chain.sh` | pre-flight (2 steps, save+eval at step 1) → train → eval per seed; stops at the first failed stage; kills a stage silent > 60 min; status file `logs/chain-<stem>.status` |
| `preemptible.sh` | one long run that yields the GPU: waits while `preempt.sh` holds a claim or the card is busy, trains with `train.sh --resumable --resume-from auto`, resumes after rc 75, then merge + eval. Used for L32 at full data (`--tag r32full`) |
| `preempt.sh` | `request` / `release` / `status` of a claim on the card; `chain.sh` requests at start and releases on exit, so every chain pre-empts a background run |
| `patch_resume.py`, `resume.py` | trainer patch: `--resume_from`, seeded skippable sampler (`C2C_RESUMABLE=1`), scaler/RNG state in `training_state.pt`, preempt file → save + exit 75 |
| `queue_L_N.sh` | after the S chain: L768 ×2 seeds → N ×1 → L32 ×2, each through `chain.sh` (`--lora` adds the merge stage and receiver-mode eval) |
| `recipes/*.json` | 10% (50k samples, anneal 194) and full (500k, anneal 1934) recipes, single process, 256 effective batch |
| `collect_results.py` | raw summaries -> `results.jsonl` with Table 4 deltas, gap rows, seed mean/range, `--check`; `control` / `control-agg` rows for S/N/E/L/T |
| `source_shuffle.py` | shuffled-sharer hook, copied into the clone as `rosetta/utils/source_shuffle.py`; `C2C_SOURCE_SHUFFLE=none|batch|prev` |
| `patch_controls.py` | idempotent patcher that calls the hook before the sharer prefill in `wrapper.py` (byte-identical behaviour when the env var is unset) |
| `probe_shuffle.py` | dl385 logit probe: proves the sharer's content reaches the fused cache and that the env hook equals an explicit other-source input |
| `merge_lora.py` | merges a peft adapter from the baseline trainer into `<ckpt>/final/merged-Qwen3-0.6B` for receiver-mode eval |
| `recipes/S_*`, `N_*`, `L_*` | self-fusion (teacher = Qwen3-0.6B), shuffled (identical to C; shuffle via env), LoRA r=768 (~484M) and r=32 (~20M) on the receiver alone |

*Note 2026-12-04 (crosswalk, chunk H): `results.jsonl` was not regenerated after the third seeds of C, N and L768 (2026-11-28 to 11-30). It has no rows for C s44, N s43 / s44 or L768 s44, and its aggregate rows for C, N and L768 (for example the C gap-agg row L18, 2.46 over seeds 42-43) are two-seed. Three-seed accuracies and deltas are in `equivalence.json`; raw summaries of every run are under `raw/`. The data file is left as it is.*

Why the patch also touches the eval path: `rosetta/utils/evaluate.py` and
`rosetta/baseline/multi_stage.py` hardcode `torch.bfloat16` for inference, so approach A
(released fuser) needs it too. `C2C_MODEL_DTYPE=bfloat16 C2C_PROJECTOR_DTYPE=bfloat16`
restores upstream behaviour on an Ampere+ card.

Recipe placeholders: `per_device_train_batch_size` / `gradient_accumulation_steps` are set
after the memory probe (plan step 11); `output_dir` is always overridden by `train.sh`.
`anneal_steps` is set to each run's own optimizer-step count (paper: 1929 for 500k samples
at effective batch 256), so the Gumbel gate temperature reaches its final value by the end
of the run in both the 10% and the full recipe.

## Pre-registered expectation (written 2026-10-18 03:00 UTC, before two_stage / rosetta results)

Approach A receiver and sharer finished first (own run, generate, fp16):

| mode | mmlu-redux | openbookqa | ai2-arc | ceval |
|---|---|---|---|---|
| receiver (Qwen3-0.6B) | 35.03 | 39.40 | 39.91 | 30.14 |
| sharer (Qwen2.5-0.5B-Instruct) | 38.87 | 46.00 | 42.00 | 40.41 |
| headroom (sharer − receiver) | 3.84 | 6.60 | 2.09 | 10.27 |
| single-run SE (pp) | ~0.9 | ~2.2 | ~1.0 | ~1.3 |

Rules adopted now and encoded in `collect_results.py`:

1. **Own baselines are the reference.** Every gain is rosetta minus *our* receiver / two_stage,
   never minus Table 4. Table 4 drift of the baselines is a warning, not a criterion; the
   receiver sits 1.1–1.9 pts under the paper on ai2-arc and ceval, which is half the effect
   size and would masquerade as a C2C loss if the paper's receiver were the reference.
2. **Resolution.** openbookqa (500 items) cannot resolve a gain under ~4 pts in one run; its
   ±2 agreement with Table 4 is uninformative. mmlu-redux and ai2-arc are the sets that can
   show a 3-pt effect in one run. `resolvable_vs_*` = |delta| > 2·SE (unpaired).
3. **Prediction.** If fusion transfers the sharer's knowledge, the rosetta gain over receiver
   should order like the headroom: **ceval > openbookqa > mmlu-redux > ai2-arc**. If ai2-arc
   shows the largest gain, something other than knowledge transfer is at work (format or
   prompting effect from the sharer context). The gap row records `headroom_order`,
   `gain_order` and `largest_gain_matches_largest_headroom`.

Caveat recorded with the prediction: the paper's own Table 4 does *not* follow the headroom
ordering. Its gains over receiver are ai2-arc 13.48 > openbookqa 13.40 > ceval 9.73 >
mmlu-redux 7.39, and its two_stage (text-to-text) baseline already gives +8.44 on ai2-arc
with a sharer only 1.05 above the receiver. So a headroom-ordered result here would
*disagree* with the paper; an arc-first result reproduces the paper but points at a
non-knowledge mechanism that Callosum's tier design must control for (same lesson as the
shuffled-bridge control).

Operational note: eval runs at ~2.7 GB / 26 % GPU (batch 1). Left as is for comparability
within Phase 0; the bridge harness should batch eval, and the card has room for tier 1 data
generation alongside these runs.

## Approach A result (2026-10-19, released fuser, own run, generate, fp16)

| mode | mmlu-redux | openbookqa | ai2-arc | ceval |
|---|---|---|---|---|
| receiver | 35.03 | 39.40 | 39.91 | 30.14 |
| sharer | 38.87 | 46.00 | 42.00 | 40.41 |
| two_stage (text channel) | 41.30 | 38.80 | 47.48 | killed |
| rosetta (released fuser) | 42.86 | 52.60 | 54.52 | 41.45 |
| rosetta − Table 4 rosetta | −0.06 | +0.00 | +0.00 | −0.32 |
| gain over receiver | +7.83 | +13.20 | +14.61 | +11.31 |
| gain minus headroom | +3.99 | +6.60 | +12.52 | +1.04 |

Reproduction: the released fuser matches Table 4 within 0.32 on all four benchmarks, so the
eval plumbing (template, `generate`, dataset revisions) is right. C2C-minus-T2T over the three
required sets is **7.47** (paper 5.35); the (3.3, 7.4) bar is missed by 0.07 because *our*
two_stage openbookqa is 38.80 against the paper's 44.0 (receiver alone is 39.40), and ceval
two_stage was not run. Treated as a baseline drift, not a fuser problem (rule 1 above).

Prediction check: `gain_order` = ai2-arc > openbookqa > ceval > mmlu-redux, the paper's
ordering and the *opposite* of the headroom ordering; `largest_gain_matches_largest_headroom`
= false. ai2-arc, where the sharer is only 2.1 pts above the receiver, gains 14.6. Together
with E (shuffled sharer loses 0.0–0.9 pts of that gain) and T below, the gain is not
knowledge arriving from the sharer.

*Corrected 2026-12-05 (independent audit 2, Thread 1 item 9 and A113-212):* "the *opposite* of the headroom
ordering" is false. The headroom order is ceval > openbookqa > mmlu-redux > ai2-arc and the gain order ai2-arc >
openbookqa > ceval > mmlu-redux (`results.jsonl` L37 `headroom_order`, `gain_order`): a different ordering, with
openbookqa second in both, not its reverse (the 2026-11-09 erratum at the top says so too). The prediction-check
verdict (`largest_gain_matches_largest_headroom` false) is unchanged. On the bar: the released fuser reproduced,
and the text-baseline target was missed (7.47 against the upper end 7.4; the paper's own gap is 5.18 over the same
three sets and 5.35 over four); the decision recorded here was to treat it as baseline drift and proceed.

## Reading of the Phase 0 result (2026-10-19, after A + E + T)

**What E shows, exactly.** Item-specific sharer content contributes ≈ 0 pp: the fuser scores the
same whether the sharer read the right item or the previous one, inside one SE on all four sets.
It does *not* show the sharer contributes nothing: the previous item is same-benchmark,
same-format, so the sharer's KV still carries a domain/format prior. The claim today is "no
item-level transfer"; "no transfer" waits on S (self-fusion) and N (train-time shuffle).

**Parameter-fraction framing.** The C2C projector has 478M trainable parameters (30.48 % of all
parameters in the fused system; frozen receiver 596M + sharer 494M = 1.09B, so the projector is
**44 % of 2N**). Callosum's bridge budget for C3 is 1–3 % of 2N. A trainable module nearly the
receiver's size, trained on task-distribution data, improving the receiver is not surprising;
this is a second model, not a bridge.

**The paper already contains the self-fusion control.** C2C §4.4 Table 5 ("Sources of
improvement", same training configuration, their Table 3 receiver = 35.53 / 39.20 / 41.04 / 32.04
on MMLU-Redux / OpenBook / ARC-C / C-Eval):

| setting (paper) | #Param | OpenBook | ARC-C | MMLU-Redux | C-Eval |
|---|---|---|---|---|---|
| Single (full fine-tune of the receiver) | 596M | 45.80 | 47.65 | 36.81 | 35.81 |
| Identical (sharer = second Qwen3-0.6B) | 529M | 50.60 | 52.52 | 42.17 | 40.34 |
| C2C (sharer = Qwen2.5-0.5B) | 478M | 52.60 | 54.52 | 42.92 | 41.77 |

Identical recovers 85–95 % of C2C's gain over the receiver (residual 2.0 / 2.0 / 0.75 / 1.4 pts,
single seed, at or under 2 SE on the resolvable sets). The authors read the residual as evidence
that "C2C improvements do not purely come from added trainable capacity"; the same table read
the other way says almost all of it does. Our S arm is a two-seed replication of Identical; our
prediction for S is therefore the Identical row ± SE. What the paper lacks and we add: the
eval-time shuffle (E), the train-time shuffle (N), and a frozen-receiver parameter-matched
adapter (L). Note that Single (full fine-tune, 596M) lands far *below* Identical, so "any 500M
trainable parameters" is not the claim; the frozen receiver plus a large adapter is the relevant
comparator, which is why L (LoRA r768 ≈ 484M, and r32 ≈ 20M) stays in the plan.

**Decision 2026-10-19 (Andrew): approach B (full 500k retrain) is dropped.** The released
checkpoint already gives B's number; C at 10 % proves fp16 trainability; S / N / L against C is a
within-10 % comparison. Gate: C at 10 % must recover at least about half of A's gain over the
receiver (≈ +3.9 / +6.6 / +7.3 on mmlu-redux / openbookqa / ai2-arc) or S ≈ C could be a floor
effect and the controls move to a 30 % recipe. Remaining Phase 0 budget ≈ 70–100 GPU-h.

**Consequence for tier 1.** A capacity-only bridge at 1–3 % of 2N on 0.6B models is 10–30M
parameters, enough to memorise 10k key → integer mappings from joint training data and bypass A.
Keys appearing in joint *test* items must never appear in bridge-training data (plan-03 updated);
same for tier-2 entities. Then a capacity-only bridge has no route to the answer and the shuffle
control bites.

**Write-up.** Short note / workshop paper: four-row table (fuser, E, S, L) plus the
parameter-fraction framing; the paper's Table 5 is cited as already containing the self-fusion
row. The "no equal-compute control" gap in the plan's prior-work section now has a demonstrated
consequence.

## Phase 0 capacity controls (plan `specs/plan/completed/plan-adw-phase0-capacity-controls.md`)

Question: is the C2C gain over the receiver *communication* (needs a different model seeing
the same item) or *capacity* (any ~478M trainable parameters trained on OpenHermes in the
receiver's format)? Argument and arithmetic: `research/2026-10-18-c2c-capacity-confound.md`.
Every arm uses the C recipe values (50k samples, 195 optimizer steps, effective batch 256,
seeds 42 and 43) and is compared with **approach C** (our 10 % fuser), not with the released
fuser. Pre-registered 2026-10-18, before any control ran:

| Arm | letter | removes | how | capacity predicts | communication predicts |
|---|---|---|---|---|---|
| Self-fusion | S | new knowledge | `recipes/S_self_0.6+0.6_fp16_10pct.json`; eval `--sharer Qwen/Qwen3-0.6B` | S ≈ C (±2) | S ≈ receiver |
| Shuffled sharer (train) | N | item-relevant content in training | `train.sh --source-shuffle batch`, normal eval | N ≈ C (±2) | N ≈ receiver or below |
| Eval-time shuffle | E | item-relevant content at test | `eval_released.sh --source-shuffle prev` on the released fuser, then on C-s42 | drop < half the gain | drop ≥ half the gain |
| Matched LoRA | L `r768` / `r32` | the second model | `recipes/L_lora_r768…`, `L_lora_r32…`; `merge_lora.py`; eval `--receiver <merged>` | L768 ≈ C; L32 between receiver and C | L768 ≪ C; L32 ≈ receiver |
| Self-two-stage | T | the sharer in the text channel | `--modes two_stage --sharer Qwen/Qwen3-0.6B` | T ≈ sharer-T2T | T ≈ receiver; sharer-T2T above by ≈ headroom |

Decision rule: judged on mmlu-redux and ai2-arc (SE ≈ 1 pp); openbookqa and ceval are
reported, not used. If S or L768 lands within 2 pts (seed mean) of C, the gain on these
benchmarks is fine-tuning: N and E become the primary Phase 0 output and C6 gets self-two-stage
as its matched-compute comparator in every tier. `collect_results.py --approach S|N|E|L|T`
emits `control` rows with `gain_vs_receiver`, `delta_vs_C`, `within_2pt_of_C`, and for E
`drop_vs_unshuffled` / `drop_fraction_of_gain`, for T `delta_vs_A_two_stage`.

Card rules: training arms never overlap anything; eval arms one at a time so `gpu_hours`
stay comparable; nothing runs while a llama judge holds the card.

*Clarified 2026-12-05 (independent audit 2, A302-338, A31-112 and Thread 1 item 10; the rule above is unchanged):*
- *The decision rule is a point criterion on seed means* and has no interval clause. The one-sided non-inferiority
  analysis at the same 2-point margin (`equivalence.json`, `scripts/analysis/c2c_equivalence.py`) was added post hoc
  on 2026-11-28, after the point estimates were known; its mixed outcome (L768 not shown non-inferior on
  mmlu-redux; on ai2-arc only L32, and only under a pooled seed variance) does not change the registered pass.
- *195 optimizer steps* above was the pre-run estimate; the runs took 192 updates (49,075 micro-steps; erratum at
  the top).
- *Card rule after the freeze.* The third seeds of 2026-11-28 to 11-30 ran through the host GPU queue on one card
  each, and on 2026-11-28 N seed 43 trained while another job held the host's second card. Its `gpu_hours` remain
  card time on one card.

Plumbing check (2026-10-18, released fuser, openbookqa-style prompt, `probe_shuffle.py`):
hook == explicit other-source input (max logit diff 0.0000); other-source vs normal fusion
max |Δlogit| 0.63; fusion vs receiver alone max |Δlogit| 14.6 (receiver's top-1 token "The",
fused "B": the fuser mostly imposes the answer format). On the 20-item smoke the shuffled and
unshuffled generations were identical on all 20 items. Early, single-prompt, not a result.

### Results

**E, eval-time shuffle on the released fuser** (2026-10-18, single run, `E-rosetta-*-shuf`,
`results.jsonl` control row; worker log confirms the hook: 500 / 1150 / 5632 / 12342 prefill
calls replaced on openbookqa / ai2-arc / mmlu-redux / ceval, one identity call each):

| | mmlu-redux | openbookqa | ai2-arc | ceval |
|---|---|---|---|---|
| receiver (own) | 35.03 | 39.40 | 39.91 | 30.14 |
| E: fuser, sharer sees the *previous* item | 42.93 | 52.40 | 53.65 | 41.22 |
| gain over receiver | +7.90 | +13.00 | +13.74 | +11.08 |
| paper Table 4 rosetta gain (unshuffled) | +7.39 | +13.40 | +13.48 | +9.73 |

With the sharer reading the wrong prompt the fuser still delivers the paper's entire gain on
every benchmark (within 1 SE on the two resolvable sets; ceval sits 0.8 pt *above* the sharer
itself). With A's own rosetta pass in (2026-10-19), `drop_vs_unshuffled` is −0.07 / +0.20 / +0.87 /
+0.23 (mmlu-redux / openbookqa / ai2-arc / ceval), i.e. 0–6 % of the gain and inside one SE on
every set. The item-specific contribution of the sharer is ≈ 0 pp; the capacity column held.

**T, self two-stage** (2026-10-19, single run, `T-two_stage-*`): Qwen3-0.6B writes the context
for itself instead of Qwen2.5-0.5B writing it.

| | mmlu-redux | openbookqa | ai2-arc |
|---|---|---|---|
| receiver (own) | 35.03 | 39.40 | 39.91 |
| A two-stage (sharer → receiver, own) | 41.30 | 38.80 | 47.48 |
| T two-stage (receiver → receiver) | 42.22 | 38.20 | 47.57 |
| T − A two-stage | +0.92 | −0.60 | +0.09 |

The text channel's gain over the receiver (+6 to +8 on the two resolvable sets) needs no second
model either: a 0.6B model prompting itself does as well as the 0.5B sharer prompting it. Both
two-stage variants sit below the fused model (E shuffled: 42.93 / 53.65), so fusion adds ~1 pt on
mmlu-redux and ~6 pts on ai2-arc over any text channel, with no item-specific sharer content.

**ceval two_stage was stopped** for A and T on 2026-10-19 (4254 and 2028 of 12342 items done at
6–7 s/item; another ~16 h each for a benchmark the decision rule does not use). ceval is now
optional in `collect_results.py` (`REQUIRED` = mmlu-redux, openbookqa, ai2-arc); rows record
their `datasets`. N, L pending.

**S, self-fusion** (2026-10-21/22, seeds 42 and 43, `S-rosetta-*-s4{2,3}`, recipe
`recipes/S_self_0.6+0.6_fp16_10pct.json`: sharer = a second frozen Qwen3-0.6B, square 529M
projector, same 10 % data and schedule as C; 12.57 / 11.81 GPU-h, 0 non-finite in 49 075
micro-steps each, loss scale 65536 throughout, peak 22.7 GB). The paper's "Identical" row
(Table 5) at our data fraction:

| | mmlu-redux | openbookqa | ai2-arc |
|---|---|---|---|
| receiver (own) | 35.03 | 39.40 | 39.91 |
| C: 0.5B sharer, own 10 % retrain, mean [s42, s43] | 38.74 [38.69, 38.78] | 46.80 [46.60, 47.00] | 49.35 [49.04, 49.65] |
| S: 0.6B copy as sharer, mean [s42, s43] | 39.46 [39.04, 39.88] | 45.50 [43.80, 47.20] | 48.00 [47.65, 48.35] |
| S − C (seed means) | +0.72 | −1.30 | −1.35 |
| S gain over receiver (seed mean) | +4.43 | +6.10 | +8.09 |

Pre-registered test "S within 2 pts of C on mmlu-redux and ai2-arc": passes on both seeds and on
the mean (openbookqa too, though its ±2.2 SE makes it unresolvable). A copy of the receiver as
sharer recovers C's gain at the same trainable budget, so at 10 % data the 0.5B sharer
contributes nothing a second 0.6B does not: the capacity column again. **Sealed 2026-10-22.**

Reading (Andrew, 2026-10-21, on s42; s43 confirmed it): the +1.10 on mmlu-redux is ~1.2 SE, noise, not
a sign the 0.5B sharer was hurting; S ≥ C on two of three sets says the sharer's content was
neutral at train time, and the knowledge-heavy set being where S is highest rules out the
domain-prior-transfer reading. The 10 % numbers scale the paper's Identical row cleanly (paper
main − Identical: 2.0 / 2.0 / 0.7; ours −0.6 / +0.7 / −1.1), so neither reading is a quirk of one
budget. One-sentence version: a 478M projector trained with a copy of the receiver as its own
sharer recovers all of C2C's reported gain; with E that is item content ≈ 0 and sharer identity
≈ 0, leaving capacity. **Queue order after S s43: L768 (both seeds), N (one seed, confirmatory:
closes "the Identical sharer is still a Qwen"), L32.** L is the row a reviewer asks for first: if
L matches C, C2C is fine-tuning with extra steps; if L falls short, the projector architecture
does something, just not communication. `queue_L_N.sh` runs that order through `chain.sh`.

Seed spread as a lesson: S's openbookqa seeds differ by 3.4 pts (43.8 vs 47.2), the ±2.2 SE of a
500-item set showing up in practice; mmlu-redux and ai2-arc (spreads 0.1–0.8) carry the claims.
This is why the plan's three-seed rule exists and why openbookqa is reported, not decided on.

**L768: which comparison is primary (decided 2026-10-22 08:00 UTC, before any L number).**
L768 is parameter-matched (484M vs 478M) and matched in data and optimizer steps (same 49 075
samples, one epoch, 192 updates) but not in GPU-hours: at 138–143 s/step it finishes in ~60 %
of the projector's time (≈7.5 vs 12.2 GPU-h). Primary = matched data and steps; GPU-hours are
recorded. Matching GPU-hours instead would mean 1.65 epochs over the same 50k items, i.e. matched
compute by breaking matched data. Pre-registered fallback: if L768 is more than 2 pts below C on
mmlu-redux or ai2-arc, run a GPU-hour-matched extension (~317 steps, schedule stretched) as a
secondary row before reading anything into the projector; if L768 ≥ C, the compute gap counts in
its favour and the finding is stronger than planned (a plain LoRA matches the projector with less
compute).

Predictions on record (Andrew, 2026-10-22, before L768 s42 eval): L768 ≥ C on mmlu-redux and
ai2-arc, within 2 pts on openbookqa, because a rank-768 LoRA on every linear can change the
receiver directly while the projector only reaches it through the KV cache (train loss 0.89–1.03
at step 59 vs the projector's final 1.05 is consistent). L32 is then the interesting row: if a
20M LoRA also matches C, "any fine-tuning on this distribution gives the reported gain"; if L32
falls short while L768 matches, there is a capacity threshold, the cleaner link to H2's width sweep.

**L768, two seeds** (2026-10-22, `L-receiver-*-r768-s4{2,3}`, recipe `recipes/L_lora_r768_0.6_fp16_10pct.json`:
rank-768 LoRA on all seven linears of the frozen receiver, 484.4M trainable, same data and 192
steps as C; 7.42 / 7.42 GPU-h (61 % of C's 12.2), 0 non-finite, loss scale 65536, peak 20.1 GB,
final train loss 0.95 / 0.96; merged with `merge_lora.py`, evaluated in receiver mode):

| | mmlu-redux | openbookqa | ai2-arc |
|---|---|---|---|
| receiver (own) | 35.03 | 39.40 | 39.91 |
| C mean [s42, s43] | 38.74 [38.69, 38.78] | 46.80 [46.60, 47.00] | 49.35 [49.04, 49.65] |
| L768 mean [s42, s43] | 38.23 [36.79, 39.67] | 51.60 [51.60, 51.60] | 50.05 [48.87, 51.22] |
| L768 − C (seed means) | −0.51 | +4.80 | +0.70 |
| L768 gain over receiver (seed mean) | +3.20 | +12.20 | +10.14 |

Pre-registered test "L768 within 2 pts of C on mmlu-redux and ai2-arc": passes on the seed means
(−0.51, +0.70); the GPU-hour-matched extension is not triggered. On openbookqa L768 is 4.8 pts
(2 SE) above C on both seeds. The prediction "L768 ≥ C on mmlu-redux and ai2-arc" holds on arc
and is a wash on mmlu-redux, where L768's seed spread (2.9 pts: 36.79 vs 39.67) is the widest of
any arm so far, so its mean carries less than C's or S's. Reading: a plain LoRA on the receiver
with matched parameters, data and steps and 61 % of the compute matches the projector on the two
resolvable sets and beats it on the third. Nothing in the C2C gain needs the second model or the
KV-projector architecture; at this data fraction, C2C is fine-tuning with extra steps. L32 (20M
trainable) decides whether the 478M mattered either. **Sealed 2026-10-22 22:30 UTC.**

**L32, two seeds** (2026-10-23, `L-receiver-*-r32-s4{2,3}`, recipe `recipes/L_lora_r32_0.6_fp16_10pct.json`:
rank-32 LoRA on all seven linears of the frozen receiver, 20.19M trainable, same data and 192 steps
as C; 7.67 / 6.92 GPU-h train (143.7 / 129.8 s/step), 0 non-finite in 49 075 micro-steps each, loss
scale 65536, peak 11.45 GB, final avg train loss 0.986 / 0.988; merged, evaluated in receiver mode):

| | mmlu-redux | openbookqa | ai2-arc |
|---|---|---|---|
| receiver (own) | 35.03 | 39.40 | 39.91 |
| C mean [s42, s43] | 38.74 [38.69, 38.78] | 46.80 [46.60, 47.00] | 49.35 [49.04, 49.65] |
| L768 mean [s42, s43] | 38.23 [36.79, 39.67] | 51.60 [51.60, 51.60] | 50.05 [48.87, 51.22] |
| L32 mean [s42, s43] | 39.78 [39.52, 40.04] | 47.40 [46.20, 48.60] | 49.05 [47.22, 50.87] |
| L32 − C (seed means) | +1.05 | +0.60 | −0.39 |
| L32 gain over receiver (seed mean) | +4.75 | +8.00 | +9.14 |

Pre-registered test "within 2 pts of C on mmlu-redux and ai2-arc": passes (+1.05, −0.39). A 20M
LoRA (1.9 % of 2N, vs the projector's 44 %) on the receiver alone, at ~60 % of C's GPU-hours,
recovers the whole 10 % C2C gain; ai2-arc's seed spread (3.7 pts) is the widest of any arm, so its
mean is the softer of the two. Of the two pre-registered branches this is "any fine-tuning on this
distribution gives the reported gain", not a capacity threshold; the plan's prediction "L32
between receiver and C" fails. Neither the second model nor the 478M projector is needed for the
number. **Sealed 2026-10-23 15:55 UTC.** N(prev) s42 training since 15:43 UTC (pre-flight
`replaced=1503 / 1504`, the hook is live), ≈ 215 s/step → eval ≈ 2026-10-24 05:30 UTC.

**Phase 0 reading so far.** Each control removed one thing and the score did not move: E removed
the item content the sharer sees (≈ 0), S removed the sharer (a copy of the receiver; ≈ 0), L32
removed the projector architecture (a 1.9 % LoRA; ≈ 0). The 10 % C2C gain is fine-tuning the
receiver on the training mix; the projector is ~24× larger than needed to deliver it.
mmlu-redux (seeds 0.5 apart, +1.05) carries the decision; ai2-arc's 3.7-pt spread makes it the softer set.

**Phase 0 conclusion as it goes in the note (2026-10-24, all controls in).**

| Control | What it removes | mmlu-redux | openbookqa | ai2-arc | vs |
|---|---|---|---|---|---|
| E (eval-time shuffled sharer, released fuser) | the item content the sharer sees | +0.07 | −0.20 | −0.87 | A rosetta |
| S (self-fusion, 2 seeds) | the second model | +0.72 | −1.30 | −1.35 | C |
| N (train-time shuffled sharer, 1 seed) | item-matched sharer caches in training | +0.69 | −0.80 | −1.87 | C |
| L768 (2 seeds) | the sharer and the projector | −0.51 | +4.80 | +0.70 | C |
| L32 (2 seeds, 1.9 % of 2N) | the sharer, the projector, 96 % of its parameters | +1.05 | +0.60 | −0.39 | C |

*ai2-arc pattern, reported as a bound, not a zero.* The three controls that change what the sharer
contributes (E, S, N) all land below the matched condition on ai2-arc (−0.87, −1.35, −1.87); L32,
which has no sharer at all but no mismatched one either, lands at −0.39. Each deficit is inside the
noise alone (arc seed spreads reach 3.7 pts), but they share a sign, so a matched sharer may add up to
about 1 pt on arc. Statement for the note: **item-level transfer, if present, is ≲ 1 pt of a 9–15 pt
gain.** mmlu-redux shows no such pattern.

*Scope, stated plainly.* Qwen3-0.6B receiver, Qwen2.5-0.5B-Instruct sharer, 10 % training budget
(50k OpenHermes, 192 updates), three benchmarks (mmlu-redux, openbookqa, ai2-arc; ceval dropped for
cost), fp16 on one RTX 6000. Whether the projector pulls ahead at full data stays open until L32 runs
at 100 % (pre-registered below).

*Paper re-check (arXiv 2510.03215 v2, 2026-03-02, read 2026-10-24).* v2 still has no shuffled,
mismatched or noise sharer (nothing like E or N) and no LoRA or parameter-matched receiver baseline
(only "Single", full fine-tuning of the receiver, 596M). Table 6 (was Table 5 in v1) is the
self-fusion row S replicates. New in v2, A.4.5 varies training steps: MMLU-Redux 35.53 at step 0,
44.30 at step 300, 42.92 at step 1929 for the same pair, i.e. the paper's own gain peaks within the
first few hundred updates, consistent with a fine-tuning effect that a 10 % budget already captures.
E, N and L remain our additions.

**L32 at full data, pre-registered 2026-10-23 16:10 UTC (before any number).** Every comparison
above is at the 10 % budget; the reviewer's objection is that the projector pulls ahead at full
data. The released fuser is the full-data projector number and is already measured here (A rosetta
42.86 / 52.60 / 54.52), so one L32 seed at 500k samples (`recipes/L_lora_r32_0.6_fp16_full.json`,
~1934 updates, ≈ 72 GPU-h at ~135 s/step) was deferred to after phase 1 on 2026-10-23; **revised 2026-10-24: it runs now as a preemptible background job** (`preemptible.sh`) that yields to every phase 1 chain and resumes in the gaps, so it costs phase 1 nothing and the note can go out with this row)
compares against it without retraining C at 100 %. Test: L32-full within 2 pts of A rosetta on
mmlu-redux and ai2-arc → the "fine-tuning, not communication" claim holds at the paper's own
operating point. Caveat recorded now: A was trained by the authors (bf16, their schedule), so
L32-full vs A is cross-recipe, not seed-matched. Prediction (Andrew): within 2 pts. N expected
within 2 pts of C like S; one seed unless it surprises.

**N, incident 2 (2026-10-22 23:00 UTC).** The queued N s42 trained with `--source-shuffle batch`,
the plan's wording from when recipes ran at micro-batch 16. Since the memory probe every recipe is
micro-batch 1, and batch mode rolls *within* the micro-batch: the hook's own counter in the
pre-flight log read `mode=batch calls=1504 replaced=0 identity=1504`, i.e. the run was C again.
Caught 25 min into training (the counter is printed at exit, so the pre-flight showed it; the
pre-flight did not yet check it). Stopped; dirs kept as `*-crashed-void-batch1-identity`. Fixes:
`train.sh` refuses `batch` at per-device batch 1 (test), `chain.sh`'s pre-flight requires
`replaced > 0` whenever a shuffle flag is set, and N runs with `--source-shuffle prev` (the sharer
sees the previous micro-step's prompt, length-fitted, the same mechanism E used at eval). Queue
now: L32 both seeds, then N(prev) one seed.

**N, one seed** (2026-10-24, `N-rosetta-*-s42`, recipe `recipes/N_shuffled_0.6+0.5_fp16_10pct.json`:
C's projector recipe, but during training the sharer sees the previous micro-step's prompt
(`--source-shuffle prev`, hook counter `replaced=51058 / 51059`); evaluated with the matched sharer
as C is. 477.8M trainable, 11.6 GPU-h, 0 non-finite, loss scale 65536, peak 20.94 GB, final avg
train loss 1.075):

| | mmlu-redux | openbookqa | ai2-arc |
|---|---|---|---|
| receiver (own) | 35.03 | 39.40 | 39.91 |
| C mean [s42, s43] | 38.74 | 46.80 | 49.35 |
| N (s42) | 39.42 | 46.00 | 47.57 |
| N − C | +0.69 | −0.80 | −1.87 |
| N gain over receiver | +4.39 | +6.60 | +7.66 |

Pre-registered "within 2 pts of C on mmlu-redux and ai2-arc": passes (+0.69, −1.87; arc near the
line but inside one SE of C's arc spread plus N's ±1.5). A projector that never saw a sharer cache
matching its prompt during training delivers C's gain: what it learned is not item-level transfer
from the sharer. Prediction (N within 2 pts of C, like S) holds. One seed by decision; no second
unless a later result makes N load-bearing. **Phase 0 controls complete:** E, S, N, L768, L32 all
within 2 pts of C on the decision sets.

### Phase C status (2026-10-19)

Memory probe (plan-01 step 11) at `max_length` 2048: per-device batch 16 / 8 / 4 OOM in the
receiver forward (lm_head logits over the 151k vocab); batch 2 completes step 1 (110 s/step)
and OOMs at step 2 once Adam state for the 478M-parameter fp32 projector is allocated. All
recipes now use **batch 1 × accum 256** (effective 256, 195 steps for the 10 % run, as the
paper's schedule). Cost: ~225 s per optimizer step at batch 1 (step 10: loss scale 65536, peak 20.9 GB), i.e. **~12 GPU-h per 10 % seed**, not the 1–2 h the plan estimated, so the
full-size B run (500k samples) would be ~120 h and is not launched without a decision.
Chain launched 04:32 UTC (log `./scratch/logs/20261019T043250Z.log`):
C s42 train → C s42 rosetta eval (3 required sets) → C s43 → eval → A rosetta
`--include-response` (3 sets). S / N / L follow, one at a time, never overlapping.

**C s42 done** (2026-10-19 16:40 UTC, 12.15 GPU-h, 49 075 micro-steps, 0 non-finite, loss scale
65536 throughout, peak 20.94 GB, train loss 1.072, eval loss 1.032):

| | mmlu-redux | openbookqa | ai2-arc |
|---|---|---|---|
| receiver | 35.03 | 39.40 | 39.91 |
| C s42 (10 % fp16 retrain) | 38.78 | 46.60 | 49.04 |
| gain over receiver | +3.75 | +7.20 | +9.13 |
| A released (500k) gain | +7.83 | +13.20 | +14.61 |
| fraction of A's gain recovered | 48 % | 55 % | 62 % |

C2C-minus-T2T 2.28 (> 0, gate for trainability passes). The B-replacement gate ("C recovers at
least about half of A's gain") passes on all three sets, so S / N / L run at the 10 % recipe,
compared to C's two-seed mean. s43 running (ends ~06:15 UTC 10-20), then its eval, then A
include-response.

**Trainer is CPU-bound.** During training the GPU sits at 9–34 % utilisation (117 W) while one
Python thread is at 100 %: ~0.9 s per sample at batch 1 for a 0.6B+0.5B pair is 4–5× what the
card's compute predicts. Likely per-sample Python work in the C2C wrapper (cross-tokenizer
`last_aligned` mapping, per-layer projector loop). A py-spy profile of a 3-step probe runs
when the card is next free, before S; if the fix is cheap it halves the remaining ~75 GPU-h.
Note also the effective nice is 19 (run.sh and train.sh both add 10); harmless at load 1.3.

**C two seeds done** (2026-10-20): s43 38.69 / 47.00 / 49.65 (12.1 GPU-h, 0 non-finite, scale 65536).
C2C-minus-T2T mean **2.46 range [2.28, 2.65]** over seeds 42, 43 (paper 5.35 at 500k samples).
*Corrected 2026-12-04 (crosswalk, chunk H): this is the two-seed value (the s43 gap is 2.6459 from the raw summaries, first printed 2.64; `results.jsonl` L18 still stores 2.64). With C s44 (2026-11-28 to 11-30; a 3-set mean of 41.85 against the two-stage 42.53) the gap over seeds 42-44 is 1.42 [-0.67, 2.65].*
Gain over receiver, seed mean: mmlu-redux +3.70, openbookqa +7.40, ai2-arc +9.43.

**A include-response diagnostic** (plan-01 step 7, released fuser, `include_response=True`, 3 sets):
39.12 / 47.60 / 50.35 vs 42.86 / 52.60 / 54.52 as shipped — **−3.7 / −5.0 / −4.2**. Letting the
sharer also see the response hurts; the shipped `False` stays the config for every arm.

**Perf patch benchmark (decision input).** 3-step probe of the S recipe with `patch_perf.py`
applied: **234 s/step** (C before the patch: 225 s/step; S's square 529M projector is ~10 % larger).
The host syncs were not the bottleneck. 60 s py-spy record of the running S s42 at 200 Hz
(12 007 samples) and a 20 s `nvidia-smi dmon` trace:

| where the main thread is | share |
|---|---|
| forward (`train_step` → wrapper → receiver), of which `F.linear` self time 30.6 % | 67.5 % |
| backward (native, no Python frame) | 29.2 % |
| optimizer / logging / data | < 3 % |
| GPU SM utilisation (20 s mean) | 21.6 % |

~370 `F.linear` calls per sample taking ~0.7 ms of CPU each is 10–30× normal dispatch cost, with
the GPU idle 78 % of the time and the process at 21.8 of 23.5 GB. The pattern fits the caching
allocator thrashing near capacity (every failed block lookup frees cached segments with a
synchronous `cudaFree` and retries), with launch overhead at batch 1 underneath. Either way the
remedy is memory headroom, which also unlocks micro-batch > 1 (fewer launches per sample):

1. **CPU-offloaded AdamW for the projector** (−3.8 GB GPU): grads copied to host at each of the
   195 optimizer steps, Adam on the 24 cores from 188 GB RAM, params copied back. ~1 s per step.
2. **Gradient checkpointing on the receiver** (−several GB of activations, +~30 % GPU compute that
   is currently idle anyway). Needs a check that the wrapper's KV fusion survives `use_cache`
   handling under checkpointing.
3. Record `num_alloc_retries` from `torch.cuda.memory_stats()` in the `[fp16]` line to confirm.

**Probe result (2026-10-20 17:22 UTC, `perf_probes.sh`, 3-step S-recipe probes between S s42 and
s43).** The allocator hypothesis is dead and so is the memory lever:

| probe | s/step | peak GB | note |
|---|---|---|---|
| batch 1, cpu-adam | 232.5 | 18.29 | 4.2 GB freed, no speed change |
| batch 2, cpu-adam | OOM | 23.1 | second sample costs > 5 GB |
| batch 4, cpu-adam | OOM | 23.4 | |
| S s42 (reference) | 230–238 | 22.4–22.7 | `alloc_retries=0` at every logged step |

The extra ~5 GB per sample is the 2048 × 151 936 logits tensor in fp32 plus its gradient. A
micro-batch of 2–4 therefore needs a chunked lm_head/loss (and perhaps receiver gradient
checkpointing) before it fits; CPU Adam alone buys nothing. The trainer is CPU-launch-bound at
batch 1 and stays at ~12 GPU-h per 10 % seed unless that work is done. Decision pending.

**Incident (2026-10-20/21).** Perf patch v2 removed `true_loss_value` but the checkpoint save at
step 100 still read it: S s42 and s43 both died at their first save after 6.5 GPU-h each
(13 GPU-h lost; dirs kept as `*-crashed-nameerror-step100`, projector weights only). Fixed by
edit 5 plus a removed-name guard in `patch_perf.py` (77c89c8). Guards added so this class of loss
cannot repeat: `chain.sh` (2-step pre-flight with `save_steps=eval_steps=1`, abort on first failed
stage, hang guard, status file) and `scripts/remote/status.sh` (one-ssh health check, used by a
session cron with push notification). S relaunched 2026-10-21 02:39 UTC through `chain.sh`.

Probe plan: when S s43 would start, kill it before step 1, run 3-step probes (batch 1 with the
offload, then batch 2 / 4 with checkpointing), relaunch S s43 with the fastest stable setting.
Expected 2–4× on the remaining ~60 GPU-h (S s43, N ×2, L768 ×2, L32 ×2).

**L32-full learning curve (Andrew, 2026-10-24).** Receiver-mode evals of intermediate L32-full
checkpoints (adapter merged into Qwen3-0.6B, same harness as the L arms). Steps 500/1000/1500
are launched by `experiments/c2c/l32_curve.sh` on dl385 as the checkpoints appear; step 1929 is the
run's own final eval (the pre-registered test above).

| | samples | mmlu-redux | openbookqa | ai2-arc |
|---|---|---|---|---|
| receiver (own) | 0 | 35.03 | 39.40 | 39.91 |
| L32-full step 178 | 45.6k | 39.45 | 42.60 | 43.48 |
| L32 10 % (2 seeds, mean) | 49.2k | 39.78 | 47.40 | 49.05 |
| A rosetta (released fuser) | 500k | 42.86 | 52.60 | 54.52 |

Step 178 is at near-peak LR (warmup 58 steps, linear decay over 1929), the 10 % run's LR had
decayed to 0 at the same sample count; mmlu-redux already carries the 10 % run's gain (+4.4 vs
+4.8), openbookqa and ai2-arc about half of it. Not a matched comparison: an annealing effect, a
schedule effect or noise (arc seed spread 3.7 pts) cannot be separated from one checkpoint.

## E split by answer length (Andrew, 2026-10-25; `e_split.py`, CPU re-analysis, no card time)

Tier 1's finding (a latent channel read from the writer's prompt pass carries at most the writer's
next-token decision) predicts that whatever item-level transfer C2C shows should sit in items whose answer
the sharer would produce in one token. The phase-0 evals saved per-item predictions, so the fuser (A), the
prev-item-sharer fuser (E), the receiver and the sharer were joined per item (19,624 items over the four
sets) and split by whether the gold option's text is one token of the sharer's tokenizer ("single", 555
items) or more ("multi"), crossed with whether the sharer alone answered the item. A - E is the item-level
part of the gain, paired SE from the discordant pairs. Full table: `e_split.json`.

| pooled bucket | n | receiver | A | E | A - E (SE) | A - receiver (SE) |
|---|---|---|---|---|---|---|
| all | 19624 | 32.4 | 42.9 | 42.7 | +0.18 (0.12) | +10.55 (0.42) |
| single-token answer | 555 | 43.8 | 51.7 | 51.5 | +0.18 (0.65) | +7.93 (2.26) |
| multi-token answer | 19069 | 32.0 | 42.7 | 42.5 | +0.18 (0.12) | +10.63 (0.42) |
| single & sharer knows | 243 | 67.5 | 68.3 | 67.1 | +1.23 (1.09) | +0.82 (3.59) |
| multi & sharer knows | 7647 | 56.7 | 61.2 | 60.6 | **+0.58 (0.20)** | +4.46 (0.75) |
| single & sharer misses | 312 | 25.3 | 38.8 | 39.4 | -0.64 (0.79) | +13.46 (2.84) |
| multi & sharer misses | 11422 | 15.5 | 30.2 | 30.3 | -0.08 (0.15) | +14.76 (0.50) |

Reading. Item-level transfer is +0.18 pts overall (1.5 SE) and the only bucket where it clears 2 SE is
"multi-token answer and the sharer knows" (+0.58, 3 SE; ceval alone +0.71 (0.24)); the single-token bucket
shows nothing distinguishable at its size. So this split does **not** show the predicted pattern. The
reason is the proxy, not necessarily the claim: all four sets are multiple choice with the options in the
prompt, so the sharer's next-token decision in its prompt pass is the option *letter*, a single token
for every item, and "the fact is multi-token" is not the quantity the finding is about. The proper test
needs free-form answers (open-domain QA where gold answers are one word vs several, e.g. single-word vs
multi-word TriviaQA / NQ-open), with the fuser, E and the receiver generated on both buckets: eval-only,
about one or two hours of card time, and new eval configs. Recorded here as the next C2C experiment; not
run. What this table does add to the phase-0 note: the fuser's gain over the receiver is +13 to +15 pts
on items the sharer gets wrong and +4.5 on items it gets right, i.e. the gain is largest exactly where
the sharer has nothing item-specific to give.

## Free-form E split (note appendix A2, 2026-11-04; `e_split_freeform.py`)

Pre-registration: `specs/plan/plan-adw-c2c-freeform-esplit.md` (committed f1aabab before any number).
Closed-book TriviaQA `rc.nocontext` validation (17,944) and NQ-open validation (3,610), all items, four
arms on the released fuser: receiver alone, sharer alone, A (fuser, own sharer cache), E (fuser, previous
item's sharer prompt; the hook logged 17,943 + 3,609 replacements). Greedy, 32 new tokens, non-thinking
template, EM after SQuAD normalisation of the first output line against any alias. Buckets: the
character-shortest normalised alias is one sharer token ("single") or more. Harness: `closedbook.py` (a
subclass of the upstream evaluator, copied into the clone; upstream file untouched), `freeform_run.sh`.
Prompt: an answer-only instruction with three fixed few-shot chat turns. The 20-item smoke showed that a
zero-shot prompt, or exemplars inside the user turn, left most first lines as sentences. The prompt was
not pre-registered. No item was skipped. Full table, per dataset too: `e_split_freeform.json`.

Pooled over both datasets (n = 21,554; bold = |A − E| > 2 paired SE):

| bucket | n | receiver | sharer | A | E | A − E (SE) |
|---|---|---|---|---|---|---|
| all | 21554 | 5.7 | 11.8 | 6.88 | 6.86 | +0.02 (0.06) |
| single | 2541 | 7.6 | 15.0 | 10.59 | 10.35 | +0.24 (0.22) |
| multi | 19013 | 5.4 | 11.4 | 6.39 | 6.39 | −0.01 (0.06) |
| single & sharer only | 273 | 0.0 | 100.0 | 23.81 | 23.81 | +0.00 (1.04) |
| single & both | 108 | 100.0 | 100.0 | 75.00 | 70.37 | +4.63 (2.42) |
| single & receiver only | 86 | 100.0 | 0.0 | 46.51 | 47.67 | −1.16 (1.16) |
| single & neither | 2074 | 0.0 | 0.0 | 4.00 | 3.91 | +0.10 (0.18) |
| multi & sharer only | 1550 | 0.0 | 100.0 | 20.71 | 22.32 | **−1.61 (0.36)** |
| multi & both | 620 | 100.0 | 100.0 | 63.71 | 63.55 | +0.16 (0.54) |
| multi & receiver only | 414 | 100.0 | 0.0 | 37.44 | 36.23 | +1.21 (0.72) |
| multi & neither | 16429 | 0.0 | 0.0 | 2.09 | 1.98 | **+0.11 (0.05)** |
| sharer only (both sizes) | 1823 | 0.0 | 100.0 | 21.17 | 22.55 | **−1.37 (0.34)** |

Per dataset, A − E: TriviaQA single +0.32 (0.25), multi −0.02 (0.07); NQ-open single −0.28 (0.28), multi
+0.06 (0.08). Arm accuracies (`results.jsonl`): TriviaQA receiver 6.36, sharer 13.39, A 7.81, E 7.79;
NQ-open 2.38, 4.10, 2.24, 2.22 (binomial SE 0.18-0.33).

**Reading 2 (null) holds, as predicted.** A − E is unresolved in "single" (+0.24, 0.22), in "multi"
(−0.01, 0.06) and in "single & sharer only" (0.00, 1.04, n = 273). Single − multi = +0.25 (unpaired SE 0.23).
The single bucket (2,541) clears the 300-item power floor. The same holds per dataset. Where the
channel could carry the answer, the released fuser does not use the sharer's item content.

Caveats:
- The one resolved item-level cell has the wrong sign. On items only the sharer answers, the fuser does
  better with the **previous** item's sharer cache: multi & sharer only −1.61 (0.36), all sizes −1.37
  (0.34), TriviaQA-driven. This was not pre-registered. It is reported, not explained. Item-specific
  content from a sharer that knows the answer does not help, and may interfere.
- The fuser answers in a sentence more often than either model alone (first line over five words:
  A 35 % / E 35 % on TriviaQA, 58 % / 58 % on NQ-open; receiver 23 % / 22 %, sharer 10 % / 24 %).
  First-line EM therefore under-counts A and E alike. It does not bias A − E, but it lowers A's level
  against the receiver.
- The floor is low. A 0.5-0.6B pair knows few of these facts closed-book. Only 1,823 items are
  sharer-only, which is the headroom any channel could use.
- Sensitivity: 1,963 TriviaQA items (44 NQ) are "multi" by their character-shortest alias but have
  another alias of one sharer token. The bucket follows the pre-registered (literal) rule.
- Card time: 3.5 h wall-clock on the RTX 6000 (05:44-09:15 UTC 2026-11-04, four arms side by side;
  9.4 process-hours), against the plan's 1-2 h estimate. L32-full was held for that window and resumed
  from checkpoint-1230 at 09:19 UTC.

## L32-full result (note appendix A1, 2026-11-05)

LoRA r32 on the receiver at the paper's full data, one seed (`recipes/L_lora_r32_0.6_fp16_full.json`, 1929 updates,
preempted four times and resumed from checkpoints each time). It finished on 2026-11-05 at 13:24 UTC. Rows are
L78-L81 of `results.jsonl`; raw summaries are in `raw/L-receiver-*-r32full-s42`.

| | MMLU-Redux | OpenBookQA | ARC-C |
|---|---|---|---|
| receiver (own) | 35.03 | 39.40 | 39.91 |
| L32-full s42 | 42.51 | 47.40 | 51.91 |
| A rosetta (released fuser) | 42.86 | 52.60 | 54.52 |
| L32-full − A | −0.36 | −5.20 | −2.61 |
| share of A's gain over the receiver | 95 % | 61 % | 82 % |

*Corrected 2026-12-04 (crosswalk, chunk A, H): the MMLU-Redux cells were differences of rounded accuracies. From item counts (5,632 items: receiver 1,973, L32-full 2,394, A 2,414) L32-full − A is −20/5,632 = −0.36 (was −0.35) and the share is 421/441 = 95.5 %, printed 95 % (was 96 %). `results.jsonl` L81 still stores −0.35; it was not edited. The pass / fail does not change.*

Pre-registered test (2026-10-23): within 2 points of A on MMLU-Redux and ARC. It **passes on MMLU-Redux and misses
on ARC by 0.61**. Andrew's prediction (within 2 points) is therefore half right. The ARC gap is not resolvable
from one run each: the unpaired SE is about 2.1, so the gap is 1.3 SE. It points the same way as E / S / N on ARC.
Item-level sharer content accounts for at most 0.87 of it (A − E on ARC). The rest is either projector capacity
(478M vs 20.19M trainable) or a sharer contribution that is not item-specific; this design cannot tell the two
apart. OpenBookQA is reported only, and the LoRA is 5.2 below there (about 1.7 SE). Cross-recipe caveat as
pre-registered: A was trained by the authors in bf16 on their schedule.

## Third seeds of S and L32 (2026-11-06 / 11-07)

Both runs went through `preemptible.sh`, which now takes `--sharer` for the S eval. S s44 was paused at step 120
from 2026-11-06 00:52 to 16:31 UTC and finished at 22:16 UTC. L32 s44 finished on 2026-11-07 at 06:12 UTC. The
aggregate rows stay at their old lines: L47 (S) and L64 (L32), now three seeds each. The per-run rows are L82-L89.

| arm | seeds | MMLU-Redux | OpenBookQA | ARC-C | Δ vs C mean (MMLU / ARC) | within 2 pt |
|---|---|---|---|---|---|---|
| S | 42-44 | 39.87 [39.04, 40.70] | 45.93 [43.80, 47.20] | 49.16 [47.65, 51.48] | +1.14 / −0.28 | yes / yes |
| L32 | 42-44 | 39.84 [39.52, 40.04] | 47.80 [46.20, 48.60] | 49.60 [47.22, 50.87] | +1.11 / +0.16 | yes / yes |

Both still pass. S's ARC deficit was −1.44 at two seeds and is −0.28 at three, so the shared negative ARC sign of
E / S / N is now mostly E and N. S s44 alone is +2.04 on ARC against C, outside 2 points in the positive direction.
C itself still has two seeds. *Note 2026-12-04 (crosswalk, chunk F, I): superseded; C, N and L768 got their third seeds on 2026-11-28 to 11-30 (next section), so every 10 % arm now has seeds 42-44.*

## Third seeds of C, N and L768 (2026-11-28 to 11-30)

Raw summaries (`meta.json` and the evaluator's `*_summary.json`) for these runs were collected into `raw/` on
2026-11-30 (`C-rosetta-*-s44`, `L-receiver-*-r768-s44`, `N-rosetta-*-s43`, `N-rosetta-*-s44`). `results.jsonl` was
not regenerated: the three-seed numbers come from `equivalence.json` (`scripts/analysis/c2c_equivalence.py`).

Run through the host GPU queue after the freeze (`experiments/gpuq/c2c_seed.sh`; hours in
`experiments/gpu_hours.md`, post-freeze ledger). Every 10% arm now has seeds 42, 43, 44. Per-seed accuracy and the
non-inferiority analysis: `experiments/c2c/equivalence.json` (`scripts/analysis/c2c_equivalence.py`).

| arm | MMLU-Redux | OpenBookQA | ARC-C | vs C mean (MMLU / OBQA / ARC) |
|---|---|---|---|---|
| C | 38.78 / 38.69 / 38.85 | 46.60 / 47.00 / 40.80 | 49.04 / 49.83 / 45.91 | |
| S | 39.88 / 39.04 / 40.70 | 47.20 / 43.80 / 46.80 | 48.35 / 47.65 / 51.48 | +1.10 / +1.13 / +0.90 |
| N | 39.42 / 38.85 / 40.07 | 46.00 / 46.40 / 46.00 | 47.57 / 48.70 / 49.30 | +0.68 / +1.33 / +0.26 |
| L768 | 36.79 / 39.67 / 35.90 | 51.60 / 51.60 / 48.40 | 48.87 / 51.22 / 47.57 | -1.32 / +5.73 / +0.96 |
| L32 | 40.04 / 39.52 / 39.97 | 48.60 / 46.20 / 48.60 | 50.87 / 47.22 / 50.70 | +1.07 / +3.00 / +1.33 |

Every seed mean is still within 2 points of C on MMLU-Redux and ARC. C's gain over the receiver is +3.74 / +5.40 /
+8.35 (was +3.70 / +7.40 / +9.53 at two seeds: seed 44 is low on OpenBookQA and ARC). L768 is not shown non-inferior
on MMLU-Redux with checkpoints fixed (-1.32, 90% interval [-2.15, -0.47]). An earlier N s44 attempt
(`20261129012752-7982`) crashed in its evals (wrong card, out of memory) and was rerun.

