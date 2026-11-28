# Most of Cache-to-Cache's gain is fine-tuning: capacity controls for KV-cache fusion, and what a single latent pass carries

**Andrew Keener** (ORCID pending)

Draft, 2026-10-29; continued 2026-10-31 in `writeup/01-c2c-note.md` from `docs/c2c-note/draft.md` (that file is
the earlier copy; this one supersedes it). Changes on 2026-10-31: Section 4.1 (the decomposition table), Appendix A
reduced to the two TODO rows, "to our knowledge" on every novelty claim; every 2026-10-29 number re-checked against
`experiments/c2c/results.jsonl` (unchanged since 2026-10-25). Every number carries an HTML comment naming its source file and section or row
(`results.jsonl Lnn` = line nn of `experiments/c2c/results.jsonl`; "c2c README" = `experiments/c2c/README.md`;
"tier1 README" = `experiments/tier1/README.md`). Values marked "derived" were computed from cited source values
for this draft and are not in any source file as written. Changes on 2026-11-04: the Section 4 arXiv re-check
found an independent eval-time mismatched-cache audit of C2C (arXiv 2608.04893), so the novelty sentences in the
abstract, Section 4 and Section 8 now claim only the train-time shuffle, the LoRA baselines and the self-two-stage
channel; the bibliography is filled from the arXiv abstract pages (`ai_docs/c2c-followups-2026-11.md`). Changes on 2026-11-09:
referee review applied (accepted in the findings doc, copied here; numbers, overclaims, the -1.61 reading, the prompt
disclosure, the A1 abstract line, the single-pass logic in Section 6).

**Before posting (2026-11-04; edited in the findings doc, copied here 2026-11-05):**

- [x] Title decision waited on L32-full (Appendix A1). Rule: within 2 points of the released fuser on MMLU-Redux and
  ARC, the title stands; short by more, retitle to "At a 10% budget, Cache-to-Cache's gain is fine-tuning". Result:
  −0.35 / −2.61, a 0.61 miss on ARC that one run cannot resolve. **Decision (Andrew 2026-11-05): the title stands**;
  the full-data ARC row is reported as a partial defence of the projector.
- [x] Third seeds of S and L32 (landed 2026-11-06 / 11-07; S s44 40.70 / 46.80 / 51.48, L32 s44 39.97 / 48.60 / 50.70).
  Section 4 table, 4.1 shares and the Seeds limitation updated 2026-11-08; both still pass.
- [x] Check every number quoted from Cheng, Das and Ramnath (arXiv 2608.04893) against the PDF, not the HTML summary.
  Done 2026-11-08 against v2: all numbers match; two readings tightened (zero-arm contrast; C2C cell is detection-level, not the ±2.8 TOST).
- [ ] Re-run the prior-work search just before posting (last run 2026-11-04; the self-two-stage novelty claim has the thinnest support).
- [ ] Scrub host paths and hostnames from the repo and READMEs before the public tag.

## Abstract

Cache-to-Cache (C2C) fuses a sharer model's KV cache into a receiver through a learned projector and reports gains
over both models and over a text channel. We reproduce C2C's Qwen3-0.6B receiver / Qwen2.5-0.5B-Instruct sharer
result (released fuser within 0.32 points of the paper on four benchmarks) and run capacity controls on the same
harness at a 10% training budget. Self-fusion, a projector trained on mismatched sharer caches, an evaluation-time
shuffled sharer and a rank-32 LoRA on the receiver alone (1.9% of the pair's parameters; the projector is 44%) all
land within 2 points of the fuser on the two decision benchmarks (MMLU-Redux resolves that margin; ARC-Challenge, with about 2 points of unpaired SE between two runs, only weakly). Item-level transfer at test time is +0.18 points (paired SE 0.12) of a +10.55 point gain, pooled over 19,624 items; the largest decision-set estimate is +0.87 (0.44), on ARC. At the paper's full data, the same rank-32 LoRA recovers 96%
of the released fuser's MMLU-Redux gain and 82% of its ARC gain (one seed), passing the pre-registered 2-point test on MMLU-Redux and missing it on ARC by 0.61, a gap one run cannot resolve. An independent eval-time mismatched-cache audit of the
released 7B/8B C2C projector (Cheng, Das and Ramnath, arXiv 2608.04893, 2026-08) reaches the same null; to our
knowledge no published evaluation of C2C includes a train-time shuffled sharer or a LoRA baseline on the receiver
(last checked 2026-11-04 against arXiv 2510.03215 v2 and a web and arXiv search for follow-ups). A controlled synthetic task shows a separate limit: one latent pass
from an autoregressive writer carries only the writer's next-token decision, and writer token steps are what let
multi-token values cross. That limit does not explain the C2C null: a free-form split finds no item-level transfer even on single-token answers.
<!-- abstract body: 150 words by wc -w on 2026-10-29; about 180 after the 2026-10-31 novelty sentence -->

## 1 Introduction

C2C [Fu et al., arXiv 2510.03215] connects two frozen language models by projecting the sharer's per-layer KV cache
into the receiver's cache and training only the projector and a per-layer gate. On the pair Qwen3-0.6B (receiver) and
Qwen2.5-0.5B-Instruct (sharer) its Table 4 reports the fused receiver at 42.92 / 52.60 / 54.52 / 41.77 on
MMLU-Redux / OpenBookQA / ARC-Challenge / C-Eval, against 35.53 / 39.20 / 41.04 / 32.04 for the receiver alone and
38.42 / 45.60 / 42.09 / 40.21 for the sharer alone.
<!-- research/2026-10-17-c2c-repository.md "The number to reproduce (paper Table 4 ...)"; research/2026-10-18-c2c-capacity-confound.md "The arithmetic" -->

The same table contains a problem for the communication reading. On ARC-Challenge the sharer is 1.05 points ahead of
the receiver, and the fused receiver beats the sharer by 12.43 points. Across the four benchmarks the gain over the
receiver orders ARC > OpenBookQA > C-Eval > MMLU-Redux, which is not the order of the sharer's headroom.
<!-- research/2026-10-18-c2c-capacity-confound.md "The arithmetic": headroom 2.89 / 6.40 / 1.05 / 8.17; C2C - sharer 4.50 / 7.00 / 12.43 / 1.56; c2c README "Pre-registered expectation" caveat paragraph for the paper's gain order -->
Two models of one family can ensemble past either one, but not by ten times the gap between them. The released
projector has about 478M trainable parameters, 44% of the 1.09B frozen pair (596M receiver + 494M sharer).
<!-- c2c README "Reading of the Phase 0 result", "Parameter-fraction framing"; research/2026-10-18 "The arithmetic" (28 projectors of ~17.07M) -->
A module that size, trained on OpenHermes in the receiver's chat format, could raise the receiver's scores without
any information arriving from the sharer.

We test this directly. We reproduce the released fuser's numbers, retrain the fuser at 10% of the paper's data in
fp16, and run five controls on the same harness, each removing one ingredient that communication would need:
item-matched sharer content at test time (E) and at training time (N), the second model (S, self-fusion), the
projector and the sharer together (L768 and L32, a LoRA on the receiver alone at matched and at 4% of the
projector's parameter count), and the sharer in the text channel (T, self-two-stage). Every control lands within
2 points of the matched fuser on the decision benchmarks (Section 4). An answer-length split of the E control and a
KV-cache handoff on a synthetic task bound what item-level transfer remains (Section 5).

The second contribution measures what a single latent pass can carry. On a synthetic
key-arithmetic task where one model knows key values and another does arithmetic, a linear probe on the writer's
prompt-pass states recovers the value's first digit (the writer's next token) at 0.90 and the second digit near chance (0.11-0.14; chance 0.10);
a trained bridge on that pass scores 0.003 on two-digit values, and the same bridge reading states after one writer
token step scores 0.526 over five seeds (Section 6). A latent pass carries the writer's next decision.

## 2 Setup

**Models and harness.** Receiver `Qwen/Qwen3-0.6B`, sharer `Qwen/Qwen2.5-0.5B-Instruct`, the official C2C code
(`thu-nics/C2C`, commit `bdb932aa`), its evaluator and its shipped evaluation config (`generate`, greedy,
`include_response=False`). <!-- results.jsonl L1 c2c_commit; plan-01 step 5 -->
The released fuser is `nics-efc/C2C_Fuser`, folder `qwen3_0.6b+qwen2.5_0.5b`. <!-- plan-01 Task Description -->

**Hardware and precision.** One RTX 6000 (Turing, 24 GB, no bf16). C2C hardcodes bf16; our patch loads the frozen
models in fp16, keeps the projector (or LoRA) in fp32, casts at the fuse point and adds a GradScaler. Every training
arm ran with 0 non-finite steps and loss scale 65536 throughout. <!-- c2c README file table (fp16.patch), "S, self-fusion", "L768", "L32", "N, one seed", "C s42 done" -->
Memory forced per-device batch 1 with gradient accumulation 256 (effective batch 256, as the paper).
<!-- c2c README "Phase C status (2026-10-19)" -->

**Training budget.** All trained arms use the "10%" recipe: 50k OpenHermes-2.5 samples, one epoch, 49,075
micro-steps, 192 optimizer updates, seeds 42 and 43 unless stated. <!-- c2c README "L768, two seeds" (49 075 samples, 192 updates), "Phase 0 conclusion" Scope -->
<!-- 192 confirmed 2026-11-04: the C s42 train.log progress bar ends at 192/192; "195" in the c2c README and the controls plan was the pre-run estimate -->
The paper's full recipe (500k samples, ~1929 steps) was not retrained (decision 2026-10-19); the released fuser is
the full-data reference. <!-- plan-01 "Phase B — full reproduction — DROPPED"; c2c README "Decision 2026-10-19" -->
A 10% fuser costs about 12 GPU-hours per seed on this card. <!-- c2c README "C s42 done" 12.15 GPU-h; "C two seeds done" 12.1 GPU-h -->

**Benchmarks and resolution.** Single-run binomial standard errors from the item counts:

| benchmark | items | SE of one accuracy (pp) | role |
|---|---|---|---|
| MMLU-Redux | 5632 | 0.64-0.66 (derived) | decision |
| ARC-Challenge | 1150 | 1.44-1.47 | decision |
| OpenBookQA | 500 | 2.19-2.24 | reported |
| C-Eval | 12342 | 0.41-0.44 | reported where run |

<!-- n: results.jsonl rows (n_items 1150 / 500 / 12342; mmlu-redux n_items is null in results.jsonl, 5632 from experiments/c2c/e_split.json datasets.mmlu-redux.all.n). SE: results.jsonl se_pp (ai2-arc L19/L23 1.44-1.47; openbookqa L22 2.19, L60 2.24; ceval L20 0.41, L25 0.44). MMLU-Redux SE derived: sqrt(p(1-p)/5632) at p = 0.3503 and 0.4286 -->
<!-- 2026-11-04: the binomial SE is quoted (the project rule is binomial SE per benchmark); the "~0.9" in the c2c README and the capacity-confound note was an estimate before n was known -->

Decision rule, pre-registered 2026-10-18 before any control ran: a control "matches" the fuser if its seed mean is
within 2 points of the matched fuser's on MMLU-Redux and ARC-Challenge. OpenBookQA and C-Eval are reported, not used.
C-Eval was dropped from the trained arms for cost. <!-- plan-adw-phase0-capacity-controls "Objective"; c2c README "Phase 0 capacity controls" decision rule; "ceval two_stage was stopped" -->
All deltas are against our own receiver and fuser runs, never against the paper's numbers (rule fixed before the
first fused result). <!-- c2c README "Pre-registered expectation" rule 1 -->

## 3 Reproduction

The released fuser, evaluated on our harness in fp16, matches Table 4 within 0.32 points on all four benchmarks.

| mode | MMLU-Redux | OpenBookQA | ARC-C | C-Eval |
|---|---|---|---|---|
| receiver (ours / paper) | 35.03 / 35.53 | 39.40 / 39.20 | 39.91 / 41.04 | 30.14 / 32.04 |
| sharer (ours / paper) | 38.87 / 38.42 | 46.00 / 45.60 | 42.00 / 42.09 | 40.41 / 40.21 |
| two-stage text channel, sharer → receiver (ours / paper) | 41.30 / 41.03 | 38.80 / 44.00 | 47.48 / 49.48 | not run / 35.88 |
| C2C, released fuser (ours / paper) | 42.86 / 42.92 | 52.60 / 52.60 | 54.52 / 54.52 | 41.45 / 41.77 |
| C2C gain over receiver (ours) | +7.83 | +13.20 | +14.61 | +11.31 |

<!-- ours: results.jsonl L21,L22,L19,L20 (receiver); L32,L33,L30,L31 (sharer); L35,L36,L34 (two_stage); L26,L28,L23,L25 (rosetta); gain: L37 gain_vs_receiver. paper: table4 field of the same rows; T2T C-Eval 35.88 from research/2026-10-17-c2c-repository.md Table 4 -->

C2C minus the text channel, averaged over the three benchmarks with both, is 7.47 in our run against 5.18 in the paper (derived; the paper's 5.35 averages four benchmarks, including C-Eval); most of the difference (1.73 of 2.29, derived) comes from our two-stage OpenBookQA (38.80, 5.2 points and about 2.4 SE under the paper's 44.00; OpenBookQA has 500 items and is not a decision set). C-Eval two-stage was stopped for cost. The receiver rows differ from the paper more than the fuser rows do (C-Eval 30.14 vs 32.04, ARC 39.91 vs 41.04); we did not trace why, and all deltas here are within our own runs. <!-- results.jsonl L37 gap 7.47, table4_gap 5.35; plan-01 Progress "Step 9 done"; c2c README "ceval two_stage was stopped" -->
Letting the sharer also see the response (`include_response=True`) lowers the fuser by 3.7 / 5.0 / 4.2 points
(MMLU-Redux / OpenBookQA / ARC), so the shipped setting is kept for every arm. <!-- c2c README "A include-response diagnostic"; results.jsonl L27,L29,L24 -->

**Pre-registered ordering check.** Before any fused result we wrote that knowledge transfer predicts gains ordered
like the sharer's headroom (C-Eval > OpenBookQA > MMLU-Redux > ARC in our run). The observed order is
ARC > OpenBookQA > C-Eval > MMLU-Redux, the paper's order and not the headroom order: ARC, where our sharer leads by
2.09, gains 14.61. <!-- c2c README "Pre-registered expectation" rule 3 and "Approach A result" Prediction check; results.jsonl L37 headroom_order, gain_order, largest_gain_matches_largest_headroom false -->

**Our 10% fuser (C).** Retrained in fp16 on 10% of the data, two seeds: 38.74 [38.69, 38.78] / 46.80 [46.60, 47.00]
/ 49.44 [49.04, 49.83] (derived mean) on MMLU-Redux / OpenBookQA / ARC, gain over the receiver +3.70 / +7.40 /
+9.53 (derived), C2C minus text channel 2.46 [2.28, 2.64] (paper 5.18 over the same three benchmarks at full data, derived).
<!-- results.jsonl L12,L13 (mmlu 38.78, 38.69), L14,L15 (obqa 46.6, 47.0), L10,L11 (arc 49.04, 49.83); L18 gap_mean 2.46 [2.28, 2.64]; c2c README "C two seeds done" gain mmlu +3.70, obqa +7.40 -->
<!-- 2026-11-04: C s43 ARC-C = 49.83 (raw summary accuracy 0.49826, results.jsonl L11). The 49.65 in the c2c README and 49.66 in the capacity-confound note are transcription errors (erratum added to the c2c README); every number here follows the JSONL -->
Seed 42 of C recovers 48-62% of the released fuser's gain, above the pre-registered threshold (about half) for running the controls at 10%
rather than a larger recipe. <!-- c2c README "C s42 done" table (48 % / 55 % / 62 %, seed 42); "Decision 2026-10-19" -->

## 4 Capacity controls

Each control removes one ingredient and is compared with the matched reference: E with the released fuser, T with
the sharer-to-receiver text channel, all trained arms with C. Accuracy is the seed mean [min, max] where there are
two or more seeds.

| arm | removes | trainable | seeds | MMLU-Redux | OpenBookQA | ARC-C | Δ vs ref. (MMLU / OBQA / ARC) |
|---|---|---|---|---|---|---|---|
| receiver alone | — | 0 | — | 35.03 | 39.40 | 39.91 | |
| A: released fuser (full data) | — | 478M | released | 42.86 | 52.60 | 54.52 | ref. for E |
| A two-stage (sharer writes text) | — | 0 | — | 41.30 | 38.80 | 47.48 | ref. for T |
| C: own fuser, 10% | — | 478M | 2 | 38.74 [38.69, 38.78] | 46.80 [46.60, 47.00] | 49.44 [49.04, 49.83] | ref. for S, N, L |
| **E**: released fuser, sharer reads the previous item | item content at test | 478M | 1 run | 42.93 | 52.40 | 53.65 | +0.07 / −0.20 / −0.87 |
| **T**: receiver writes its own text | the sharer in the text channel | 0 | 1 run | 42.22 | 38.20 | 47.57 | +0.92 / −0.60 / +0.09 |
| **S**: self-fusion (sharer = second Qwen3-0.6B) | the second model | 529M | 3 | 39.87 [39.04, 40.70] | 45.93 [43.80, 47.20] | 49.16 [47.65, 51.48] | +1.14 / −0.87 / −0.28 |
| **N**: sharer reads the previous item during training | item-matched caches in training | 477.8M | 1 | 39.42 | 46.00 | 47.57 | +0.69 / −0.8 / −1.87 |
| **L768**: LoRA r768 on the receiver | sharer and projector | 484.4M | 2 | 38.23 [36.79, 39.67] | 51.60 [51.60, 51.60] | 50.05 [48.87, 51.22] | −0.5 / +4.8 / +0.61 |
| **L32**: LoRA r32 on the receiver | sharer, projector, 96% of its parameters | 20.19M (1.9% of 2N) | 3 | 39.84 [39.52, 40.04] | 47.80 [46.20, 48.60] | 49.60 [47.22, 50.87] | +1.11 / +1.0 / +0.16 |

<!-- receiver: results.jsonl L21,L22,L19. A: L26,L28,L23. A two-stage: L35,L36,L34. C: L10-L15 (arc mean derived, see Section 3 TODO). E: L9 acc and delta_vs_A_rosetta. T: L4 acc and delta_vs_A_two_stage. S: L47 acc_mean/min/max and delta_vs_C_mean. N: L69 acc and delta_vs_C. L768: L65. L32: L64. Trainable: c2c README "Parameter-fraction framing" (478M), "S, self-fusion" (529M), "N, one seed" (477.8M), "L768, two seeds" (484.4M), "L32, two seeds" (20.19M, 1.9 % of 2N) -->

<!-- 2026-11-04: the control-agg rows of results.jsonl are used; the README's S -1.35 / L768 +0.70 on ARC follow from the erroneous 49.65 (Section 3 comment) -->

**Every control passes the pre-registered test.** On MMLU-Redux and ARC every seed mean is within 2 points of its
reference. Two single seeds fall outside 2 points, one each way: L32 s43 on ARC (−2.22) and S s44 on ARC (+2.04). <!-- results.jsonl L63 within_2pt_of_C ai2-arc false, delta_vs_C -2.22; L85 (S s44) ai2-arc false, +2.04; L47, L64 (three-seed aggregates since 2026-11-08), L65, L69 within_2pt_of_C true -->
Under the pre-registered table every arm matched the capacity column, not the communication column
(plan-adw-phase0-capacity-controls "Objective" table). In order:

- **E** (eval-time shuffle). With the sharer's prefill replaced by the previous item's prompt, the released fuser keeps
  its whole gain: the drop from the unshuffled fuser is −0.07 / +0.20 / +0.87 / +0.23 on MMLU-Redux / OpenBookQA / ARC
  / C-Eval, 0-6% of the gain, at most 2.0 paired SE (MMLU-Redux SE 0.22, OpenBookQA 0.72, ARC 0.44, C-Eval 0.15). On C-Eval the shuffled fuser (41.22) is above the sharer
  itself (40.41). <!-- results.jsonl L9 drop_vs_unshuffled, drop_fraction_of_gain; L6 (ceval 41.22), L31 (sharer ceval 40.41); c2c README "E, eval-time shuffle" -->
  The hook was verified live: a logit probe shows the hooked input equals an explicit other-item input (max logit
  difference 0.0000) and changes the fused logits (max |Δlogit| 0.63). <!-- c2c README "Plumbing check (2026-10-18 ...)" -->
  Caveat: the previous item is from the same benchmark and format, so E removes item content, not a domain or format
  prior. <!-- c2c README "Reading of the Phase 0 result" "What E shows, exactly" -->
- **S** (self-fusion). A second frozen Qwen3-0.6B as sharer, square 529M projector, same data and schedule:
  +1.14 / −0.28 against C on MMLU-Redux / ARC over three seeds. This is a three-seed replication, at our budget, of the paper's own
  "Identical" row (Table 5 in v1, Table 6 in v2: 50.60 / 52.52 / 42.17 / 40.34 on OpenBookQA / ARC / MMLU-Redux /
  C-Eval, against C2C 52.60 / 54.52 / 42.92 / 41.77), which already recovers 85-90% of C2C's gain over the receiver.
  <!-- results.jsonl L47; c2c README "S, self-fusion" and "The paper already contains the self-fusion control"; research/2026-10-18 "Update 2026-10-24 — paper v2 re-check" -->
  S's OpenBookQA seeds differ by 3.4 points (43.8 vs 47.2), the 500-item set's SE showing up in practice.
  <!-- c2c README "Seed spread as a lesson"; results.jsonl L43, L44 -->
- **N** (train-time shuffle). The projector never sees a sharer cache that matches its prompt during training
  (hook counter 51,058 of 51,059 calls replaced: the 49,075 training micro-steps plus 1,984 calls, which divide evenly over the run's 4 validation passes) and is evaluated with the matched sharer: +0.69 / −1.87.
  <!-- c2c README "N, one seed"; results.jsonl L69 -->
- **L768** (parameter-matched LoRA, no sharer, no projector). Matched parameters (484.4M vs 478M), data and updates, 61%
  of C's GPU-hours (7.42 vs ~12.2 per seed): −0.5 / +0.61, and 4.8 points (about 2 SE) above C on OpenBookQA on both
  seeds. Its MMLU-Redux seeds differ by 2.9 points. <!-- c2c README "L768, two seeds"; results.jsonl L65 -->
- **L32** (a 20.19M LoRA, 1.9% of 2N, 4% of the projector). +1.11 / +0.16 over three seeds at ~60% of C's GPU-hours
  (7.67 / 6.92 per seed for s42 / s43). The pre-registered prediction "L32 between the receiver and C" failed: a small LoRA recovers the whole 10%
  gain. ARC's seed spread (3.7 points) is among the widest of any arm, so MMLU-Redux (seeds 0.5 apart) carries this row.
  <!-- c2c README "L32, two seeds" and "Phase 0 reading so far"; results.jsonl L64; capacity-confound note "Update 2026-10-24 — phase 0 controls complete" ("4 % of the projector's parameters") -->
- **T** (self-two-stage). Qwen3-0.6B writing its own background text matches the sharer writing it: +0.92 / −0.60 /
  +0.09. The text channel's gain over the receiver (+7.19 / +7.66 on MMLU-Redux / ARC) needs no second model either.
  Both text variants sit below the fused model, by about 1 point on MMLU-Redux and about 6 on ARC, with no
  item-specific sharer content in the fused model's gain. <!-- results.jsonl L4 delta_vs_A_two_stage, gain_vs_receiver; c2c README "T, self two-stage" -->

**The paper's own training curve agrees.** C2C v2 (A.4.5) reports MMLU-Redux 35.53 at step 0, 44.30 at step 300 and
42.92 at step 1929 for this pair: the gain peaks within the first few hundred updates, as a fine-tuning effect would.
<!-- c2c README "Paper re-check (arXiv 2510.03215 v2 ...)"; research/2026-10-18 "Update 2026-10-24 — paper v2 re-check" -->
C2C v2 still contains no shuffled, mismatched or noise sharer and no LoRA or parameter-matched receiver baseline; its
only receiver-training baseline is "Single", a full fine-tune of the receiver (596M) at 45.80 / 47.65 / 36.81 / 35.81
(OpenBookQA / ARC / MMLU-Redux / C-Eval). Single sits below Identical and, across the two papers' runs (context only, not a within-run delta), below our L32 at 39.84 / 49.60 on MMLU-Redux / ARC. So the finding is not that any fine-tuning reproduces the gain, but that training a small adapter on the frozen receiver does. We did not run Single's recipe, and this design does not explain the difference. <!-- c2c README "Paper re-check"; "The paper already contains the self-fusion control" table -->
Independently of this work, Cheng, Das and Ramnath [arXiv 2608.04893] audited the released C2C projector for
Qwen2.5-7B-Instruct → Qwen3-8B by permuting the sharer caches within a batch at evaluation time ("deranged"), on
their own 500-item battery with three seeds: fused minus deranged is +2.0 / +0.6 / −1.8 points, sign-mixed, which
they read as no detected example-specific transfer; zeroing the cache costs about 17 points, though the cache arms
sit at the level of their answer-irrelevant controls, so that contrast separates a well-formed cache from a
degenerate one rather than showing content transfer. The null replicates on a prose surface (−0.2 / −0.2 / +2.6). That is the E control on a larger pair. Their audit has no train-time
shuffle, no self-fusion and no LoRA or parameter-matched receiver baseline.
<!-- arXiv 2608.04893 Section 5.1 / Figure 3 (correct of 500 by seed: true 114/114/117, deranged 104/111/126, zero 29/26/35; "about 17 points" derived from these counts), Appendix C.4, D.1; read 2026-11-04 via the arXiv HTML, recorded in ai_docs/c2c-followups-2026-11.md section 2; checked against the v2 PDF 2026-11-08 (Section 5.1 p. 8, Appendix C.4 Table 7 p. 17-18) -->
<!-- 2026-11-04 arXiv re-check (replaces the TODO): 2510.03215 is still v2 (2026-03-02), no v3. Searched WebSearch x3, the arXiv listing for "Cache-to-Cache" (39 of 131 hits read, the rest generic cache papers) and the handoff papers in research/2026-10-29-soft-token-calibration-novelty.md. Found: 2608.04893 (above) runs an eval-time mismatched-cache control on C2C; 2607.26773 (Zhang and Emu) runs an other-example-message control on a LatentMAS-style relay only, C2C in related work only; Latent Cache Flow 2605.22863, KV Cache Translation 2607.28979, CacheBridge 2609.00891 and KVComm 2510.03346 have no mismatched-sharer control and no receiver-training baseline; eigendash/kv-cache-fusion (GitHub, toy from-scratch models, not a paper) has a mismatched-cache control and no fine-tuning baseline. No paper found with a train-time shuffle, a LoRA or parameter-matched receiver baseline, or a self-fusion replication. The "close paper in 2026-10" in plan-adw-phase3-tier3-vision.md is about closed-loop feedback into a frozen vision encoder (tier 3), not C2C. Details and URLs: ai_docs/c2c-followups-2026-11.md -->


**Non-inferiority test.** We test each control against C for non-inferiority at the pre-registered 2-point margin
(54% of C's gain on MMLU-Redux, 21% on ARC), with a paired bootstrap over items and one-sided alpha 0.05. With the
trained checkpoints held fixed, every control is non-inferior on MMLU-Redux (lower 90% bounds of control minus C from
-1.40 to +0.61), and self-fusion (S) and both LoRAs are on ARC (-1.33 to -1.22). The train-time shuffle (N), with one seed, is
not shown non-inferior on ARC (-1.87, 90% interval [-3.35, -0.43]). Adding seed-to-seed variation (seed SD pooled over
the five arms: 0.97 points on MMLU-Redux, 1.82 on ARC, 6 degrees of freedom), self-fusion (S), the rank-32 LoRA (L32) and the
train-time shuffle (N) (one seed, so resting on the pooled SD) stay non-inferior on MMLU-Redux, and no control is shown
non-inferior on ARC, where 2 points is inside the seed noise of a single run. "Not shown" is inconclusive: no interval
lies wholly below -2. Further seeds are queued; about nine per arm would be needed to settle ARC at this margin.
<!-- research/2026-11-28-c2c-equivalence.md; experiments/c2c/equivalence.json; scripts/analysis/c2c_equivalence.py -->

**Reading.** Each control removed one thing and the score did not drop beyond the noise (on MMLU-Redux, S, N and L32 sit above every C seed): item content (E, N), the
second model (S), the projector (L768), and 96% of the trainable parameters (L32). At this scale and budget the C2C
gain is fine-tuning of the receiver on the training mix. The three controls that change what the sharer contributes
(E, S, N) all land below their reference on ARC (−0.87, −0.28, −1.87; S was −1.44 at two seeds and moved toward 0 with
the third); none clears 2 SE alone, and together they suggest a matched sharer may add on the order of 1 point on ARC, which is why ARC is reported as consistent with matching and not as established. Only E gives a usable test-time estimate: +0.87 (paired SE 0.44) on ARC and +0.18 (0.12) pooled, of a gain of 7.83-14.61 points. S and N are at the 10% budget with wider margins, and N is one seed. MMLU-Redux shows no such pattern. <!-- c2c README "Phase 0 conclusion" ai2-arc pattern paragraph; S from results.jsonl L47 (three seeds, 2026-11-08) -->

### 4.1 The decomposition at a glance

Where C2C's gain over the receiver comes from, on the two decision benchmarks (MMLU-Redux / ARC-C). Rows (a)-(b) use
the released fuser at full data; rows (c)-(g) use our 10% recipe, where the reference gain is C's. A share above 100%
means the control recovers more than C's gain; with two or three seeds and ARC seed spreads up to 3.8 points, ARC shares within about ±20% of 100% are not distinguishable from 100%; S and L32 at 130-131% on MMLU-Redux are above that band, because those arms beat C there.

| component | how it is isolated | MMLU-Redux | ARC-C | share of the reference gain (MMLU / ARC) |
|---|---|---|---|---|
| (a) C2C gain over the receiver, released fuser, our harness | A − receiver | +7.83 | +14.61 | 100% (reference for (b)) |
| (b) item-level sharer content at test time | A − E (one greedy run each) | −0.07 | +0.87 | −1% / 6% |
| (b′) same, pooled over 19,624 items of all four sets, paired SE | A − E, E split | +0.18 (0.12) pooled | | 2% of +10.55 (derived) |
| (c) C2C gain at 10% data, own fuser C (2 seeds) | C − receiver | +3.70 | +9.53 (derived) | 100% (reference for (d)-(g)) |
| (d) second model replaced by a copy of the receiver | S − receiver (3 seeds) | +4.84 | +9.25 | 131% / 97% (derived) |
| (e) item-matched sharer caches removed from training | N − receiver (1 seed) | +4.39 | +7.66 | 119% / 80% (derived) |
| (f) sharer and projector removed, parameter-matched LoRA r768 on the receiver | L768 − receiver (2 seeds) | +3.20 | +10.14 | 86% / 106% (derived) |
| (g) sharer and projector removed, LoRA r32 (4% of the projector) | L32 − receiver (3 seeds) | +4.81 | +9.69 | 130% / 102% (derived) |
| (h) sharer removed from the text channel | T − A two-stage (receiver writes its own text) | +0.92 | +0.09 | — |
| (i) sharer and projector removed at full data, LoRA r32 (1 seed) | L32-full − receiver vs (a) | +7.48 | +12.00 | 96% / 82% (derived) |

<!-- (a) results.jsonl L37 gain_vs_receiver. (b) L9 delta_vs_A_rosetta (sign flipped) and drop_fraction_of_gain (ai2-arc 0.06; mmlu-redux negative). (b′) c2c README "E split by answer length" pooled row; e_split.json; 0.18 / 10.55 derived. (c) c2c README "C two seeds done" (mmlu +3.70); ARC derived from L10-L11 mean 49.435 − receiver 39.91 (README's +9.43 uses s43 = 49.65). (d) L47 gain_vs_receiver_mean. (e) L69 gain_vs_receiver. (f) L65. (g) L64. Shares derived as row / (c). (h) L4 delta_vs_A_two_stage. -->

Read as a decomposition: of the full-data gain, the item-specific part (b, b′) is 0-6%; the rest (E − receiver:
+7.90 / +13.74, derived from L9 and L21 / L19) survives a sharer that reads the wrong item. At the 10% budget every
ablation of the sharer's content (d, e) or of the sharer itself (f, g) recovers 80-131% of the gain, so the
remaining part is attributed to training the receiver's path on the OpenHermes mix, not to the sharer. At full data (row i) a rank-32 LoRA trained on the paper's 500k samples recovers 96% of the released fuser's
MMLU-Redux gain (42.51 vs 42.86, −0.35) and 82% of its ARC gain (51.91 vs 54.52, −2.61). The pre-registered test
(within 2 points on both) passes on MMLU-Redux and misses on ARC by 0.61. The rule written beforehand called for a retitle on a miss; the title was kept by author decision (2026-11-05), and this ARC row is reported as a partial defence of the projector. The ARC gap is 1.3 unpaired SE of one run
each (about 2.1 points) and is not resolvable, but it points the same way as the E, S and N controls. About 0.87 of it (paired SE 0.44; row b) is item-level sharer content; the rest is projector capacity (478M vs 20M trainable) or a
non-item-specific sharer contribution, which this design does not separate. On OpenBookQA, reported only, the LoRA
is 5.2 points below (47.40 vs 52.60, about 1.7 SE).
<!-- results.jsonl rows L78-L81 (approach L, tag r32full-s42, 2026-11-05; control row delta_vs_A_rosetta -0.35 / -5.2 / -2.61); receiver L19, L21, L22; A L23, L26, L28. Shares derived: 7.48 / 7.83, 12.00 / 14.61. SE: se_pp 1.47 per ARC run -->

## 5 The E split and the KV handoff

**E split by answer length and by whether the sharer knows.** Section 6 predicts that any item-level transfer through
a single prefill pass should sit on items whose answer the sharer would emit in one token. We joined the per-item
predictions of the receiver, the sharer, the released fuser (A) and the eval-shuffled fuser (E) over 19,624 items
(all four benchmarks; C-Eval is 12,342 of them), split by whether the gold option's text is one token of the sharer's
tokenizer, and crossed with whether the sharer alone answered the item correctly. A − E is the item-level part of the
gain, with a paired SE from discordant pairs. CPU re-analysis; no new runs. <!-- c2c README "E split by answer length"; experiments/c2c/e_split.py docstring -->

| pooled bucket | n | receiver | A | E | A − E (SE) | A − receiver (SE) |
|---|---|---|---|---|---|---|
| all | 19624 | 32.4 | 42.9 | 42.7 | +0.18 (0.12) | +10.55 (0.42) |
| single-token answer | 555 | 43.8 | 51.7 | 51.5 | +0.18 (0.65) | +7.93 (2.26) |
| multi-token answer | 19069 | 32.0 | 42.7 | 42.5 | +0.18 (0.12) | +10.63 (0.42) |
| single, sharer knows | 243 | 67.5 | 68.3 | 67.1 | +1.23 (1.09) | +0.82 (3.59) |
| multi, sharer knows | 7647 | 56.7 | 61.2 | 60.6 | +0.58 (0.20) | +4.46 (0.75) |
| single, sharer misses | 312 | 25.3 | 38.8 | 39.4 | −0.64 (0.79) | +13.46 (2.84) |
| multi, sharer misses | 11422 | 15.5 | 30.2 | 30.3 | −0.08 (0.15) | +14.76 (0.50) |

<!-- c2c README "E split by answer length" table; experiments/c2c/e_split.json pooled -->

Item-level transfer is +0.18 points overall (1.5 SE). The only bucket where it clears 2 SE is "multi-token answer and
the sharer knows" (+0.58, 3 SE; C-Eval alone +0.71 (0.24)). The single-token bucket is too small to show anything.
This split does not show the predicted pattern, and it was not a fair test of it: all four sets are multiple choice
with the options in the prompt, so the sharer's next-token decision in its prompt pass is the option letter, a single
token for every item. <!-- c2c README "E split by answer length" Reading -->
What the table does show is where the fuser's gain sits: +13 to +15 points on items the sharer gets wrong, +4.5 (and
+0.8) on items it gets right. The gain is largest where the sharer has nothing item-specific to give, but this contrast is confounded: the buckets select on the sharer's errors, which track the receiver's (receiver 15.5 vs 56.7 on multi-token items), so regression toward chance and a ceiling both widen it. A − E is not affected, since A and E share the selection.
<!-- same section, last sentences; e_split.json pooled -->

**Items only the sharer knows.** The sharpest place to look for transfer is the items the sharer answers and the
receiver does not: 3387 of the 19,624. There the fuser scores 54.4 and the shuffled-sharer fuser 54.9; A − E is
−0.44 (SE 0.28). On these items the fuser does no better with the right item's sharer cache than with the wrong
item's. The only buckets with A − E above +2 SE are items both models already answer (+1.38, SE 0.26, n 4503) and
items only the receiver answers (+1.08, SE 0.43, n 1846). Items neither model answers sit at −0.31 (SE 0.15, n 9888), just past −2 SE. Whatever item-level effect exists comes from agreement
or from the receiver's own knowledge, not from the sharer supplying an answer the receiver lacks.
<!-- e_split.json pooled "sharer only" / "both" / "receiver only" / "neither" (e_split.py re-run 2026-11-04 with the sharer x receiver buckets; the earlier buckets reproduce unchanged); neither: A - E -0.31 (0.15), n 9888 -->

**Free-form answers.** Multiple-choice items cannot separate short answers from long ones, because the sharer's
next token is always an option letter. So we repeated the split on closed-book TriviaQA (rc.nocontext validation,
17,944 items) and NQ-open (validation, 3,610), scored by exact match. The prompt (an answer-only instruction with three fixed few-shot chat turns) was chosen after a 20-item smoke test and was not part of the pre-registration: a zero-shot prompt, or exemplars inside the user turn, left most first lines as sentences. Buckets use the character-shortest normalised alias. The prediction and four readings were
registered before any number. Pooled over 21,554 items, A − E is +0.02 (SE 0.06). Exact match is low in every arm: receiver 5.7, sharer 11.8, A 6.9, E 6.9. The fuser's gain over the receiver is +1.18 (0.17) here against +10.55 on multiple choice, and it stays below the sharer. It is +0.24 (0.22) where the
answer is a single sharer token (n 2541) and −0.01 (0.06) where it is longer. It is +0.00 (1.04) on single-token items
only the sharer answers (n 273): the fuser scores 23.8 there with the right item's cache and with the wrong one.
This is the pre-registered null. Even where a single prefill pass could carry the answer, we detect no use of the sharer's item content by the released fuser. One unregistered cell resolves, and with the opposite sign: on multi-token items
only the sharer answers, the fuser does better with the previous item's cache (−1.61, SE 0.36, n 1550). It is
unregistered and about 4.5 SE from zero, so we report it rather than drop it, and read it narrowly: a resolved A − E means the fuser's output does depend on the item-matched cache on these items, and the dependence lowers exact match (20.7 vs 22.3). That is interference, not transfer, and a receiver that ignored the cache would not produce it. We have not tested a mechanism. Nothing below builds on it. The fuser also answers in full sentences more often than either model alone (first line
over five words: 35% on TriviaQA against 22-23% for the receiver). This lowers A and E equally and leaves A − E
unchanged.
<!-- experiments/c2c/e_split_freeform.json pooled; c2c README "Free-form E split (note appendix A2, 2026-11-04)"; pre-registration specs/plan/completed/plan-adw-c2c-freeform-esplit.md (commit f1aabab, before the run); prompt = answer-only instruction + three fixed few-shot chat turns, chosen on a 20-item smoke test (not part of the pre-registration); buckets by the shortest alias in characters -->

**KV-cache handoff on the synthetic task (training-free).** As a direct test of a published untrained latent handoff,
we ran LatentMAS's mechanism (A's per-layer prompt K/V, optionally with m latent steps, prepended to B's cache; identity
realignment and norm rescale, as LatentMAS does for tied-embedding models) between the two specialists of Section 6.
<!-- tier1 README "(c) KV-cache handoff result"; research/2026-10-26-latent-writer-steps.md "Does the KV handoff require identical models?" -->

| condition | joint_ood_key | joint_id_test | b_id_test |
|---|---|---|---|
| self-check B → B, m = 0, keep all (1000 rows) | 0.004 | — | 0.898 (B alone 0.8985) |
| LatentMAS A → B, m = 0, keep all | 0.005 | 0.0045 | 0.837 |
| LatentMAS A → B, m = 2, keep all | 0.0055 | 0.0045 | — |
| LatentMAS A → B, m = 2, keep latent positions only | 0.0035 | 0.0045 | — |

<!-- tier1 README "(c) KV-cache handoff result" table; rows latentmas-* in experiments/tier1/results.jsonl (not opened for this draft) -->

The self-check reproduces B, so the plumbing is right; A's K/V read by B's weights carries nothing B can use (0.005,
the same as B alone on the joint task) with or without latent steps, and prepending A's prompt cache costs B 0.06 on
its own task. <!-- tier1 README "(c) KV-cache handoff result" -->
LatentMAS's handoff is defined for one model reading its own cache; across two fine-tunes of one base it is at the
floor here. <!-- research/2026-10-26-latent-writer-steps.md "Does the KV handoff require identical models?"; tier1 README same section -->

## 6 What a latent pass carries

**Task.** Synthetic key arithmetic after CALM [arXiv 2401.02412]. Specialist A (Qwen3-0.6B, fully fine-tuned) has
memorised a table of 2,000 keys ("K0017") to integer values; specialist B (Qwen3-0.6B, fully fine-tuned) evaluates
arithmetic expressions over literals. Joint items are expressions over keys only ("(K0017 + K0204) * K0009"); neither
specialist scores on them alone. 20% of the keys never appear in any joint training row; `joint_ood_key` uses only
those keys, so a bridge can score there only by reading A. Each split has n = 2000 rows. <!-- configs/data/tier1.yaml (n 2000, heldout_fraction 0.2, joint_literal_leaf_prob 0.0, sizes); Callosum Project Plan.md tier table row 1; tier1 README "The held-out split works as intended" and "Phase 1 closure" table header -->
Two data versions matter here: v7 with single-digit values (0-9) and v4 with two-digit values (0-99). On v4,
specialist B scores 0.8985 on its own held-out expressions and A recalls held-out keys' values as text at 0.993.
<!-- configs/data/tier1.yaml value_max comment; tier1 README "Specialist B attempt 4" (b_id_test 0.8985), "Phase 1b: writer steps, training-free" (greedy text = value 0.993) -->
The bridge (C3) reads A's states at the key tokens with a linear digit head, writes a class-mean codebook entry
into B's block 3 at the key's span, and has a gate initialised at zero so step 0 reproduces B exactly; it has 1.60M
trainable parameters (0.135% of 2N). <!-- tier1 README "Phase 1 closure" table (c3al row), "What the result is, and what it is not"; "Phase 1b results, seed 42" table (c3step 1.60 M (0.135 %)) -->

**The single-pass limit.** A recalls a two-digit value as two tokens. Ridge probes on A's prompt-only pass (v4 data), fitted on
training keys and scored on held-out keys (10 classes per digit, chance 0.10):

| A state (prompt pass) | tens digit | units digit | value (100-way) |
|---|---|---|---|
| block 23, key's last token | 0.35 | 0.13 | 0.01 |
| block 25, key's last token | 0.59 | 0.11 | 0.02 |
| block 26, key's last token | 0.78 | 0.12 | 0.05 |
| block 27, key's last token | 0.90 | 0.14 | 0.07 |
| blocks 23-27, token after the key | 0.11-0.17 | 0.10-0.11 | 0.01-0.02 |

<!-- tier1 README "Training-free pipeline and what A actually exposes", probe table -->

The tens digit, which is A's next token at the key, is readable at 0.90; the units digit, which A computes one
generation step later, is near chance (0.10-0.14) in every layer and position of the prompt pass. <!-- same section, paragraph after the table -->
A trained bridge on the prompt pass inherits this exactly. On v4, `c3alv4` (the C3 reader with no writer steps)
scores 0.003 on joint_ood_key (one seed). <!-- tier1 README "Phase 1b results, seed 42" table -->
When the value is a single token (v7), the same single-pass design carries it: C3 scores 0.731 [0.6975, 0.784] over
three seeds on joint_ood_key, against 0.065 [0.0565, 0.0705] for a bridge trained with a shuffled writer, 0.070
[0.067, 0.0725] for a LoRA on B with matched data, a training-free ridge-plus-codebook pipeline at 0.745, and the
codebook oracle (true digit written) at 0.773. <!-- tier1 README "Phase 1 closure" table (c3al, c3shufal, c7v3, landmarks) -->

**Writer steps.** We let A take T greedy token steps per key before the bridge reads, feeding back A's own argmax
token, and read the state after each step. One step later the units digit is readable at 0.917 (prompt pass 0.137,
same probe, layer 28 = post-final-norm block 27). <!-- tier1 README "Phase 1b: writer steps, training-free" step probe table; research/2026-10-26-latent-writer-steps.md Open Questions (layer 28 is post-norm) -->
The step state carries exactly the next decision again; T steps carry T decisions. <!-- tier1 README same section, "Reading" second bullet -->

| arm (v4 two-digit values, joint_ood_key, n = 2000) | seeds | joint_ood_key | joint_id_test |
|---|---|---|---|
| single pass, C3 reader (`c3alv4`) | 1 | 0.003 | 0.006 |
| one token step, C3 reader, teacher-forced write for 2 epochs (`c3steptf`) | 5 | **0.526 [0.49, 0.564]** | 0.69-0.70 |
| same, zero-init gate, no forcing (`c3step`) | 5 | per seed 0.6375 / 0.013 / 0.6155 / 0.4135 / 0.5915 (4 of 5 opened) | 0.6975 / 0.0165 / 0.699 / 0.6325 / 0.692 |
| one token step, shuffled writer (`c3shufsteptf`) | 1 | 0.007 | 0.007 |
| one continuous step, trainable d×d adapter (`c3ctf`) | 5 | 0.4994 [0.449, 0.527] | 0.6726 (mean) |
| LoRA on B, 15.8M (`c7v4`) | 1 | 0.0075 | 0.322 |
| *training-free* step pipeline (ridge + codebook) | — | 0.656 | 0.681 |
| *oracle* true digits through the codebook | — | 0.706 | 0.713 |
| *text*: A's two argmax digits pasted into B's prompt (C6-step) | — | 0.958 | 0.951 |
| *text*: true value pasted into B's prompt (c6o) | — | 0.972 | 0.978 |

<!-- c3alv4, c7v4: tier1 README "Phase 1b results, seed 42" table. c3steptf: tier1 README "Answers landed" flag 3 table (0.526 [0.49, 0.564], joint_id_test 0.69-0.70) and "step_tf landed" per-seed table. c3step: "step_seeds5 landed" table. c3shufsteptf: "step_tf landed" table. c3ctf: "(b) result" table. Landmarks: "Phase 1b: writer steps, training-free" pipeline table (1000 rows per split). -->

The bridge, readout and losses of `c3alv4` and `c3step` are identical; only the writer step differs, and it moves
joint_ood_key from 0.003 to 0.64 on seed 42. The shuffled-writer control with steps stays at the floor, so the step
states carry the right item's content. <!-- tier1 README "Phase 1b results, seed 42" Reading first bullet -->
The zero-init gate opens on 4 of 5 seeds; forcing the write to the true digit for the first two epochs opens 5 of 5
at a lower median (0.5225 vs 0.5915), and is the reported number because it does not depend on the seed.
<!-- tier1 README "step_seeds5 landed" paragraph -->
A continuous step (A's post-norm state fed back through an identity-initialised adapter, rescaled to the
input-embedding norm as LatentMAS does) also carries the second digit, at 0.027 lower mean and 1.47× the GPU-hours.
<!-- tier1 README "(b) result" paragraph; "(b) first attempt failed numerically" for the norm fix -->
Every bridge arm leaves B's own task unchanged (b_id_test 0.8985 = B alone). <!-- tier1 README "Phase 1b results, seed 42" bold summary; "(b) result" paragraph -->

**Text still wins on this tier.** A's two greedy digits pasted as text reach 0.958, against 0.526 for the step bridge.
The read side is not the main limit: the zero-init arm reaches 0.6375 on its best seed (forced arm mean 0.526) and the training-free pipeline 0.656, against a codebook oracle at 0.706, which loses 0.27 against the
same digits as text. <!-- tier1 README "Phase 1b: writer steps, training-free" Reading ("The write side is now the ceiling") and "Phase 1b results, seed 42" Reading ("Text still wins, by 0.32") -->

**Connection to C2C.** C2C fuses the sharer's prefill cache, a single pass. If the single-pass limit holds there,
whatever the sharer can contribute item by item is its next-token decision at the end of the prompt; on multiple-choice
benchmarks with the options in the prompt that is the option letter. An option letter is the whole answer, so the limit alone does not predict the small transfer in Section 4; it leaves that channel open. The free-form split (Section 5) tests it directly and finds no item-level transfer even on
single-token answers, so we detect no use by the released fuser of the next-token channel the limit leaves open. The single-pass limit bounds what such a channel could carry; it does not explain the C2C null.

## 7 Limitations

- **Scale.** All C2C results are for one pair at 0.6B / 0.5B; tier 1 uses two Qwen3-0.6B specialists. Whether the
  projector pulls ahead at larger scale is not tested. <!-- c2c README "Phase 0 conclusion" Scope -->
- **Budget.** The controls are at 10% of the paper's training data (192 updates). The full-data comparison is one
  LoRA run (L32-full, Appendix A1), compared against the authors' released fuser, which was trained in bf16 on their
  schedule: cross-recipe, not seed-matched. <!-- c2c README "L32 at full data, pre-registered" caveat -->
- **Hardware and precision.** One RTX 6000, fp16 frozen models with an fp32 trainable part; the paper trains in bf16.
  The released fuser matches Table 4 within 0.32 points under our fp16 evaluation. <!-- c2c README "Approach A result" -->
- **Seeds.** S and L32, the two rows the conclusion rests on, have three seeds; C and L768 have two; N has one (by
  decision, since S covers the same question); A, E and T are single greedy evaluation runs.
  OpenBookQA (500 items) cannot resolve differences under about 4 points in one run; ARC seed spreads reach 3.8 points (S).
  Tier 1 arms have three to five seeds except where marked. The project's own rule is three seeds minimum; C and L768
  do not meet it. <!-- c2c README "Pre-registered expectation" rule 2, "L32, two seeds"; CLAUDE.md scientific invariants -->
- **Benchmarks.** Three multiple-choice benchmarks decide; C-Eval was dropped from the trained arms. Multiple choice
  cannot separate format exposure from knowledge as cleanly as a held-out-key task. <!-- capacity-confound note "Consequences adopted" item 4 -->
- **E keeps a prior.** The shuffled sharer reads another item of the same benchmark, so E bounds item-level transfer,
  not all transfer. S and N address sharer identity and training-time content. <!-- c2c README "What E shows, exactly" -->
- **Synthetic tier 1.** The single-pass result is shown on one synthetic task, one writer, digits as the unit of
  decision, and specialists fine-tuned from the same base. Data versions changed during the work (v4, v7) for
  documented reasons; reported numbers name their version. <!-- configs/data/tier1.yaml deviation comments -->
- **Step bridge selection.** Five-seed `c3steptf` is reported as mean and range; the zero-init arm is bimodal and is
  reported per seed, as pre-registered. <!-- tier1 README "Phase 1b: the gate-opening bimodality" reporting rule -->

## 8 Related work

**C2C** [Fu et al., arXiv 2510.03215; ICLR 2026] projects and fuses a sharer's KV cache into a receiver with a learned
per-layer gate; its Table 5/6 "Identical" row is a self-fusion control, which the authors read as showing the gain is
not purely capacity. We add the eval-time and train-time shuffles, the parameter-matched and small LoRA baselines and
the self-two-stage text channel. The eval-time shuffle has since been run independently on the released 7B/8B
projector by Cheng, Das and Ramnath [arXiv 2608.04893], with the same null result (Section 4); to our knowledge
the train-time shuffle, the parameter-matched and small LoRA baselines and the self-two-stage channel have not
been published for C2C or its follow-ups (checked 2026-11-04). <!-- research/2026-10-17-c2c-repository.md Identity; c2c README "The paper already contains the self-fusion control" and "Paper re-check"; ai_docs/c2c-followups-2026-11.md section 2 -->
**Causal audits of latent channels.** Cheng, Das and Ramnath [arXiv 2608.04893] replace relayed KV caches with
deranged, zeroed and moment-matched random versions at evaluation time and test equivalence with a pre-registered
±2.8-point margin on their natural-regime cells; on a calibrated receiver-necessity battery (three seeds,
detection-level) LatentMAS's native relay carries example-specific content at ceiling, KVComm's layer subset part
of it, and C2C's released projector none detected. Zhang and Emu [arXiv 2607.26773] apply the same
idea (other-example and self-generated messages) to a LatentMAS-style relay on Qwen3-4B / 8B and do not evaluate
C2C. Neither has a receiver-training baseline. <!-- ai_docs/c2c-followups-2026-11.md section 2 (arXiv abs and HTML of both, read 2026-11-04) -->
**CALM** [arXiv 2401.02412] composes two frozen PaLM models with full-width cross-attention trained at matched layers and
introduced the key-arithmetic task our tier 1 follows. <!-- Callosum Project Plan.md "Prior work and the gap" -->
**Latent Cache Flow** [arXiv 2605.22863] transmits a compressed K/V summary of what the target lacks with an adapter
about 4% of C2C's size, reporting a 13 MB adapter beating a 956 MB C2C adapter in shared-context settings.
<!-- Callosum Project Plan.md "Prior work and the gap" table and bullet -->
**LatentMAS** [arXiv 2511.20639] passes last-layer hidden states and KV caches between agents without training; its
handoff assumes one set of weights reading its own cache, and across two fine-tunes it is at the floor in our test
(Section 5). <!-- research/2026-10-26-latent-writer-steps.md; Callosum Project Plan.md prior-work table -->
**Coconut** [arXiv 2412.06769] feeds a model's post-norm last-layer state back as its next input; the model is
fine-tuned end to end through a curriculum, and without the curriculum it scores below no-CoT on GSM8k (14.4 vs 16.5).
Our continuous-step arm moves the learning to a bridge-side adapter and leaves the writer frozen.
<!-- research/2026-10-26-latent-writer-steps.md "Is the base model trained for the step?" -->
**Flamingo**-style gated cross-attention [Alayrac et al., arXiv 2204.14198; NeurIPS 2022] is the origin of the
zero-initialised tanh gate. <!-- Callosum Project Plan.md prior-work table; arXiv id and venue from the abs page, ai_docs/c2c-followups-2026-11.md section 3 -->

### References

<!-- All entries verified 2026-11-04 against the arXiv abstract pages (author order, version dates, comments field); venues from the comments field and, for C2C, the ICLR 2026 proceedings page; for CALM, iclr.cc/virtual/2024/poster/18011 (ICLR 2024 poster). Record: ai_docs/c2c-followups-2026-11.md sections 1 and 3. No OpenReview page was opened (browser check). -->

- Tianyu Fu, Zihan Min, Hanling Zhang, Jichao Yan, Guohao Dai, Wanli Ouyang, Yu Wang. *Cache-to-Cache: Direct
  Semantic Communication Between Large Language Models.* ICLR 2026. arXiv 2510.03215 (v1 2025-10-03, v2 2026-03-02).
- Rachit Bansal, Bidisha Samanta, Siddharth Dalmia, Nitish Gupta, Shikhar Vashishth, Sriram Ganapathy, Abhishek
  Bapna, Prateek Jain, Partha Talukdar. *LLM Augmented LLMs: Expanding Capabilities through Composition* (CALM).
  ICLR 2024. arXiv 2401.02412 (v1 2024-01-04). <!-- the iclr.cc poster page lists eight authors, omitting Vashishth; the arXiv list is used -->
- Maximillian Rossi, Prajwal Raghunath, Eugene Wu. *Latent Cache Flow: Model-to-Model Communication Without Text.*
  arXiv 2605.22863 (v1 2026-05-19, v2 2026-06-06); no venue listed.
- Jiaru Zou, Ruizhong Qiu, Gaotang Li, Xiyuan Yang, Katherine Tieu, Pan Lu, Ke Shen, Hanghang Tong, Yejin Choi,
  Jingrui He, James Zou, Mengdi Wang, Ling Yang. *Latent Collaboration in Multi-Agent Systems* (LatentMAS). ICML 2026
  (spotlight). arXiv 2511.20639 (v1 2025-11-25, v4 2026-08-03).
- Shibo Hao, Sainbayar Sukhbaatar, DiJia Su, Xian Li, Zhiting Hu, Jason Weston, Yuandong Tian. *Training Large
  Language Models to Reason in a Continuous Latent Space* (Coconut). COLM 2025. arXiv 2412.06769 (v1 2024-12-09,
  v4 2026-08-23).
- Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur
  Mensch, Katie Millican, Malcolm Reynolds, Roman Ring, Eliza Rutherford, Serkan Cabi, Tengda Han, Zhitao Gong, Sina
  Samangooei, Marianne Monteiro, Jacob Menick, Sebastian Borgeaud, Andrew Brock, Aida Nematzadeh, Sahand
  Sharifzadeh, Mikolaj Binkowski, Ricardo Barreira, Oriol Vinyals, Andrew Zisserman, Karen Simonyan. *Flamingo: a
  Visual Language Model for Few-Shot Learning.* NeurIPS 2022. arXiv 2204.14198 (v1 2022-04-29, v2 2022-11-15).
- Jiaming Cheng, Subhransu Das, Rajiv Ramnath. *When Does Latent Communication Pay? A Causal Audit of Relayed KV
  Caches in Multi-Agent LLMs.* arXiv 2608.04893 (v1 2026-08-05, v2 2026-08-27); no venue listed.
- Huixiang Zhang, Mahzabeen Emu. *Do Latent Channels Actually Communicate? A Causal Audit of Latent Multi-Agent
  LLM.* arXiv 2607.26773 (v1 2026-07-29); no venue listed.

## Appendix A: late rows

| row | status | pre-registered test | number |
|---|---|---|---|
| **A1. L32-full**: LoRA r32 on the receiver at the paper's full data (500k samples, 1929 updates, one seed, preemptible; `experiments/c2c/recipes/L_lora_r32_0.6_fp16_full.json`) vs the released fuser (42.86 / 52.60 / 54.52) | **Done 2026-11-05** (1929 updates; preempted four times, each resumed from its checkpoint). | within 2 points of the released fuser on MMLU-Redux and ARC -> "fine-tuning, not communication" holds at the paper's operating point (prediction, Andrew: within 2 points). Cross-recipe, not seed-matched. | **42.51 / 47.40 / 51.91**: −0.35 / −5.2 / −2.61 against the fuser. Passes on MMLU-Redux, misses on ARC by 0.61 (not resolvable at one run; Section 4.1). |
| **A2. Free-form E split**: open-domain QA with one-word vs multi-word gold answers (e.g. TriviaQA / NQ-open); receiver, released fuser (A) and eval-shuffled fuser (E) generated on both buckets | **Done 2026-11-04** (3.5 GPU-h wall-clock). TriviaQA rc.nocontext + NQ-open validation, closed-book, exact match. | the single-pass limit predicts item-level transfer (A − E) concentrated in the single-token bucket. Pre-registered 2026-11-04 in `specs/plan/completed/plan-adw-c2c-freeform-esplit.md` (four readings; prediction: null). | **Reading 2 (null), as predicted.** A − E single +0.24 (0.22), multi −0.01 (0.06), single & sharer only +0.00 (1.04); `e_split_freeform.json`. |

<!-- A1: c2c README "L32 at full data, pre-registered 2026-10-23 16:10 UTC" and "L32-full learning curve" (step 178). 1929 confirmed: the run's progress bar total is 1929 (train.log). A2: c2c README "E split by answer length" last paragraph; Callosum Project Plan.md tier map row 0 ("L32-full, free-form E split pending as appendix rows"). -->

## Appendix B: reproducibility

Harness, patches and recipes: `experiments/c2c/` (`fp16.patch`, `source_shuffle.py`, `patch_controls.py`,
`merge_lora.py`, `recipes/*.json`, `collect_results.py`); every accuracy in Sections 3-4 is a row of
`experiments/c2c/results.jsonl` with its config path, C2C commit and checkpoint. The E split is
`experiments/c2c/e_split.py` → `e_split.json`. Tier 1 configs are under `configs/tier1/` and rows in
`experiments/tier1/results.jsonl`. Code: github.com/amkeener/callosum at tag `research-freeze-2026-11-04` (the frozen research state), Apache-2.0, the licence of the upstream harness (thu-nics/C2C) the patches apply to. <!-- decision Andrew 2026-11-04; the repo is made public after a scrub for host paths and secrets -->
