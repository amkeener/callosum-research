# Claim-to-evidence matrix for the main paper

Date: 2026-11-30. Paper audited: `writeup/04-main-paper.md` at commit `2ebfc67` of the private working repository
(branch `docs/main-paper`), which is not a commit of the public repository. That exact text is kept as
`writeup/audit/04-main-paper-audited-2ebfc67.md` (one header comment line added, so a matrix line L is line L + 1
there; the owner-notes tail is cut). The current `04-main-paper.md` has since been corrected: see "Status of the
findings" at the end; the quotes below are the audited wording, not the current one.

**Scope.** One row per substantive claim in the Abstract (A), the Conclusion (C), and the contributions and
compute paragraphs of "Scope and framing" where they add a claim the abstract lacks (S). Five body sentences
(B) are included because an abstract or conclusion claim rests on them. 41 rows, plus four rows (R, Table 7) and
three rows (E, Table 8) added after the audit.

**How to read the tables.**

- *Claim* quotes the manuscript; L = line number in `04-main-paper.md`.
- *Evidence* names the artifact I opened and the key read. "matches" means the quoted number equals the artifact
  after rounding. Provenance is marked: **J** = committed JSON or JSONL, **R** = committed README or `results.md`
  prose or table only (no machine-readable row behind it in the repo), **L** = a local file that is gitignored
  (`experiments/tier4/pulled/`), so not a committed artifact.
- *Registration* cites the README section; A.7 = `writeup/05-methods-appendix.md` section A.7.
- *Verdict* is one of: supported as worded / tighten (supported, wording should be tightened) / not traceable /
  contradicted. Every verdict other than "supported as worded" is listed under Findings with a wording change.
- Short names: t1, t2, t3, t4 = `experiments/tierN/README.md`; t4r = `experiments/tier4/results.md`;
  c2c = `experiments/c2c/README.md`; 7b = `experiments/scale7b/README.md`; gpu = `experiments/gpu_hours.md`;
  frz = `freeze/`.

**What was checked and what was not** is stated at the end. Nothing was run on a GPU; no number was recomputed
from per-item rows.

## Table 1. Abstract, results (1) to (3): C2C, the one-pass bound, the channel

| id | Claim (line) | Experiment | Evidence and check | Statistical support | Replication | Registration | Does not establish | Verdict |
|---|---|---|---|---|---|---|---|---|
| A1 | "Four synthetic and benchmark tiers, about 318 GPU-hours on one RTX 6000, give five results." (L22) | All tiers to the 2026-11-03 freeze | gpu section 3, grand total "~318 GPU-h (165 + 37.5 + 30.3 + 20.6 + 4.5 + 60)": matches. Same file: "of which measured ~106"; addendum 8.1 GPU-h rerun; post-freeze ledger total 69.17 h "not in the 318 GPU-h total" (R) | A sum; about 106 GPU-h measured, the rest README prose, derived or residual (tier 4 evals about 17 GPU-h "not a measurement") | n/a | n/a | That 318 GPU-h bought the five results as stated. Results that the abstract quotes come from post-freeze jobs: the third C2C seeds (46.13 h), the 7B check and ladder (18.50 h), n-best (2.78 h), inhibition (0.36 h), the step-7,000 rerun | tighten |
| A2 | "at our scale 65-129% of its gain is recovered without the sharer's content or the sharer" (L23-24) | Tier 0, 10% recipe; arms C, S, N, L768, L32, seeds 42-44 | `experiments/c2c/equivalence.json` `arms.{mmlu-redux,ai2-arc}.seed_mean` minus `receiver_acc`, over `C_gain_over_receiver` (3.741, 8.348): MMLU 129 / 118 / 65 / 129%, ARC 111 / 103 / 111 / 116%: matches (J). Script `scripts/analysis/c2c_equivalence.py` | Ratio of seed means; no interval on the ratio. Single-run SE 0.64-0.66 (MMLU), 1.44-1.47 (ARC) | 3 training seeds per arm; 5,632 and 1,150 items | Pre-registered test is "seed mean within 2 points of C" (c2c "Phase 0 capacity controls"); the percentage is descriptive (A.7). Third seeds added post-freeze | "Its gain" reads as C2C's. The denominator is our own projector retrained on 10% of the data (+3.74 / +8.35), about half the released fuser's gain (+7.83 / +14.61). OpenBookQA is left out (121-206% there). The 65% arm (L768, MMLU) is the one not shown non-inferior. One model pair (0.6B, 0.5B) | tighten |
| A3 | "item-level transfer at test time is +0.18 points (SE 0.12) of a +10.55 point gain" (L24-25) | Tier 0, released fuser, arm A against arm E (eval-time shuffle) | `experiments/c2c/e_split.json` `pooled.all`: A_minus_E 0.1834, SE 0.1164, A_minus_receiver 10.553, n 19,624: matches (J). Script `experiments/c2c/e_split.py` | Paired SE over items | One greedy run per arm; 19,624 items, four benchmarks | Arm E pre-registered with the controls; free-form split pre-registered null (commit `f1aabab`) (A.7) | Absence of a small transfer (ARC alone +0.87, SE 0.44). One model pair, released checkpoint | supported as worded |
| A4 | "ridge probes read the first digit of a two-digit value at 0.90 and the second at chance at every tested layer and position" (L25-26) | Tier 1, data v4, writer A (inline), held-out keys | t1 "Training-free pipeline and what A actually exposes": blocks 23, 25, 26, 27 at the key token, blocks 23-27 at the next token; tens 0.90, units 0.11-0.14 (R). `frz/tier1/step_probe/a_step_probe_digits.json` `ridge[state=key]` layers 26-28: tens 0.590 / 0.782 / 0.898, units 0.112 / 0.117 / 0.137: matches for those three (J) | Probe accuracy on held-out keys; no interval. 2,307 key occurrences | One writer, one data seed, one probe fit | Diagnostic, no prediction written before it (A.7) | "Every tested" is four late blocks and two positions; earlier blocks were not probed. 0.137 at block 27 has no interval and its cross-validated score is 0.101. A ridge probe does not rule out a nonlinear code (paper says so, L279) | tighten |
| A5 | "one writer step per later decision recovers it" (L26-27) | Tier 1b step probe; step bridge c3steptf | frz step probe `ridge[layer=28, state=t1].units.test` 0.9172: matches 0.917 (J). Step bridge 0.526 [0.49, 0.564], 5 seeds: t1 line 1236 (R; no committed JSONL row, gpu section 4 item 5) | Probe accuracy; bridge mean [min, max] | Probe: one run. Bridge: 5 training seeds | Go rule (probe at least 0.5) pre-registered, passed; teacher-forcing prediction 0.60-0.66 failed (t1 "Phase 1b") | "Recovers" is linear readability. The trained bridge that uses the step reaches 0.526 against text's 0.958. "Per later decision" beyond one step rests on tier 2's four name steps, where no probe was run | tighten |
| A6 | "composes two specialists at 0.944 [0.931, 0.957] with nothing trained, where a trained mid-layer bridge reaches 0.112" (L29-30) | Tier 2; C3-soft T = 0.5 on joint_fresh_key (A2, B2); c3step 5 seeds on joint_ood_key (A, B) | 0.944: `frz/tier2/rescore_2x2.json` `joint_fresh_key.sweep["0.5"]` soft acc 0.9446; interval in t2 "Confirmation": matches (J + R). 0.112 [0.109, 0.117]: t2 line 145 only (R); `experiments/tier2/summary.jsonl` holds specialist rows only | 0.944: person-clustered bootstrap 95%. 0.112: mean [min, max] | 0.944: one specialist pair, training-free (a second writer seed gives 0.956). 0.112: 5 training seeds | Both pre-registered: F1-F4 hold; the bridge's prediction missed on 5 of 5 seeds (t2 "C3 fix arm: pre-registration", "Pre-registration") | The two numbers are on different splits and different specialists. On the bridge's own split the training-free arm scores 0.958 (argmax) and 0.933 (soft, T = 1) (t2 line 246). Writer and reader are fine-tunes of one base model, so they share embeddings, not only a vocabulary | tighten |

## Table 2. Abstract, result (4): accuracy and calibration across N, and the 7B check

| id | Claim (line) | Experiment | Evidence and check | Statistical support | Replication | Registration | Does not establish | Verdict |
|---|---|---|---|---|---|---|---|---|
| A7 | "composition does not beat the generalists on 2-hop accuracy: it scores 0.947-0.978 against 0.989 for a 4B model that fails our one-hop recall bar" (L30-32) | Tier 4, text handoff (C6) under trained routers, both specialist sets; `c1cot4b-n8` s42 | `frz/tier4/compose{,_u}/rc_router-*.json` `n{N}_joint_test2.accuracy.c6`: 0.947 to 0.9777: matches. 4B: `frz/tier4/compose/c1calib_4b_n8_s42.json` `files.n8_joint_test2.generalist_accuracy` 0.9885: matches. Recall 0.553-0.584: t4r recall table (J, R) | Point accuracies, range over routers and sets; n = 1,656 to 2,000 | Router seeds: 1 at N = 2, 4; 3 at N = 8. Specialist seeds: 1 per set. 4B: 1 seed | Q6 parity prediction (t4 "Predictions"); retrained set is an owner revision | The range is the text handoff. The soft arm, which carries the calibration claim two sentences later, scores 0.916-0.973 (0.916-0.945 at N = 8) in the same files. The 4B used 9.0 GPU-h against S(8) = 2.1 | tighten |
| A8 | "0.947-0.964 at N = 8 against the one 1.7B seed that passes it, which scores 0.888 when it first reaches the bar (1.7 GPU-h) and 0.954 at the end of its run (2.8 GPU-h)" (L32-33) | Tier 4, N = 8; `c1cot17e-n8-tier4-s44` and its `-cross7000` rerun (queue job `20261128053120-c8d2`) | 0.888: `experiments/tier4/cross7000/c1calib_e_n8_s44_step7000.json` `files.n8_joint_test2.generalist_accuracy`: matches. 0.954: frz `c1calib_e_n8_s44.json` 0.9535: matches. 2.819 GPU-h: t4r recall table. 1.7: t4r gives 1.716; gpu says the rerun's 1.7251 is "derived" from the training log; its `summary.json` is not committed (J, R) | Point accuracies, n = 2,000 | One generalist seed of three passes the bar | Post hoc rerun (t4 "Seed 44 at the recall-bar crossing step") | Anything about generalists in general: one seed. 1.716 and 1.7251 are both quoted in the repo for the same quantity | supported as worded |
| A9 | "The soft mixture handoff is the best-calibrated arm at every N, ahead of confidence-gated text by 0.05-0.06 AURC" (L33-34) | Tier 4 confabulation set, oracle routing, retrained specialists, soft gated on reader margin against C6-tau | `frz/tier4/compose_u/rc_oracle_n{2,4,8}.json` `n{N}_confab.curves`: 0.0279 / 0.0323 / 0.0433 against 0.0906 / 0.0856 / 0.1001; `aurc_ci["c3soft/final_margin - c6/logp_sum"]` [-0.080, -0.048], [-0.069, -0.037], [-0.071, -0.043]: matches (J). Per-item rows `experiments/per_item/tier4/retrained/`; verifier `scripts/analysis/verify_per_item.py` (its README records a match on 2026-11-29; not rerun here) | Paired AURC difference, subject-clustered bootstrap 95%, 1,000 draws, 3,000 chains per N | One specialist set per condition (seed 0); training-free arms | Q8 registered the opposite ordering and fails. The 0.05-0.06 is on the retrained set, post-registration; the registered set gives 0.11-0.14 (A.7) | Four limits, all in the same files. (a) Oracle routing: under the trained routers the edge is 0.03-0.06 (retrained) although the sentence opens "with a trained router". (b) Confabulation set only: on known-only chains the soft arm gated on reader margin is worse than C6-tau, [+0.009, +0.065] at N = 4 and [+0.031, +0.073] at N = 8 (2-hop), [+0.130, +0.214] at N = 8 (3-hop). (c) The text arm is gated on the writer; text with a combined gate is 0.050 / 0.041 / 0.048, and no paired interval against it is committed. (d) Against text where the writer may say "unknown" (the bar used at 7B) the gap is 0.04 / 0.03 / 0.04 | tighten |
| A10 | "the edge belongs to the channel" (L34) | Tier 4 2x2 (channel by gate), retrained set; generalist confidence from the constant-epoch series | t4r "The 2x2" retrained: text/writer 0.091 / 0.086 / 0.100, text/reader 0.063 / 0.057 / 0.064, soft/writer 0.080 / 0.076 / 0.088, soft/reader 0.028 / 0.032 / 0.043 (R; same values in frz JSON) | Paired intervals exist against text/writer only; soft/reader minus text/reader has no committed interval | As A9 | Post hoc (A.7: eval-only 2x2, owner revision) | That the 0.05-0.06 is a channel effect. With the gate held fixed the channel is worth 0.035 / 0.025 / 0.021 (reader gate) or 0.011 / 0.009 / 0.012 (writer gate); the rest of the 0.05-0.06 is the gating signal (text gains 0.028 / 0.029 / 0.036 from the reader's margin). In the body the phrase means "not the specialists' confidence" (L465); the abstract does not say that | tighten |
| A11 | "It does not grow with N, and neither does the composed system's calibration gap to the generalist, which we pre-registered would grow." (L34-35) | Tier 4, N = 2, 4, 8; soft minus C6-tau; C6-tau against the generalist's own confidence | Soft edge 0.063 / 0.053 / 0.057 (retrained), 0.112 / 0.135 / 0.128 (original): frz JSON (J). Generalist gap: t4r AURC tables (R) | No trend test; three values of N | Generalists: matched budget 1 / 1 / 3 seeds; constant epoch 1 / 3 / 3 on the original set, 1 seed on the retrained set | Q2 registers growth of the gap between C6-tau and the generalist; fails as stated. No prediction registers growth of the soft arm's edge (A.7) | See B5: on the retrained set against the matched-budget generalists the gap is 0.076 / 0.131 / 0.120. Every generalist in the comparison but one failed the recall bar, so the README calls it descriptive | tighten |
| A12 | "Between off-the-shelf 7B and 8B models on real 2-hop questions that edge is not seen (soft and gated text are level)" (L35-36) | 7B check P1: Qwen2.5-7B-Instruct to Qwen3-8B, MuSiQue; queue job `20261128181722-f095` | `experiments/scale7b/results/p1/reading-p1.json` `D.paper` -0.0155 / +0.0052 range, three intervals include 0, `channel.reading` "unchanged"; `curves-test-s{0,1,2}.json` `paper.cells`: text/reader 0.248 / 0.260 / 0.250, soft/reader 0.238 / 0.259 / 0.246: matches (J) | Paired AURC difference per data seed, bootstrap clustered on the bridge entity, 1,000 draws | 3 data seeds over the same 3,000 test rows; one model pair; nothing trained | Pre-registered before any run (7b "Pre-registration") | Other model pairs. The same-model replication was void. Under the secondary scoring (S-gold) D is -0.09 to -0.10 with intervals below 0; the README attributes that to the text bar's abstentions being scored wrong | supported as worded |
| A13 | "gating on the reader's margin beats gating on writer confidence by 0.10-0.12 AURC" (L36) | Same | `reading-p1.json` `G_text` -0.103 to -0.120, `G_soft` -0.103 to -0.123, `gating_signal.reading` "strengthens": matches (J) | As A12; intervals below 0 on every seed (7b run log) | As A12 | Pre-registered | The size under S-gold, where the committed cells differ by about 0.04 (0.41 to 0.37); no interval was checked there | supported as worded |

## Table 3. Abstract, result (5) and the closing sentences: cost, failures, inhibition

| id | Claim (line) | Experiment | Evidence and check | Statistical support | Replication | Registration | Does not establish | Verdict |
|---|---|---|---|---|---|---|---|---|
| A14 | "cheaper to update (0.49 GPU-h against a rebuild of 1.7 to the recall bar, or 2.8 to match the composed accuracy)" (L36) | Tier 4 domain update event (`spec-d0v2-tier4-s0`, `router-n8v2-tier4-s42`); generalist `c1cot17e-n8-tier4-s44` | `frz/tier4/b_of_n8.json` `b` 0.485 (0.4646 + 0.0204): matches. 1.716 and 2.819: t4r (J, R) | Measured GPU-h, single runs | One update event (one domain, 10% of its facts); one generalist seed | C4 predicted 0.25-0.45; measured 0.485 (A.7) | A comparison with an incremental fine-tune of the generalist (not measured, L699). The other two generalist seeds never reached the bar | supported as worded |
| A15 | "and cheaper per query" (L37) | Tier 4 inference timing at batch 128 | Paper body (L694-695): composed 0.012 s, 1.7B 0.02-0.03 s at N = 2 on 2-hop chains, sourced to t4 line 314-316. The committed generalist timings disagree: `frz/tier4/compose/c1calib*_n{2,4,8}_s*.json` `files.n{N}_joint_test2.timing.s_per_query` is 0.0122-0.0141 for every 1.7B run (4B: 0.0177). At audit time no committed file held the composed timing (a summary is now committed as `experiments/tier4/timing_per_query.json`; the compose summaries it was read from are still uncommitted, and whether the figures include specialist loading is unresolved); the local copy `experiments/tier4/pulled/compose/{oracle,router}-n*.json` (L) gives the text handoff 0.0105 (N = 2, oracle), 0.0147 (N = 2, trained router), 0.014-0.019 (N = 4), 0.025-0.029 (N = 8) | Wall-clock over one pass per file; no repeat | One timing per run | C7 predicted the composed system 1.5-2.5 times slower | Cheaper per query. On the files above the two are level at N = 2 and the composed system takes about twice as long at N = 8, which is the registered prediction | contradicted |
| A16 | "cheaper to build holds on two generalist seeds of three" (L37) | Tier 4, N = 8, constant-epoch seeds 42-44 | t4r recall table: G > 2.94, > 2.85, = 1.716 against S = 2.107: matches (R); `frz/tier4/s_of_n.json` 2.1074 (J) | Measured GPU-h | 3 generalist seeds | Post hoc, "not claimed" (A.7) | The two seeds where it holds never met the recall bar; their G is a lower bound | supported as worded |
| A17 | "two learned gates, including the one-way write gate that was the plan's test of inhibition, and a vision tier cut at its precondition" (L37-39) | Tier 1b dead gate; tier 2 H3; tier 3 | t1 lines 1236-1238 (opens 4 of 5, then 5 of 5); t2 line 489 (pre-activation 9.83 / 9.92), line 615 (-0.230 against -0.233); t3 lines 66, 104 (0.380 / 0.374, 0.708 / 0.699 against 0.817 / 0.814): matches (R) | Mean [min, max] over seeds | 5 seeds (dead gate), 3 seeds (H3) | H1-H5 pre-registered; tier 3 bars pre-stated (A.7) | That gates of this kind cannot be learned; the paper says so | supported as worded |
| A18 | "the reader's own confidence removes the interference the learned gate left (0.621 to 0.993 on distractor questions)" (L39-40) | Tier 2 two-way inhibition, Part R; queue job `20261129122511-119f` | `experiments/tier2/inhibition/summary.json` `arms.R0.acc.dis_fresh_matched` 0.621, `arms.R2` 0.993, `hypotheses.HI-1.gain` 0.372 [0.340, 0.403]: matches (J). Script `scripts/analysis/tier2_inhibition.py` | Paired difference, person-clustered bootstrap, 1,000 draws | One specialist pair; nothing trained; three derangement seeds for the shuffled control | Pre-registered, selection committed before the test split (t2 "Two-way inhibition: pre-registration") | Other pairs or tiers. The method runs the reader twice per row | supported as worded |
| A19 | "this is selection: a graded gate, and a second direction of inhibition, add nothing measurable" (L40-41) | Same | `summary.json` `hypotheses.HI-4.diff` +0.0019 [-0.0007, 0.005]; `HI-2.diff` -0.0002 [-0.0023, 0.0021]: matches. Same file, `hypotheses.HI-5.diff` (two-way minus always-write, confabulation AURC) -0.0765 [-0.0903, -0.0631]; `arms.R1.aurc_margin` 0.226 against `arms.R2.aurc_margin` 0.305 (J) | As A18 | As A18 | Pre-registered readings "one direction suffices", "inhibition equals selection" | "Nothing measurable" holds on J, the registered score (chains plus matched distractors). The writer's direction lowers confabulation AURC by 0.077 with the interval clear of zero; the body says this (L781-782), the abstract and conclusion do not | tighten |
| A20 | "The hypothesis that composition beats a generalist on quality at equal total compute is not supported." (L41-42; restated L839-840) | Gates G1, G2, G4 | t1 summary: bridge 0.731 [0.6975, 0.784] (`experiments/tier1/summary.jsonl` c3al, J) against the generalist 0.752 [0.665, 0.7965] at matched total compute (t1 line 1150, R); t2: 0.944 against C1-CoT 0.926 [0.905, 0.938] (t2 line 665, R); t4: A7, A8 | Mean [min, max]; bootstrap for training-free arms | 3 seeds per trained arm; see A7, A8 | Gate records (A.7) | That composition is worse: tier 1 and tier 2 are ties or within range | supported as worded |

## Table 4. Scope and framing: claims the abstract lacks

| id | Claim (line) | Experiment | Evidence and check | Statistical support | Replication | Registration | Does not establish | Verdict |
|---|---|---|---|---|---|---|---|---|
| S1 | "A train-time shuffle of the sharer, receiver-only LoRAs at matched parameters and a self-two-stage text baseline for C2C, which together recover 65-129% of its gain without the sharer's content" (L64-65) | Tier 0 arms N, L768, L32, T; the range also needs arm S | As A2. The range's upper end (129%) comes from self-fusion (S) and the rank-32 LoRA. The self-two-stage text row is +0.92 / +0.09 against the two-stage baseline (paper Table 1 row h; `experiments/c2c/results.jsonl` `delta_vs_A_two_stage`), not a share of the fuser's gain | As A2 | As A2; text baseline one run | As A2 | The list and the range do not match: the text baseline is not in the 65-129%, self-fusion is in it and not listed, and only the rank-768 LoRA is at matched parameters (rank 32 is 4% of the projector) | tighten |
| S2 | "and 0.917 after one writer step" (L70) | Tier 1b step probe | frz step probe 0.9172: matches (J) | Probe accuracy, no interval | One run | Go rule pre-registered | See A5 | supported as worded |
| S3 | "A patch ladder locates the mid-layer bridge's loss in averaging, not depth (0.999 for B's exact states against 0.33 for a codebook)" (L70-72) | Tier 2 patch ladder, joint_ood_key | `frz/tier2/diag/ladder_ood.json` `rows[layer=4]`: exact/pad 0.999, mean/pad 0.328; n 1,000: matches (J) | Point accuracies, no interval | One reader, one run | Diagnostic run after the bridge missed (t2 "C3 seeds and the diagnosis", script `scripts/dl385/_tier2_patch_ladder.py`); whether a prediction preceded it was not checked | Other readers or depths beyond the six tested | supported as worded |
| S4 | "beats confidence-gated text by 0.05-0.06 AURC at every N at tier 4 and ties it at tier 2" (L74-75) | Tier 4 as A9; tier 2 2x2 re-score | `frz/tier2/rescore_2x2.json` `confab_fresh.arms["T*"]`: soft/reader 0.1624, text/writer 0.1778, difference [-0.0326, +0.0007]; `arms["0.5"]`: 0.303, difference [+0.1047, +0.1462]: matches (J; identical to `experiments/tier2/rescore_2x2.json`) | Paired AURC, person-clustered bootstrap; T* by two-fold cross-fit | One specialist pair, 2,000 chains | T = 0.5 was the registered value; the calibration-chosen T is exploratory (t2 "Temperature sweep, EXPLORATORY") | The tie exists only at the post hoc T. At the registered T text is ahead by 0.125. On known chains (joint_fresh_key) soft is behind at both T ([+0.007, +0.024], [+0.017, +0.037]) | tighten |
| S5 | "break-even K of 1.7-2.1 on the one generalist seed that reached the bar ... or 0.9-1.1 if that run is charged in full" (L75-77) | Tier 4, N = 8 | S 2.107 (frz `s_of_n.json`) and 2.562 (1.859 + 0.703); b 0.485; G 1.716, 2.819. Recomputed here: 1.71, 2.08, 0.90, 1.10: matches (J, R) | Arithmetic on measured GPU-h | One generalist seed | C5 (cost branch, not the recorded branch) | A general break-even: one seed, one update protocol, one card | supported as worded |
| S6 | "That total excludes later work: the tier 4 selection-rule rerun (8.1 GPU-h), the free-form C2C split (3.5 h wall), and the full-data LoRA and third-seed C2C runs, whose spend is not recorded." (L96-98) | Compute ledger | gpu "Post-freeze ledger": C seed 44 11.90 h, L768 seed 44 8.42 h, N seeds 43 and 44 12.29 h and 13.15 h are recorded (C2C seeds 46.13 h in all). Unrecorded per the addendum: L32-full, S seed 44, L32 seed 44. The ledger's other 23 h (7B, ladder, n-best, inhibition, tier 4 follow-ups) are not in the paper's list (R) | n/a | n/a | n/a | n/a | contradicted |

## Table 5. Conclusion

| id | Claim (line) | Experiment | Evidence and check | Statistical support | Replication | Registration | Does not establish | Verdict |
|---|---|---|---|---|---|---|---|---|
| C1 | "at our scale most of Cache-to-Cache's gain survives removing the sharer" (L841) | Tier 0 arms S, L768, L32 (10% recipe); L32-full | As A2: 65-129% of the 10%-recipe gain. Full data: `experiments/c2c/results.jsonl` tag `r32full`, 42.51 / 47.40 / 51.91, gain 7.48 / 12.00 of 7.83 / 14.61 (96% / 82%): matches (J) | As A2; full data is one run | 3 seeds at 10%; 1 seed at full data | As A2; L32-full has the pre-registered 2-point test, passes on MMLU-Redux, misses on ARC by 0.61 | At the paper's full data the claim rests on one seed. One model pair | tighten |
| C2 | "One writer pass carries one decision, so a handoff of several decisions needs writer steps" (L841-842) | As A4, A5; single-pass bridge c3alv4 | As A4. Single-pass bridge 0.003 on held-out keys: t1 line 1487, seed 42 (R) | As A4 | One writer; the single-pass bridge at two digits is one seed | As A4 | "Carries" is stronger than the abstract's "linearly exposes"; the evidence is linear probes plus one trained bridge, on one task | tighten |
| C3 | "the handoff that works is the writer's output distribution written in the reader's embedding space, with nothing trained" (L842-844) | As A6; patch ladder S3 | As A6, S3 | As A6 | As A6 | As A6 | A trained map into the embedding space, or different vocabularies: neither was run (paper says so, L383) | supported as worded |
| C4 | "in the one setting where we tested it the reader takes the top token and one scalar from that distribution, the top token's mass" (L844-845) | Tier 4 entropy diagnostic; queue job `20261128053121-2f96` | `experiments/tier4/entropy_diag.json` `n{N}_confab.aurc`: mix 0.0279 / 0.0323 / 0.0433, tailperm 0.0268 / 0.0289 / 0.0504, tailflat 0.0245 / 0.0331 / 0.0477; paired intervals from [-0.0123, 0.0032] to [-0.0006, 0.015]: matches (J). Script `scripts/analysis/tier4_entropy_diag.py`. The wording is "top token and its mass" throughout; "a scalar alone" does not occur in the paper | Paired AURC, subject-clustered bootstrap, 1,000 draws | One specialist set, oracle routing, selected T; no seeds | Exploratory, no registered prediction (A.7) | Equivalence: the differences are unresolved, not shown to be zero, and at N = 8 the tail does matter (accuracy 0.886 to 0.859 / 0.854; known 2-hop AURC worse by [0.001, 0.035]). A name has one to four tokens, so it is one scalar per name token | tighten |
| C5 | "sending whole candidate names with their weights does not give it more" (L845-846) | Tier 4 n-best (E1); queue jobs `20261130022458-9abc`, `-d68a` | `experiments/tier4/nbest.json` `headline.H-N1.per_n.8.vs_c3soft` -0.0036 [-0.0138, 0.0057]; `headline.H-N3.per_n` (real minus shuffled) -0.0008, +0.0025, -0.0014, none resolved; `recovery.3` 71 of 157, [0.367, 0.558]; `precondition.by_k.3` 45 of 105: matches (J). Script `scripts/analysis/tier4_nbest.py` | Paired AURC, subject-clustered bootstrap; three shuffle seeds | One specialist set; oracle routing primary; router results descriptive | Pre-registered (t4 "N-best whole candidates: pre-registration"); the reading "the gain comes from the weights" is not registered (A.7) | "Not more" holds for calibration. On the 157 rows where the top candidate is wrong and the true bridge is among the candidates, whole candidates answer 0.45 and the soft mixture 0.00-0.36 (`recovery.3.per_n.*.acc_c3soft`) | tighten |
| C6 | "on our synthetic tiers the soft handoff is better calibrated by 0.05-0.06 AURC" (L846-847) | Tier 4 (A9) and tier 2 (S4) | Tier 4: as A9. Tier 2: `frz/tier2/rescore_2x2.json`, tie at T* ([-0.033, +0.001]) and text ahead by 0.125 at the registered T | As A9, S4 | As A9, S4 | As A9, S4 | The plural. The edge is a tier 4 result; the paper's own Section 4 and contribution 3 say tier 2 ties | contradicted |
| C7 | "between 7B and 8B models on real questions the two are level, while gating on the reader's margin beats gating on writer confidence there" (L847-848) | As A12, A13 | As A12, A13: matches | As A12 | As A12 | Pre-registered | As A12 | supported as worded |
| C8 | "Composition's measured advantage is cost, to update and per query, not accuracy" (L849) | As A14, A15 | Update: as A14, matches. Per query: as A15 | As A14, A15 | As A14, A15 | As A14, A15 | The per-query half (see A15) | contradicted |
| C9 | "The learned gates failed." (L849) | As A17 | As A17 | As A17 | As A17 | As A17 | As A17 | supported as worded |
| C10 | "the reader's own confidence removes the interference the learned gate left, and that is selection: neither a graded gate nor a second direction of inhibition added anything measurable" (L849-851) | As A18, A19 | As A18, A19 | As A18 | As A18 | As A18 | As A19: the writer's direction lowers confabulation AURC by 0.077 | tighten |

## Table 6. Body sentences that the abstract and conclusion rest on

| id | Claim (line) | Experiment | Evidence and check | Statistical support | Replication | Registration | Does not establish | Verdict |
|---|---|---|---|---|---|---|---|---|
| B1 | Non-inferiority paragraph (L217-228): self-fusion, the train-time shuffle and the rank-32 LoRA non-inferior on MMLU-Redux with checkpoints fixed (+0.31 to +0.62) and across seeds (-0.47, -0.56, -0.86); every control on ARC with checkpoints fixed (-0.81 to -0.03); across seeds on ARC only the rank-32 LoRA (-1.78; self-fusion -2.02); rank-768 LoRA not shown on MMLU-Redux (-1.32 [-2.15, -0.47]) | Tier 0, 10% recipe, five arms | `experiments/c2c/equivalence.json` `comparisons.<arm>.<set>.intervals["90"].{item,total_pooled}.ci`: item lower bounds S 0.616, N 0.308, L32 0.444 (MMLU); -0.087, -0.522, -0.812, -0.029 (ARC); total_pooled S -0.475, L32 -0.562, N -0.862 (MMLU), L32 -1.779, S -2.020, N -2.598, L768 -2.382 (ARC); L768 MMLU [-2.154, -0.473]; `pooled_seed_sd` 1.001, 1.838, df 10; margins 53% and 24% of C's gain: every number matches (J) | Paired bootstrap over items, 10,000 draws, one-sided 0.05; seed term from a pooled seed SD | 3 training seeds per arm | Margin pre-registered; the interval analysis is post hoc (2026-11-28) (A.7) | Under each arm's own seed variance (`total_welch`) no control is non-inferior on ARC and the paper says so. Equivalence is not claimed | supported as worded |
| B2 | Ladder sentences (L560-566): reader margin better "at every rung and seed (by 0.09-0.26 AURC)"; "Soft and text are level at 4B, and at 1.7B on one seed of three (soft worse by 0.02 on the other two)"; 0.6B readers at 0.18, "their soft edge (0.05-0.07) is not interpreted" | 7B ladder, rungs r06, r17, r4, s06; queue job `20261129022409-1826` | 7b "Ladder result" table: G_text -0.090 to -0.261: matches. r17 C -0.001 / +0.026 / +0.018: matches. r06 and s06 C -0.045 to -0.078: the paper's 0.05-0.07 should read 0.05-0.08. Summaries `experiments/scale7b/results/{r06,r17,r4,s06}/reading-*.json` exist; I read the README table, not these files (R) | Paired AURC per data seed, clustered bootstrap | 4 rungs, 3 data seeds each over the same rows | Pre-registered as exploratory (7b "Reader-size ladder") | The 1.7B and 4B rungs also fail the 0.60 precondition (0.414, 0.594) that voided the same-model replication at 0.524; the ladder reads them under its own 0.30 bar, fixed in advance. The paper does not mention this | tighten |
| B3 | Two-way inhibition paragraph and table (L759-787) | Tier 2 Parts R and P; tier 4 peer replication (jobs `-d536`, `-484c`) | `experiments/tier2/inhibition/summary.json` `arms.*`, `stats.*`, `part_p.*`; `tier4_p_orig.json`, `tier4_p_u.json`: every table cell and every interval in the paragraph matches, including +0.262 to +0.265, -0.0002 [-0.002, 0.002], +0.002 [-0.001, 0.005], +0.000 [-0.003, 0.003], -0.002 and -0.001 (file: -0.0005), 0.10-0.41 below the oracle (J) | Person-clustered paired bootstrap, 1,000 draws | One tier 2 pair; two tier 4 pairs for Part P; derangement seeds | Pre-registered | On the tier 4 retrained pair mutual inhibition does not beat its shuffled control (-0.013 to -0.019, intervals include 0; t2 run log). The paper omits this; it does not change the reading | supported as worded |
| B4 | "On known chains the two arms tie." (L470) | Tier 4, soft against C6-tau | `frz/tier4/compose_u/rc_oracle_n{4,8}.json` `n{N}_joint_test{2,3}.aurc_ci["c3soft/final_margin - c6/logp_sum"]`: [+0.009, +0.065], [+0.021, +0.082] at N = 4; [+0.031, +0.073], [+0.130, +0.214] at N = 8. Original set: 2-hop intervals include 0; 3-hop [+0.023, +0.082], [+0.021, +0.064]. Accuracy at N = 8: 0.932 / 0.889 against 0.965 / 0.946 (J) | As A9 | As A9 | Q3, Q4 scored descriptively (t4 "G4 reading") | A tie in calibration on known chains. The README's "known chains tie" refers to accuracy by group inside the confabulation set | tighten |
| B5 | "The second fails: the gap to the generalist does not grow with N on either specialist set." (L456-457) | Tier 4, C6-tau against the generalist's best confidence score | t4r AURC tables. Original set, matched-budget generalists: gap 0.016 (N = 2), 0.021 (N = 8, mean of 3). Retrained set, matched budget: 0.076 [0.038, 0.126] (N = 2), 0.131 (N = 4), 0.120 (N = 8, "gap mean 0.1195", three seeds off zero). Retrained set, constant epoch seed 42: 0.050 / 0.031 / 0.055 (R) | Paired AURC, subject-clustered bootstrap; Q2's rule compares the N = 8 mean gap with the N = 2 gap plus its interval half-width | 1 generalist seed at N = 2 and 4, 3 at N = 8 (matched budget) | Q2 (t4 "Predictions") | On the retrained set against the matched-budget generalists the gap is larger at N = 4 and 8 than at N = 2; by my arithmetic it misses Q2's growth criterion by about 0.001 (0.1195 - 0.0763 = 0.043 against a half-width of 0.044). Q2 was registered for the original set, where the gap is flat | tighten |

## Table 7. Added after the audit: the sequential round trip (2026-11-30)

These rows were checked against the committed JSON by the author of the paper edit, not by the independent auditor
of Tables 1 to 6; no GPU rerun and no recomputation of the bootstrap. The claims are in the abstract, Section 6
("A sequential round trip") and Limitations ("Direction") of the current `04-main-paper.md`; they are not in the
audited snapshot, whose sentence "no experiment here exchanges latent messages in both directions" they supersede.
Evidence file throughout: `experiments/tier4/reciprocal.json` (**J**), `sets.{retrained,original}`;
preconditions in `reciprocal_pre.json` (**J**); queue jobs `20261130073610-8f81`, `-d43d`.

| id | Claim | Experiment | Evidence and check | Statistical support | Replication | Registration | Does not establish | Verdict |
|---|---|---|---|---|---|---|---|---|
| R1 | A sequential A to B to A embedding-space handoff solves chains that neither specialist nor either one-way handoff solves (0.978; 0.992 gold names; one-way and alone 0.000-0.003) | Tier 4, N = 2, `n2_joint_test3`, 624 chains (372 A-B-A, 252 B-A-B), retrained specialists, T = 1.5, oracle routing | `verdicts.H-R1`: soft-soft 0.9776, oracle 0.992, diff -0.0144 [-0.0376, 0.0]: matches. `verdicts.H-R4`: -0.0108 (A-B-A), -0.0198 (B-A-B): matches. Preconditions hold on 250 validation rows. Existing arms reproduced on 624 of 624 rows | Paired, subject-clustered bootstrap, 1,000 draws; interval inside the 0.05 margin | Fails on the original pair (R4) | Pre-registered before any new number, **partially**: the pooled soft, argmax and text accuracies on this split were already known (stated in the registration), so H-R1 and H-R5 were predictable; the order split, one-way arms and per-handoff shuffles were new | Simultaneous mutual conditioning; routed or gated round trips; N > 2; other bases or tokenizers; real data | Supported, primary set only |
| R2 | Both messages are used: shuffling either one drops accuracy to 0.04-0.05 | Same; shuffle-1, shuffle-2, shuffle-both, three derangement seeds | `verdicts.H-R2.diff`: +0.930 [0.8987, 0.9554], +0.9412 [0.9079, 0.9634]; per seed 0.917-0.949; both orders above zero: matches. `descriptives.shuffle-*`: the foreign message names the true entity on 0.029-0.069 of rows; accuracy without those rows 0.000-0.003 | Intervals far from zero on every seed and order | Holds on the original pair (+0.866, +0.875) | Pre-registered; not known beforehand | That the reader uses more than the top token of each message (H-R5 says it need not) | Supported |
| R3 | The soft handoff does not outperform argmax or text | Same | text-text and argmax-argmax 0.986, soft-soft 0.978; `verdicts.H-R5.diff` -0.008 [-0.0255, 0.0]; `H-R3` loss-2 minus loss-1 -0.0064 [-0.0204, 0.0] (predicted to fail, holds) | Soft is never above tokens; the interval's upper end is 0 | Original pair: -0.0032 [-0.016, 0.0085] | H-R5 registered as reported, not decisive | Whether soft helps calibration on a round trip (no gating or confabulation arm here) | Supported (a null result for the soft form) |
| R4 | The near-oracle result does not replicate on the original specialist pair | Same, original specialists, T = 2 | `verdicts.H-R1`: 0.9103 against 0.9728, -0.0625 [-0.1183, -0.0185]; `H-R4`: A-B-A -0.0914 [-0.1855, -0.025] fails, B-A-B -0.0198 holds: matches. text-text 0.913 | Interval crosses the 0.05 margin | | Replication set registered. The reading that the loss is the handoff names and not the soft form (text loses as much) is **post hoc** | Why the original pair loses; one specialist set per condition, no training seeds | Supported as a failure to replicate; the explanation is not established |

## Table 8. Added after the audit: entity vector (E2) and cache reuse (E3) (2026-12-02)

As Table 7: checked against the committed JSON by the author of the paper edit, not by the independent auditor; no
GPU rerun, no recomputation. The claims are in Section 2 ("One pass for a whole name is not demonstrated"), the
Conclusion, Limitations ("Neutral long context", "One pass per entity") and Appendix A.9 of the current
`04-main-paper.md`; none is in the abstract. Source note: `research/2026-12-02-channel-options-e2-e3.md`.

| id | Claim | Experiment | Evidence and check | Statistical support | Replication | Registration | Does not establish | Verdict |
|---|---|---|---|---|---|---|---|---|
| V1 | A single final-layer prompt state exposes the writer's next token (A2's head 0.981), but the tested readouts do not reliably recover the whole multi-token entity (0.045-0.052 against 0.90) or its length (0.420 against a majority rate of 0.438) | Tier 2, A2 writes, `joint_val_key` (908 rows, 200 held-out people), three fit seeds; job `20261202051352-12f9` | `experiments/tier2/entity_vector/pre.json` (**J**): `acc` 0.0453 / 0.0525 / 0.0494, `ok` false; `per_seed.0.descriptive`: `first_token_a2_head` 0.9813, `first_token_logistic.acc` 0.5356, `length_logistic.acc` 0.4196, `length_majority_rate` 0.4383; `n_classes` 1394, `lam` 1e-05; people disjoint: matches | None beyond three seeds; descriptive reads on seed 0 | Run 1 (0.010-0.014, job `20261202044733-d2a0`) was a build defect | Precondition pre-registered; amendments 1 and 2 committed before run 2. Void: no arm ran | That later-token identity is absent from the state: the probes are sample-starved (about 6 rows per class, lambda at the grid edge; first-token probe 0.536 against the head's 0.981) | Supported as a scoped negative |
| V2 | With neutral WikiText in front, the tier 4 specialists collapse (one-hop 0.864 to 0.175 / 0.122 / 0.095; joint 0.969 to 0.140 / 0.065 / 0.046 at 200 / 800 / 2,000 tokens), voiding the accuracy hypotheses of E3 | Tier 4, N = 8 retrained specialists, 800 one-hop and 800 joint rows, seeds 0-2; job `20261202051048-2e2d` | `experiments/tier4/cache_reuse.json` (**J**) `precondition.{onehop,joint}.{200,800,2000}`: own 0.1754 / 0.1217 / 0.0954 against 0.8638; `accuracy.joint.*.own` 0.1396 / 0.065 / 0.0462 against 0.9688; `holds` false everywhere: matches. A CPU `generate` check (20 rows) is in the note, not in a JSON | Seed ranges in `accuracy` | Not repeated on the original specialists | Precondition pre-registered | Why the specialists abstain (the note's reading is untested) | Supported |
| V3 | Reusing the un-fine-tuned base's cache, reader weights unchanged, recovers one-hop accuracy to 0.478 at 800 tokens (+0.356 [+0.331, +0.383]); full reuse saves 42-93% of reader prefill at 800-2,000 tokens; lower-half reuse saves 0.10 at 800 (H-K2 fails) | Same | `accuracy.onehop.800.base-all` 0.478 [0.464, 0.493]; `cost.onehop.800.base-all` -0.3558 [-0.3828, -0.3305] (own minus arm; sign flipped in the paper); `timing.*.saving` base-all 0.416 / 0.818 (800, batch 1 / 8), 0.872 / 0.929 (2,000); `verdicts.H-K2` fails, `saving_800` 0.097 / 0.096: matches | Paired, subject-clustered bootstrap, 1,000 draws; timing medians on 64 rows | Seeds vary passage and shuffle, not weights | Recovery exploratory (the hypotheses it would bear on are void); H-K2 pre-registered | Which mechanism (representation or attention disruption); system-level speed-up (source prefill and transfer not timed); that a reused cache is semantically usable | Supported as exploratory |

## Findings

Every claim whose verdict is not "supported as worded", most serious first. Line numbers are in
`writeup/04-main-paper.md`.

1. **Per-query cost (A15, L37; C8, L849; body L694-696): contradicted.** The 1.7B generalist's committed timings
   are 0.012-0.014 s per query on 2-hop chains at batch 128 in all 17 calibration files
   (`freeze/tier4/compose/c1calib*.json`, `files.*.timing.s_per_query`), not 0.02-0.03 s. The composed system's
   0.012 s is in no committed file; the gitignored local copies give 0.0105 s at N = 2 under oracle routing,
   0.0147 s at N = 2 with the trained router and 0.025-0.029 s at N = 8. On these numbers the two are level at
   N = 2 and the composed system is about twice as slow at N = 8, which is what prediction (C7) said.
   Recommended: delete "and cheaper per query" from the abstract and "and per query" from the conclusion.
   Replace L694-696 with: "Per query the composed system is not cheaper: at batch 128 on 2-hop chains it takes
   0.011-0.015 s at N = 2 and 0.025-0.029 s at N = 8, against 0.012-0.014 s for the 1.7B generalist at every N.
   Our prediction of a 1.5-2.5 times slowdown holds at N = 8." Commit the composed timing files first, and
   correct t4 lines 314-316 and A.7's "(5) Cheaper per query" row.
2. **"On our synthetic tiers" (C6, L846-847): contradicted by the paper's own tier 2 result.** Tier 2 is a tie at
   the calibration-chosen T ([-0.033, +0.001]) and a loss of 0.125 at the registered T. Recommended: "at tier 4
   the soft handoff is better calibrated than text gated on the writer's confidence by 0.05-0.06 AURC on chains
   that may contain an unknown entity; at tier 2 the two tie".
3. **The compute exclusions (S6, L96-98): contradicted in part; and "about 318 GPU-hours ... give five results"
   (A1, L22) understates.** The third seeds of C, L768 and the train-time shuffle are recorded (46.13 h), and the
   post-freeze ledger (69.17 h: those seeds, the 7B check and ladder, n-best, inhibition, tier 4 follow-ups) is
   missing from the paper's list. Results (1), (4) and the inhibition follow-up in the abstract depend on that
   work. Recommended, L22: "about 318 GPU-hours to the 2026-11-03 freeze and about 77 after it, on one RTX 6000".
   L96-98: "That total excludes later work: the tier 4 selection-rule rerun (8.1 GPU-h); 69.2 h of queued jobs
   from 2026-11-28 (third C2C seeds 46.1, the 7B check and ladder 18.5, n-best 2.8, tier 4 follow-ups 1.4,
   inhibition 0.4); the free-form C2C split (3.5 h wall); and the full-data LoRA and the third seeds of
   self-fusion and the rank-32 LoRA, whose spend is not recorded." Also say that about 106 of the 318 GPU-h are
   measured and the rest are README figures, derived values and one residual.
4. **"Best-calibrated arm at every N, ahead ... by 0.05-0.06 AURC" (A9, L33-34; body L451, L470): four unstated
   conditions.** The figure is under oracle routing (0.03-0.06 under the trained routers that the sentence
   names), on the retrained specialists, on the confabulation set, and against text gated on the writer's
   confidence. On known-only chains the soft arm gated on the reader's margin is worse calibrated than C6-tau
   at N = 4 and 8 (for example [+0.031, +0.073] on 2-hop chains at N = 8), so L470's "On known chains the two
   arms tie" (B4) is wrong for calibration. Recommended, abstract: "On chains that may contain an unknown entity
   the soft mixture handoff is better calibrated than text gated on the writer's confidence at every N, by
   0.05-0.06 AURC under oracle routing (0.03-0.06 with the trained routers); on known-only chains it is worse
   calibrated at N = 4 and 8." L470: "On known chains inside the confabulation set the two arms' accuracies are
   close; on the known-only test chains the soft arm's AURC is worse at N = 4 and 8."
5. **"The edge belongs to the channel" (A10, L34): over-attributed.** With the gate held fixed the channel is
   worth 0.02-0.035 AURC under the reader's margin and about 0.01 under the writer's confidence; the remaining
   0.03-0.035 of the headline gap is the gating signal, the part that carries to 7B. Recommended: "about half of
   that gap is the channel (0.02-0.04 with both arms gated on the reader's margin) and half is gating on the
   reader; it is not better confidence in the specialists". Add the paired interval for soft/reader minus
   text/reader to the committed summaries; none exists.
6. **"65-129% of its gain" (A2, L23-24; S1, L64-65; C1, L841): the denominator and the list of controls.** The
   reference gain is our projector retrained on 10% of the data, not C2C's released gain; the 65% arm is the one
   control not shown non-inferior; OpenBookQA is excluded. In S1 the listed controls are not the ones that
   produce the range. Recommended, abstract: "controls without the sharer's content or without the sharer
   recover 65-129% of the gain of a projector retrained on 10% of the data (two decision benchmarks, three seeds
   per arm); at full data a rank-32 LoRA on the receiver recovers 96% and 82% of the released gain on one seed".
   S1: "Self-fusion, a train-time shuffle of the sharer and receiver-only LoRAs (one at matched parameters, one
   at 4%), which recover 65-129% ...; and a self-two-stage text baseline". C1: "for our 0.6B / 0.5B pair most of
   the gain of a projector retrained at a 10% budget survives removing the sharer, and on one full-data seed
   82-96% does".
7. **"A second direction of inhibition adds nothing measurable" (A19, L40-41; C10, L849-851).** True on the
   registered interference score. The writer's direction lowers confabulation AURC from 0.303 to 0.227
   (-0.077 [-0.090, -0.063], HI-5 in `experiments/tier2/inhibition/summary.json`). Recommended: "a graded gate,
   and a second direction of inhibition, add nothing measurable on the interference score; the writer's
   direction does lower confabulation AURC (0.303 to 0.227)".
8. **"Neither does the composed system's calibration gap to the generalist" (A11, L34-35; B5, L456-457).** On
   the retrained set against the matched-budget generalists the gap is 0.076 at N = 2 and 0.131 / 0.120 at
   N = 4 / 8, and misses the registered growth criterion by about 0.001. It is flat on the registered (original)
   set and against the one constant-epoch seed. Recommended, L456: "the gap to the generalist does not grow with
   N on the registered specialist set; on the retrained set it is larger at N = 4 and 8 than at N = 2 against
   the matched-budget generalists and misses the registered criterion narrowly". Abstract: add "on the
   registered specialist set". Also split the abstract sentence so that "pre-registered" attaches only to the
   generalist gap; no prediction registered growth of the soft arm's edge.
9. **Accuracy range and arm (A7, L30-32).** 0.947-0.978 is the text handoff; the soft handoff that carries the
   calibration claim scores 0.916-0.973 (0.916-0.945 at N = 8, below the passing generalist's 0.954).
   Recommended: "the text handoff scores 0.947-0.978 (the soft handoff 0.916-0.973)".
10. **"Ties it at tier 2" (S4, L74-75).** The tie is at a post hoc, calibration-chosen T. Recommended: "and ties
    it at tier 2 once T is chosen for calibration (exploratory; at the registered T text is ahead by 0.125)".
11. **0.944 against 0.112 (A6, L29-30).** Different splits and specialists. Recommended: "composes two
    specialists at 0.944 [0.931, 0.957] on a fresh split with nothing trained; on the split where a trained
    mid-layer bridge reaches 0.112 it scores 0.93-0.96". Say once that writer and reader are fine-tunes of one
    base model.
12. **"At chance at every tested layer and position" (A4, L25-26) and "carries one decision" (C2, L841-842).**
    Four late blocks and two positions were probed; units accuracy is 0.11-0.14 with no interval. Recommended,
    abstract: "the second near chance (0.11-0.14 against 0.10) at the four late layers and two positions
    probed". Conclusion: "One writer pass linearly exposes one decision".
13. **"One writer step per later decision recovers it" (A5, L26-27).** Recommended: "after one writer step the
    second digit is readable at 0.917; a bridge trained on that step reaches 0.526 against text's 0.958".
14. **"One scalar" and "does not give it more" (C4, C5, L844-846).** Recommended: "the reader takes the top
    token and that token's mass at each name position; no dependence on the other tokens was resolved, apart
    from a small one at N = 8, and sending whole candidate names with their weights does not improve
    calibration, though it recovers answers on the 3% of rows where the right name is second or third".
15. **Ladder sentence (B2, L560-566).** "0.05-0.07" should be "0.05-0.08" (the committed range is 0.045-0.078).
    Add that the 1.7B and 4B rungs also fall below the 0.60 precondition of the main check and are read under
    the ladder's own 0.30 bar.

No claim is "not traceable" in full. Parts of four claims rest on README prose with no machine-readable row in
the repo: the trained mid-layer bridge's 0.112 (A6), the step bridge's 0.526 and the single-pass bridge's 0.003
(A5, C2), the probe table for blocks 23 and the next-token position (A4), and the composed per-query timing (A15).

## What was not checked

- No per-item recomputation. `scripts/analysis/verify_per_item.py` was not run; the match it reports is the one
  recorded in `experiments/per_item/README.md` on 2026-11-29. Summaries were compared with the paper, not
  rebuilt.
- The ladder's `reading-*.json` files and `curves-test-*.json` for r06, r17, r4 and s06 were not opened; B2 was
  checked against the README table. P2's `gates.json` (0.524) was not opened.
- The 7B intervals for G_text and G_soft, and the S-gold intervals, were read from the README, not from the
  curve files.
- Tier 1 and tier 3 numbers in A17 and A20 (dead gate, H3, the vision precondition, the matched-compute
  generalist) were checked against README text only.
- Registration timing was taken from the README headings and A.7; commit dates were not compared with result
  dates, except that `select.json` is stated to be committed at `f161b46` before the inhibition test split.
- The two "contradicted" timing figures come from single wall-clock passes; whether the composed timing includes
  model loading or router time was not established from the code.
- The paired interval for the soft arm against text with a combined gate, against text gated on the reader, and
  against text with a writer that may say "unknown" does not exist in a committed file and was not computed.
- Sections of the paper outside the Abstract, Scope and framing, and Conclusion were read but not audited line by
  line; Related work, the tables and the figures were not checked.
- arXiv was not re-searched for the four claimed gaps; this task makes no gate decision.

## Status of the findings (updated 2026-11-30)

All fifteen findings but one are applied to the current `04-main-paper.md`, each after the number was checked
against its artifact:

- Same day as the audit: 1 (per-query cost; erratum in `experiments/tier4/README.md`, summary in
  `experiments/tier4/timing_per_query.json`), 2, 3, 7, 10, 12, 14, 15.
- After external review of this matrix: 4 (conditions on the calibration edge; known-only chains), 5 (channel
  against gating signal), 6 (the 65-129% denominator and the list of controls), 9 (text and soft accuracy ranges),
  11 (0.944 and 0.112 are on different splits), 13 (what one writer step recovers).
- Open: 8 (the gap to the generalist on the retrained set misses the registered growth criterion narrowly; the
  margin is the auditor's arithmetic, not a stored value).

Added after the audit and not in the tables: the Limitations line on direction now distinguishes the one-way
embedding handoff from the peer output ensemble; the inhibition paragraph is renamed "dual-signal gating of a one-way
handoff" with post hoc paired AURC comparisons (`experiments/tier2/inhibition/aurc_pairs_posthoc.json`); the
reader-size ladder is described as exploratory and void under the main check's accuracy gate.

Added 2026-11-30: the sequential round trip (A to B to A) has its own rows in Table 7.
Added 2026-12-02: entity vector (E2) and cache reuse (E3) have their own rows in Table 8.
