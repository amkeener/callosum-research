# Tier 4: N frozen domain specialists against a generalist, N in {2, 4, 8}

Plan: `specs/plan/plan-adw-phase4-tier4.md` (gate G4). This file is step 9, the pre-registration: it was committed on
2026-11-01 before any composition number (step 11) or generalist confidence number was read. Sections marked
**measured** hold numbers that already existed when it was written (specialists, routers, landmarks, the matched
generalists' recall); everything under "Predictions" is a bet. Results land in "Results" below as the chains finish.

Data: `configs/data/tier4.yaml` (f = 0.7: 700 entities x 4 facts per domain, 770 chains per ordered pair at every N).
Specialists `configs/tier4/specialist_d{0..7}.yaml`; routers `router_n{2,4,8}.yaml`; generalists
`c1cot17-n{2,4,8}.yaml` (budget = measured S(N), passed on the stage line) and `c1cot4b-n8.yaml` (9 GPU-h cap,
matched-budget save at S(8)). Scratch on dl385: `./scratch/tier4/` (runs/, compose/, results.jsonl).

## Recorded branch: quality (step 1, 2026-10-31)

Tier 2's C1-CoT calibration (`c1cot_calib_s42.json`, confab_fresh): paired AURC difference C1-CoT - C6-tau =
[+0.0025, +0.0223], off zero, so the plan's pre-registered rule selects the **quality** scoping. It rests on tier 2's
seed 42 (s43/s44 are reported when they land, never used to re-select). The cost-scaling predictions are kept below,
marked unrun; they become the reading if the null rule fires.

## Measured before pre-registration

### Specialists (step 7; B3r recipe, pure fp32, early stop inline >= 0.95 AND id >= 0.85, cap 0.6 GPU-h)

| domain | inline_test | id_test | unknown_test ("unknown") | leakage max on other domains' id_test | GPU-h |
|---|---|---|---|---|---|
| d0 | 0.973 | 0.869 | 0.435 | 0.001 | 0.232 |
| d1 | 0.989 | 0.857 | 0.445 | 0.001 | 0.264 |
| d2 | 0.988 | 0.897 | 0.380 | 0.002 | 0.175 |
| d3 | 0.985 | 0.851 | 0.330 | 0.002 | 0.205 |
| d4 | 0.972 | 0.852 | 0.395 | 0.002 | 0.117 |
| d5 | 0.950 | 0.893 | 0.235 | 0.000 | 0.176 |
| d6 | 0.983 | 0.909 | 0.385 | 0.001 | 0.117 |
| d7 | 0.977 | 0.861 | 0.445 | 0.001 | 0.118 |

Writer gate (inline >= 0.95) holds for all eight. Leakage floor (<= prior + 0.01) holds. Sum = 1.404 GPU-h.
The recall bar for a generalist is each row's id_test and inline_test minus 0.02 (`c1cot4b-n8.yaml` early_stop).

### Routers (step 10) and S(N)

| N | run | router_test top-1 (all rows) | on rows with a known subject | on "none" rows (unknown subject) | GPU-h |
|---|---|---|---|---|---|
| 2 | router-n2 s42 (fp16, 5 ep) | 0.838 (n = 8184) | 0.9999 (6684) | 0.116 (1500) | 0.059 |
| 4 | router-n4 s42 (fp16, 5 ep) | 0.879 (n = 10000) | (split pending collect) | | 0.203 |
| 8 | router-n8 s42-44 | pending (rest4) | | | 0.703 (budgeted, see incident) |

The trained router learns every owner but not "none": the "none" training rows are the domains' unknown-train
names, the test's "none" rows are names nobody trained on, and a router cannot know a name is unknown without having
seen it. So under a trained router an unknown hop-1 subject is routed to some domain and abstention falls to the
specialist's confidence, exactly as under the oracle (which routes unknowns to a seeded random domain). Reported as a
result; (Q7)'s top-1 is read on the known-subject rows and the "none" recall is reported beside it.

**S(N)** = specialists d0..d(N-1) + router(N) (`tier4/s_of_n.json`, plan D3): **S(2) = 0.5548, S(4) = 1.0796,
S(8) = 2.1074 GPU-h**. These set the 1.7B generalists' budgets (step 12).

**Incident, router N = 8 (2026-11-01):** the fp16 + GradScaler run reached 1.0 on router_test at step 3500 of 4880,
then went non-finite (loss nan from step 3440, scale -> 0; 1447 non-finite steps). chain.sh flagged it (rc 8) and the
stage stopped before s43/s44. The N = 8 router is retrained pure fp32 (as the specialists; never bf16 on Turing) with
`budget_gpu_hours: 0.7031`, the GPU-h the fp16 run cost and the router(8) term already inside S(8): S(8) stays the
measured number and the router gets exactly the compute it was charged (about 2.4 fp32 epochs; the fp16 run was at
0.9975 by epoch 2.5). N = 2 and N = 4 finished clean at fp16 and stand.

### Landmarks (step 8, oracle routing, `compose/landmarks_n{N}.json`) and gate P0

| N | c6o joint_test2 / test3 | C2 test2 / test3 | shuffled test2 / test3 | C6 test2 | C3-argmax test2 | agreement c6 = c3argmax |
|---|---|---|---|---|---|---|
| 2 | 0.993 / 0.973 | 0.002 / 0.000 | 0.009 / 0.005 | 0.979 | 0.979 | (pending collect) |
| 4 | 0.989 / 0.991 | 0.002 / 0.003 | 0.002 / 0.005 | 0.977 | 0.978 | |
| 8 | 0.987 / 0.985 | 0.002 / 0.001 | 0.003 / 0.000 | 0.968 | 0.968 | 0.9985 |

P0 holds at every N on joint_test2: C2 <= 0.02, shuffled <= 0.02, c6o >= 0.9 x the final-hop specialists' recall.
C3-argmax = C6 (tier 2's F1 check repeated). The hop-1 writer step accuracy is 0.978 at N = 8.

**Incident, 3-hop rows:** the first landmarks run scored C6 / C3-argmax / shuffled at 0.000-0.006 on joint_test3
because the hop-2 writer prompt ended at "the <noun> of <x>" and the specialists emitted eos there; they only continue
the possessive "<x>'s <noun>" (fix `5933db2`). c6o's final-hop numbers above stand (true intermediates as text); the
3-hop C6 / C3 landmark rows are rerun first in `stages/rest4.txt`.

### Generalist recall check (step 12, the 1.7B at matched budget S(N), seed 42; selected on n{N}_joint_val)

| N | budget GPU-h | steps (epochs) | joint_val | id_test per domain | inline_test per domain | bar (spec - 0.02) |
|---|---|---|---|---|---|---|
| 2 | 0.555 | 2427 (4.8) | 0.912 | 0.717, 0.754 | 0.980, 0.979 | id 0.849 / 0.837; inline 0.953 / 0.969 |
| 4 | 1.080 | 4032 (3.6) | 0.914 | 0.709, 0.731, 0.745, 0.723 | 0.969, 0.973, 0.976, 0.970 | id 0.831-0.877; inline 0.952-0.969 |
| 8 | 2.107 | 7113 (2.7) | 0.898 | 0.553-0.579 | 0.942-0.968 | id 0.831-0.889; inline 0.930-0.969 |

**The 1.7B fails the recall bar on id_test (held-out phrasing of a one-hop fact) in every domain at every N**, by
0.10-0.15 at N = 2 and 4 and by about 0.30 at N = 8 for seed 42, while passing inline_test (writer recall) within
0.02 at N = 2 and within 0.035 at N = 8. **Seed 43 at N = 8 (landed 10:35 UTC, after the predictions below were
written but before any composition number): id_test 0.807-0.847, inline 0.958-0.966, joint_val 0.904**: it misses
the bar by 0.01-0.05 in six domains and passes two (d5, d7). The selected checkpoint's one-hop recall is strongly
seed-dependent (the 1.7B's recall curve is not monotone, below), so the N = 8 recall reading is "fails, by a
seed-dependent margin"; the per-seed numbers are reported, never the best seed. Its recall curve is not monotone: at N = 4 the id_test mean was 0.846 at step 3000 (near
the bar) and 0.726 at the selected step 4000; at N = 8 it was 0.763 at step 5000, 0.474 at 6000, 0.564 at 7000. The
checkpoint that joint_val selects trades one-hop recall for chain accuracy. Per the plan, **the 1.7B has no
composition score at any N; the cell reads "did not hold the facts at matched compute"**, and (C6) is already false.
Its confab AURC is still measured and reported descriptively (stage calib4), labelled as a generalist that failed the
recall check, so the tier 2 comparison is visible but not claimed. G(1.7B) is read from the recall curves as a lower
bound (the bar was not reached within S(N)); the 1.5x contingency run is not launched because the resumable
checkpoint is discarded at the end of a run and a fresh 1.5x run would cost 3.2 GPU-h, more than the 4B's
matched-budget checkpoint tells us for free.

### Owner revision (Ender, 2026-11-01, after the recall check and before any composition number was read)

**The matched-budget 1.7B was starved by construction.** At tier 2 the same 1.7B and recipe held both domains
(recall 0.98) at budget (ii) = 1.86 GPU-h. Tier 4's S(2) is 0.555 GPU-h because the specialists early-stopped at
0.12-0.26 GPU-h each. "Fails at every N" is therefore a statement about the budget rule, not about N. The
matched-budget rows stay, labelled "fails recall at matched budget", and a **constant-epoch 1.7B series** becomes the
main comparison:
- N = 2 trains to the recall bar (early stop on every domain's id_test and inline_test at specialist - 0.02; cap
  3 GPU-h): its GPU-h is G(2), its epochs over the rows set E (`configs/tier4/c1cot17e-n2.yaml`).
- N = 4 and 8 train for E epochs over their fact rows, one seed each, with the joint chains capped at 1,540 rows
  (N = 2's total, a seeded sample stratified over the first-handoff pair), so cost grows with the facts, not with the
  12x / 56x pairs (`c1cot17e-n4.yaml`, `c1cot17e-n8.yaml`, `scripts/dl385/_tier4_queue_const_epoch.py`).
- Stated as a compute overmatch against S(N). It asks whether a 1.7B holding N domains loses recall or composition
  at a budget where it is not starved: recall falling with N at constant epochs is the capacity effect the hypothesis
  predicts; recall holding means the compute-matched arm ties and tier 4 reads as a cost study.
- Checkpoint selection for these runs: the checkpoint that passes the recall bar first, joint_val as the tiebreak
  (`train.select_gate`); joint_val alone had picked checkpoints trading one-hop recall for chain accuracy (N = 4:
  0.846 -> 0.726). The matched-budget runs keep their joint_val selection (their intermediate checkpoints are gone);
  stated.
- About 13 GPU-h; runs in the calib4 hook before the D0 update event and the 4B.

**Specialists' weak explicit "unknown" (0.24-0.45) is accepted and reported**, with one check: C6-tau never used an
explicit "unknown" at tier 2 (B2's was 0.19, A2 had none); it abstains on the specialist's confidence. Each specialist's
confidence on known against unknown subjects is scored by AUC (`scripts/dl385/_tier4_spec_conf.py`, bar 0.85 on the
best score, per specialist). Below the bar, that specialist is retrained with more unknown rows (about 1.5 GPU-h for
all eight); above it, nothing changes.

**The N = 2 calibration edge from tier 2 is small** (0.012 AURC, [+0.0025, +0.0223], partly an accuracy difference)
and is reported as such. The tier 4 question is whether it grows with N; if it does not, "specialists' confidence is
slightly better calibrated than a generalist's" is the honest result.

**Routing adds no abstention of its own** (the trained router routes unknown subjects to a domain, 0.116 "none"
recall at N = 2); abstention falls to the specialist's confidence at every N, as under the oracle. Stated in every
routed comparison. **The 4B's matched-budget checkpoint at S(8)** is subject to the same starvation and is expected
to fail recall; the 4B trained to the bar is the row that counts.

## Predictions (written before the composition and calibration numbers)

Common, both branches:
- (P0) holds at every N: **measured, true** (above).
- (C7) Inference cost per query: composed = h x 0.6B passes (+ the router) against one 1.7B / 4B pass with CoT
  tokens, in tokens/s and wall-clock on the RTX 6000. Predicted: the composed system is 1.5-2.5x the 1.7B's wall-clock
  per 2-hop query and under the 4B's.

Quality branch (the recorded one):
- (Q1) N = 2 replicates tier 2: C6-tau / oracle AURC on n2_confab below C1-CoT-1.7B's, paired subject-clustered CI
  excluding 0. Predicted: yes, difference about -0.01 to -0.03. **Caveat recorded now:** the 1.7B failed recall, so the
  comparison is descriptive; the 1.7B's confab accuracy is expected to be lower than C6-tau's, which inflates its AURC.
- (Q2) The gap grows with N (N = 8 gap, mean of three seeds, exceeds the N = 2 gap by more than the N = 2 CI
  half-width; CI off zero on all three seeds). Predicted: yes, but for the "wrong" reason: the generalist's recall
  collapse at N = 8 dominates, so the gap is a recall gap, not a calibration gap. Reading rule: report the gap also at
  matched accuracy (selective accuracy at the coverage where the two arms' accuracies cross), which is the honest
  calibration comparison when recall differs.
- (Q3) Gap larger on 3-hop than 2-hop confab rows at N = 8. Predicted: yes.
- (Q4) C6-tau's advantage largest on rows unknown at hop 2 or 3. Predicted: yes.
- (Q5) The 4B narrows the N = 8 gap, CI still off zero (s42 only). Predicted: the 4B reaches the recall bar within its
  cap (early stop fires between 4 and 7 GPU-h) and narrows the gap to about half; its matched-budget checkpoint at
  S(8) = 2.1 GPU-h fails recall like the 1.7B.
- (Q6) Accuracy parity: C6-tau / oracle on joint_test2 within 0.03 of C1-CoT-1.7B at every N where the 1.7B passes
  recall. No such N; reported descriptively. Predicted C6 / oracle joint_test2: 0.979 / 0.977 / 0.968 (measured
  landmarks); predicted 1.7B joint_test2: 0.90 / 0.90 / 0.87.
- (Q7) Router >= 0.98 top-1 at N = 2 and >= 0.95 at N = 8 on known-subject rows: predicted yes (0.9999 at N = 2
  measured). Routing errors <= 1/3 of composed errors at N = 8: predicted yes. "none" recall at N = 8: predicted
  below 0.2 (0.116 at N = 2 measured).
- (Q8) C6-tau AURC <= C3-soft AURC at every N (tier 2's ordering): predicted yes at every N, by 0.005-0.02.
- Null rule: if the N = 8 gap's CI includes 0 on 2 or more of 3 seeds, the quality advantage does not scale.

Cost-scaling branch (unrun; becomes the reading only if the null rule fires):
- (C1) accuracy parity within 0.03 where the 1.7B passes recall (no such N).
- (C2) S(N) linear: measured 0.55 / 1.08 / 2.11 (ratio 1 : 1.95 : 3.80; the specialists got cheaper per domain
  as early stop fired sooner, so slightly sub-linear).
- (C3) G(1.7B) >= linear: predicted "> S(N)" at every N (bar not reached); G(4B, N = 8) about 4-7 GPU-h.
- (C4) b about 0.4 GPU-h (one specialist retrain + router refit): predicted 0.25-0.45.
- (C5) K = S / (G - b): with G a lower bound, K is an upper bound; predicted K(8) < 2.1 / (2.1 - 0.4) = 1.2 against
  the 1.7B and about 0.4 against the 4B. Falsifier G <= b: predicted not to fire.
- (C6) the 1.7B passes recall at N = 2 and 4: **false (measured)**.

## Chains and order (dl385)

`stages/specialists4.txt` (done 2026-10-31 20:05 UTC), `routers4.txt` (N = 2, 4 done; N = 8 failed, see incident),
`queue_generalists4.txt` (wrote S(N), launched the generalists: n2, n4, n8 s42 done; s43 running at the time of
writing), `landmarks4.txt` (done, P0 passed), then **`rest4.txt`**: s43 eval, 3-hop landmark rerun, routers N = 8
s42-44 (fp32), `compose4.txt`'s lines, n8 s44, hooks for `calib4.txt` / `upgrade4.txt` if built by then, and the 4B
last (9 GPU-h cap).

## Results

Tables: `experiments/tier4/results.md` (generated by `collect.py --pull`; `summary.jsonl` holds every eval row's mean
and range). This section carries the readings; numbers below are from the 14:10 UTC pull (compose4 landed; the
generalists' calibration, the constant-epoch series, the update event and the 4B are pending).

### Composition (step 11, landed 2026-11-01 14:10 UTC)

| N | C6 / oracle test2 / test3 / confab | C3-soft (T = 2) / oracle | C6 / router s42 test2 | router top-1 hop 1 / hop 2 | routing share of composed errors (C6, test2) |
|---|---|---|---|---|---|
| 2 | 0.979 / 0.913 / 0.696 | 0.975 / 0.910 / 0.807 | 0.978 | 0.999 / 0.995 | 0.054 |
| 4 | 0.977 / 0.960 / 0.642 | 0.971 / 0.934 / 0.763 | 0.976 | 1.000 / 0.989 | 0.042 |
| 8 | 0.968 / 0.934 / 0.636 | 0.950 / 0.881 / 0.742 | 0.957 (s42), 0.951 (s43) | 0.993 / 0.974 (s42) | 0.264 (s42), 0.347 (s43) |

C3-argmax = C6 at every N (row agreement 0.998-1.0 on test2). Shuffled floors stay at 0.002-0.009 on the chain
splits.

**How T was chosen, and why accuracy holds at T = 2 here (Ender 2026-11-02, item 1).** T is chosen per N from
{0.5, 0.7, 1, 1.5, 2} by the AURC of C3-soft gated on the final reader's margin on n{N}_conf_val (val subjects, half
unknown; `_tier4_risk_coverage.py select-t`, `compose/T_n{N}.json`), never on accuracy and never on a scored split:
the tier 2 methods lesson (T chosen on val accuracy landed near the worst calibration). conf_val AURC at N = 2 falls
monotonically, 0.130 / 0.123 / 0.111 / 0.086 / 0.064 at T = 0.5 / 0.7 / 1 / 1.5 / 2, so T = 2 is the grid's top.
**The eval-only extension to T = 3 and 4 (`compose/tsweep/`, landed 03:15 UTC Nov 3) shows T = 2 is the optimum,
not a truncation:** conf_val AURC 0.236 / 0.204 / 0.284 at T = 3 and 0.47 / 0.44 / 0.50 at T = 4 (N = 2 / 4 / 8),
with known-chain accuracy collapsing to 0.67 / 0.67 / 0.56 at T = 3 and 0.08-0.10 at T = 4; the renormalised name
mixture tolerates T = 2 and no more. At tier 2, T = 2 cost accuracy (joint_val_key 0.644 against 0.960 at T = 0.5; the
exploratory sweep's AURC optimum was T = 1.5 at 0.861 accuracy). Here known-chain accuracy at T = 2 is 0.975 / 0.971
/ 0.950 on joint_test2 against C6's 0.979 / 0.977 / 0.968, within 0.02 at N = 2 and 4. The difference is the
handoff's construction, recorded in the plan (step 11): tier 4's soft handoff drops the writer's eos mass and
renormalises over the name tokens, so the mixture the reader sees always lies inside the simplex of name embeddings
and a hotter softmax only flattens it among names; tier 2 put the eos mass on a leading-class codebook vector, so a
hotter softmax moved mass onto a non-name direction and the reader lost the name. The writers are also more
confident here (hop-1 step accuracy 0.97-0.98, so the argmax name keeps most of the mass even at T = 2). The one
place T = 2 does cost accuracy is 3-hop chains at N = 8 (0.881 against C6's 0.934): two flattened handoffs compound.

**AURC on confab, oracle routing (lower is better; paired subject-clustered 95 % CIs):**

| N | C6-tau (writer logp_sum, pre-registered) | C6 best score (final_logp, post hoc) | C3-soft / final_margin (pre-registered) | C3-soft - C6-tau |
|---|---|---|---|---|
| 2 | 0.151 [0.128, 0.176] | 0.090 | 0.039 [0.032, 0.047] | [-0.133, -0.092] |
| 4 | 0.195 [0.172, 0.220] | 0.121 | 0.060 [0.050, 0.071] | [-0.158, -0.114] |
| 8 | 0.197 [0.177, 0.219] | 0.128 | 0.069 [0.059, 0.079] | [-0.146, -0.110] |

*Corrected 2026-12-04 (crosswalk follow-up, chunk C): the N = 8 C3-soft AURC was printed 0.070 [0.059, 0.080] here and as 0.070 throughout this README; per-item 0.069478 [0.058898, 0.079488], rounded once is 0.069 [0.059, 0.079]. Routing share at N = 2 / 4 (chunk D): the text handoff is 0.017-0.054, the soft reaches 0.067 (N = 2, original set); first printed 0.02-0.05 for both.*

**Readings so far:**
- (Q6) C6 / oracle holds 0.968-0.979 on 2-hop chains at every N, a 0.011 decline from N = 2 to 8; 3-hop 0.913-0.960.
  The generalist side of parity waits on the constant-epoch series (the matched 1.7B has no composition score).
- (Q7) Router top-1 on known subjects 0.989-1.000 at hop 1 at every N (corrected 2026-11-28: 0.993 was router seed 42
  alone at N = 8; seeds 43 / 44 give 0.989 / 0.998, `results.md`; the bar was >= 0.95 at N = 8): holds. Routing errors as a share of composed
  errors at N = 8: 0.264 (s42) and 0.347 (s43), astride the 1/3 bar; s44 pending. Routing adds no abstention of its
  own (the "none" class is not learned).
- **The 2x2, channel x gating signal, plus a combined gate (Ender 2026-11-02, item 2; confab, oracle routing, AURC,
  eval only; `results.md` has the CIs and selective accuracies):**

  | N | text / writer conf. (= C6-tau) | text / reader margin | text / combined (writer + reader log-prob) | soft / writer conf. | soft / reader margin | soft / combined |
  |---|---|---|---|---|---|---|
  | 2 | 0.151 | 0.103 | 0.083 | 0.133 | **0.039** | 0.062 |
  | 4 | 0.195 | 0.136 | 0.102 | 0.176 | **0.060** | 0.076 |
  | 8 | 0.197 | 0.141 | 0.105 | 0.180 | **0.069** | 0.081 |

  Every paired difference against C6-tau is off zero (`results.md`). Reading: (i) the gating signal matters more
  than the channel for text, and the channel matters more than the signal for soft: the reader's margin beats the
  writer's confidence in both channels (by 0.05-0.06 for text, by 0.09-0.12 for soft), and soft beats text under
  either gate (by 0.02 under the writer's confidence, by 0.06-0.08 under the reader's margin); (ii) the combined
  gate helps text (0.083 / 0.102 / 0.105, its best gate) and hurts soft (0.062-0.081 against 0.039-0.069), because
  the writer's confidence, which cannot express doubt (no "unknown" in its vocabulary), only dilutes a reader margin
  that already carries the doubt the soft handoff delivered; (iii) the ordering is the same at every N. The
  pre-registered cell, text / writer, is the worst of the four at every N.
- **Tier 2 re-scored at a calibration-chosen T with the same 2x2 (item 3; `scripts/dl385/_tier2_rescore_2x2.py`,
  `experiments/tier2/rescore_2x2.json`; confab_fresh, n = 2000, A2 / B2 seed 0; T* by 2-fold cross-fitting on
  person clusters, because tier 2 has no val split with unknown people; both folds chose T* = 1.5):**

  | tier 2, confab_fresh | text / writer conf. (C6-tau) | text / reader margin | text / combined | soft / writer conf. | soft / reader margin | soft / combined (rank) |
  |---|---|---|---|---|---|---|
  | T* = 1.5 (cross-fit) | 0.178 [0.152, 0.209] | 0.505 [0.462, 0.547] | 0.178 (log-prob) / 0.256 (rank) | 0.176 | **0.162** [0.140, 0.186] | 0.157 [0.137, 0.181] |
  | T = 0.5 (tier 2's accuracy-chosen T) | 0.178 | 0.505 | same | 0.174 | 0.303 | 0.197 |
  | accuracy at T* / T = 0.5 | 0.480 | | | 0.548 / 0.511 | | |

  Paired, T*: soft / reader - text / writer = [-0.033, +0.001] (a tie, soft ahead by a hair); text / reader -
  text / writer = [+0.30, +0.35] (B2's final margin carries nothing on unknown people, AURC at chance, the tier 2
  finding); soft / combined - soft / reader = [-0.013, +0.001]. So at tier 2 the writer's confidence was the only
  signal in the text channel, and a calibration-chosen T made the soft channel's reader margin as good as it
  (0.162 against 0.178), where the accuracy-chosen T = 0.5 had left it at 0.303. At tier 4 the same 2x2 reads
  differently in one cell: the reader's margin is informative even in the text channel (0.103-0.141) and best of all
  in the soft channel (0.039-0.069). The two tiers agree that the soft channel at a calibration-chosen T matches or
  beats confidence-gated text; they differ on whether the final reader's own margin is a signal at all, which is a
  property of the reader (tier 4's specialists were trained with "unknown" rows at 10 % and are read through name
  tokens; tier 2's B2 answered "unknown" on 0.19 of unknown people and its margin was at chance).
- **The composed side on the retrained specialists (`compose_u/`, landed 05:48 UTC; `results.md`, section
  "Retrained specialists"):** known-chain accuracy unchanged (C6 0.966 / 0.978 / 0.965 on test2), P0 holds, T by
  conf_val AURC = 1.5 / 1.5 / 2.0. On confab the specialists' explicit "unknown" changes everything on the text side:

  | N | C6 confab acc. (was) | C3-soft confab acc. (was) | C6-tau AURC (was) | C3-soft / reader AURC (was) | C3-soft - C6-tau | text / combined | C6-tau, writer may say unknown | const.-epoch generalist best - C6-tau |
  |---|---|---|---|---|---|---|---|---|
  | 2 | 0.811 (0.696) | 0.880 (0.807) | 0.091 (0.151) | 0.028 (0.039) | [-0.080, -0.048] | 0.050 | 0.066 | [+0.027, +0.075] |
  | 4 | 0.826 (0.642) | 0.888 (0.763) | 0.086 (0.195) | 0.032 (0.060) | [-0.069, -0.037] | 0.041 | 0.060 | [+0.011, +0.049] |
  | 8 | 0.803 (0.636) | 0.886 (0.742) | 0.100 (0.197) | 0.043 (0.069) | [-0.071, -0.043] | 0.048 | 0.080 | [+0.037, +0.075] |

  Readings: (i) with specialists that can say "unknown", confidence-gated text halves its AURC (0.09-0.10) and now
  **beats the constant-epoch generalist's confidence at every N** (the earlier reversal at N >= 4 was a property of
  specialists that could not abstain); (ii) **C3-soft still beats C6-tau at every N** by 0.04-0.07 AURC, CIs off
  zero, so (Q8) still fails and the quality claim's rewording stands: the channel's edge survives better
  specialists; (iii) the text channel's combined gate (writer + reader log-prob, 0.041-0.050) closes most of the gap
  to soft / reader (0.028-0.043); (iv) the gap between the two specialist sets is as large as any gap between arms:
  training the specialists to abstain was worth 0.06-0.11 AURC to the text channel and 0.01-0.03 to soft. At N = 8
  C3-soft's T = 2 costs 0.03-0.06 accuracy on known chains against C6 (0.932 / 0.889 against 0.965 / 0.946), the
  one place the soft channel pays for its calibration. Routing adds no abstention (router share of composed errors
  0.02 / 0.02 / 0.24).
- **Domain update event (step 14, landed 06:28 UTC; `compose/upgrade_*.json`, `tier4/b_of_n8.json`):** D0 v2 =
  280 of D0's 2,800 facts given a new object on a fresh stream (every v1 file byte-identical). Retraining specialist
  D0 on v2 (B3r recipe, 0.465 GPU-h, early stop later than v1's 0.232) and refitting the N = 8 router on the v2
  router rows (0.020 GPU-h) gives **b = 0.485 GPU-h**. The update takes: on 2-hop chains through changed D0 facts
  the composed system goes from 0.006 (v1 specialists, oracle) to 0.982 (C6) / 0.980 (C3-soft), unchanged chains
  stay at 0.984 -> 0.986; with the refitted router 0.956 / 0.954 on changed and 0.962 on unchanged (hop-2 top-1
  0.972). One-hop: spec-d0v2 0.879 on changed and 0.929 on unchanged facts (v1 0.000 / 0.893). Only the one
  specialist and the router changed; the other seven and the composed system are untouched, which is the
  modularity claim in one number: the update cost 0.485 GPU-h, about a quarter of S(8) and a sixth of the
  constant-epoch generalist's 2.94.
- **Break-even (plan's cost scoping; `results.md`):** G, the generalist's GPU-h to the recall bar, is measured
  once, **G(8) = 1.716 GPU-h (constant-epoch seed 44)**, and is a lower bound everywhere else (N = 2: > 3.0 (cap)
  and > 0.71; N = 4: > 1.39 / 1.37 / 1.41; N = 8 seeds 42 / 43: > 2.94 / 2.85). So at N = 8, **K = S / (G - b) =
  2.11 / (1.72 - 0.49) = 1.7 on the seed that reached the bar, and < 0.9 on the two that did not; K' = 0.32**:
  the modular system is cheaper than a generalist build before the first update on two seeds of three and after
  two updates on the third; at N = 2 and 4 K < 0.22 / 1.2 as bounds. The falsifier G <= b does not fire (G >= 1.37
  > 0.485 everywhere). Stated plainly: a 1.7B can reach the bar in less than S(8) on a lucky seed (1.72 against
  2.11 GPU-h), so "cheaper to build" is not a safe claim for the modular system; "cheaper to update" is (b = 0.49
  against a rebuild of >= 1.7). (C2) S(N) linear: 0.55 / 1.08 / 2.11 (ratio 1 : 1.95 : 3.80), holds. (C3) G grows with N:
  as lower bounds, 0.7 -> 1.4 -> 2.9, consistent. (C4) b about 0.4: measured 0.485, holds. (C5) K <= 2 at every N:
  holds as a bound. (C6) false. (C7) inference cost per query: composed C6 0.012 s/query at batch 128 on the RTX
  6000 (2-hop, N = 2; `compose/*.json` timing), the 1.7B generalist 0.02-0.03 s/query at batch 128 with CoT
  decoding (c1calib timing; the smoke run's 2.1 s/query was CPU): the composed system is the cheaper one per query
  here because it decodes 1-4 name tokens per hop against the generalist's 15-25 CoT tokens; stated with its
  batch, and the 4B's number follows.

  *Clarified 2026-12-05 (independent audit 2, A302-338 and section D "Update and break-even economics"; the
  readings above are historical and unchanged):* (C4) belongs to the cost-scaling branch, which was not the recorded
  branch, and its written range is 0.25-0.45 GPU-h; the measured 0.485 lies outside that range. "Holds" above
  scored it against "about 0.4" and stands as the historical reading. "Cheaper to update (b = 0.49 against a
  rebuild of >= 1.7)" compares the one measured modular update with a modelled full rebuild of the generalist
  taken from its original training on unchanged facts; no generalist was updated, so incremental generalist
  adaptation was not measured. "Reached the bar" means the first observed crossing on the monitored recall files at
  a scheduled evaluation: the constant-epoch runs evaluate all 1,000 rows of every domain's id_test and inline_test
  at each check and select on them, so the crossing has no independent confirmation set. K = S / (G - b) treats the
  generalist's first build as sunk; with both built from scratch the count is K' = (S - G) / (G - b), 0.32 at N = 8
  on the original set.
- **4B (`c1cot4b-n8`, landed 17:28 UTC; 9.0 GPU-h, 11,797 steps = 4.5 epochs, r256 LoRA, 19.4 GB peak):** the
  matched-budget checkpoint at S(8) = 2.107 GPU-h (step 2,866, 1.1 epochs) reads held-out recall 0.58-0.65, inline
  0.85, joint_val 0.70: **fails recall at matched compute, as predicted**. **Trained to its cap it never reaches the
  bar either:** held-out recall peaked at 0.75-0.83 at step 4,000 (1.5 epochs, about 3 GPU-h) and settled at
  0.52-0.65 from step 5,000 on (Corrected 2026-12-04 (crosswalk, chunk D): first printed 0.54-0.60; the per-step range in `metrics.jsonl` from step 5,000 to 11,000 is 0.522-0.648) while inline recall went to 0.99 and joint_val to 1.0 (500-row subset; 0.992 on the
  full file). Its pre-registered selection (joint_val; the config predates the recall-first gate) picked step
  11,000: held-out **0.553-0.584**, inline 0.994-0.999, joint_val 0.992. The early stop at the bar never fired, so G
  for the 4B is a lower bound, > 9 GPU-h, and (Q5) has no recall-passing 4B to score; its calibration is run
  descriptively (queued after the seed replication). The parameter-matched reading is therefore the same as the
  compute-matched one: a 4B LoRA holds the chains and the inline form of all eight domains and loses the held-out
  phrasing after about 1.5 epochs, exactly as the 1.7B does, at 3x the cost. The phrasing overfit is the generalist's
  failure mode at every size tried. **Its calibration (descriptive; landed 03:30 UTC Nov 3):** selected checkpoint
  joint_test2 0.989 (the best chain accuracy of any generalist), confab accuracy 0.531, best AURC 0.144 (all-token
  log-prob): against the original specialists' C6-tau [-0.071, -0.037] (4B better), against the retrained set's
  C6-tau [+0.027, +0.061] (C6-tau better), against C3-soft [+0.056, +0.093] / [+0.079, +0.123] (soft better on both
  sets), the 1.7B's pattern exactly. Its matched-budget checkpoint: joint_test2 0.681, AURC 0.320.
- **Which recall tier 2's C1-CoT 0.98 was (item 5):** held-out phrasing. Tier 2's C1-CoT s42 scored 0.991 on
  a_id_test (A facts, held-out phrasing), 0.9925 on a_inline_test (held-out inline context) and 0.897 on b_id_test
  (B facts, held-out phrasing; B's own specialist reached 0.68 there); s43 / s44: 0.9915 / 0.981 (a_id), 0.786 /
  0.776 (b_id). So tier 2's generalist held the A half's facts at the held-out phrasing, and the tier 4 bar (held-out
  phrasing, specialist - 0.02) is the same kind of recall; what differs at tier 4 is the budget (S(2) = 0.555
  against 1.86 GPU-h) and, in the constant-epoch series, the phrasing overfit that appears after about 6 epochs.
- **The quality claim, reworded (Ender 2026-11-02, item 6):** the soft mixture handoff beats confidence-gated text,
  and the constant-epoch generalist's own confidence beats C6-tau at N >= 4, so **the calibration edge is the
  channel's, not the specialists'**: what a frozen specialist offers is not better confidence than a generalist, it is
  a handoff that can carry doubt as a flat mixture the next reader was trained to read. Tier 2's "specialists'
  confidence is the signal" does not survive N > 2.
- (Q8) **Fails at every N, and in the other direction from tier 2:** C3-soft gated on the final reader's margin is
  better calibrated than C6-tau by 0.09-0.16 AURC with every CI far from zero, and more accurate on confab
  (0.807 / 0.763 / 0.742 against 0.696 / 0.642 / 0.636). On known chains the two arms tie (N = 2: 0.959 against
  0.961); the whole gap is on the unknown rows, where the soft handoff lets the final reader answer "unknown"
  (0.786 against 0.416 at an unknown hop 1), while a text handoff gives it a confidently named entity. Two
  mechanisms, both stated: (a) the tier 4 writer's name vocabulary has no "unknown", so its confidence (C6-tau's
  score) cannot express doubt the way tier 2's A could, and the post-hoc writer-unknown arm (calib4) measures how
  much that costs; (b) a flat soft mixture at T = 2 is itself a signal of doubt that the reader, trained with
  "unknown" rows, reads. Even C6's best post-hoc score (the reader's own final log-prob, 0.090-0.128) stays behind
  C3-soft. Calibration worsens with N for both arms (C3-soft 0.039 -> 0.069; C6-tau 0.151 -> 0.197).
- (Q1-Q5, matched-budget 1.7B, descriptive only; landed 16:48 UTC) The generalist's confab accuracy is 0.584 /
  0.451 / 0.458 (N = 8 mean of three seeds, range 0.447-0.478) against C6-tau's answers at 0.696 / 0.642 / 0.636, and
  its best confidence score (log-prob summed over its whole generation) gives AURC 0.167 / 0.217 / 0.219
  [0.200, 0.235]. Paired against C6-tau (writer logp_sum): N = 2 [-0.023, +0.068], N = 4 [-0.000, +0.045], N = 8
  [-0.018, +0.021], [+0.018, +0.059], [+0.005, +0.043]: two of three N = 8 seeds off zero, so (Q2)'s "all three"
  fails and the null rule does not fire either. Against C3-soft (0.039-0.069) the generalist is 0.13-0.15 AURC
  worse at every N. All of it descriptive: this generalist failed recall, and the gap is mostly its accuracy.
  The constant-epoch series replaces this comparison.
- **s44 (N = 8, landed 16:27 UTC)** id_test 0.581-0.625, joint_val 0.878: fails. Three seeds: 0.55-0.58 /
  0.81-0.85 / 0.58-0.63.
- **Post-hoc writer-unknown arm (calib4, 16:36 UTC):** letting the writer emit "unknown" lifts C6's confab accuracy
  to 0.763 / 0.706 / 0.690 (from 0.696 / 0.642 / 0.636; known chains unchanged) and C6-tau's AURC to 0.120 / 0.169 /
  0.173 (from 0.151 / 0.195 / 0.197). So the missing "unknown" explains about a quarter of the gap to C3-soft
  (0.039 / 0.060 / 0.069); the rest is the soft channel's own doubt signal.
- **Constant-epoch 1.7B series (owner revision; landed from 19:50 UTC):**
  - N = 2 to the bar (`c1cot17e-n2`, 24-epoch schedule, cap 3 GPU-h): **the bar was not reached.** Held-out recall
    rose to 0.797 / 0.823 at step 3,000 (5.9 epochs, 0.8 GPU-h; bars 0.849 / 0.837) and then collapsed to 0.50 / 0.52
    by step 4,000 and stayed there to the cap (11,416 steps), while inline recall went to 0.99 and joint_val to 0.96:
    with more passes over the three training phrasings the LoRA loses the held-out phrasing. The recall-first
    selection kept step 3,000. **E = 5.9 epochs** (from the selected step; `tier4/const_epoch.json`), and N = 2 was
    rerun at E with a full schedule (`c1cot17ee-n2`, 0.71 GPU-h) so the three runs share one recipe: its selected
    step 2,000 reads 0.691 / 0.743; its last step (2,980, scored separately as `-last` rows) reads 0.657 / 0.714, so
    the selection stands (the loop did not evaluate a final step that was not an eval_steps multiple; fixed `cfe75da`).
  - N = 4 at E (`c1cot17e-n4`, 1.39 GPU-h against S(4) = 1.08; joint chains capped at 1,540): held-out recall
    **0.834 / 0.868 / 0.883 / 0.873** against bars 0.849 / 0.837 / 0.877 / 0.831 (three pass, d0 misses by 0.015,
    about one binomial SE), inline 1.0, joint_val 0.957, selected step 5,000 of 5,818; its last step reads 0.833-0.884, the same.
    Against the matched-budget run's 0.709-0.745 this is the budget rule's whole effect at N = 4.
  - **N = 4 seeds 43 and 44 (landed 20:38 UTC):** held-out recall 0.713-0.745 (joint_val 0.620, inline 0.89-0.92)
    and 0.743-0.777 (joint_val 0.965, inline 1.0), against seed 42's 0.834-0.883. **Three seeds at N = 4: held-out
    recall 0.71-0.88, mean of the per-seed means 0.78**; "holds the facts at N = 4" was seed 42 alone. The seed spread
    (0.15 between seeds 42 and 43 at the same epochs and budget) is as large as the N = 4 to N = 8 difference seen
    at one seed, so the capacity reading waits on the N = 8 seeds (running).
  - N = 8 at E (`c1cot17e-n8`, 2.94 GPU-h against S(8) = 2.11; chains capped at 1,540): held-out recall
    **0.707-0.738** against bars 0.831-0.889 (all eight fail, by 0.10-0.17), inline 0.997-1.0, joint_val 0.911,
    selected step 9,000 of 11,500 (the curve: 0.68-0.72 at 7,000, 0.59-0.62 at 8,000, 0.71-0.74 at 9,000, 0.64-0.68
    after; the last step was evaluated). **N = 8 seeds 43 and 44 (landed 23:47 UTC and 03:00 UTC Nov 3): 0.760-0.819 (joint_val 0.693) and
    0.916-0.950 (joint_val 0.925, inline 1.0, every domain at the bar, G(8) = 1.716 GPU-h at the crossing step)**,
    against seed 42's 0.707-0.738. **Three seeds at N = 8: held-out recall 0.71-0.95; at N = 4: 0.71-0.88. The
    ranges overlap and the one seed that passes the bar is at N = 8, so no drop of held-out recall with N exists in
    this series** (Ender 2026-11-02, item 4: "consistent with", never "the effect"; now not even that). The series'
    robust reading is the seed spread itself: at fixed epochs and budget the same recipe lands anywhere between
    0.71 and 0.95 on held-out phrasing (joint_val 0.62-0.97), so a one-seed generalist recall number at any N is
    uninformative, and the matched-budget failures above are consistent with starvation plus this variance. The N = 2 reading is the least clean (0.80 / 0.82 at the capped
    run's peak, 0.69 / 0.74 at the rerun's selected step 2,000 of 2,980; its last step, 2,980, reads 0.657 / 0.714).
  - **Constant-epoch generalist calibration (confab, 01:28 UTC; `compose/c1calib_e_n{N}_s42.json`):** accuracy
    0.536 / 0.589 / 0.537; best confidence score (log-prob over the whole generation) AURC **0.140 / 0.116 / 0.155**.
    Paired against the pre-registered C6-tau (0.151 / 0.195 / 0.197): N = 2 [-0.030, +0.012] (tie), N = 4
    [-0.099, -0.059], N = 8 [-0.062, -0.023]: **this generalist is better calibrated than C6-tau at N = 4 and 8**, so
    (Q1)/(Q2) fail in their pre-registered form and reverse at the larger N. Against C3-soft (0.039 / 0.060 / 0.069)
    the generalist is 0.06-0.10 AURC worse at every N with its accuracy 0.17-0.27 lower. The reading, both ways: the
    writer-side confidence that C6-tau gates on (a writer whose vocabulary has no "unknown") is the weak link of the
    composed system; the final reader's own margin under a soft handoff is the strong one.
    **Seeds 43 and 44 (original specialists; landed 03:03 UTC Nov 3):** the generalist's AURC tracks its own
    accuracy: N = 4 s43 0.340 (confab acc. 0.367), s44 0.130 (0.572); N = 8 s43 0.268 (0.417), s44 0.181 (0.510).
    Three-seed means 0.196 [0.116, 0.340] at N = 4 and 0.201 [0.155, 0.268] at N = 8 against C6-tau's 0.195 /
    0.197: **a tie on average, with one seed per N in each direction off zero** (generalist better: s42 and s44 at
    N = 4; C6-tau better: s43 at both N). Against the retrained specialists only seed 42 was scored (C6-tau better
    at every N). Against C3-soft every seed loses at every N.
- **Specialists' confidence, known against unknown subjects (16:55 UTC; `compose/spec_conf/report.json`):** best
  score neg_ent; AUC d0 0.805, d1 0.748, d2 0.860, d3 0.841, d4 0.876, d5 0.932, d6 0.871, d7 0.844; pooled 0.845.
  **Four specialists (d0, d1, d3, d7) miss the 0.85 bar** and, per the owner's rule, all eight are retrained with 3x
  the unknown rows (`data/tier4_u`: the extra rows on their own stream, every original file byte-identical; stage
  `specialists4u`, `compose_u/`); both versions are reported.
  - **Retrained set (landed 03:45 UTC):** held-out recall 0.849-0.885 (unchanged), inline 0.95-1.0, leakage floors
    hold, P0 holds (c6o 0.983 / 0.991 on 2-hop at N = 2 / 4). **Explicit "unknown" on unknown subjects rose from
    0.24-0.45 to 0.60-0.84.** The confidence AUC fell to 0.43-0.65 for every specialist (pooled 0.45-0.52): once a
    specialist answers "unknown" confidently, the confidence over its generated tokens no longer separates known
    from unknown subjects, because the metric scores a confident "unknown" as a confident wrong name. The AUC was
    the right check for specialists that could not say "unknown"; for these, abstention lives in the answer, and the
    check that matters is the composed one: C6 with the writer allowed to say "unknown" (the `wu` arm) against
    C3-soft, on the retrained set (`compose_u/`, below).

## Pre-G4 check: checkpoint selection of the matched-budget generalists (Ender 2026-11-03)

The matched-budget rows (`c1cot17-n{2,4,8}`, 5 runs) selected their checkpoint on **joint_val alone**; the recall-first
gate (`train.select_gate`, 2026-11-01) was added for the constant-epoch series and never applied to them, while the
specialists were early-stopped on their recall bar. `keep: best+final` left no intermediate checkpoint, so re-selection
from disk is impossible (only the joint_val pick and the last step survive; the last steps read 0.657-0.714 at N = 2
and 0.833-0.884 at N = 4). Per the owner's rule the five runs are **rerun with the identical config, seed, budget and
eval schedule and recall-first selection** (`c1cot17r-n{2,4,8}`, `stages/recall_select4.txt`, N = 8 three seeds,
about 8 GPU-h, launched 04:22 UTC). Reading rule, fixed before the rows land: if a rerun passes the bar at its matched
budget, "no generalist reached the bar at matched compute" is withdrawn for that N and the cell is scored; if none
does, the claim stands with the symmetric protocol. The joint_val rows stay in the tables as the pre-registered
selection. **Outcome so far (`c1cot17r`):**
- N = 2 (0.555 GPU-h): no checkpoint passes; the gate's pick (step 1,000, the largest minimum margin) reads held-out
  0.704 / 0.744 against the joint_val pick's 0.717 / 0.754, at a chain-accuracy cost (joint_val 0.568 against 0.886).
  The protocol made no difference at N = 2; the claim stands.
- N = 4 (1.080 GPU-h): the gate picks step 3,000 (3,000 of 4,086): held-out **0.826 / 0.849 / 0.866 / 0.839** against
  bars 0.849 / 0.837 / 0.877 / 0.831 (d1 and d3 pass, d0 and d2 miss by 0.023 and 0.011), inline 0.965 / 0.942 /
  0.963 / 0.947 (d1 and d3 miss by 0.027 and 0.018), joint_val 0.832 against the joint_val pick's 0.916. **Still a miss,
  but the symmetric protocol recovers about 0.1 of held-out recall (0.71-0.75 -> 0.83-0.87) at N = 4**, so "did not
  hold the facts at matched compute" is true at N = 4 only by 0.01-0.03 per domain, with the chain accuracy that the
  joint_val selection bought given back. Stated in the paper beside the joint_val row.
- N = 8 seed 42 (2.139 GPU-h): the gate picks step 5,000 (of 7,216): held-out **0.721-0.782** against bars
  0.831-0.889 (every domain misses, by 0.06-0.13), inline 0.921-0.947 (misses by 0.01-0.03), joint_val 0.807 against
  the joint_val pick's 0.872 and 0.553-0.579 held-out. The symmetric protocol recovers 0.17-0.22 of held-out recall per domain (domain mean +0.20; Corrected 2026-12-04 (crosswalk, chunk D): first printed 0.17, the low end) and
  the run still fails the bar at matched compute.
- N = 8 seed 43 (2.140 GPU-h): the gate and joint_val pick the same step (7,000 of 7,116; the reruns reproduce the
  original trajectories exactly, so the two rules only differ when the best-margin step is not the best-joint_val
  step): held-out 0.807-0.847, inline 0.958-0.966, joint_val 0.904, the joint_val run's numbers to the digit; six
  domains miss by 0.01-0.05.
- N = 8 seed 44 (2.141 GPU-h): the gate picks step 5,000 (of 7,088): held-out **0.609-0.663**, inline 0.919-0.934,
  joint_val 0.792 against the joint_val pick's 0.581-0.625 / 0.878. Fails.

**Verdict (13:20 UTC Nov 3): the claim stands with the symmetric protocol.** None of the five matched-budget runs
reaches the recall bar under recall-first selection. What the symmetric protocol changes: held-out recall changes by
-0.01 (N = 2), +0.12 (N = 4: 0.71-0.75 -> 0.83-0.87, a narrow miss of 0.01-0.02 in two domains), and +0.20 / 0.00 / +0.03
(N = 8 seeds 42 / 43 / 44: 0.61-0.78 against bars 0.83-0.89) (domain means; Corrected 2026-12-04 (crosswalk, chunk D): first printed "rises by 0.00 / 0.10 / 0.17 / 0.00 / 0.04"; in the freeze `tier4/results.jsonl` `d*_id_test` rows, c1cot17r against c1cot17, N = 2 falls 0.717 / 0.754 -> 0.704 / 0.744 and N = 8 seed 42 rises by 0.17-0.22 per domain), always at a chain-accuracy cost (joint_val 0.57 /
0.83 / 0.79-0.90 against 0.89 / 0.92 / 0.87-0.90). The paper states "no generalist reached the bar at matched compute"
with both selection rules in the table, N = 4 labelled a narrow miss, and the joint_val-selected rows kept as the
pre-registered selection. The reruns reproduce the original trajectories to the digit (same seed, same data order),
so the only difference between the two rows of each pair is the step picked. Their calibration (descriptive,
`compose/c1calib_r_*`): confab accuracy 0.32-0.46 and best AURC 0.22-0.42, worse than C6-tau on both specialist sets
and worse than C3-soft by 0.14-0.43 at every N; the recall-first pick buys recall with chain accuracy and loses
calibration with it. Nothing in the G4 reading moves. Cost of the check: 8.1 GPU-h.

## G4 reading (final, 2026-11-03 13:20 UTC; every number landed; the selection-rule check above passed: the claim stands; G4 signed by Andrew 2026-11-08)

**Erratum (2026-11-09):** router s44 landed after this was written. C6's routing share at N = 8 is 0.264 / 0.347 / 0.123 (original) and 0.239 / 0.340 / 0.125 (retrained); C3-soft 0.200 / 0.259 / 0.099 and 0.117 / 0.195 / 0.056 (`results.md`). Claim 5's "about a third (0.24-0.35)" should read 0.12-0.35. Trained-router accuracy over both sets is 0.947-0.978.

**In the order of how well each part is supported (Ender 2026-11-03); the retrained specialists are the primary set,
the originals the robustness row:**
1. **Composition ties the generalist on accuracy at every N.** C6 / oracle 0.965-0.979 on 2-hop chains, 0.951-0.978
   under trained routers; the 4B's selected checkpoint reaches 0.989. Solid; both tiers agree.
2. **The soft mixture handoff is the best-calibrated arm at every N, by a wide margin, and the edge belongs to the
   channel.** Retrained set: 0.028 / 0.032 / 0.043 against confidence-gated text's 0.091 / 0.086 / 0.100; original set
   0.039 / 0.060 / 0.069 against 0.151 / 0.195 / 0.197; every interval off zero; the 2x2 filled; T = 2 the grid
   optimum. **It does not grow with N: the pre-registered bet was that it would, and it fails.**
3. **Cost.** Cheaper to update (b = 0.49 GPU-h against a rebuild of >= 1.7) and cheaper per query are safe; cheaper
   to build holds on two seeds of three; K = 1.7 on the passing seed.
4. **Capacity.** No recall drop with N is resolvable; the robust finding is the seed variance of 0.71-0.95 on
   held-out phrasing at a fixed budget and epoch count, which makes any single generalist recall number
   uninformative. A methods finding in its own right. At matched compute no generalist reaches the bar under either
   selection rule (five runs rerun with recall-first selection: -0.01 to +0.20 held-out recall in domain means, N = 4 a narrow miss; Corrected 2026-12-04 (crosswalk, chunk D): first printed +0.00 to +0.17).
5. **Routing.** About a third of composed errors at N = 8 (0.24-0.35), 0.02-0.05 at N = 2 / 4 for the text handoff and 0.02-0.07 for the soft; no abstention from
   the router (the "none" class is not learned).

*Clarified 2026-12-05 (independent audit 2, section D first and second Major findings and A302-338; the five
readings above are historical and unchanged):*
- *(Q2)'s reading rule was not reported.* The registration asks that the gap also be reported "at matched accuracy
  (selective accuracy at the coverage where the two arms' accuracies cross)"; no such readout was computed with
  these results, a deviation from the registration. Computed from the stored per-item rows on 2026-12-05, after
  every other outcome was known, for the registered pairing (matched-budget generalist, original specialists): the
  curves cross at coverage 0.620 [0.544, 0.708] at N = 2 and 0.536 / 0.486 / 0.518 at N = 8. At the crossing the two
  selective accuracies are equal by construction and the crossing is not unique at N = 2, so no matched-accuracy gap
  is uniquely defined and none is a registered verdict. "(Q2) fails as stated" rests on the growth rule (registered
  pairing: N = 8 mean 0.022 against a threshold of 0.061) and stands.
- *"The gap does not grow with N in either set"* holds for the pairings scored here. A post hoc pairing scored then
  on seed 42 only, the constant-epoch generalist against the retrained specialists, meets the growth rule's
  arithmetic with all three N = 8 seeds (N = 8 mean 0.101 against a threshold of 0.074), carried by seed 43, whose
  confabulation accuracy is 0.417 (without it the mean is 0.068); it is neither the registered generalist nor the
  registered specialist set.
- *Reading 1 ("ties the generalist") and reading 2 ("best-calibrated", "the edge belongs to the channel").* No
  equivalence test was registered or run, and the accuracies compared come from different selection rules,
  checkpoints and costs (the 4B's 0.989 is its selected checkpoint of a 9 GPU-h run; at its S(8) save it scored
  0.681). AURC measures selective prediction, not probability calibration. Soft / reader has lower AURC than C6-tau
  at every N, but a two-factor difference has no unique split between channel and score; a post hoc contrast with
  both channels gated on the reader's margin is in the revised appendix.
- *Reading 3.* The update comparison is with a modelled rebuild, not a measured generalist update (note under the
  cost scoring above).

Spend: about 60 GPU-h against the plan's 45; the difference is the owner's two additions (the constant-epoch series
with three seeds, about 14; the retrained specialists and their re-evaluation, about 4), the T sweep and the 4B's
calibration (0.5), and three incidents (about 1.5 GPU-h idle: two stale-detector kills, one full NVMe).

**Scored against the recorded (quality) branch, in detail:**

**Scored against the recorded (quality) branch:**
- (P0) holds at every N on both specialist sets. (Q6) composed accuracy parity: C6 / oracle 0.968-0.979 on 2-hop
  at every N (retrained set 0.965-0.978); the generalist side has no matched-budget number (recall failed at every
  N) and the constant-epoch generalist holds the facts only at N = 4. (Q7) holds on known subjects (router top-1
  >= 0.989 at hop 1 over the three N = 8 router seeds; corrected 2026-11-28 from the seed-42 figure 0.993); routing errors are 0.02-0.05 (text) and 0.02-0.07 (soft) of composed errors at N = 2 / 4 and 0.24-0.35 at N = 8, astride
  the 1/3 bar; the router never learns "none", so routing adds no abstention.
- (Q8) **fails at every N on both specialist sets**: C3-soft gated on the final reader's margin is better
  calibrated than C6-tau (0.039 / 0.060 / 0.069 against 0.151 / 0.195 / 0.197; retrained 0.028 / 0.032 / 0.043
  against 0.091 / 0.086 / 0.100), every interval off zero. Tier 2's ordering does not survive N > 2, and tier 2
  itself re-scored at a calibration-chosen T reads as a tie.
- (Q1, Q2, Q5) the pre-registered comparison (C6-tau against the generalist's confidence) has no matched-budget
  generalist to compare with. Against the constant-epoch generalist over three seeds at N = 4 and 8, with the
  original specialists it is a tie on average (0.196 / 0.201 against 0.195 / 0.197) with one seed per N off zero in
  each direction; with specialists that can say "unknown" C6-tau wins at every N on the one seed scored
  ([+0.03, +0.08], [+0.01, +0.05], [+0.04, +0.08]). The gap does not grow with N in either set, so (Q2) fails as
  stated. (Q5) has no recall-passing 4B.
- (Q3, Q4) the soft channel's advantage is concentrated on rows with an unknown entity (known chains tie); by hop
  it is largest at hop 1 and 2 (`results.md`, by-group accuracies), consistent with (Q4); (Q3) 3-hop gaps are
  reported per set.
- **The quality claim, as it stands:** the soft mixture handoff beats confidence-gated text at every N, and a
  generalist's own confidence beats confidence-gated text when the specialists cannot abstain and loses to it when
  they can. The edge is the channel's: a handoff that carries doubt as a flat mixture the next reader was trained to
  read. It is a calibration edge of 0.04-0.07 AURC (retrained set) at a cost of 0.00-0.06 accuracy on known chains
  (largest at N = 8, T = 2), and it does not grow with N (the AURC of both arms worsens with N at about the same
  rate).
- **(Q5)** cannot be scored as pre-registered: the 4B never reached the recall bar (peak 0.75-0.83 at 1.5 epochs,
  0.55-0.58 at its selected checkpoint). Its calibration is reported descriptively once run.

**Cost scoping (not the recorded branch, reported because the recall check made it the live one):** S(N) linear
(0.55 / 1.08 / 2.11 GPU-h); the matched generalist is starved by construction (fails recall at every N); at
constant epochs (5.9) the 1.7B's held-out recall is 0.71-0.88 at N = 4 and 0.71-0.95 at N = 8 over three seeds
each, one N = 8 seed passing the bar at G(8) = 1.72 GPU-h: no recall drop with N, and a seed spread that makes
any one-seed generalist recall number uninformative. One domain update costs b = 0.485 GPU-h and takes. K at N = 8
is 1.7 on the seed that reached the bar and < 0.9 on the two that did not (K' = 0.32); K < 0.22 / 1.2 at N = 2 / 4
as bounds. The safe cost claims: the modular system is cheaper to update (b = 0.49 against a rebuild of >= 1.7)
and cheaper per query (C7); "cheaper to build" holds on two seeds of three and not on the third.

**Limitations stated:** three seeds at N = 4 and 8 for the constant-epoch series, one at N = 2 (and one for the
4B); exactly one generalist run reached the recall bar on held-out phrasing (constant-epoch N = 8 seed 44), so the
generalist's composition and calibration numbers are descriptive except for that run; the specialists' recall
ceiling (held-out phrasing 0.85-0.91) bounds every composed number; T = 2 is the AURC optimum of {0.5 .. 4}; the
writer-unknown and combined-gate arms, the retrained-specialist set and the constant-epoch series are owner-approved
additions after the pre-registration, labelled as such throughout.


## Entropy against identity in the soft handoff (eval-only, 2026-11-28)

AURC of C3-soft gated on the reader's margin, confabulation set: unmodified 0.028 / 0.032 / 0.043 at N = 2 / 4 / 8,
tail permuted 0.027 / 0.029 / 0.050, tail flattened 0.025 / 0.033 / 0.048; C6-tau 0.091 / 0.086 / 0.100. No paired
difference from the unmodified mixture is resolved on the confabulation set; all three keep the edge over C6-tau.
Retrained specialists (seed 0), oracle routing, the selected T per N (1.5, 1.5, 2).

- Variants (`callosum.eval.chain.soft_transform`): `tailperm` keeps the top token, its mass and the entropy and
  permutes the other masses over random tokens; `tailflat` keeps only the top token and its mass.
- Reading: the calibration gain needs the top token's mass, not the identity of the alternatives.
- At N = 8 the tail matters a little: confabulation-set accuracy 0.886 -> 0.859 / 0.854, and on `n8_joint_test2`
  permuted minus unmodified AURC is [0.001, 0.035].
- Run: `experiments/gpuq/entropy_diag.sh` (GPU queue). Analysis: `python3 scripts/analysis/tier4_entropy_diag.py`
  -> `experiments/tier4/entropy_diag.json` (1,000 subject-clustered paired bootstrap draws).

## Seed 44 at the recall-bar crossing step (rerun, 2026-11-28)

Generalist `c1cot17e-n8-tier4-s44` rerun to step 7,000 of its 11,500-step schedule: 2-hop test 0.888, 3-hop 0.704,
confabulation-set accuracy 0.453; recall bar passed; 1.73 GPU-h. The final checkpoint scores 0.954 on the 2-hop test
at 2.819 GPU-h.

- The rerun is bit-identical to the original where they overlap (losses, step-1,000 evaluation); `--stop-step`
  ends training early without shortening the LR schedule.
- AURC at step 7,000 (generalist, best score `all_logp_sum`): 0.224 confabulation, 0.035 2-hop, 0.113 3-hop.
- Run: `experiments/gpuq/cross7000.sh`. Result: `experiments/tier4/cross7000/c1calib_e_n8_s44_step7000.json`.

*Clarified 2026-12-05 (independent audit 2, A213-254 and Thread 1 item 2):* the rerun resumed training from a
step-4,000 checkpoint and trained to step 7,000 before evaluating; it was not a re-evaluation only. The "1.73 GPU-h"
above is the reconstructed trajectory's trainer clock (1.7251); the break-even table uses 1.716, prorated from the
original run (2.819 x 7,000 / 11,500); both are about 1.7. "Recall bar passed" and "the crossing step" refer to the
first observed crossing on the monitored recall files at a scheduled evaluation: the constant-epoch series evaluates
all 1,000 rows of each domain's id_test and inline_test at every check and uses them in checkpoint selection, so the
crossing is a monitored selection criterion with no independent confirmation set. The one-hop phrasings in those
files are held out from fitting.

## N-best whole candidates: pre-registration (2026-11-29, before any number exists)

Plan: `specs/plan/plan-adw-channel-options.md`, E1 (approved 2026-11-29; E2 and E3 are held and not built). Eval
only, nothing trains; fp16; one lane of the GPU queue. No scored number exists at this commit. One thing was looked
at before it: a CPU smoke run of the code on the first 24 rows of the N = 2 files (does it run on the real
checkpoints, is k = 1 equal to c3argmax); it led to one rule change, listed under "Deviations".

**Question.** The soft handoff blends pieces of different names position by position, and the reader uses only the
top token's mass from it (entropy diagnostic above). Do the writer's top k complete names, sent with their
probabilities, give the reader alternatives it can use?

**Setting.** N = 2, 4, 8; the retrained specialists (`spec-d{k}u-tier4-s0`, seed 0, the only set); oracle routing
(primary) and the trained routers (`router-n2/n4-tier4-s42`, `router-n8-tier4-s42/43/44`; descriptive, mean and
range over the three seeds at N = 8); C3-soft at the selected T per N (1.5, 1.5, 2); `data/tier4`: `n{N}_confab`,
`n{N}_joint_test2`, `n{N}_joint_test3`; validation `n{N}_conf_val`, `n{N}_joint_val`. k in {2, 3}; **primary
k = 3**, k = 2 reported next to it.

**Arms** (`callosum/eval/nbest.py`; the chain up to the final reader is c3argmax's in every arm):

| arm | what the final reader gets at the last handoff | reader passes |
|---|---|---|
| c6 (gated on the writer's logp_sum = C6-tau), c3argmax, c3soft at T* | the paper's arms, rerun in the same job | 1 |
| nbest-k1 | one candidate through the n-best code: must equal c3argmax row for row (reported as an integrity check) | 1 |
| nbest-marginal-k{2,3} | each candidate spliced as tokens in its own pass; the answer is decoded from the weighted mixture of the passes | k |
| nbest-embed-k{2,3} | one span: the weighted sum of the candidates' token embeddings, aligned by position | 1 |
| nbest-text-k{2,3} | the candidates and weights as text | 1 |
| shuffled alternatives, seeds 0, 1, 2 (each n-best arm, each k) | candidates 2..k from another row, the row's candidate 1 and weights kept | as the arm |

**Rules fixed now.**
- *Candidates.* Beam search, width 4, over the writer's step vocabulary (entity-name tokens + eos), at most 4 name
  tokens, temperature 1, from the prompt the greedy writer read. A hypothesis is complete at eos (its eos
  log-probability counts) or at 4 name tokens. Score = the sum of its tokens' log-probabilities. Candidate 1 is
  always the greedy writer's name (what c6 and c3argmax send), kept in the beam even if it would be pruned and kept
  first even if another hypothesis scores higher. Candidates 2..k are the best other complete hypotheses, skipping
  the empty name and names whose text repeats an earlier candidate. Weights = softmax of the k scores
  (renormalised over the k used). A row with fewer than k candidates uses what it has.
- *More than one handoff (3-hop).* N-best on the last handoff only; earlier handoffs cross as argmax tokens. The
  final hop is routed from the argmax name as text and that one specialist reads every candidate.
- *Decoding from the mixture (nbest-marginal).* The mixture is over answer sequences, p(y) = sum_c w_c p_c(y),
  decoded greedily: at each step the next-token distribution is sum_c w_c(t) p_c(. | y_<t) with w_c(t) proportional
  to w_c p_c(y_<t) (the weights are updated by Bayes' rule after each emitted token), every pass is fed the chosen
  token, up to 12 tokens or eos. At the first token this is the plain probability-weighted mixture.
- *Scores recorded.* Row format of `_tier4_compose.py`. Writer confidence (logp_sum, pmax_min, pmax_mean,
  margin_min, neg_ent): the greedy writer's over every handoff, the same numbers as c3argmax and c6.
  `final_margin`: for nbest-marginal, top-1 minus top-2 of the mixture's log-probabilities at the first answer
  token (the mixture's margin; equal in kind to the single-pass logit margin); for the one-pass arms, the reader's
  logit margin. `final_logp`: the log-probability of the emitted answer (under the mixture for nbest-marginal).
  `nbest_w1` (candidate 1's weight) is recorded and reported, not a pre-registered gate.
- *Blended span (nbest-embed).* Candidates are aligned from the left, token position by token position. Position i
  is in the span while the candidates that have a token at i hold at least half of the weight; its embedding is the
  weighted sum of those candidates' token embeddings at i, weights renormalised to 1. Tokens of a longer candidate
  beyond the span are dropped.
- *Text (nbest-text).* The phrase is replaced by `<name 1> (<w 1>) or <name 2> (<w 2>)` (k = 3: one more
  ` or <name 3> (<w 3>)`), weights with two decimals, e.g. `Geth (0.82) or Vrim (0.18)`, re-tokenised as c6's text.
- *Shuffled alternatives.* Within one reader call (rows of one hop count in one batch of 128, in file order), the
  rows with at least k candidates are deranged with seed `<seed>:nbest-alt:<k>:<first row id>`; each takes its
  donor's candidates 2..k rank for rank and keeps its own candidate 1 and its own k weights. A row never donates to
  itself; a call with one such row leaves it unshuffled (counted in the report). Run under oracle routing on the
  confabulation set.

**Precondition** (job `nbest_pre.sh`; if it fails E1 is void and `nbest.sh` does not run). Validation rows of
`n{N}_conf_val` and `n{N}_joint_val` that have a true bridge at the last handoff, oracle routing, pooled over
N = 2, 4, 8: among the rows whose candidate 1 is not the true bridge, the true bridge is among candidates 2..k on
at least 0.03, at k = 3. Per-N rates, k = 2 and the rate among rows whose earlier handoffs were right are reported.

**Hypotheses** (thresholds as in the plan; oracle routing, k = 3; AURC on `n{N}_confab`, lower is better; every
difference paired on the same rows, subject-clustered bootstrap, 1,000 draws, 95 %, the same draws on both sides):
- **H-N1 (calibration).** nbest-marginal gated on the mixture's margin has lower AURC than C3-soft at T* gated on
  the reader's margin with the interval off zero at N = 8, and lower AURC than C6-tau at every N (point
  differences; the intervals are reported and whether each is off zero).
- **H-N2 (accuracy).** On known chains (the rows of `n{N}_confab`, `n{N}_joint_test2`, `n{N}_joint_test3` with no
  unknown hop, pooled over N), nbest-marginal answers correctly at least a third of the rows where candidate 1 is
  not the true bridge and the true bridge is among candidates 2..k. Per-N rates, the clustered interval and the
  other arms' accuracy on the same rows are reported. No such row: not testable.
- **H-N3 (it is the alternatives).** nbest-marginal's AURC minus the mean AURC of its three shuffled-alternatives
  controls has its interval below zero at N = 8 (every N and each seed are reported, and the same for nbest-embed
  and nbest-text).
- **H-N4 (one pass is enough).** |AURC(nbest-embed) - AURC(nbest-marginal)| <= 0.01 at every N, each gated on its
  own `final_margin` (point differences; intervals reported).

**Prediction (from the plan).** H-N1 and H-N3 hold at N = 8; H-N2 holds weakly; H-N4 fails (the blended span
behaves like C3-soft).

**Deviations from the plan, and choices it left open.**
- Tier 2 (`confab_fresh`, `joint_fresh_key`) is not run: its rows do not go through the tier 4 executor (no
  `spans` / `owners` / `bridges` lists, relations outside tier 4's table, a different writer and reader pair and
  handoff format), so it is not cheap through this code path.
- "Top k by beam search" is implemented with candidate 1 fixed to the greedy name, so that k = 1 equals c3argmax
  exactly; the beam supplies candidates 2..k.
- The plan does not say at which N or k each hypothesis is read, how the precondition is pooled, or what "beats"
  means in H-N3; the readings above (k = 3 primary; N = 8 for the interval clauses; pooled over N for the
  precondition and H-N2; AURC on the confabulation set for H-N3) are fixed here.
- Shuffled controls run under oracle routing on the confabulation set only, and the trained routers on the
  confabulation set only (budget: about 3 GPU-h, hard stop 6).
- Blended-span length: the first version let the span run to the longest candidate; the 24-row smoke run showed a
  1-token candidate with weight 0.99 followed by the tail of a 3-token candidate with weight 0.01. Changed, before
  this pre-registration, to the weighted-majority length above.
- "Three seeds": the three shuffle seeds (and three router seeds at N = 8). There is one retrained specialist set.

**Run.** `experiments/gpuq/nbest_pre.sh`, then `experiments/gpuq/nbest.sh` (GPU queue; each takes `--print`).
Runner `scripts/dl385/_tier4_nbest.py` (preds under `$CALLOSUM_SCRATCH/tier4/compose_nbest/preds`); analysis
`scripts/analysis/tier4_nbest.py` -> `experiments/tier4/nbest_pre.json`, `experiments/tier4/nbest.json`.

## N-best whole candidates: run log (2026-11-30)

Jobs: `nbest_pre.sh` (`20261130022458-9abc`, exit 0, 0.07 GPU-h) and `nbest.sh` (`20261130022458-d68a`, exit 0,
2.71 GPU-h); 2.78 GPU-h against a budget of about 3 (hard stop 6). Summaries: `nbest_pre.json`, `nbest.json`.
No deviation from the pre-registration above.

**Precondition: holds.** k = 3, pooled over N: the true bridge is among candidates 2..3 on 45 of 105 validation
rows where candidate 1 is wrong = 0.43 (needs >= 0.03). Per N: 6/26, 15/26, 24/53. k = 2: 33/105 = 0.31.

**Integrity.** nbest-k1 equals c3argmax row for row (answers and margins) at every N; every row had 3 candidates;
every eligible row was shuffled in the controls.

**AURC on the confabulation set, oracle routing, k = 3** (lower is better; 3,000 rows per N; intervals in
`nbest.json`):

| N | c6-tau | c3argmax = k1 | C3-soft at T* | nbest-marginal | nbest-embed | nbest-text |
|---|---|---|---|---|---|---|
| 2 | 0.0906 | 0.0626 | 0.0279 | 0.0380 | 0.0387 | 0.3104 |
| 4 | 0.0856 | 0.0568 | 0.0323 | 0.0348 | 0.0389 | 0.2889 |
| 8 | 0.1001 | 0.0647 | 0.0433 | 0.0397 | 0.0408 | 0.2648 |

Accuracy at N = 8: c3argmax 0.802, nbest-marginal 0.838, nbest-embed 0.850, C3-soft 0.886, nbest-text 0.594.

**Paired differences (95 %, subject-clustered):**

| N | marginal - C3-soft | marginal - c6-tau | marginal - shuffled (mean of 3) | embed - marginal | marginal - k1 |
|---|---|---|---|---|---|
| 2 | +0.0100 [-0.0000, +0.0192] | -0.0526 [-0.0651, -0.0419] | -0.0008 [-0.0030, +0.0013] | +0.0007 [-0.0066, +0.0087] | -0.0246 [-0.0343, -0.0153] |
| 4 | +0.0025 [-0.0069, +0.0102] | -0.0508 [-0.0634, -0.0374] | +0.0025 [-0.0006, +0.0070] | +0.0040 [-0.0022, +0.0109] | -0.0219 [-0.0281, -0.0157] |
| 8 | -0.0036 [-0.0138, +0.0057] | -0.0604 [-0.0708, -0.0493] | -0.0014 [-0.0045, +0.0019] | +0.0011 [-0.0053, +0.0080] | -0.0250 [-0.0343, -0.0160] |

**Hypotheses (k = 3, the primary; k = 2 gives the same four verdicts):**

| | verdict | number | predicted |
|---|---|---|---|
| H-N1 calibration | **fails** | below c6-tau at every N (interval off zero each time), but not below C3-soft at N = 8: -0.0036 [-0.0138, +0.0057] | hold |
| H-N2 accuracy | **holds** | 71 of 157 eligible rows recovered = 0.45 [0.37, 0.56] (needs >= 1/3); per N 14/41, 29/55, 28/61 | hold weakly |
| H-N3 it is the alternatives | **fails** | marginal - shuffled at N = 8: -0.0014 [-0.0045, +0.0019]; no N has the interval below zero | hold |
| H-N4 one pass is enough | **holds** | embed - marginal +0.0007, +0.0040, +0.0011 (all within 0.01) | fail |

One of four as predicted (H-N2).

**Other reported numbers.**
- nbest-text is far worse than every other arm (AURC 0.26 to 0.31; accuracy 0.56 to 0.59 against c3argmax's 0.80
  to 0.83), and its shuffled control is worse still (text - shuffled -0.046, -0.061, -0.081, intervals below zero):
  the text arm is the only one where the identity of the alternatives shows.
- On the H-N2 rows, nbest-text is right on 0.29 / 0.45 / 0.44 (N = 2, 4, 8), C3-soft on 0.00 / 0.36 / 0.07,
  nbest-embed on 0.00 / 0.33 / 0.20.
- Trained routers (descriptive), k = 3, marginal - C3-soft: +0.0117 (N = 2), +0.0075 (N = 4), +0.0527
  [range +0.0442, +0.0620] over three router seeds at N = 8; marginal - c6-tau at N = 8: +0.0045
  [-0.0039, +0.0109]; embed - marginal at N = 8: +0.0274 [+0.0222, +0.0340]. Under a trained router at N = 8
  the n-best arms do not beat confidence-gated text and are well behind C3-soft.

**Reading (mine, not pre-registered).** N-best over whole names improves on the argmax handoff (about -0.025 AURC,
+0.03 to +0.04 accuracy) and recovers 45 % of the rows where the gold bridge is candidate 2 or 3, but it does not
beat the per-position soft mixture, and the calibration gain is the same with another row's alternatives. So the
gain in AURC comes from the weights (how sure the writer is of candidate 1), not from which alternatives are sent;
the accuracy recovery on the eligible rows (under 3 % of rows) is the only place their identity matters. This is
the plan's "if it does not hold" outcome for calibration: the "reader uses only a scalar" finding carries over to
intact alternatives. Limits: one specialist set; shuffled controls under oracle routing only; tier 2 not run.

## Erratum, 2026-11-30: per-query cost (C7)

The (C7) lines above ("the 1.7B generalist 0.02-0.03 s/query ... the composed system is the cheaper one per
query", repeated in the G4 reading and the cost summary) are wrong. The committed generalist timings are 0.012-0.014
s/query on 2-hop chains at batch 128 in all 17 1.7B calibration files (`freeze/tier4/compose/c1calib*.json`); the
composed text handoff takes 0.0105 / 0.0142 / 0.0246 s (oracle) and 0.0147 / 0.0186 / 0.029 s (trained routers) at
N = 2 / 4 / 8 (`timing_per_query.json`). Level at N = 2, about twice as slow at N = 8: prediction (C7) holds at
N = 8. Found by the claim-to-evidence audit (`writeup/06-claim-evidence.md`).

## Reciprocal handoff (A to B to A): pre-registration (2026-11-30, before any new number exists)

Plan: `specs/plan/plan-adw-reciprocal-handoff.md` (owner decisions 2026-11-30: the existing tier 4 N = 2 three-hop
chains, oracle routing only, build now). Eval only, nothing trains; fp16; one lane of the GPU queue. No number of
any new arm exists at this commit.

**What is already known, and what was looked at.** The pooled accuracies of three of the arms on this test split
are already published: soft-soft 0.978 and text-text 0.986 (retrained specialists, oracle routing, `n2_joint_test3`;
the paper's N = 2 three-hop row), and argmax-argmax with them (the per-item export
`experiments/per_item/tier4/{retrained,original}/rc_oracle_n2.jsonl.gz` holds all three row for row). H-R1, H-R4
and H-R5 are therefore written with the pooled soft and text numbers in view; H-R2, H-R3, the preconditions, and
everything by owner order are not. No existing result split by owner order and no per-handoff number was looked at
before this section was written. What was looked at while building: the row counts of `n2_joint_val`,
`n2_joint_test2` and `n2_joint_test3` by hop count and owner order (data only); the first chain of
`n2_joint_test3` and that one chain's frozen rows (c6, c3argmax, c3soft, both sets: all six correct), to read the
file formats; the selected T and its validation AURC table (`compose{,_u}/T_n2.json`); the GPU wall time of the
reference arms in the N-best run (about 7 s per arm on this split); and one CPU smoke
run of the runner on the first 24 rows of `n2_joint_test3` (retrained set, fp32) with the per-arm accuracy output
switched off: read from it were the integrity lines (the five identity arms equal the in-job reference arms and
the frozen predictions on 24 of 24 rows), the wall times, and the shuffle flags of the nine shuffled files (every
row shuffled, no row its own donor). The answers and accuracies of the new arms on those 24 rows were not read and
the files were deleted. The smoke run changed no rule.

**Question.** Neither part of the two-way inhibition experiment exchanges latent messages in both directions. Can
two frozen specialists complete a chain that needs a soft message in each direction (A to B, then B to A), is each
message necessary, and is its content what the reader uses?

**Setting.** N = 2. `data/tier4/n2_joint_test3.jsonl`: 624 three-hop chains whose owners alternate, 372 with
owners (d0, d1, d0) and 252 with (d1, d0, d1) (labels `010` and `101`; the second is the mirror test). In each
chain A = the owner of hops 1 and 3, B = the owner of hop 2: A writes X (the hop-1 bridge), B reads X and writes Y
(the hop-2 bridge), A reads Y and answers. Handoff 1 = X, A to B; handoff 2 = Y, B to A. Validation: the 3-hop rows
of `n2_joint_val`, 250 rows (114 `010`, 136 `101`); its 750 two-hop rows are not used. Oracle routing only.
Specialist sets: **retrained** (`spec-d{k}u-tier4-s0`, primary) and **original** (`spec-d{k}-tier4-s0`,
replication), from the freeze, read only. Soft handoffs at each set's selected T (`T_n2.json`: **1.5 retrained**,
2 original), the T its frozen C3-soft predictions were made at. Writer and reader as the paper's arms: prefix
writer prompt, at most 4 name tokens over the entity-name step vocabulary, greedy reader of at most 12 tokens,
batch 128 in file order.

**Arms** (`callosum/eval/reciprocal.py`; each handoff takes its form independently):

| arm | handoff 1 (X) | handoff 2 (Y) | purpose |
|---|---|---|---|
| soft-soft | soft | soft | the reciprocal latent channel (= c3soft at T) |
| argmax-argmax | argmax | argmax | does the distribution matter (= c3argmax) |
| text-text | text | text | ordinary message passing (= c6) |
| oracle | gold name | gold name | upper bound (= c6o) |
| none | hidden | hidden | lower bound; A alone on the question (= c2) |
| alone-b | none | none | B alone on the original question, no writer runs (for P-b) |
| forward-only | soft | hidden | no return message |
| return-only | hidden | soft | no outbound message |
| soft-text, text-soft | mixed | mixed | which direction costs what |
| shuffle-1, shuffle-2, shuffle-both; seeds 0, 1, 2 | soft, another row's at handoff 1, 2 or both | | is the content used at each handoff |

**Rules fixed now.**
- *Soft, argmax, text, gold.* The executor's existing handoff forms (c3soft: the writer's softmax at T over the
  name tokens, eos dropped and renormalised, mixing the reader's token embeddings at each name position; c3argmax:
  the argmax tokens spliced; c6: the argmax name as a string, re-tokenised; c6o: the true bridge as text while the
  writer still runs and is scored). Nothing in `callosum/eval/chain.py` changes.
- *Hidden.* No existing arm withholds one handoff of a chain (c2 runs no writer at all), so it is defined here: no
  message crosses, and the reader's input keeps, as text, the phrase the message would have replaced.
  Handoff 1 hidden: B's writer prompt is the usual hop-2 prompt with the hop-1 phrase standing where X would be,
  e.g. `Who is the mayor of Gus Brei's bank's headquarters city` in place of `Who is the mayor of <X>'s
  headquarters city`. Handoff 2 hidden: A's final input is the question as it stood before handoff 2's
  substitution, `Who is the mayor of the headquarters city of <X>?`, with X in the form handoff 1 has in that arm
  (A wrote X itself and needs no channel to have it; in forward-only X is spliced soft into A's own embeddings).
  Both hidden: the original question, which makes `none` the same computation as c2. The writers run in every
  arm and their step accuracy is recorded; a hidden handoff only withholds the message.
- *Shuffled.* At a shuffled handoff the reader gets another row's whole soft message of that handoff (its name
  positions and distributions). Donors are a derangement (no row donates to itself) among the rows of one reader
  call with the same owner order: the rows of one executor chunk (128 rows in file order) whose `owners` are equal,
  which under oracle routing at N = 2 is one reader call. Seed string `<seed>:recip-shuf:<handoff>:<first row id of
  the group>` (the N-best control's convention). A group of one row stays unshuffled and is counted. shuffle-1: B
  reads a foreign X and writes its Y from it; A reads that Y soft. shuffle-2: the chain is the row's own up to Y;
  A reads a foreign Y. shuffle-both: handoff 1 is deranged, then handoff 2 is deranged again with the added
  constraint that the donor's Y does not derive from the row's own X (a group of two cannot satisfy it; such rows
  are flagged `own_source` and counted). Chance matches are not removed: a donor whose message names the row's
  true bridge stays a donor; the fraction and the accuracy without those rows are reported.
- *Accuracy.* The executor's `correct`: exact match of the final answer against the gold answer after
  `normalize_text` (`callosum/eval/scoring.py`). Accuracy = its mean over the rows. No gating, no abstention; the
  confidence scores are recorded and not used.
- *Intervals.* Paired on the same rows; bootstrap over subject clusters (a chain's `subject`, the hop-1 entity:
  `callosum/eval/bootstrap.py`), 1,000 draws, percentile 95 %, the same draws for every arm, seed 0.
- *Three seeds.* The three derangement seeds. A shuffled control's accuracy is the mean over its seeds (range
  reported); in a paired difference each row's control value is its mean over the three seeds. There is one
  specialist set per condition (no specialist seeds).
- *Thresholds* are inclusive (>= and <=) on unrounded point estimates.
- *Split by owner order.* Every accuracy, difference and interval is also computed on the `010` rows and on the
  `101` rows.
- *Integrity unit* (first in each job; a failure stops the job with exit 7 before any other arm runs, and the
  analysis refuses to write a result). Row for row on the answer string and on `correct`: soft-soft = c3soft at T,
  argmax-argmax = c3argmax, text-text = c6, oracle = c6o, none = c2, each against the same arm run through the
  unchanged executor in the same job (validation and test), against the frozen predictions under the freeze's
  `compose{,_u}/preds` (test), and for the first three against the committed per-item export (test).

**Preconditions** (job `reciprocal_pre.sh`; the 250 validation rows, both orders pooled; per-order values
reported). The primary set failing any of them makes the experiment void: `reciprocal.sh` does not run and the
failure is reported. The replication set has its own; failing them voids the replication only.
- **P-a.** oracle accuracy >= 0.90.
- **P-b.** Each specialist alone on the original question <= 0.05: d0 alone and d1 alone, each over all 250 rows (a
  row's A alone is arm `none`, its B alone is arm `alone-b`); and arm `none` <= 0.05.
- **P-c.** forward-only <= 0.10 and return-only <= 0.10.

**Hypotheses** (thresholds as in the plan; `n2_joint_test3`, primary set; the replication set is reported the same
way next to it).
- **H-R1 (the round trip works).** acc(soft-soft) >= acc(oracle) - 0.05, point estimates, all 624 rows. The paired
  difference and its interval are reported.
- **H-R2 (each message is used).** acc(soft-soft) - acc(shuffle-1) has its interval above zero, and so has
  acc(soft-soft) - acc(shuffle-2); all rows; each control the mean of its three seeds. Each seed, each order and
  shuffle-both are reported.
- **H-R3 (the return costs no more than the outbound message).** loss-1 = acc(text-text) - acc(soft-text) is the
  accuracy lost by making handoff 1 soft; loss-2 = acc(text-text) - acc(text-soft) by making handoff 2 soft.
  "Within 0.02" means |loss-2 - loss-1| <= 0.02 on the point estimates (two-sided; the difference equals
  acc(soft-text) - acc(text-soft)). The signed difference, its interval and the one-sided reading
  (loss-2 - loss-1 <= 0.02) are reported.
- **H-R4 (both orders).** H-R1's inequality holds on the 372 `010` rows and on the 252 `101` rows, each separately.
- **H-R5 (distribution against token).** |acc(soft-soft) - acc(argmax-argmax)| <= 0.02, point estimates, all rows.
  Reported, not decisive.

**Prediction (from the plan).** P-a to P-c hold. H-R1, H-R2 and H-R4 hold (the pooled 0.978 is already known).
H-R3 fails mildly: the second handoff costs more, because its writer read a soft token. H-R5 holds.

**Readings (from the plan).** H-R1, H-R2 and H-R4 hold: a reciprocal soft exchange between two frozen same-base
specialists works, and both messages are used. H-R1 fails: the round trip compounds loss; reported by handoff
(each writer's step accuracy per arm). H-R2 fails at a handoff: that message is not what the reader uses there.

**Deviations from the plan, and choices it left open.**
- *Hidden* had no precedent in the chain executor and is defined above. For handoff 2 the plan's "the span is left
  as the unresolved phrase" could also mean handing A the original question; that reading is arm `none`. The one
  chosen gives A everything it has without a return message (its own X), which is the harder control for P-c.
- *"Each specialist alone"* (P-b) is read by domain (d0, d1), assembled from `none` (the row's A) and the new arm
  `alone-b` (the row's B); the by-role values are reported.
- *T.* The plan says "the selected T = 1.5"; that is the retrained set's. The original set runs at its own
  selected T = 2, the T of its frozen C3-soft predictions, so that its integrity unit can hold. The original set
  is not also run at 1.5.
- *"Beats ... with the interval off zero"* (H-R2): the lower end of the paired interval is above zero, against the
  mean of the three seeds, on all rows, for shuffle-1 and for shuffle-2 separately. shuffle-both is a control that
  is reported but is in no hypothesis.
- *H-R3* is titled one-sided and worded two-sided in the plan; the two-sided wording decides, the one-sided value
  is reported.
- *H-R1 / H-R4 / H-R5* are decided on point estimates (the plan gives no interval clause for them).
- The integrity unit also checks oracle = c6o and none = c2 (the plan names three arms).
- The pre job runs only the arms the preconditions and the integrity unit need on validation; the other arms have
  no validation numbers.
- The plan's "hidden-hidden equals the no-channel arm" test is on the answer, `correct` and the reader's scores;
  `none` also records the two writers' names, which c2 does not have.

**What it will not show (from the plan).** Same-base fine-tunes with one tokenizer; one specialist set per
condition; oracle routing; a sequential exchange (each model speaks in turn), not simultaneous mutual conditioning;
no confidence gating; N = 2 only. A gated or simultaneous version is a later experiment, only if this one holds.

**Run.** `experiments/gpuq/reciprocal_pre.sh` (about 8 min), then `experiments/gpuq/reciprocal.sh` `--after` it
(about 15 min; hard stop 2 GPU-h for both, `RECIP_MAX_MIN`); GPU queue, one lane, `--project callosum --class
normal --nice 10`; each takes `--print`. Runner `scripts/dl385/_tier4_reciprocal.py` (preds under
`$CALLOSUM_SCRATCH/tier4/compose_recip/{retrained,original}/preds`); analysis
`scripts/analysis/tier4_reciprocal.py` -> `experiments/tier4/reciprocal_pre.json`,
`experiments/tier4/reciprocal.json`. Tests: `tests/test_reciprocal.py`.

## Reciprocal handoff (A to B to A): run log (2026-11-30)

Jobs: `reciprocal_pre.sh` (`20261130073610-8f81`, exit 0, 0.04 GPU-h) and `reciprocal.sh` (`20261130073610-d43d`,
exit 0, 0.11 GPU-h); 0.15 GPU-h against a budget of about 0.5 (hard stop 2). Summaries: `reciprocal_pre.json`,
`reciprocal.json`. No deviation from the pre-registration above.

**Integrity.** soft-soft, argmax-argmax, text-text, oracle and none equal c3soft, c3argmax, c6, c6o and c2 on
624 of 624 test rows, in-job and against the frozen predictions, on both specialist sets.

**Preconditions: hold on both sets** (250 validation rows). Oracle 0.976 (retrained) / 0.988 (original); each
specialist alone, no handoff, forward only and return only all 0.000.

**Accuracy on `n2_joint_test3`** (624 chains: 372 d0-d1-d0, 252 d1-d0-d1; oracle routing):

| arm | retrained (T = 1.5), primary | 010 | 101 | original (T = 2), replication | 010 | 101 |
|---|---|---|---|---|---|---|
| oracle (gold names) | 0.992 | 0.987 | 1.000 | 0.973 | 0.984 | 0.956 |
| text-text | 0.986 | 0.976 | 1.000 | 0.913 | 0.900 | 0.932 |
| argmax-argmax | 0.986 | 0.976 | 1.000 | 0.913 | 0.900 | 0.932 |
| soft-soft | 0.978 | 0.976 | 0.980 | 0.910 | 0.892 | 0.936 |
| soft-text / text-soft | 0.979 / 0.986 | 0.976 / 0.976 | 0.984 / 1.000 | 0.915 / 0.913 | 0.903 / 0.895 | 0.932 / 0.941 |
| forward only / return only | 0.000 / 0.003 | | | 0.000 / 0.000 | | |
| none; either specialist alone | 0.000 | | | 0.000 | | |
| shuffle-1 / shuffle-2 / shuffle-both (mean of 3 seeds) | 0.048 / 0.036 / 0.011 | | | 0.044 / 0.035 / 0.009 | | |

**Hypotheses** (paired, subject-clustered, 95 %):

| | retrained (primary) | original (replication) | predicted |
|---|---|---|---|
| H-R1 round trip within 0.05 of the oracle | **holds**: -0.014 [-0.038, 0.000] | **fails**: -0.063 [-0.118, -0.019] | hold |
| H-R2 each message is used | **holds**: +0.930 [0.899, 0.955] against shuffle-1, +0.941 [0.908, 0.963] against shuffle-2 | **holds**: +0.866, +0.875 | hold |
| H-R3 the return costs no more (within 0.02) | **holds**: loss-2 minus loss-1 -0.006 [-0.020, 0.000] | **holds**: +0.002 [-0.011, +0.015] | fail |
| H-R4 both orders | **holds**: -0.011 (010), -0.020 (101) | **fails**: -0.091 (010), -0.020 (101) | hold |
| H-R5 soft within 0.02 of argmax | **holds**: -0.008 | **holds**: -0.003 | hold |

Primary set: all five hold; four of five as predicted (H-R3 was predicted to fail and holds).

**Reading, by the pre-registered rule (primary set): a reciprocal soft exchange between two frozen same-base
specialists works, and both messages are used.** Each one-way arm scores 0.000 to 0.003, each shuffled message
drops accuracy to 0.04-0.05, and the soft round trip is 0.014 below gold names and 0.008 below text.

**Notes (mine, not pre-registered).**
- The soft channel adds nothing over tokens here: argmax-argmax equals text-text row for row in accuracy, and
  soft-soft is 0.008 below them on the primary set. The result is that the round trip works through the reader's
  embedding space, not that the distribution helps.
- On the original set the round trip is 0.063 below gold names, but text-text and argmax-argmax are 0.060 below
  as well (0.913): the loss on that set is the specialists' handoff names (the reason the set was retrained), not the
  soft channel. H-R1 and H-R4 fail there for every channel.
- What little the soft form costs on the primary set is at the first handoff on d1-d0-d1 chains (soft-text 0.984,
  text-soft 1.000).

**Limits.** Same-base fine-tunes, one tokenizer; one specialist set per condition; oracle routing; a sequential
exchange, not simultaneous mutual conditioning; no confidence gating; N = 2; 624 chains.

*Clarified 2026-12-05 (independent audit 2, A302-338; verdicts unchanged):* H-R1, H-R4 and H-R5 are point-estimate
criteria; the intervals in the table are reported beside them and decide nothing. The pooled soft, argmax and text
accuracies were known when they were registered (the registration says so); the new evidence is in the one-way
and shuffled controls and the split by owner order. On the original set H-R1's difference is -0.0625 (-39 / 624)
[-0.1183, -0.0185] (`reciprocal.json`; printed above rounded to -0.063 [-0.118, -0.019]): an accuracy loss whose
interval straddles the -0.05 margin, so the original pair does not demonstrate noninferiority to gold. "The soft
channel adds nothing over tokens" (note above) means that superiority of the soft message over sending tokens was
not demonstrated (H-R5, soft minus argmax, -0.0080 [-0.0255, 0.0000] on the primary set); it is not an equivalence
result.

## Cache reuse (E3): pre-registration (2026-12-02, before any number exists)

Plan: `specs/plan/plan-adw-channel-options.md`, E3 (owner decision 4, 2026-12-02: the hold is lifted; built now as a
follow-up, not for the current draft; the context source is fixed as below). Speed only, eval only: nothing trains;
fp16 on the GPU; one lane of the GPU queue. No E3 number exists at this commit. What was looked at: a CPU smoke run
of the runner on dl385 (GPUs hidden) with the base Qwen3-0.6B standing in for every specialist (N = 2, 4 rows per
file, L = 16 and 32, seed 0, a synthetic passage file), checked only for completing and for the record format; it
carries no specialist number. The question is about engineering cost, not about the paper's claims (the plan: lowest priority;
the synthetic tiers have no long shared context).

**Question.** The tier 4 specialists are full fine-tunes of one base. When a shared context sits in front of every
question, can a reader skip re-reading it by reusing another model's K/V cache of it, and at what accuracy cost?

**Setting.**
- N = 8. The retrained specialists `spec-d{k}u-tier4-s0` (k = 0..7; the freeze,
  `tier4/runs/spec-d{k}u-tier4-s0/final`, read only), and the base they were all fine-tuned from, `Qwen/Qwen3-0.6B`
  (`models:` in `configs/tier4/specialist_d{k}u.yaml`), from the HF cache. 28 layers, so the split is at layer 14:
  "lower" = layers 0-13, "upper" = layers 14-27 (`n_layers // 2`).
- Rows (`scripts/dl385/_tier4_cache_reuse.py` defaults; the ids land in the run's `manifest.json`):
  - **one-hop**: 100 rows of each `d{k}_id_test` (800 rows), a seeded sample
    (`random.Random("cache-reuse:rows:d{k}_id_test")`, kept in file order). Reader = the owner d{k}.
    **Writer = d((k + 1) mod 8)**: a same-base fine-tune that does not own the fact; on a one-hop row it only
    encodes the shared context.
  - **joint**: 800 rows of `n8_joint_test2` (all 2,000 are known 2-hop chains; seeded sample
    `cache-reuse:rows:n8_joint_test2`, file order). Oracle routing. Writer = the hop-1 owner, which writes the
    bridge name as tier 4's C6 writer (greedy over the entity-name tokens + eos, 4 steps, the "prefix" prompt) after
    the passage, on its own cache of it, once per row; reader = the hop-2 owner, which reads C6's text form of the
    rewritten question. The writer's name is the same in every arm of a row, so the arms differ only in the
    reader's context cache.
- **Shared context.** WikiText-103 (`Salesforce/wikitext`, `wikitext-103-raw-v1`, test split) paragraphs: every
  non-empty line that is not a section heading (` = ... = `), stripped, in file order. A row's passage starts at
  paragraph `sha256("cache-reuse:<seed>:<row id>") mod #paragraphs` (first 8 bytes, big-endian); consecutive
  paragraphs (wrapping round the split) are joined with a newline until the text has at least L tokens under the
  Qwen3 tokenizer, and the token ids are cut to exactly L. The passage depends only on the row id, the seed and L:
  the same for the writer, the reader, the base and every arm. **L in {200, 800, 2000}**; H-K1 and H-K3 are read
  at 800, H-K2 at 800 and 2000; every L is reported.
- Prompt: the passage's L tokens at positions 0..L-1, then the question segment `"\n\n" + <question> + "\nAnswer:"`
  (the writer: `"\n\n" + <C6 writer prefix>`), positions continuing at L (as in one unpadded full prompt; a test
  checks it). Greedy, at most 12 new tokens, eos stops; correct = tier 4's `exact_match`.

**Arms** (`callosum/eval/cache_reuse.py`; what the reader attends to over the passage):

| arm | context K/V | the reader's own context compute |
|---|---|---|
| own (baseline) | its own encoding | all 28 layers |
| writer-all | the writer's, every layer | none |
| writer-lower | the writer's K/V for layers 0-13; for 14-27 the reader's own layers run over the writer's residual stream entering layer 14 | layers 14-27 |
| base-all | the base's encoding, every layer (one encoding serves every specialist) | none |
| base-lower | the base's K/V for 0-13; the reader's own 14-27 over the base's residual | layers 14-27 |
| shuffled | the reader's own encoding of another row's passage | (control) |
| writer-lower-splice, base-lower-splice (descriptive) | the source's K/V for 0-13; the reader's own full-pass K/V for 14-27 | all 28 (saves nothing) |
| no context (reference) | no passage; the specialists' own prompt | - |

**Rules fixed now.**
- *Seeds.* Three: 0, 1, 2. Seed s fixes both the passage choice (above) and the shuffle. Every arm runs at every
  seed on the same rows; accuracies are given per seed with mean and range; a row's correctness is averaged over
  the seeds before the paired interval.
- *Shuffled.* Rows are processed in batches that share (question type, writer, reader); inside one batch the rows
  are deranged with `random.Random("<seed>:cache-shuf:<L>:<first row id in the batch>")`, and each row reads the
  reader's own cache of its donor's passage. A row is never its own donor (a test). A batch has at least two rows
  unless its whole group is one row. Rows alone in their group are pooled and deranged among themselves with
  `random.Random("<seed>:cache-shuf:<L>:singletons")` (a single such row draws its donor from the call's other rows
  with the same generator); each reads its own reader's encoding of the donor's passage, and `shuffled_from` is
  recorded. A row with no possible donor (a one-row call) is left unshuffled; the analysis drops it from the
  shuffled comparison and reports the count. All passages have L tokens, so any cache fits any row position for
  position. The control is the **passage-noise floor**: own -
  shuffled is reported next to every cost, and a cost within it is not read as a cache effect.
- *Cost* of an arm = acc(own) - acc(arm) on the same rows, per question type and L; 95 % interval by a paired
  subject-clustered bootstrap (`callosum.eval.bootstrap.diff_ci`: subjects drawn with replacement, 1,000 draws,
  draw seed 0, the same draws on both sides).
- *Precondition P-K* (per question type and L): own's seed-mean accuracy is at least 0.80 x the no-context accuracy
  on the same rows. The specialists never saw a long prefix in training; where P-K fails, the accuracy hypotheses at
  that type and L are **void** (reported, not read). Timing does not depend on it.
- *Timing.* Rows: the first 8 one-hop rows of each domain in the sample (64), passage seed 0. Per row at reader
  batch 1 (the primary: latency) and per domain batch of 8 (descriptive: throughput), the reader's prefill in
  seconds: `full` = context + question in one forward from nothing (the cost without reuse); `writer-all` /
  `base-all` = the question on top of the reused cache; `writer-lower` / `base-lower` = the reader's layers 14-27
  over the source's residual, then the question. The source encodings are computed beforehand and not timed (the
  writer and the base pay for them anyway). First-token logits only; `torch.cuda.synchronize` before and after each
  measurement; one untimed warm-up per measurement set, then the median of 3 repeats. Saving per row =
  1 - t(arm) / t(full); reported as median and IQR per L, batch size and arm.
- *Confidence-gated arm* (owner decision 2026-12-02, added before any number exists). For each reuse arm (writer-
  lower, base-lower, writer-all, base-all) and L: per row, the reuse arm's answer when the reader's first-token
  logit margin in that arm is >= tau, otherwise the own arm's answer (the reader falls back to reading the passage
  itself). Computed in the analysis from the recorded margins and answers.
  - *Calibration rows*, disjoint from the test rows: 25 other rows of each `d{k}_id_test` (200; seeded sample
    `cache-reuse:rows:cal:d{k}_id_test` of the rows not in the test sample) and 200 other rows of `n8_joint_test2`
    (`cache-reuse:rows:cal:n8_joint_test2`, from the rows not in the test sample); every arm at every L, passage
    seed 0 (units `cal-{onehop,joint}-L{L}-s0`).
  - *tau rule*: candidates are the arm's distinct first-token margins on the calibration rows (both types) and
    +inf (always own); tau is the smallest candidate (the most reuse) at which the gated accuracy on the
    calibration rows is at least own's calibration accuracy - 0.02 on each question type separately. +inf always
    qualifies, so tau always exists. tau is fixed per arm and L before the test rows are read.
  - *The bar*: on the test rows at that tau, the coverage (share of rows that keep the reuse answer, pooled over
    seeds and types) and the gated accuracy per type, with its cost against own (paired clustered interval as
    above, a row's gated correctness averaged over seeds).
  - *Gated timing*: every row pays the reuse arm's prefill and a fallback row also pays own's full prefill:
    saving = 1 - (T(arm) + (1 - coverage) x T(full)) / T(full), with T the median per-row seconds at reader batch 1
    (timing rows above) and the coverage from the test rows at that L.

**Hypotheses** (thresholds as in the plan; H-K4 added by the owner):
- **H-K1** (lower reuse is nearly free). writer-lower or base-lower costs at most 0.02 at L = 800 on both one-hop
  and joint. Per arm and type: holds if the interval's upper end is <= 0.02, fails if its lower end is > 0.02,
  inconclusive otherwise; an arm holds if both types hold and fails if either fails; H-K1 holds if either arm
  holds and fails if both fail.
- **H-K2** (it saves time). For a lower arm at reader batch 1: the median saving is >= 0.30 at L = 800 and the
  median saving at 2,000 is larger than at 800. H-K2 holds if it holds for writer-lower or base-lower; the report
  names any arm that holds both H-K1 and H-K2 (the useful result).
- **H-K3** (full reuse is not free). writer-all and base-all each cost more than 0.05 at L = 800 on both types.
  Per arm and type: holds if the interval's lower end is > 0.05, fails if its upper end is <= 0.05, inconclusive
  otherwise; H-K3 holds if all four hold and fails if any fails.
- **H-K4** (the confidence-gated bar saves time at own's accuracy; owner, 2026-12-02). For some gated reuse arm
  (writer-lower, base-lower, writer-all or base-all) at its calibrated tau at L = 800: the gated saving (fallbacks
  charged) is >= 0.30, and its test cost against own is <= 0.02 on both types (point estimates; the intervals are
  reported). Per arm: holds or fails; void where P-K fails at 800; untestable without the calibration or timing
  units. H-K4 holds if any arm holds. Every L and every arm's coverage, accuracy and saving are reported.

**Prediction (from the plan).** H-K3 holds; H-K1 holds for base-lower; H-K2 holds only at 2,000 tokens (the 800
clause fails and the saving at 2,000 is at least 0.30). H-K4: no prediction (added by the owner, not in the plan).

**Deviations from the plan, and choices it left open.**
- *"writer-lower: its own above."* Read as the reader's own upper layers run over the source's residual stream at
  the split, because that is the only reading in which the reader skips any of the context (half of it). The
  literal reading (the reader's own upper K/V from its own full pass) saves nothing; it runs as the descriptive
  `*-lower-splice` arms, which also separate "foreign lower K/V" from "foreign residual". **Owner decision
  (2026-12-02): confirmed as built** (the writer's lower-half K/V, then the reader's own upper layers on the
  writer's layer-14 hidden state; the same for the base).
- *Which N and specialists*: N = 8, the retrained set (the only set of eight; all 56 ordered pairs occur among the
  2,000 joint rows). *One-hop writer*: d((k + 1) mod 8), fixed above. *Joint*: 2-hop chains only
  (`n8_joint_test2`), oracle routing; no trained router, no 3-hop rows.
- *Shuffled* is the passage-noise floor, not a hypothesis control: in E3 nothing is transmitted, so "another row's
  cache" differs from own only in which neutral passage it encodes.
- The precondition P-K and the three-state reading of "at most" / "more than" are added here; the plan gives the
  thresholds but not how an interval is read against them.
- The confidence-gated bar is the methods rule's gated fallback applied to reuse (owner decision 2026-12-02):
  E3 passes no message between the specialists, so the fallback is to own (the reader reads the passage itself),
  not to text. H-K4, the calibration rows and the gated timing were added on 2026-12-02, before any number existed
  (the first submission of the job was stopped while loading weights; nothing was scored).
- Timing is at reader batch 1 (latency); the batch of 8 is descriptive. The plan does not fix a batch.

**Budget.** About 2 GPU-h, hard stop 4. Not measured (both GPUs were in use while this was written). Estimate: per
row, four 28-layer-equivalent context passes (own, writer, base, and the two half passes) at about 1 GFLOP per
token, about 13 TFLOP per row over the three L; 1,600 rows x 3 seeds is about 60 PFLOP, about 40 min at an
effective 25 TFLOP/s in fp16; plus about 30 min of launch-bound greedy decoding (8 arms, about 500 reader batches
per seed), the timing (about 5 min), the calibration rows (400 rows at seed 0, about a quarter of one seed) and
loading: about 1.4 GPU-h. The job runs the calibration rows and seed 0 at every L first, then the timing, then
seeds 1 and 2, and starts no unit after 220 min (`CACHE_REUSE_MAX_MIN`). If seeds 1 and 2 do not
finish within the hard stop, the analysis reads the seeds that finished and says so; rows, arms and rules do not
change. Accuracy batches hold at most 12,000 context tokens (6 rows at L = 2,000), estimated at about 18 GB with
nine fp16 models loaded; if that does not fit, only `--token-budget` is lowered (logged as a deviation).

**Open items (checked on dl385 on CPU, 2026-12-02; the GPUs were held by another tenant, so nothing was measured).**
1. WikiText-103 is **not** in the dl385 HF datasets cache (`$HF_HOME/datasets` holds ai2_arc, ceval, mmlu-redux,
   nq_open, trivia_qa, openbookqa, open_hermes). It has to be fetched once (owner's go; only the test split is
   read) or given as `--passages` before the job is submitted; until then `cache_reuse.sh --print` exits 3.
2. The base's revision: the specialists' `run_config.json` names `Qwen/Qwen3-0.6B` without a revision; the dl385
   HF cache holds exactly one snapshot of it, `c1899de289a04d12100db370d81485cdf75e47ca`, and the eight
   `spec-d{k}u-tier4-s0/final` configs match it in shape (28 layers, vocabulary 151,936). Taken as the base; not
   provable beyond that.
3. Throughput and memory are the estimates above, not measurements.
4. Resolved 2026-12-02: the owner confirmed "writer-lower" as built (see Deviations).

**Run.** `experiments/gpuq/cache_reuse.sh` (GPU queue, one lane; takes `--print`). Runner
`scripts/dl385/_tier4_cache_reuse.py` (preds under `$CALLOSUM_SCRATCH/tier4/cache_reuse/preds`); analysis
`scripts/analysis/tier4_cache_reuse.py` -> `experiments/tier4/cache_reuse.json`. Tests: `tests/test_cache_reuse.py`.
