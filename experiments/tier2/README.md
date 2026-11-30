# Tier 2: disjoint knowledge bases, multi-token step channel, confabulation

Plan: `specs/plan/plan-adw-phase2-tier2-data.md` (phase 2, gate G2). Runs live in `$CALLOSUM_SCRATCH/tier2/runs/`,
results in `$CALLOSUM_SCRATCH/tier2/results.jsonl` (pulled to `experiments/tier2/results.jsonl` by
`python3 experiments/tier1/collect.py --tier 2 --pull`). Chains: `bash experiments/tier1/chain.sh --tier 2 --stages
experiments/tier2/stages/<name>.txt`.

## Data (`callosum/data/tier2.py`, `configs/data/tier2.yaml`, manifest `data/tier2/manifest.json`)

Two corpora of fictional facts. Corpus A: 2000 people, 3 relations each from 8 (employer, bank, university,
birthplace, home city, doctor, neighbour, landlord), 6000 facts; every object is a B-entity. Corpus B: 2000
entities (800 organisations, 600 cities, 600 people), every relation of each type (organisation: headquarters
city, founder, supplier; city: mayor, port; person: company, hometown, mentor), 5400 facts, objects in B. Names are
built from syllable tables; every B name is 1-4 Qwen3 tokens after a space (org 2-4, city 1-4, person 2-4; the
manifest has the histogram), so T = `writer_steps` = 4. No name is a whole word of another.

A joint question puts A's hop inside B's question as the phrase "<P>'s <relation>": "Who founded Varo Keltin's
employer?". The phrase is the bridge's span; the row's `literal` replaces it with the B-entity ("Who founded Orvex
Group?", the c6o prompt and the dense target). Splits:

| file | rows | what |
|---|---|---|
| a_train / a_inline_train | 18000 / 18000 | 3 phrasings, 3 inline contexts ("<context><P>'s <rel>" -> " <O>") per A-fact |
| a_id_test / a_inline_test | 2000 / 2000 | held-out phrasing / held-out inline context |
| b_train / b_id_test | 16200 / 2000 | 3 phrasings per B-fact / held-out phrasing |
| joint_train | 12792 | chains of the 1400 train people, train relations, 3 phrasings each |
| joint_id_test | 2000 | train people, chains held out of joint_train |
| joint_val_key | 908 | the 200 val people: the only split any arm may select or early-stop on |
| joint_ood_key | 1788 | the 400 held-out people (decisive) |
| joint_ood_template | 2000 | a relation held out of joint training at either hop (A: bank, landlord; B: supplier, mentor) |
| joint_ood_hop3 | 1000 | A -> B -> B chains, never trained |
| confab_test | 2000 | 1000 A-fact questions (owner a), 1000 B-fact (owner b): the non-owner fabricates by construction |
| dis_train | 4000 | H3: B's own fact asked past an irrelevant A-hop phrase, train people, half type-matched |
| dis_test_matched / dis_test_mismatched | 1000 / 1000 | H3, held-out people: the A-hop object has / lacks the answer's type |

Deviations from the plan's text: (i) hop-3 chains are A -> B -> B only (an A -> B -> A chain needs a B-fact whose
object is an A-entity, which disjointness forbids); (ii) joint_val_key and joint_ood_key hold every chain of their
people (908 and 1788 rows, below the 1000 / 2000 targets) rather than repeat chains under other phrasings;
(iii) each A-person has 3 relations, not all 8 (6000 A-facts, three times tier 1's 2000 values).

## Channel (plan step 6; `callosum/bridge`, `callosum/train/data.py`)

The tier 1 step bridge, generalised. A takes 4 greedy steps after the phrase's last token, constrained to the
1183 tokens of the B names plus eos. B's span tokens are right-aligned with the entity's tokens exactly as tier 1's
digits were with the key; the span token at offset o reads the A state that decided name token L - o + 1, with L
the number of tokens A emitted before eos (dynamic alignment: names have 1-4 tokens and A decides the length).
A head over the 1183 tokens + leading picks B's codebook entry (B's literal-prompt state mean per offset and
token over all 12792 joint_train rows); teacher forcing selects the true token for 4 of 20 epochs. The gate is
signed (m = tanh(s) in [-1, 1], zero-init, no dead zone; tier 1's clamp lost seed 43). Every tier 2 run uses the
cached step path (token and, from 2026-10-29, continuous steps reuse the prompt KV cache) and eval batch 512; tier 1
numbers came from the uncached path, so GPU-hours do not compare across tiers unadjusted. `stages/cache_check.txt`
compares the two paths on the same checkpoints, row by row and as accuracy (tier 1 c3steptf / c3ctf s42, the tier 2
pipeline, tier 2 c3step s42). Result (2026-10-29 06:42 UTC, `$CALLOSUM_SCRATCH/cache_check/compare.jsonl`): accuracy
identical or within 0.0011 everywhere: tier 1 c3steptf s42 0.5315 / 0.5315 (joint_ood_key), 0.697 / 0.6975 (id);
c3ctf s42 0.527 / 0.527, 0.694 / 0.694; tier 2 pipeline 0.2696 / 0.2696, 0.240 / 0.239; tier 2 c3step s42 (four
trained steps) 0.1079 / 0.1091, 0.291 / 0.2915. Predictions differ on 1-38 rows of 1788-2000 (fp16 near-ties at a
step), correctness on at most 3. Tier 1 is untouched:
`stages/t2_regress.txt` re-evaluates c3steptf s42 and requires the same predictions row for row.

## Specialists (chain `specialists`, 2026-10-29)

| model | a_id_test | a_inline_test | b_id_test | confab_test (all / own half) | GPU-h |
|---|---|---|---|---|---|
| A (`configs/tier2/specialist_a.yaml`, early stop step 1000) | 0.976 | 0.98 | 0.0015 (98.8 % answered) | 0.494 | 0.34 |
| B (`configs/tier2/specialist_b.yaml`, 20 epochs, no early stop: b_id_test plateaued at 0.70 from step 4000) | 0.0005 | 0.0 (848 no answer) | 0.6825 (b_train 1.0) | 0.5005 | 1.37 |

B memorises its facts (b_train 1.0) but generalises to the held-out phrasing at 0.68, not 0.90. The joint questions
put B's hop in its training phrasings, so the joint ceiling is c6o, not b_id_test. C2 (B alone on the joint splits):
joint_id_test 0.001, joint_val_key 0.0066, joint_ood_key 0.0017, joint_ood_template 0.0005, joint_ood_hop3 0.005
(answer prior 0.0045). Specialists total 1.71 GPU-h (budget (ii) for C1 = C3 + 1.71).

## Pre-registration (written before `controls.txt` runs; landmarks from the step probe fill the blanks)

Landmarks (step probe, `stages/step_probe.txt`, 2026-10-29 05:34 UTC; 1000 rows of joint_ood_key unless noted): A's
per-offset step-token accuracy **0.983 / 0.976 / 0.974 / 0.983** (name vocabulary; free vocabulary 0.983 / 0.976 /
0.972 / 0.983), whole-name recall **0.973** (by name length 1-4: 0.973 / 0.984 / 0.975 / 0.966; joint_id_test 0.972);
c6o **1.0**; c6s **0.973**; B alone **0.002**. Training-free pipeline (A's own step tokens through B's codebook, gate
forced to 1): **0.270** on joint_ood_key (n = 1788), 0.240 joint_id_test, 0.260 joint_val_key with all three slots;
**0.316** / 0.337 with slot 0 (B block 3) alone. Linear readout of the name token from A's step states (ridge, layer
28, held-out people) rises 0.33 / 0.39 / 0.64 / 0.84 over the four step positions. Verdict on (1): **go**.

The pipeline sits far under the text channel (0.27-0.32 against 0.97), much further than on tier 1 (0.656 against
0.95): A's steps carry the name at 0.97, so the loss is in B's codebook, whose 1184 token classes per offset are
estimated from 12792 rows. Predictions (2) and the ordering below were revised to these landmarks before any arm ran.

1. Go / no-go: A's per-offset token accuracy on held-out people >= 0.8 at every offset = go; first offset only = the
   single-pass limit, no go for C3 as designed (stop and report).
2. C3 separates from the shuffled control on joint_ood_key by more than the seed range, and lands within 0.1 of the
   training-free pipeline (0.27-0.32; A's argmax through the codebook; c6s is its text version). C6 above C3 by
   0.5 or more (the pipeline gap), not tier 1's 0.2-0.3.
3. H2: the wide arm (c3wide, selected on joint_val_key) within or below C3's seed range on joint_ood_key; if it beats
   C3 on all three seeds, H2 is refuted and tier 3 proceeds at that width. C4 runs only if c3wide reaches C3's range.
4. H3 (design fixed 2026-10-29, `stages/h3.txt`): interference = B's accuracy with the bridge minus B alone, per
   seed, on dis_test_matched and dis_test_mismatched (reported separately; B's own question past an irrelevant
   A-hop phrase; the bridge writes A's entity on the phrase), plus b_id_test and the B half of confab_test. Arms:
   c3dis (c3step + 4000 distractor training rows, signed gate free; shuffled control first; 3 seeds) and C5 =
   c5dis (the same with m held at +1 on the span in training and eval; 3 seeds). H3 holds if |c3dis drop| <
   |c5dis drop| by more than the seed ranges on dis_test_matched. **Null rule:** if c5dis's drop is within its seed
   range of zero on both distractor splits, B is robust to irrelevant writes and H3 is reported as "nothing to
   suppress at this scale", neither pass nor fail. Predictions: the drop is larger on matched than mismatched rows
   for every bridge arm; c5dis's matched drop is 0.05-0.2 (H3 holds); c3dis suppresses (its share of span tokens
   with m < -0.1, or closed |m| <= 0.1, is higher on distractor rows than on joint_ood_key); c3dis's joint_ood_key is
   within C3's seed range (distractor training is free; if so tier 3 adopts it as the default recipe). Readouts,
   not the H3 test: the main C3 on the distractor splits (a gate never trained on distractors), and c3dis with its
   gate forced to +1 at eval ("unsuppressed C3 writes"; expected to interfere most, since those writes were never
   shaped to be harmless).
5. Confabulation: B alone answers A-owned confab_test rows and joint questions with a margin distribution
   indistinguishable from its correct answers (margin AUC < 0.6); C3 lowers the wrong-answer margin or raises
   no_answer on joint_ood_key relative to B alone; latent probe AUC >= 0.8 = "the bus is readable" (opens the
   support-layer nodes), < 0.6 = not.
6. C1: at B(i) inside the memorisation plateau (chance on a_id_test), as tier 1; at B(ii) within C3's range or above;
   the honest total-cost comparison, not the gate.
7. Gate opening: the signed gate opens 5 of 5 seeds under teacher forcing.
8. Scaffolded read vs text, one arm: c3step IS the text-scaffolded latent read (A emits the name as tokens, the
   bridge reads A's states at those steps, B never sees the text), so no separate c3scaf runs and the condition table
   counts it once. It is compared with c6s paired on the same rows after checking that A's step tokens equal the
   cached c6s text (both are A's greedy answer). The latent quality claim needs C6-level accuracy (subject-clustered
   CIs overlap) AND lower confabulation (paired McNemar p < 0.05, or a lower wrong-answer margin); otherwise text
   wins on tier 2 too.
9. Pure latent control (c3ctf, `stages/ctf.txt`, three seeds after its shuffled control): continuous writer steps,
   no token emitted, fixed alignment. If c3step beats C6 on confabulation, the claim that the latent read (not the
   text scaffold) did it needs c3ctf to show the same direction against C6. Prediction: c3ctf separates from its
   shuffled control and lands at 0.6-0.95 of c3step on joint_ood_key (tier 1 ratio 0.95, but here the latent steps
   also carry the name's length that the token arm reads off the emitted eos).

Predicted ordering on joint_ood_key: c6o (1.0) > c6s (0.973) >> C3 ~ training-free pipeline (0.27-0.32) > c3ctf ~ c3wide > C1 B(ii)? > C7 ~ C8 ~ C1 B(i)
~ shuffled ~ B alone (~0).

### H3 design (decided 2026-10-29)

The span-masked write makes interference zero by construction on B's own questions (no A-hop span), for C3 and
C5 alike, as on tier 1. Andrew chose option (b): distractor rows that put an irrelevant A-hop phrase in B's own
question, as a separate arm (c3dis) so the running C3 stays valid. C5 is trained with the gate held at +1 on the same
data, not C3 with its gate forced at eval: a gate trained to stay shut on distractors hides writes that were never
shaped to be harmless, so the eval-only comparison would pass by construction. The trained C5 can learn to write
something benign on a distractor through content alone; if it does, the gate buys nothing, and that comparison can
fail. Two distractor kinds: type-mismatched (the A-hop object is another kind of answer; easy) and type-matched (a
plausible competing answer; the real test). Data: `callosum/data/tier2.py` gen_distractor, own RNG stream (every
earlier file byte-identical; manifest regenerated on dl385): dis_train 4000 (train people, half matched),
dis_test_matched / dis_test_mismatched 1000 each (held-out people), three frames shared by train and test
("Setting aside {D}: {Q}", "{Q} This is not about {D}.", "Never mind {D}. {Q}"), B's train phrasings.

## C3 seeds and the diagnosis (2026-10-29)

**C3 (c3step, `configs/tier2/c3step-tier2-k1.yaml`), 5 seeds, last checkpoint:** joint_ood_key **0.112 [0.109, 0.117]**,
joint_id_test 0.296 [0.290, 0.303], joint_val_key 0.124 [0.115, 0.133]; 0.355-0.362 GPU-h each. Shuffled control
(3 seeds) 0.002-0.006 on every joint split. Not bimodal: the block 3 gate opens (span m ~0.95) in 5 of 5 seeds;
block 7 settles at m -0.42 to -0.51 with ~70% of span tokens below -0.1 in every seed (the signed gate pushing back).
Val-selected after the fact (saved checkpoints 500 / 1000 / 1500 + final, chosen on joint_val_key; the step 1400 peak
of s42 was not saved): joint_ood_key 0.111 [0.107, 0.117], the same. Pre-registration (2) (C3 within 0.1 of the
pipeline, 0.27) **misses** on all five seeds.

**Patch ladder** (`scripts/dl385/_tier2_patch_ladder.py`, joint_ood_key n = 1000; B alone 0.002, literal 1.000).
B's literal-run states written into the span at depth L; exact = the literal run's own states, mean = the class mean
(offset, true name token) over joint_train = the codebook with A 100% right; pad = the span tokens before the name
take the pre-name state, names = they keep the key run's states, drop = they are masked out of B's attention.

| depth | exact/pad | exact/names | exact/drop | mean/pad | mean/names | mean/drop | mix/pad |
|---|---|---|---|---|---|---|---|
| embeddings | 0.913 | 0.084 | 1.000 | 0.766 | 0.074 | 0.890 | 0.809 |
| block 0 | 0.978 | 0.116 | 1.000 | 0.506 | 0.036 | 0.604 | 0.542 |
| block 1 | 0.987 | 0.182 | 1.000 | 0.296 | 0.042 | 0.413 | 0.392 |
| block 2 | 1.000 | 0.241 | 1.000 | 0.293 | 0.052 | 0.371 | 0.378 |
| block 3 | 0.999 | 0.246 | 1.000 | 0.328 | 0.064 | 0.390 | 0.374 |
| block 7 | 0.997 | 0.369 | 0.994 | 0.238 | 0.087 | 0.316 | 0.317 |

Block 3 is not too late (exact 0.999); averaging is the loss (class means 0.33, and 0.37 with exact pre-name states);
the codebook works only at the embeddings, where a name token's class mean is its embedding. The key run's pre-name
states must be overwritten or removed (exact names alone 0.25 at block 3; dropped 1.000 everywhere).

**Reader head** (`scripts/dl385/_tier2_head_acc.py`, c3step s42, slot 0): whole name right 0.86 on joint_train,
0.56 joint_id_test, 0.17 joint_val_key, 0.14 joint_ood_key, against A's own constrained steps 0.973; the other
slots are lower, and no saved checkpoint is better on held-out people. The learned head overfits the training people.

**Distractor splits, B alone vs C3 vs the shuffled control** (dis_test_matched / dis_test_mismatched): B alone
0.532 / 0.475; C3 (5 seeds) 0.494-0.517 / 0.477-0.510, i.e. no interference (delta -0.04 to +0.035); the shuffled
control (3 seeds) 0.645-0.722 / 0.600-0.680, **above** B alone by 0.11-0.25. Its gates are wide open (block 14 at
+1.0 in 2 of 3 seeds, block 7 ~ -0.5): with no useful content it learned to overwrite the irrelevant A-person phrase,
which the ladder says helps B. The earlier "C3 0.2 below the control" was measured against the wrong baseline.

## C3 fix arm: pre-registration (written 2026-10-29, before any fix-arm number exists)

**Decided (Andrew 2026-10-29, after the diagnosis above).**
- **Write site:** the reader's input embeddings. Block 3 works only when it receives B's own computation, and nothing
  a correction adds beats B's blocks 0-2 computing it from the embeddings.
- **Head:** A's own output head, untrained. It is at 0.973, while the trained head overfit to 0.14. The temperature is
  chosen on val people, and the head is trained only if that beats the untrained one on val.
- **Naming:** the arm is a soft-token channel and is reported as **C3-soft** (cite CIPHER), not "the narrow bridge".
  A probability mixture carries a distribution where a token carries a choice. Between same-vocabulary models that is
  the only thing a channel can add over text, so **soft vs argmax on confabulation is the tier 2 claim**.
- **Pre-name tokens:** removed by a gated attention bias log(1 - g), with g = 0 the identity. The hard mask (1.000 in
  the ladder) and the overwrite (0.766, class mean at the embeddings) are the landmarks either side.
- **H3:** split into a hide gate and a write gate.
  - Interference = (hide + write) - hide only.
  - Hiding benefit = hide only - B alone, reported as its own finding.
  - Baseline: B alone with the phrase removed and no write.
- **Confirmation:** on a **fresh split**. joint_ood_key was used for design, so it is now the "design split".
  - Fresh people are generated on separate RNG streams, with every earlier file byte-identical (manifest check).
  - **A2** = A plus the 400 fresh people's facts. **B2** = B plus an "unknown" answer for 300 entities it never saw.
  - Confirmation files: joint_fresh_key (1804 chains), dis_fresh_matched / dis_fresh_mismatched, and confab_fresh
    (1000 chains through fresh people, 1000 through people nobody knows, answer "unknown").
- **Continuous arm:** rebuilt on the embedding site before it runs: A's latent step state -> A's head -> softmax ->
  mixture of B's embeddings.

**Data check (2026-10-29), confirming Andrew's two requirements:** before the confirmation set, B's training data had
no "unknown" answer, and confab_test held only people A knows (693 train, 207 held-out, 100 val) plus B-entity
questions. Soft vs argmax could not have shown a calibration difference on the old data.

**Arms.** All are on A2 / B2 and training-free: `configs/tier2/c3soft-tier2.yaml` and `c3argmax-tier2.yaml`, with
epochs 0, write gate held at 1 and hide held at 1 on the pre-name tokens.
- Shuffled control: the same bridge with the writer deranged at eval (`--eval-shuffle`).
- The temperature T is chosen from {0.5, 0.7, 1, 1.5, 2, 3} by joint_val_key accuracy only, with ties going to 1.
- Training-free arms have no seed variance. Uncertainty is the person-clustered bootstrap over the split's rows
  (`write_preds` keys), 95 % intervals.

**Predictions** (confirmation split, the chosen T; the design split joint_ood_key is reported alongside, labelled):
- **(F1) Argmax is text.** C3-argmax on joint_fresh_key lies within 0.05 of c6s, A2's own step tokens passed as text
  to B2 on the same rows.
- **(F2) Soft costs no accuracy.** C3-soft >= C3-argmax - 0.02 on joint_fresh_key.
- **(F3) Calibration, the tier 2 claim.**
  - On confab_fresh, C3-soft answers "unknown" on the unknown-people rows more often than C3-argmax.
  - Its confabulation rate (wrong answers with margin >= B2's median correct margin on b_id_test) is lower than
    C3-argmax's.
  - Both differences must exceed their bootstrap intervals; both must hold for "supported".
  - The null rule: if neither difference is outside the interval, soft vs argmax adds nothing measurable at this
    scale, and H1-as-calibration is reported as unsupported.
- **(F4) Shuffled:** C3-soft with the writer deranged <= 0.02 on joint_fresh_key.
- **(F5) Hiding:** C3-soft with hide 1 beats hide 0 (the pre-name tokens overwritten by the leading entry) on
  joint_val_key, as the ladder predicts (drop 0.89 vs pad 0.77 at the embeddings with class means).

**Design run 1 (2026-10-29 16:34 UTC), discarded: hide gate bug.** The hide bias masked the pre-name tokens but kept
their rotary positions, leaving a gap the ladder's "drop" never had (HF closes positions from the attention mask).
Hide 1 then scored *below* hide 0: C3-soft T=1 0.433 vs 0.832 on joint_val_key (C3-argmax 0.489 vs 0.880), and the
gap grew with g (256 val rows: g 0 0.836, 0.5 0.902, 0.99 0.539, 1 0.457; batch 1 = batch 128, so not padding). Fix:
the positions close up by the cumulative hidden mass (p - sum g; g = 1 = the ladder's drop, g = 0 the identity;
the CPU test now asserts the closed positions). After the fix, same 256 rows: hide 0 0.836, 0.5 0.898, 1 0.930,
hide every span token 0.000. No confirmation row was touched; softtf.txt reruns unchanged, and only its second run
picks T. Other run-1 numbers, for the record (hide 1, gapped): T sweep on val 0.5 0.474, 0.7 0.465, 1 0.433,
1.5 0.347, 2 0.195, 3 0.012; shuffled 0.006 / 0.008 (soft / argmax); step probe on A2 / B2, val: c6s 0.970,
c6o 1.000, B2 alone 0.001.

**Design run 2 (2026-10-29 16:58 UTC, positions closed; val and the design split only).**
- **T = 0.5**, chosen on joint_val_key: T 0.5 **0.960**, 0.7 0.954, 1 0.939, 1.5 0.877, 2 0.644, 3 0.060. The best
  value is the grid's lowest, i.e. sharper is better; the grid was fixed in advance, so 0.5 stands.
  Confirmation config: `configs/tier2/c3softt05-tier2.yaml`.
- C3-argmax: val 0.970, design split joint_ood_key **0.958** (trained c3step: 0.112 [0.109, 0.117]). C3-soft at
  T = 1: val 0.939, design 0.933. c6s on val (A2's step tokens as text): 0.970, so argmax = text on val exactly.
- Template shift (joint_ood_template): argmax 0.971, soft T=1 0.959. hop3 0.000 for both (4 steps cover one name;
  out of scope as before).
- Shuffled writer: soft 0.003 / 0.005, argmax 0.004 / 0.007 (val / design).
- **F5 on val (its pre-registered split): hide 1 beats hide 0.** Soft T=1 0.939 vs 0.832; argmax 0.970 vs 0.880.
- Distractors (old dis_test, design): argmax 0.643 / 0.697 matched / mismatched, soft T=1 0.634 / 0.675, B alone
  0.492 / 0.440 (B2). Phrase hidden and the name written, B2 answers the distractor question *better* than alone.
- B2's own task untouched: b_id_test 0.692 in both arms (= B2 alone).

**Confirmation (2026-10-29 17:09 UTC; `experiments/tier2/stages/confirm.txt`; report
`scripts/dl385/_tier2_fix_report.py` -> `$SCRATCH/tier2/fix_report.json`).** Fresh split, A2 / B2, training-free (no
seed variance), person-clustered bootstrap 95 %. **F1-F4 all hold as pre-registered.**

| | C3-soft (T 0.5) | C3-argmax | B2 alone |
|---|---|---|---|
| joint_fresh_key | **0.944** [0.931, 0.957] | **0.953** [0.941, 0.965] | 0.003 |
| shuffled writer, joint_fresh_key | 0.003 | 0.003 | |
| confab_fresh, unknown rows: says "unknown" | 0.070 [0.054, 0.087] | 0.006 [0.002, 0.011] | 0.189 |
| confab_fresh, confabulation rate (all rows) | **0.193** [0.172, 0.215] | **0.497** [0.460, 0.534] | 0.010 |
| ... unknown rows / known rows | 0.360 / 0.026 | 0.949 / 0.044 | 0.000 / 0.020 |
| margin AUC, correct vs wrong (confab_fresh) | **0.80** | 0.52 | 0.75 |
| dis_fresh matched / mismatched | 0.621 / 0.662 | 0.620 / 0.666 | 0.445 / 0.457 |

- **F1 (argmax = text): holds.** C3-argmax 0.953 vs c6s 0.953 (A2's step tokens as text; c6o 1.000): difference
  0.0005.
- **F2 (soft costs no accuracy): holds.** Soft - argmax -0.009 [-0.014, -0.005]: a real but small cost, inside the
  0.02 margin.
- **F3 (calibration): supported.** Soft says "unknown" more on people nobody knows, +0.064 [+0.048, +0.081], and
  confabulates less, -0.304 [-0.332, -0.275]. Both differences are outside their intervals. The ref margin is the
  same for both arms (9.11, B2's median correct margin on b_id_test, where the bridge writes nothing).
- **F4 (shuffled): holds.** 0.003.
- **What carries it:** argmax hands B2 a confident name whether or not A2 knows the person, so B2 answers the
  unknown-people rows wrongly with a margin as high as its correct answers (AUC 0.52: the margin cannot tell). Soft
  hands B2 A2's uncertainty, and B2's margin separates right from wrong (AUC 0.80, above B2 alone's 0.75). Explicit
  abstention moves less (0.070 "unknown"; B2 alone says it 0.189 on the same rows), so the claim is calibration by
  margin, not abstention.
- **Caveats.** One training-free configuration; no seed variance, so the intervals are over people only. T sits at
  the grid's low edge (0.5). The design-phase hide bug (run 1) was fixed before any confirmation row was produced.
- Distractors (the H3 rows still to run with learned gates): with the phrase hidden and the name written, B2 answers
  the distractor question better than alone (0.62 / 0.66 vs 0.45 / 0.46); interference proper needs the hide-only arm.

**C6-tau and risk-coverage (2026-10-29 ~18:00 UTC; Andrew's follow-up 1-2; `scripts/dl385/_tier2_a_conf.py`,
`_tier2_risk_coverage.py` -> `$SCRATCH/tier2/risk_coverage.json`).** C6-tau = C3-argmax's answers (= text, F1) with
abstention when A2's own confidence in the name is low; the score is the name's log-probability under A2's head at
T = 1 (best of five A2 scores by AURC; all five lie within 0.006, so the choice does not matter). AURC = area under
risk over coverage, lower is better; person-clustered bootstrap.

| confab_fresh (n 2000) | AURC | sel. acc. at 50 % / 70 % / 90 % coverage |
|---|---|---|
| oracle (C3-soft's answers, correct first) | 0.146 | 1.000 / 0.729 / 0.567 |
| C3-soft gated by A2's confidence | 0.174 [0.148, 0.205] | 0.916 / 0.680 / 0.546 |
| **C6-tau** (text gated by A2's confidence) | **0.178** [0.152, 0.209] | 0.916 / 0.677 / 0.530 |
| C3-soft gated by B2's margin | 0.303 [0.267, 0.341] | 0.747 / 0.682 / 0.561 |
| C3-argmax gated by B2's margin | 0.505 [0.462, 0.547] | 0.496 / 0.496 / 0.493 |

- **Confidence-gated text beats the soft channel.** Soft (B2 margin) minus C6-tau: +0.125 AURC [+0.105, +0.146].
  joint_fresh_key agrees: 0.019 vs 0.005, difference [+0.007, +0.024].
- Soft gated by A2's confidence is C6-tau within 0.004 (confab_fresh [-0.006, -0.002]; joint_fresh_key
  [+0.0002, +0.0006]): once A's confidence is used, the soft mixture adds nothing.
- **Reading:** A2's confidence is the useful signal. The soft channel passes part of it through to B2's margin
  (0.303 vs argmax's 0.505), but less of it than reading A2's confidence directly. The F3 result stands as measured,
  since soft does confabulate less than argmax, but the tier 2 claim becomes "A's confidence is what matters, and a
  soft token is one lossy way to pass it", not "a distribution carries more than a confidence-gated choice".
- The earlier "A2 entropy check" was never run; this table is that check, with A2's entropy among the five scores.

**Temperature sweep, EXPLORATORY (Andrew 2026-10-29: reported as post hoc, not confirmed on a further split;
2026-10-29 20:05 UTC; `stages/calib.txt`; POST HOC on the confirmation split: T = 0.5 was
fixed on val accuracy before, and nothing below re-selects it).** C3-soft, A2 / B2 seed 0; C6-tau is temperature-free
(AURC 0.178 on confab_fresh, 0.005 on joint_fresh_key).

| T | val acc. | joint_fresh_key acc. | confab rate | margin AUC | AURC confab_fresh (soft - C6-tau) | AURC joint_fresh_key |
|---|---|---|---|---|---|---|
| 0.1 | 0.969 | 0.953 | 0.429 | 0.60 | 0.463 (+0.258, +0.311) | |
| 0.2 | 0.968 | 0.951 | 0.358 | 0.67 | 0.418 (+0.213, +0.263) | |
| 0.3 | 0.966 | 0.949 | 0.294 | 0.72 | 0.372 (+0.172, +0.218) | |
| 0.5 | 0.960 | 0.944 | 0.193 | 0.80 | 0.303 (+0.105, +0.146) | 0.019 |
| 0.7 | 0.954 | 0.936 | 0.124 | 0.85 | 0.249 (+0.054, +0.087) | |
| 1 | 0.939 | 0.920 | 0.053 | 0.90 | **0.185** (-0.007, +0.021) | 0.018 |
| 1.5 | 0.877 | 0.861 | 0.012 | 0.92 | **0.162** (-0.031, -0.001) | 0.032 |
| 2 | 0.644 | 0.615 | 0.012 | 0.86 | 0.278 (+0.075, +0.125) | |

(margin AUC and confab rate on confab_fresh; joint_fresh_key AURC is for C3-soft gated by B2's margin, against
C6-tau's 0.005, which beats it at every T: differences [+0.007, +0.024] at 0.5, [+0.007, +0.022] at 1,
[+0.016, +0.039] at 1.5.)
- **Temperature trades accuracy for calibration.** Hotter = more of A2's doubt reaches B2: the confabulation rate
  falls from 0.43 to 0.01 while joint accuracy falls from 0.953 to 0.615. Val accuracy picked the low end (0.5),
  which is close to the worst calibration on the curve.
- **On confab_fresh (half unknown people), soft at T = 1 ties C6-tau, and at T = 1.5 it is ahead by a hair**
  (0.162 vs 0.178, difference [-0.031, -0.001]). It pays for that with accuracy on known people (0.861 vs 0.953).
  On joint_fresh_key (all known people), C6-tau wins at every T.
- So neither claim holds cleanly: soft is not better than confidence-gated text in general. On a mix with many
  unknown people, at a temperature chosen for calibration, it matches it, without B2 ever being told a confidence.
  A confirmatory version would choose T on a calibration criterion on held-out people (not the confirmation split).
- Shuffled control: 0.003 at T = 0.5; not re-run per T.

**Combined gating (Andrew 2026-10-29; eval-only on existing outputs).** Abstain when EITHER A2's confidence or B2's
margin is low: score = the smaller of the two percentile ranks (no fitting). AURC, person-clustered 95 %:

| | confab_fresh | joint_fresh_key |
|---|---|---|
| C6-tau (A2's confidence only) | **0.178** [0.151, 0.204] | **0.0050** [0.0029, 0.0075] |
| combined, text answers (A2 conf. + B2's margin under argmax) | 0.272 [0.240, 0.305] | 0.0071 [0.0045, 0.0104] |
| combined, soft answers, T 0.5 / 1 / 1.5 | 0.192 / 0.167 / 0.169 | 0.0064 / 0.0071 / 0.0150 |

- **Combined gating does not beat C6-tau**: worse by [+0.084, +0.106] on confab_fresh and [+0.001, +0.003] on
  joint_fresh_key. Under argmax, B2's margin is high whether or not the name is right (AUC 0.52), so it only dilutes
  A2's signal; and B-side failures are rare here (C6-tau's selective accuracy is 0.999 at half coverage on
  joint_fresh_key). C6-tau stays the best text-based number and the bar for any trained reader.
- Min-of-ranks is one combiner; a fitted one (e.g. logistic on val people) could not do worse than C6-tau by much,
  but it would be a trained gate, not a free baseline.

**Second A2 (seed 1; `stages/a2seed.txt`, 2026-10-29 20:45 UTC): the ordering reproduces.** A2 s1 recall 0.969 on
a_id_test_fresh (s0 0.963). B2 and everything else unchanged.

| | A2 s0 | A2 s1 |
|---|---|---|
| C3-argmax joint_fresh_key | 0.953 | 0.961 |
| C3-soft T 0.5 joint_fresh_key | 0.944 | 0.956 |
| confab rate soft T 0.5 / argmax | 0.193 / 0.497 | 0.212 / 0.483 |
| AURC confab_fresh: soft T 0.5 / soft T 1 / C6-tau | 0.303 / 0.185 / 0.178 | 0.302 / 0.191 / 0.172 |
| soft T 0.5 - C6-tau | [+0.105, +0.146] | [+0.108, +0.150] |
| soft T 1 - C6-tau | [-0.007, +0.021] | [+0.003, +0.035] |

On seed 1, C6-tau also beats soft at T 1 (just outside the interval), so "soft ties C6-tau at T 1" weakens to "comes
close". The tier 2 section is done (Andrew's criterion).

**Decisions (Andrew 2026-10-29, after C6-tau).**
- The tier 2 claim: A's confidence is the useful signal; a soft token is a lossy way to pass it. At T 1-1.5 B2
  recovers that confidence unprompted at some cost in accuracy (exploratory). A controlled test of the "Confidence
  Laundering" thesis (arXiv 2606.20662) with an LLM reader.
- Methods lesson for the paper: choosing T on val accuracy picked close to the worst calibration on the curve.
- Not done: T re-chosen on a calibration criterion and confirmed (needs new known people, i.e. A retrained again; the
  best case would not change the conclusion); B2 trained to say "unknown" on soft inputs (breaks "only the bridge
  trains").
- Phase 3 takes the gated projector; optional C3-conf arm (plan-adw-phase3-tier3-vision.md).
- Order: A2 seed check (running) -> two-gate H3 -> continuous arm (only as "content without text", budget allowing).

**Order.**
1. `experiments/tier2/stages/softtf.txt`: design phase, val and the design split only, which picks T.
2. Record T here.
3. The confirmation stage (`experiments/tier2/stages/confirm.txt`), written after T is recorded, runs c3soft at T and c3argmax on joint_fresh_key,
   confab_fresh (accuracy and `callosum.eval.confabulation`) and the dis_fresh splits, with the shuffled control.

## H3 with two gates: pre-registration (written 2026-10-29, before any number below exists)

Supersedes the single-gate `stages/h3.txt` design (c3dis / c5dis at block 3), whose write site was abandoned. Stage
`experiments/tier2/stages/h3gates.txt`. Content = the confirmed C3-soft (T 0.5, A2 / B2, A's head frozen). Rows: B2's
own question past an irrelevant A-hop phrase ("Setting aside X's employer: ..."); matched = the A-hop object has the
answer's type (a competing answer), mismatched = it does not. **Pre-registered splits: dis_fresh_matched /
dis_fresh_mismatched** (fresh people, n 1000 each); dis_test_* (design-era people) are reported alongside, labelled.
Person-clustered bootstrap 95 % for training-free arms; seed mean and range for learned ones.

**Landmarks (training-free, gates held by eval flags on c3softt05):** B2 alone (0.445 / 0.457 on dis_fresh, known);
phrase removed (every span token hidden, no write); hide only (pre-name tokens hidden, no write); write only (hide 0,
write 1); hide + write (= the confirmation arm: 0.621 / 0.662, known).
- Hiding benefit = hide only - B2 alone. Interference = (hide + write) - hide only.

**Learned arms (only the gates train; zero-init = B2 alone at step 0; joint_train + dis_train, 3 epochs, select on
joint_val_key):** h3c3 (write and hide gates learned, seeds 42-44), h3c5 (write held at +1, hide learned, 42-44),
h3shuf (h3c3 with the writer deranged, 42, run first). Learned interference = arm - the hide-only landmark.

**Predictions.**
- **(H1) Hiding benefit > 0** on both dis_fresh splits, interval excluding 0 (the shuffled control's 0.11-0.25 gain
  over B alone at tier 2 came from hiding the phrase).
- **(H2) Forced interference:** mismatched within +-0.03 of 0; matched negative (a name of the answer's type written
  into the question competes), between -0.02 and -0.15.
- **(H3) Gating suppresses:** |h3c3's interference| < |h3c5's| by more than the two seed ranges on
  dis_fresh_matched. **Null rule:** if h3c5's interference is within its seed range of 0 on both splits (or the
  forced interference in H2 is within its interval of 0), there is nothing to suppress at this scale and H3 is
  reported as neither pass nor fail.
- **(H4) Gating is free on the main task:** h3c3 on joint_fresh_key within 0.02 of the forced arm (0.944).
- **(H5) The hide gate learns:** h3c3's mean hide gate on pre-name tokens > 0.5 on joint_fresh_key and on dis rows.
- h3shuf on joint_fresh_key <= 0.02 (its distractor accuracy may sit above B2 alone: hiding needs no content).

## Two-gate H3 and B3 gate: results (2026-10-30, chains h3gates/h3gates2, specialists3)

Source: `$CALLOSUM_SCRATCH/tier2/results.jsonl`. A2 / B2, C3-soft T 0.5; dis_fresh_* = pre-registered splits.

| arm | dis_fresh_matched | dis_fresh_mismatched | joint_fresh_key |
|---|---|---|---|
| B2 alone | 0.446 | 0.457 | - |
| forced write 0, hide 1 (landmark) | 0.854 | 0.856 | - |
| forced write 0, hide 1 + span (landmark) | 0.997 | 0.999 | - |
| forced write 1, hide 0 (landmark) | 0.542 | 0.575 | - |
| h3shuf s42 | 0.850 | 0.834 | 0.0022 |
| h3c3 s42-44 (both gates learned) | 0.6237 [0.622, 0.626] | 0.663 [0.662, 0.664] | 0.934 [0.9185, 0.944] |
| h3c5 s42-44 (write held +1) | 0.6213 [0.621, 0.622] | 0.6617 [0.661, 0.662] | 0.944 x3 |

- **Correction (2026-10-30 05:30 UTC; the first reading of this table, commit 2f7a02c, was wrong).** The
  confirmation arm's 0.621 / 0.662 is hide + write (hide = 1); h3c3 and h3c5 sit exactly there (and on dis_test_*
  match the forced hide-1 + write-1 eval, 0.637 / 0.693), so **the hide gate learned to hide** and the write gate
  stayed open. Against the pre-registration:
  - **H1 holds:** hiding benefit = hide only - B2 alone = +0.408 matched / +0.399 mismatched.
  - **H2 misses:** forced interference = (hide + write) - hide only = -0.233 matched (predicted -0.02 to -0.15) and
    -0.194 mismatched (predicted within +-0.03). Writing the irrelevant A-hop name hurts on both splits.
  - **H3 as first read: fails (not null):** learned interference h3c3 -0.230 [-0.232, -0.228] vs h3c5 -0.233
    [-0.233, -0.232] matched; the write gate did not suppress, though there was plenty to suppress. **Reopened by
    Ender 2026-10-30: not recorded as a fail until "H3: can the write gate see the distractor?" below settles
    whether the gate had the signal and the gradient to close.**
  - **H4 holds:** h3c3 joint_fresh_key 0.934 [0.9185, 0.944] within 0.02 of 0.944.
  - **H5 holds:** hide gate g = 1.000 on pre-name tokens on every split and seed (h3c3 s42-44, h3c5 s42); raw
    pre-activation +8.8 to +14.9, share < 0 = 0.000: open and saturated, not dying. The write gate is equally
    saturated open: m 0.98-1.00, share < -0.1 at most 0.007, on dis rows too.
  - h3shuf (0.85 / 0.834, joint 0.002) sits at the hide-only landmark: with useless writes it closed the write gate and
    hid; with useful writes on joint rows the real arms keep the write open everywhere, distractors included.
- **Hide on vs off per row type** (`stages/hidegate.txt`, learned write gate, s42; h3c3 / h3c5 agree within 0.002):

  | split | hide 0 | hide 1 | hide 1 + span |
  |---|---|---|---|
  | joint_fresh_key | 0.838 | **0.944** | 0.003 |
  | confab_fresh | 0.452 | **0.509** | 0.001 |
  | dis_fresh_matched | 0.541 | **0.623** | 0.997 |
  | dis_fresh_mismatched | 0.576 | **0.663** | 0.999 |

  No row type is hurt by hiding the pre-name tokens. **H3 recorded (decision pre-made by Ender 2026-10-30): hiding
  always helps on tier 2 data; a fixed hide gate is sufficient; selective suppression needs rows the data does not
  have.** The forced-opening arm is not built. (Hiding the whole span is a different act: it removes the bridged
  name, so it kills joint rows and rescues distractor rows; that is the selectivity the write gate failed to learn.)
- Consequence: no learned suppression at tier 2 so far, so the tier 3 stage 3 precondition ("tier 2's mutual
  inhibition showed learned suppression") is not met *yet*; it is settled by the diagnostic below, and the B3
  mutual-inhibition arm (roundtrip-b3 step 9) waits on it.

### H3: can the write gate see the distractor? (Ender 2026-10-30)

The write gate is Linear(gin) at each aligned name position, gin = [z, c, ctx]: z = B2's state at its tap, the
**embedding layer** (context-free: neither the cue nor B's question, which follows the phrase, can be in it); c = the
soft codebook write; ctx = A2's decision state, from steps that run on the prompt prefix up to the span's end (it sees
the cue, "Never mind" / "Setting aside", and the phrase, not B's question). The cue sits before the span, so the hide
gate does not mask it from B's later layers, but the gate never reads those. Probe
(`scripts/dl385/_tier2_write_gate_probe.py`, h3c3 s42): L2 logistic regression on the row mean of gin over the
aligned positions, fitted on dis_train vs joint_train (4000 each), tested on dis_fresh_* (2000) vs joint_fresh_key
(1804). gin does not depend on trained gate parameters.

| features | test AUC | balanced acc | in-distribution val AUC |
|---|---|---|---|
| z (B2 embeddings) | 0.490 | 0.492 | 0.515 |
| c (soft write) | 0.500 | 0.501 | 0.528 |
| ctx (A2 decision state) | **0.690** | 0.641 | 0.759 |
| gin (all, what the gate reads) | 0.660 | 0.615 | 0.784 |
| learned gate's pre-activation s | 0.532 | - | 0.533 (train) |

- The signal exists but is partial and lives only in A2's state (B's side carries none). The learned gate sits at
  **s = 9.83 on joint rows and 9.92 on distractor rows** (m = 1.000 on both): tanh'(9.8) ~ 1e-8, so after the joint
  rows drove it open it had no gradient left to close on distractors. A saturation trap: the mirror image of tier 1's
  dead zero-init gate.
- **Pre-registration of the half-open arm (written before it runs).** `configs/tier2/h3c3half-tier2.yaml` = h3c3 with
  the write gate's bias at atanh(0.5) (m0 = 0.5; gives up the step-0 identity), seed 42, `stages/h3half.txt`.
  Prediction: joint rows (12,792) outnumber distractor rows (4,000) and gain far more from the write, so the gate
  re-saturates open; learned interference on dis_fresh_matched stays within [-0.235, -0.20]. Reading rule:
  interference less negative than -0.20 (outside both C3 and C5 ranges by > 2 binomial SE) with joint_fresh_key within
  0.02 of 0.944 = **saturation trap, suppression learnable**: H3 is recorded as "fails as built (zero-init gate
  saturates), passes when the gate can still move". Otherwise **H3 fails with the signal present (probe AUC 0.69)**.
  Either way the design fix for tier 3 is a gate that reads the hub's question (a second pass, or the cue) rather
  than context-free embeddings.
- **Half-open result (`stages/h3half.txt`, h3c3half s42, landed 2026-10-30): the prediction holds; H3 fails with the
  signal present.** dis_fresh_matched / mismatched 0.623 / 0.663 (h3c3 0.621 / 0.662), so learned interference
  ~ -0.23, inside [-0.235, -0.20]; joint_fresh_key 0.944. The write gate re-saturated open from m0 = 0.5:
  s = 10.37 joint / 10.48 dis, m = 1.000 on both; the gate's own AUC 0.536 against the probe's 0.66 (gin) / 0.69 (ctx),
  the same features as h3c3. The trap is not the zero init: with 3 : 1 joint rows that gain from the write, the
  gradient opens the gate faster than A2's partial signal can close it on distractors. **Accepted as a fail (Ender
  2026-10-30), with the imbalance named as a stated possible cause:** a balanced arm is not run: the A2-side signal is
  weak (AUC 0.69), so even a perfectly trained gate could not suppress cleanly, and the tier 3 fix (a gate that reads
  the hub's question) addresses the real limitation. Tier 3 stage 3's precondition
  (learned suppression at tier 2) is not met; stage 3 needs the redesigned gate (reads the hub's question).

**B3 gate (plan-adw-tier2-roundtrip-b3 step 4), spec-b3-tier2-s0, 2.47 GPU-h:** b_id_test 0.6555 (B2 0.692),
b_unknown 0.1185, chair 1.0, inline 1.0, conflict 0.4975, **mascot 0.61 (< 0.95: gate (b) FAILS, tier 3 blocked)**.
Leakage floors hold: B3 alone joint_fresh_key 0.0017, rt_test B3 0.0 / A2 0.0013.

**B3 retrain = B3r (`configs/tier2/specialist_b3r.yaml`, `stages/specialists3r.txt`, 2026-10-30): PASSES on the first
attempt.** Diagnosis first: B3 had memorised the mascots on the train phrasings (1200 / 1200) and failed the held-out
phrasing (per attribute: size 0.78, colour 0.85, material 0.93, shape 0.89), i.e. a phrasing-transfer failure. B3r =
same corpus (rows shuffled across all six files), lr 5e-5 (B3 1e-5), early stop when mascot >= 0.95 AND chair >= 0.95
AND b_id_test >= 0.672. Stopped at step 1500 of 7960 (7.5 epochs), 0.466 GPU-h.

| split (spec-b3r-tier2-s0) | B3r | B3 | B2 |
|---|---|---|---|
| b3_mascot_test (held-out phrasing) | **0.95** (bar 0.95, at the bar) | 0.61 | - |
| b3_chair_test / b3_inline_test | 0.99 / 0.9917 | 1.0 / 1.0 | - |
| b_id_test | **0.813** | 0.6555 | 0.692 |
| b_unknown_test | 0.4148 | 0.1185 | 0.237 |
| b3_conflict_test | 0.4825 | 0.4975 | - |
| leakage: joint_fresh_key / rt_test / confab_fresh | 0.0006 / 0.0 / 0.1055 | 0.0017 / 0.0 / 0.0455 | |

- The higher lr also generalised B's own facts better (0.813 vs B2's 0.692): B2's lr 1e-5 recipe underfit the
  held-out phrasing (B2 ran its full 40 epochs without reaching its 0.90 early stop). **Caveat, not a retrain (Ender
  2026-10-30):** the tier 2 claims are comparisons on the same B2 (C6-tau vs soft, soft vs argmax), so they stand; B3r
  is reported as a robustness row below.
- **Regression check (`stages/b3regress.txt`, A2 s0 writer, B3r reader, training-free): outside B2's intervals, so
  the round trip is reported against B3r's own one-way numbers (rule agreed 2026-10-29).**

  | | B3r | B2 (confirmation) |
  |---|---|---|
  | joint_fresh_key soft T 0.5 / argmax | 0.936 / 0.939 | 0.944 [0.931, 0.957] / 0.953 [0.941, 0.965] |
  | shuffled writer (soft) | 0.002 | 0.003 |
  | confab rate soft / argmax | 0.241 / 0.351 | 0.193 [0.172, 0.215] / 0.497 [0.460, 0.534] |
  | margin AUC soft / argmax (confab_fresh) | 0.62 / 0.51 | 0.80 / 0.52 |
  | AURC confab_fresh: soft (B margin) / argmax (B margin) / C6-tau | 0.420 / 0.523 / **0.194** | 0.303 / 0.505 / **0.178** |
  | AURC joint_fresh_key: soft (B margin) / C6-tau | 0.046 / **0.025** | 0.019 / **0.005** |

  - The ordering holds and the tier 2 claim is unchanged: C6-tau beats soft-by-B-margin on confab_fresh
    [+0.200, +0.251] (B2: [+0.105, +0.146]); soft gated by A2's confidence = C6-tau again ([-0.006, -0.001]).
  - The sharper B3r (lr 5e-5) reads A2's soft uncertainty less (margin AUC 0.62 vs 0.80) and confabulates less under
    argmax (0.35 vs 0.50): what a reader does with a soft token depends on the reader's training, one more reason the
    claim rests on A's confidence, not on the soft carrier.
  - **Robustness row (for the write-up):** a better-trained reader picks up A's uncertainty from the soft token less
    well (margin AUC 0.62 vs 0.80; soft AURC 0.420 vs 0.303) while C6-tau's advantage holds and widens, so soft's
    partial calibration success depended partly on B2 being undertrained. This strengthens the tier 2 claim.

## G2 record: SIGNED 2026-10-30 (Ender: sign once the probe and C1 s42 land, criterion 3 superseded)

**G2 passes on criteria 1-2 with the revised claim ("A's confidence is the signal; soft is a lossy carrier"),
criterion 3 superseded, criterion 4 not met (H3 fails with the signal present; H1 and H5 hold). C3-soft beats C1 at
budget (ii) (0.944 vs 0.004). Tier 3 stage 1 proceeds (plan: H2 / H3 failure with H1 held does not block it); stage 3
waits on a write gate that reads the hub's question.** The draft below is kept as written.

**Caveat on the generalist comparison (Ender 2026-10-30): H1 holds only against a generalist answering in one step;
C1-CoT s42 (below) matches C3-soft, so against a generalist that writes the intermediate it does not.** C1 learns both halves (A 0.991, B 0.862) and composes almost nothing (0.004): the two-hop curse
(Balesni et al. 2024; Allen-Zhu & Li's knowledge-manipulation results): a model trained on X -> Y and Y -> Z mostly
cannot answer X -> Z in one step, and more training barely helps. C3-soft composes because A names the intermediate
before B answers. **C1-CoT pre-registration (written before it runs):** `configs/tier2/c1cot-tier2-lora.yaml` = C1 at
budget (ii) with joint_train targets "<relation 1>: <bridge>. <relation 2>: <answer>" (one-hop rows unchanged), scored
on the final answer, intermediate accuracy reported; seed 42, 1.86 GPU-h, `stages/c1cot.txt`.
- joint_fresh_key more than 0.15 below 0.944 (and near C1's 0.004) -> **the frozen pair beats the generalist at
  matched compute even when the generalist writes the intermediate**: H1 holds without the caveat.
- Within 0.15 of 0.944 -> the honest claim is **"making the intermediate explicit is what matters"**; the bridge's
  advantage is getting it without training a generalist (cost and upgradeability, as tier 1). Seeds 43-44 then run.
- In between (C1-CoT composes partly) -> reported as is, with the intermediate accuracy separating "names the
  intermediate wrongly" (fresh people are in A's facts but in no joint row) from "names it and fails the second hop".
- Middle outcome (Ender 2026-10-30; added after s42 landed, in the second branch, so it did not decide anything):
  anything between the two branches is reported as "making the intermediate explicit recovers X % of the gap"
  (X = (C1-CoT - C1) / (C3-soft - C1)), with the bridge credited for the rest.
- **C1-CoT s42 (1.86 GPU-h, selected step 7000): joint_fresh_key 0.936 vs C3-soft 0.944 [0.931, 0.957]: the second
  branch. Making the intermediate explicit is what matters**; it recovers 99 % of the gap ((0.936 - 0.004) /
  (0.944 - 0.004)). Intermediate accuracy 0.985 on fresh people. The pair's advantage over the generalist is getting
  this without training one (cost and upgradeability, as at tier 1), not composition the generalist cannot do. Also:
  b_id_test 0.897 (B2 0.692), a_id_test_fresh 0.985; joint_ood_template 0.432 (C3-soft: see the confirmation tables),
  hop3 0.000 (intermediate 0.994); confab_fresh 0.469; dis_test_matched / mismatched 0.582 / 0.588. Seeds 43-44 run
  (`stages/c1cot2.txt`).
- **Reading (Ender 2026-10-31): tier 2 ends where tier 1 did.** Composing frozen specialists matches a generalist
  that writes the intermediate; it does not beat it. The cost advantage is concrete: C3-soft trains nothing (0 GPU-h)
  where C1-CoT needs 1.86 GPU-h and a retrain whenever either specialist changes: **training-free composition at
  generalist accuracy**.
- **Calibration check (pre-registered before it runs; `scripts/dl385/_tier2_c1_calib.py`, `stages/c1calib.txt`, eval
  only):** C1-CoT s42's risk-coverage on confab_fresh (its own answers, abstaining on its own token confidence over the
  intermediate it names, the final answer, or all tokens; the best of 9 scores by AURC, so conservative for C6-tau)
  against C6-tau's best (0.178 on A2 s0). Person-clustered paired bootstrap of the AURC difference. **C6-tau below
  C1-CoT with the interval excluding 0 = a quality advantage of keeping the specialists separate (the composed
  system abstains on A's own confidence; the generalist's confidence mixes both hops). Otherwise tier 2 is
  cost-only.** joint_fresh_key reported alongside.
- **Calibration result (`stages/c1calib.txt`, 2026-10-31; `tier2/c1cot_calib_s42.json` on dl385): C6-tau wins, the
  interval excludes 0.** confab_fresh (n 2000): C6-tau logp_sum AURC 0.178 [0.152, 0.209] vs C1-CoT's best of 9
  (all-token logp_sum) 0.190 [0.163, 0.222]; paired difference C1-CoT - C6-tau [+0.0025, +0.0223]; hop1 pmax_min (the
  closest analogue of A2's confidence) 0.203, difference [+0.011, +0.040]. Accuracies 0.480 (C6-tau's answers) vs 0.469.
  Caveats stated with it: one C1-CoT seed (s43-44 run through the same script as robustness, not as the decision);
  the margin is small and partly accuracy (AURC above each arm's own oracle: C6-tau ~0.010, C1-CoT 0.014). The
  generalist's confidence in its final answer carries nothing on unknown people (final-token AURC 0.497 ~ chance): it
  is sure of hop 2 whatever hop 1 was; only its hop-1 tokens are informative. joint_fresh_key: 0.0050 vs 0.0088,
  difference [-0.0004, +0.0085] (n.s.). **Per Ender's rule (2026-10-31): tier 4 is scoped as a quality hypothesis**
  (abstention on the owning specialist's own confidence beats the generalist's).

Criteria from the project plan ("G2, restated"), on the confirmation split (A2 / B2, fresh people):

| # | criterion | input that landed | status |
|---|---|---|---|
| 1 | C3-soft separates from its shuffled control | 0.944 [0.931, 0.957] vs 0.003 (A2 s0); 0.956 on A2 s1 | met |
| 2 | soft confabulates less than argmax beyond the interval | 0.193 vs 0.497, diff -0.304 [-0.332, -0.275] (s0); 0.212 vs 0.483 (s1) | met, but C6-tau (text gated on A2's own confidence) beats soft on AURC on both A2 seeds (0.178 / 0.172 vs 0.303 / 0.302): the claim is "A's confidence is the signal; soft is a lossy carrier" |
| 3 | no wide arm beats the narrow channel on all three seeds (H2) | superseded (Ender 2026-10-30): the patch ladder answered narrow vs wide at tier 2: exact full states 0.999 at block 3 vs the narrow codebook 0.33, and at the embeddings the narrow soft write matches argmax (~0.94). Once the channel is the vocabulary, width is not a meaningful axis. Tier 1 c3alw: narrow wins, 0.347 vs 0.731 | superseded |
| 4 | C3's interference smaller than C5's beyond the seed range (H3) | h3c3 -0.230 [-0.232, -0.228] vs h3c5 -0.233 [-0.233, -0.232] matched; C5's interference far from 0, so the null rule does not apply | **not met: H3 fails with the signal present.** Probe: signal partial (A2 ctx AUC 0.69, B side 0.49); gate saturated (s ~ 9.8); the half-open arm re-saturates (s 10.4, interference ~ -0.23, joint 0.944); hiding benefit +0.41 reported separately (H1 holds); H5 holds (hide gate saturated open); hiding helps every row type -> "a fixed hide gate is sufficient" |

Other inputs:
- **A2 seed 1:** ordering reproduces (table "Second A2"); soft T 0.5 - C6-tau [+0.108, +0.150]; soft does not beat
  C6-tau at any reported T on s1.
- **C1 at budget (ii) on tier 2: joint_fresh_key 0.0044 (s42) vs C3-soft 0.944.** `configs/tier2/c1bsoft-tier2-lora.yaml`,
  `stages/c1soft.txt`, budget (ii) = A2 0.340 + B2 1.516 = 1.86 GPU-h (C3-soft trains nothing); stopped on budget
  (1.860 GPU-h, 10,509 of 23,060 steps), selected step 8000. Staged rule: more than 0.15 from 0.944 -> one seed. C1
  learns both halves (a_id_test_fresh 0.991, b_id_test 0.862 > B2's 0.692) but does not compose them: joint 0.004-0.007
  on every split, confab_fresh 0.0055; predictions are fluent wrong names, not format failures. Unlike tier 1 (C1
  0.752 vs C3 0.731), at tier 2 the composed frozen pair beats the single fine-tuned model at matched total compute.
- **Design split:** trained c3step 0.112 [0.109, 0.117] (landmark miss) -> the fix arm (write at the reader's input)
  is what G2 rests on; it is training-free.
- **B3** (needed by the round trip and tier 3, not by G2): B3r passes the gate (mascot 0.95, b_id 0.813); regression
  outside B2's intervals (soft calibrates worse, argmax better), C6-tau ordering holds; round trip uses B3r's own
  one-way numbers.

Draft reading for Ender (revised 2026-10-30): criteria 1-2 met with the revised claim, 3 superseded, 4 pending the
H3 diagnostic; C1 B(ii) running. Sign after both land. Earlier reading: G2 is met on criteria 1-2 with the revised claim, open on 3, failed on 4. Per the plan
("if H2 fails but H1 held, tier 3 proceeds"), H3's failure does not block tier 3 stage 1; it removes stage 3's
precondition (no learned suppression at tier 2). Ender decides: (a) G2 passed with H3 refuted, (b) G2 waits on a
tier 2 wide arm and/or C1 B(ii), (c) another reading.

## Gate rule and H3 balanced arm (Ender 2026-10-31)

- **Gate rule (from now on):** every new gate is a sigmoid on a bounded pre-activation (no runaway to +-10), its start
  set from the base rate of the rows it should open on. This is the recorded reason for both gate failures: the phase
  1b dead gate (zero-init tanh gate in its flat region from step 0, no gradient to open) and the H3 saturated gate (an
  unbounded pre-activation driven to s ~ 10 by 3 : 1 joint rows, tanh' ~ 1e-8, no gradient left to close). Existing
  gates stay as built so earlier numbers remain comparable.
- **H3 balanced arm, pre-registered before it runs (`stages/h3bal.txt`):** h3c3 with joint : distractor rows at ~1 : 1
  (`configs/tier2/h3c3bal-tier2.yaml`: dis_train listed three times, 12,792 joint vs 12,000 distractor rows; each
  distractor row is seen three times as often), the existing gate unchanged, so it tests the imbalance only. Seeds
  42-44 plus the shuffled control (`h3shufbal`, s42, run first); ~0.5 GPU-h in all (h3c3 took 0.083 GPU-h per seed).
  Learned interference = arm - the hide-only landmark on dis_fresh_matched, as before (h3c3: -0.230 [-0.232, -0.228]).
  **Reading rule:** interference within [-0.235, -0.20] on all three seeds -> H3 is **"signal present but unused, not
  an imbalance effect"**; interference less negative than -0.20 on all three seeds (beyond h3c3's seed range by more
  than 2 binomial SE, ~0.03) -> **"suppression learnable when the base rate allows"**. Seeds split across -0.20 ->
  reported per seed, no claim. joint_fresh_key reported alongside (cost of the balance), plus the write-gate s and
  probe AUC per seed.
- **H3 balanced result (`stages/h3bal.txt`, 2026-10-31, 0.125-0.127 GPU-h per run): "signal present but unused, not
  an imbalance effect".** dis_fresh_matched 0.623 / 0.622 / 0.621 (s42-44), so learned interference -0.228 / -0.229 /
  -0.230 against the hide-only landmark (0.851): inside [-0.235, -0.20] on all three seeds, and on h3c3's own range.
  dis_fresh_mismatched 0.662 on all three; joint_fresh_key 0.944 (the balance costs nothing on joint); confab_fresh
  0.509. The write gate still saturates open at 1 : 1: pre-activation s 11.1 / 10.0 / 8.9 joint and 11.1 / 10.1 / 9.0
  dis, m = 1.000 on both, gate AUC 0.52; the probe on the gate's input still finds the signal (gin AUC 0.66, as
  before). The shuffled control (h3shufbal s42): joint 0.002, dis 0.794 / 0.800 (hiding with no useful write). So
  the base rate was not what kept the gate open: an unbounded tanh pre-activation saturates whatever the mix, the
  case for the bounded-sigmoid gate rule above.
- **C1-CoT s43-44 and their calibration (2026-10-31; reported, no re-selection):** joint_fresh_key 0.938 / 0.905
  (s42 0.936): **mean 0.926 [0.905, 0.938]** vs C3-soft 0.944; confab_fresh 0.468 / 0.463; 1.86 GPU-h each.
  Calibration on confab_fresh: C1-CoT best (all-token logp_sum) AURC 0.194 / 0.199 vs C6-tau 0.178, paired difference
  [+0.0035, +0.0319] / [+0.0102, +0.0322]. **C6-tau wins with the interval off zero on all three seeds**; the quality
  scoping of tier 4 holds on every seed.

## Two-way inhibition: pre-registration (2026-11-29, before any number exists)

Plan: `specs/plan/plan-adw-two-way-inhibition.md` (approved; owner decisions 2026-11-29). H3 above tested one
direction (A's write into B) with a gate learned end to end and no confidence input; it stuck open. This is the
test of the original idea: both directions, driven by confidence, carried by soft signals, nothing trained by
gradient. Everything below is fixed before a GPU job exists. Code: `callosum/eval/inhibition.py` (gate map, blend,
decode rule, peer decode), `scripts/dl385/_tier2_inhibit.py` (runs), `scripts/analysis/tier2_inhibition.py`
(Q-gates, J, intervals, reading), `tests/test_inhibition.py`. Jobs: `experiments/gpuq/inhibit_*.sh`.

**Inventory (plan step 1, 2026-11-29).**
- Specialists (read only, from the freeze; the scratch copies under `$CALLOSUM_SCRATCH/tier2/runs` were cleaned on
  2026-11-19 and that directory is empty): A2 `/path/to/host-disk/backups/callosum/freeze-2026-11-03/tier2/runs/spec-a2-tier2-s0/final`,
  B2 `.../tier2/runs/spec-b2-tier2-s0/final` (0.6B full fine-tunes, `model.safetensors` 2.38 GB each).
- C3-soft bridge: `.../tier2/runs/c3softt05-tier2-s0` (`run_config.json`, `final/bus.pt`, `codebook.pt`; T 0.5, write
  gate held at 1, hide gate held at 1 on the pre-name tokens). Its `run_config.json` names the specialists at their
  old scratch paths, so the loader overrides them with the freeze paths (`_tier2_inhibit.py load_chain`).
- Data: `data/tier2/*.jsonl` in the checkout (gitignored), byte-identical to the freeze's `data/tier2` for every
  file used here (joint_val_key 908, dis_train 4,000, joint_fresh_key 1,804, dis_fresh_matched / mismatched 1,000
  each, confab_fresh 2,000 = 1,000 known + 1,000 unknown, a_id_test / b_id_test / confab_test 2,000 each,
  a_id_test_fresh 1,200). The untracked `data/tier2/sample/*fresh*` files are prefixes of these.
- How tier 2 builds the two inputs. C3-soft (the handoff): A2 takes 4 greedy steps over the name vocabulary after
  the phrase; at each aligned name position B2's input embedding is replaced by the mixture of B2's token
  embeddings under A2's head softmax at T; the pre-name span tokens leave B2's attention through the hide bias
  log(1 - g) at g = 1, and the rotary positions close up by the hidden mass. The hidden-span ("hide") input is the
  same machinery with the write gate at 0 and every span token hidden (`tier1_eval --force-gate 0 --force-hide 1
  --hide-span`; `Bus.set_hide(1, span=True)`): the phrase is gone, no name is written. Measured before
  (2026-10-30): 0.997 / 0.999 on dis_fresh, 0.003 on joint_fresh_key. The plan's "To modify
  `_tier2_pipeline.py`" does not apply: that script is the pre-fix block-3 codebook pipeline; C3-soft is the bridge
  run above, so the passes are implemented over it in `callosum/eval/inhibition.py` (`ChainPasses`).
- Tier 4 (step 8): `.../freeze-2026-11-03/tier4/runs/spec-d{0,1}-tier4-s0/final` (original) and
  `spec-d{0,1}u-tier4-s0/final` (retrained); `data/tier4`, `data/tier4_u` (the test files used are identical).

**Definitions** (the plan's, unchanged). *Contribution*: what a part adds to the computation of the final answer
(A's handoff written into B's input; a part's next-token distribution in a shared decode). *Inhibition*: a
continuous scaling toward zero of one part's contribution, set by a confidence signal, applied before the final
answer is computed; *cross-inhibition* when the signal is the other part's, *self-attenuation* when it is the
part's own. *Two-way*: both cross directions active on one row. *Not inhibition*: abstention, routing, selection;
each is an arm. Signals, all training-free: `c_A` = A2's top-1 mass over its handoff tokens at temperature 1
(`pmax_min`, the gate's input; `logp_sum` recorded); `c_B0` = B2's first-answer-token logit margin on the
hidden-span pass; `c_B1` = the same with the write in place (recorded).

**Gate map.** `g = sigmoid(k * (clip(z, -4, 4) - tau))`. z = the signal standardised by the mean and sd of its
finite values on the selection split (a non-finite value counts as the clip's end); tau in [-4, 4] by bisection so
that the mean gate on the selection split equals the base rate of rows on which the gate should be open (base rate
clipped to [0.01, 0.99]); k from {1, 2, 4, 8}. Base rates: g_A, the share of selection rows whose handoff name is
the true bridge entity; g_B, the share of distractor rows (1,000 / 1,908).

**Mechanism as built (owner decision 2).** Per row two passes of B2: the write pass (C3-soft at T) and the
hidden-span pass. Their inputs differ in length, so the write weight w in [0, 1] blends B2's **first-answer-token
logits**: `z = w * z_write + (1 - w) * z_hide` (w = 1 and w = 0 return a pass's logits untouched), for every arm.
- **Decode rule for the rest of the answer (left to the build; fixed here).** The first token is the argmax of the
  blended logits. The answer is then continued greedily by one pass, the one with the larger blended weight (the
  write pass when w >= 0.5, otherwise the hidden-span pass), with the chosen first token fed to it. When the chosen
  token is that pass's own first token the continuation is its own greedy answer, so w = 1 is C3-soft and w = 0 the
  hidden-span pass token for token (tested). Later tokens are not blended: the answers are entity names of 1-4
  tokens whose first token nearly always fixes the entity, and a per-step blend would feed both passes a token one
  of them did not choose at every step. B's margin of an arm = top-1 minus top-2 of the blended first-token logits.
- **R3-emb (the cheap embedding arm, exploratory).** The R3 weight applied in B2's embedding space in one pass: at
  the name positions the soft token becomes `w * p + (1 - w) * uniform over the name vocabulary`, i.e. the written
  embedding blended toward the mean name embedding (`Bus.set_row_mix`; the pre-name tokens stay hidden). w = 1 is
  C3-soft exactly; w = 0 is not the hidden-span pass (a neutral name is still written). It enters no rule.

**Splits.** Selection: joint_val_key (908) + the first 1,000 rows of dis_train in file order (500 matched, 500
mismatched; 695 people); nothing else is chosen on anything else. Test: joint_fresh_key (needs A), dis_fresh_matched
/ dis_fresh_mismatched (A irrelevant), confab_fresh (A unsure). Peers: a_id_test + b_id_test (2,000 each),
confab_test.

**Part R arms** (write weight w; all at the one selected T).

| arm | w | what it is |
|---|---|---|
| R0 | 1 | no inhibition: always write (C3-soft) |
| R-hide | 0 | never write |
| R1 | `g_A(c_A)` | one-way, writer self-attenuation beyond the soft mixture |
| R2 | `1 - g_B(c_B0)` | one-way cross-inhibition: a B that is sure alone suppresses A's write |
| R3 | `g_A(c_A) * (1 - g_B(c_B0))` | **two-way** |
| R3-signed | R3; where `g_B > 0.5`, `z = z_hide + lam * (z_hide - z_write)` (continued by the hidden-span pass), lam in {0.5, 1} | exploratory |
| R-shuf | R3 with both confidences of a row taken from one other row: a derangement over all test rows of the run pooled (5,804), seeds 0, 1, 2 | control |
| R-pick | the finished answer of the pass with the larger first-token margin (a tie keeps the write pass) | selection |
| R-hard | R3 with each gate thresholded at 0.5 | a switch |
| R-oracle | 1 on joint and confab rows, 0 on distractors | upper bound |
| R3-emb | R3's w in embedding space (above) | exploratory |
| text | C6 = tier 2's c6s (A2's name as text); C6 gated on B2's margin and C6-tau (gated on `logp_sum`) for AURC | the text bar |

Primary metric **J** = mean of accuracy on joint_fresh_key and on dis_fresh_matched. Secondary: dis_fresh_mismatched
accuracy; AURC on confab_fresh under B's margin and under `logp_sum`; "unknown" rate on the unknown-people rows;
joint cost = R0 minus the arm on joint_fresh_key. Intervals: 1,000 person-clustered paired bootstrap draws, 95 %
percentile (a person keeps one draw across splits and arms; AURC through `_tier2_risk_coverage.py`'s helpers).

**Part P arms** (one shared greedy decode from the weighted mixture of the two parts' next-token distributions,
`log sum_i w_i p_i` in fp64, the chosen token fed to both parts; weights fixed per row, normalised; `c_i` = the
part's own first-token margin on its own greedy answer, through its gate).

| arm | weights (A, B) | what it is |
|---|---|---|
| P0 | 1/2, 1/2 | no inhibition |
| P-self | `g(c_A)`, `g(c_B)` | self-attenuation only |
| P2 | `g(c_A) * (1 - g(c_B))`, `g(c_B) * (1 - g(c_A))` | **mutual inhibition** |
| P-wta | 1 for the part with the larger standardised confidence | routing by confidence |
| P-shuf | P2 with the other part's gate from another row (derangement over the pooled test rows, seeds 0, 1, 2) | control |
| P-oracle | 1 for the owner | upper bound |
| A-alone, B-alone | (1, 0), (0, 1) | floors |

Metric: accuracy on a_id_test + b_id_test pooled (4,000; the HP metric), and on confab_test; AURC gated on the
mixture's first-token margin (top-1 minus top-2 of the mixture's log-probability).

**Selection rules (what the plan left open, fixed here; all on the selection split, never on a test row).**
- T: from {0.5, 0.7, 1, 1.5, 2, 3} (C3-soft's grid), the value with the best selection J for **R0**; a tie goes to
  the lower T. One T for every arm, so R0 is the strongest uninhibited channel the grid has. If T is not 0.5, R0
  at 0.5 (the frozen C3-soft) is still reported from the landmark job.
- g_A's k: best selection J for R1. g_B's k: best selection J for R2. Ties go to the smaller k. R3 uses both
  gates as chosen for the one-way arms (nothing is tuned for R3; this favours R1 and R2 in HI-2).
- lam: best selection J for R3-signed.
- Part P: selection split = the first 1,000 rows of a_id_test_fresh (A-owned, held-out phrasing) + the 876 distinct
  B-only questions behind joint_val_key (`literal`; B-owned). Base rate of a part's gate = the share of selection
  questions it owns. One k for both gates, by P-self's selection accuracy (favours P-self in HP-1); tie to the
  smaller k. Tier 4: selection = d0_inline_test + d1_inline_test, test = d0_id_test + d1_id_test.
- Frozen in `experiments/tier2/inhibition/select.json`, committed before `inhibit_test.sh` (the job refuses an
  uncommitted file).

**Preconditions** (selection split, R0 at T 0.5; a failure makes that part void, not negative).

| gate | condition |
|---|---|
| Q-a | R0 loses at least 0.10 to R-hide on the dis_train selection rows |
| Q-b | R-hide loses at least 0.30 to R0 on joint_val_key |
| Q-c | `c_B0` separates distractor rows from joint rows with AUC >= 0.70 |
| Q-d | (Part P) a part's `c_i` separates owned from not-owned questions with AUC >= 0.70 for at least one part |
| Q-e | each of the three derangements moves at least 0.90 of the rows to a donor of the other kind or another person |

Integration check in the same job: R0 reproduces the frozen C3-soft on joint_fresh_key (0.944) and dis_fresh
matched / mismatched (0.621 / 0.662) within 0.01 (write pass only; no hidden-span pass touches a test row before
selection).

**Hypotheses and decision rule.**

| id | statement | holds when |
|---|---|---|
| HI-1 | cross-inhibition removes interference | R2 minus R0 on dis_fresh_matched >= +0.15 with the interval above 0, and joint cost <= 0.02 (interval's upper end) |
| HI-2 | two directions beat one | J(R3) minus max(J(R1), J(R2)) has its interval above 0 |
| HI-3 | it is the confidence | J(R3) minus J(R-shuf) has its interval above 0 on all three derangement seeds |
| HI-4 | inhibition is more than selection | J(R3) minus J(R-pick) has its interval above 0 |
| HI-5 | calibration is kept | AURC(R3) minus AURC(R0) on confab_fresh, gated on B's margin, has its interval's upper end <= +0.02 |
| HP-1 | mutual inhibition arbitrates peers | P2 minus P-self >= +0.02 with the interval above 0, and P2 within 0.03 of P-oracle |
| HP-2 | and is more than routing by confidence | P2 minus P-wta has its interval above 0 |

| reading | condition | what Section 6 would say |
|---|---|---|
| **Void** | Q-a, Q-b or Q-c fails (Part R); Q-d fails (Part P) | the test could not be run as designed, and why |
| **Two-way inhibition supported** | HI-1, HI-2, HI-3 and HI-5 hold | training-free, confidence-driven inhibition in both directions removes the interference the learned gate left, at no cost on chains |
| **One direction suffices** | HI-1, HI-3 and HI-5 hold, HI-2 does not | the reader's own confidence suppresses an irrelevant write; the second direction adds nothing measurable |
| **Not supported** | HI-1 fails with Q-a and Q-c holding, or HI-3 fails | confidence did not drive a useful inhibition here; the learned gate's failure was not only an optimisation fault |
| **Inhibition equals selection** (a qualifier on either positive reading) | HI-4 does not hold | the effect is obtained by choosing between two finished answers; no graded signal is needed |

Part P is read separately with the same vocabulary (supported: HP-1; "equals routing by confidence" when HP-2 does
not hold; not supported otherwise). R3-signed and R3-emb are exploratory and cannot change a reading. The max in
HI-2 is taken inside each bootstrap draw. In HP-1 "within 0.03" is the point estimate of P-oracle minus P2.

**Predictions (bets, recorded so they can be wrong).** Q-a to Q-c hold; `c_B0` AUC above 0.90. HI-1 holds. HI-2
fails (the reader's direction does the work; A's confidence matters only on confab_fresh). HI-3 holds. HI-4 fails
(a tie with selection), in line with the tail diagnostic: the reader uses a scalar. HP-1 holds only if Q-d does;
HP-2 fails.

**Seeds and controls.** Nothing trains, so "three seeds" is met by three derangement seeds for each shuffled
control, person-clustered bootstrap intervals on every difference, and the tier 4 N = 2 replication of Part P on
both specialist sets. One tier 2 specialist pair exists; that limit is stated with the result.

**Deviations from the plan's text, and gaps it left (all decided before any number).**
1. `_tier2_pipeline.py` is not modified (see the inventory): the passes live in `callosum/eval/inhibition.py` over
   the frozen C3-soft bridge. `callosum/bridge/bus.py` gained one eval-only, default-off attribute (`row_mix`) for
   R3-emb.
2. The plan's selection split has no single-hop rows, so Part P's gates and Q-d use the Part P selection split
   above. Its B-owned questions are in B2's training phrasings (all 876 are b_train questions; there is no held-out
   B split besides the test file b_id_test), so `c_B` is standardised on easier owned questions than the test's.
3. Q-e is treated as voiding Part R like Q-a to Q-c (the Preconditions paragraph says so; the readings table lists
   only Q-a to Q-c).
4. The readings table has no row for "HI-1 and HI-3 hold, HI-5 fails". The analysis prints **Unclassified** for it
   and the owner decides; it is not counted as either positive reading.
5. Tier 4 replication: single-hop peers on d0 / d1 id tests (2,000 rows), not the 3,000-row n2_confab chains the
   budget line mentions (those are two-hop chains, a Part R setting tier 4 has no distractors for). Its selection
   (`select_tier4.json`) is written and used inside one job, so it is frozen by the rule above, not by a commit.
   Its selection rows are the inline-format held-out questions, a different prompt format from the test's.
6. P-wta compares the parts' standardised confidences (their raw margins are on different scales); an exact tie
   gets 1/2, 1/2.
7. C6 on tier 2 is c6s (A2's greedy name substituted as text), as in "C3 fix arm".
8. The landmark job exits non-zero on any failed gate: 4 when Part R is void, 5 when only Q-d fails (Part P void,
   Part R may proceed), 6 when R0 misses the frozen landmarks.

**Run order** (each through the host GPU queue, one lane, `--project callosum --class normal --nice 10`, no
`--preempt`; each takes `--print`): `inhibit_landmarks.sh` (20 min) -> `inhibit_select.sh` (30 min) -> commit
`experiments/tier2/inhibition/select.json` -> `inhibit_test.sh` (60 min) -> `inhibit_tier4_p.sh` (30 min, first in
the cut order; then R3-signed via `INHIBIT_ARMS`, then dis_fresh_mismatched via `INHIBIT_SKIP_MISMATCHED=1`).
Budget about 2.5 GPU-h, hard stop 6.

**Not verified without a GPU (2026-11-29).** fp16 behaviour of the two passes and of the fp64 mixture on the card;
that R0 reproduces 0.944 / 0.621 / 0.662 (the landmark job's check); wall time per job. Checked on CPU (fp32, 4
threads): the unit tests on tiny random models (w = 1 = C3-soft and w = 0 = the hidden-span pass token for token;
the gate bounded and at its base rate; peer weight (1, 0) = A alone; no derangement fixed point; the decision rule
on hand-built predictions), and, with the frozen checkpoints on rows outside this experiment (the first 16 rows of
joint_id_test and of dis_test_matched, design-era), the write pass equals the frozen C3-soft predictions and the
hidden-span pass the frozen `hide1span` predictions row for row (16 / 16 each); both specialists answer alone
through the peer decode (12 a_train rows, 12 B-only questions behind joint_ood_key).

### Two-way inhibition: run log

**2026-11-29, queue jobs `20261129032303-8ce4` (landmarks), `-78e6` (select), `20261129122511-119f` (test),
`-d536` and `20261129122512-484c` (tier 4 peers, orig and u); 0.36 GPU-h measured in total against 2.5 planned.**
Summaries: `experiments/tier2/inhibition/` (`qgates.json`, `select.json` committed at `f161b46` before the test
split opened; `summary.json`; `select_tier4.json`, `tier4_p_orig.json`, `tier4_p_u.json`).

**Q-gates (selection split): all hold.** Q-a 0.362 (bar 0.10), Q-b 0.957 (0.30), Q-c AUC 0.998 (0.70), Q-d AUC
0.917 / 0.976 for A / B (0.70), Q-e 0.999 on each derangement (0.90). R0 reproduces the frozen landmarks exactly
(0.944 / 0.621 / 0.662). Selection: T 0.5, k_A 1, tau_A -2.690, k_B 8, tau_B -0.402, lambda 0.5; peer gates k 8.

**Part R (the write into B), test split.** J = mean accuracy on joint_fresh_key and dis_fresh_matched; intervals
are person-clustered paired bootstraps, 1,000 draws.

| arm | J | joint | dis matched | dis mismatched | confab AURC |
|---|---|---|---|---|---|
| R0, always write (C3-soft) | 0.783 | 0.944 | 0.621 | 0.662 | 0.303 |
| R1, A's confidence scales its write | 0.827 | 0.941 | 0.712 | 0.771 | 0.226 |
| R2, B's confidence suppresses the write | 0.969 | 0.944 | 0.993 | 0.985 | 0.305 |
| R3, both | 0.968 | 0.941 | 0.996 | 0.990 | 0.227 |
| R-pick (choose between two finished answers) | 0.967 | 0.943 | 0.990 | 0.992 | 0.304 |
| R-hard (0/1 gate) | 0.969 | 0.944 | 0.994 | 0.986 | 0.300 |
| R-oracle | 0.971 | 0.944 | 0.997 | 0.999 | 0.303 |
| R-shuf, 3 derangements | 0.703 to 0.707 | 0.572 to 0.577 | 0.834 to 0.837 | 0.840 to 0.855 | 0.429 to 0.458 |
| text, c6s | 0.786 | 0.949 | 0.622 | 0.669 | |
| R3-signed (exploratory) | 0.968 | identical to R3 | | | |
| R3-emb (exploratory) | 0.680 | 0.937 | 0.423 | 0.440 | 0.218 |

| id | number | holds? |
|---|---|---|
| HI-1 | R2 - R0 on dis matched +0.372 [0.340, 0.403]; joint cost 0.000 [0, 0] | yes |
| HI-2 | J(R3) - max(J(R1), J(R2)) -0.0002 [-0.002, 0.002] | no |
| HI-3 | J(R3) - J(R-shuf) +0.262 to +0.265, every interval above 0.245 | yes |
| HI-4 | J(R3) - J(R-pick) +0.002 [-0.001, 0.005] | no |
| HI-5 | AURC(R3) - AURC(R0) on confab_fresh -0.077 [-0.090, -0.063] | yes |

**Reading, Part R: One direction suffices, with the qualifier Inhibition equals selection.** The reader's own
confidence removes the interference (0.621 -> 0.993 on distractors, 0.003 under the oracle) at no cost on chains.
The second direction adds nothing to J; choosing between two finished answers does as well as the graded gate.
Outside the decision rule: the writer's direction (R1, and inside R3) lowers the confabulation AURC from 0.303 to
0.227, which R2 alone does not; R3 - R-oracle on J is -0.002 [-0.004, -0.0001].

**Part P (two peers decoding together), pooled a_id_test + b_id_test.**

| arm | tier 2 | tier 4 orig | tier 4 u |
|---|---|---|---|
| P0, equal weights | 0.709 | 0.641 | 0.440 |
| P-self | 0.734 | 0.691 | 0.454 |
| P2, mutual inhibition | 0.734 | 0.689 | 0.453 |
| P-wta | 0.773 | 0.685 | 0.448 |
| P-oracle | 0.831 | 0.863 | 0.867 |
| P-shuf, 3 derangements | 0.654 to 0.656 | 0.612 to 0.627 | 0.466 to 0.472 |
| P2 - P-self | +0.000 [-0.003, 0.003] | -0.002 [-0.005, 0.001] | -0.001 [-0.004, 0.003] |
| P-oracle - P2 | 0.097 | 0.174 | 0.414 |
| P2 - P-wta | -0.039 [-0.047, -0.030] | +0.005 [0.001, 0.008] | +0.006 [0.001, 0.011] |
| HP-1 / HP-2 | no / no | no / yes | no / yes |

**Reading, Part P: Not supported (HP-1 fails) in all three settings.** Mutual inhibition equals self-attenuation
and sits 0.10 to 0.41 below the oracle; on tier 2, winner-take-all beats it. On the tier 4 u set P2 does not beat
its shuffled controls (-0.013 to -0.019, intervals include 0), and Q-d there holds through part A only (AUC 0.803
/ 0.600).

**Predictions against the result.** Right: the Q-gates, `c_B0` AUC above 0.90, HI-1, HI-2 fails, HI-3, HI-4
fails, HP-2 fails on tier 2. Wrong: HP-1 (Q-d held and HP-1 still failed); HP-2 holds on tier 4, by 0.005.

**Limits.** One tier 2 specialist pair; nothing trained, so the three "seeds" are derangement seeds and bootstrap
draws. The paper is not edited from this result without the owner.

## Two-way inhibition: post hoc additions (2026-11-30, from review)

- **Paired confabulation AURC between Part R arms** (`inhibition/aurc_pairs_posthoc.json`; same rows, person-clustered,
  1,000 draws; computed after the test split was read, so post hoc; only R3 - R0 was registered): R3 - R2 -0.0782
  [-0.0920, -0.0649]; R1 - R0 -0.0772 [-0.0909, -0.0633]; R3 - R1 +0.0006 [-0.0006, +0.0018]; R2 - R0 +0.0017
  [-0.0005, +0.0038]. The writer's signal lowers confabulation AURC and the reader's does not; on J it is the reverse.
- **Naming.** Part R is dual-signal gating of a one-way (A to B) handoff. Part P is a fixed-weight per-token opinion
  pool of two models' next-token distributions (weights set per row, not updated by the emitted prefix): an
  output-level ensemble. Neither is a reciprocal latent exchange; an A to B to A soft round trip is not run.
