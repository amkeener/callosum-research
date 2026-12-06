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
| B (`configs/tier2/specialist_b.yaml`, 40 epochs, no early stop: b_id_test plateaued at 0.70 from step 4000) | 0.0005 | 0.0 (848 no answer) | 0.6825 (b_train 1.0) | 0.5005 | 1.37 |

*Corrected 2026-12-04 (crosswalk, chunk I): the B row said 20 epochs; B ran 40 (`configs/tier2/specialist_b.yaml` `epochs: 40`, the run's `run_config.json` 40.0, 5,040 steps, last metrics epoch index 39).*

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
of s42 was not saved): joint_ood_key 0.113 [0.107, 0.120], the same (Corrected 2026-12-04 (crosswalk, chunk I): first printed 0.111 [0.107, 0.117], which keeps s43's final checkpoint; the rule picks checkpoint 1500 for s43, val 0.1344 against 0.1333, and for s45; freeze `tier2/results.jsonl` `c3step-ck*` rows). Pre-registration (2) (C3 within 0.1 of the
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
Hide 1 then scored *below* hide 0: C3-soft T=1 0.433 vs 0.831 on joint_val_key (Corrected 2026-12-04 (crosswalk, chunk B): hide 0 is 755/908 = 0.8315, first printed 0.832) (C3-argmax 0.489 vs 0.880), and the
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
- **F5 on val (its pre-registered split): hide 1 beats hide 0.** Soft T=1 0.939 vs 0.831 (Corrected 2026-12-04 (crosswalk, chunk B): 755/908, first printed 0.832); argmax 0.970 vs 0.880.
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
  *Corrected 2026-12-05 (independent audit 2, Thread 1 item 8): the hide-only landmark on dis_fresh_matched is
  854 / 1,000 = 0.854 (the landmark row of the H3 table above; prediction file
  `c3soft-t0.5-forced-hide1-k1-s0-dis_fresh_matched.jsonl`, counted read-only from the 2026-11-03 archive), not
  0.851; the balanced arms' prediction files give 623 / 622 / 621 correct. Learned interference against the landmark
  is therefore -0.231 / -0.232 / -0.233 (s42-44), not -0.228 / -0.229 / -0.230. All three still lie inside
  [-0.235, -0.20], so the registered reading above, "signal present but unused, not an imbalance effect", is
  unchanged.*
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

*Note added 2026-12-05 (paper restructure; the registration above is unchanged).* "Section 6" in the readings table
names the main paper's section as drafted when this test was registered. In the paper as restructured on 2026-12-05
this study is reported in the methods appendix, Appendix B.4 (`writeup/05-methods-appendix.md`).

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
| R3, both | 0.968 | 0.941 | 0.996 | 0.990 | 0.226 |
| R-pick (choose between two finished answers) | 0.967 | 0.943 | 0.990 | 0.992 | 0.304 |
| R-hard (0/1 gate) | 0.969 | 0.944 | 0.994 | 0.986 | 0.300 |
| R-oracle | 0.971 | 0.944 | 0.997 | 0.999 | 0.303 |
| R-shuf, 3 derangements | 0.703 to 0.707 | 0.572 to 0.577 | 0.834 to 0.837 | 0.840 to 0.855 | 0.429 to 0.458 |
| text, c6s | 0.786 | 0.949 | 0.622 | 0.669 | |
| R3-signed (exploratory) | 0.968 | identical to R3 | | | |
| R3-emb (exploratory) | 0.680 | 0.937 | 0.423 | 0.440 | 0.218 |

*Corrected 2026-12-04 (crosswalk, chunk E): R3's confab AURC was printed 0.227; the per-item value is 0.226496 (stored 0.2265), so 0.226, and 0.303 - 0.226 = 0.077 agrees with HI-5.*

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
0.226 (Corrected 2026-12-04 (crosswalk, chunk E): first printed 0.227; see the note under the Part R table), which R2 alone does not; R3 - R-oracle on J is -0.002 [-0.004, -0.0001].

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

*Clarified 2026-12-05 (independent audit 2, A302-338): HI-2 and HI-4 are superiority tests (each needs its
interval above 0); no equivalence margin was registered. "Inhibition equals selection" is the registered name of
the reading that HI-4's failure triggers and is kept as that label; what the data show is J(R3) - J(R-pick) +0.002
[-0.001, 0.005], so superiority of the graded gate over selection was not shown on this sample, not that the two
are equal. Likewise "the second direction adds nothing to J" reports HI-2's interval, -0.0002 [-0.002, 0.002],
which does not resolve a difference. The registered AURC contrast is HI-5, R3 - R0; the writer-signal increment
R3 - R2 is post hoc (next section). Readings and verdicts above are unchanged.*

## Two-way inhibition: post hoc additions (2026-11-30, from review)

- **Paired confabulation AURC between Part R arms** (`inhibition/aurc_pairs_posthoc.json`; same rows, person-clustered,
  1,000 draws; computed after the test split was read, so post hoc; only R3 - R0 was registered): R3 - R2 -0.0782
  [-0.0920, -0.0649]; R1 - R0 -0.0772 [-0.0909, -0.0633]; R3 - R1 +0.0006 [-0.0006, +0.0018]; R2 - R0 +0.0017
  [-0.0005, +0.0038]. The writer's signal lowers confabulation AURC and the reader's does not; on J it is the reverse.
- **Naming.** Part R is dual-signal gating of a one-way (A to B) handoff. Part P is a fixed-weight per-token opinion
  pool of two models' next-token distributions (weights set per row, not updated by the emitted prefix): an
  output-level ensemble. Neither is a reciprocal latent exchange; an A to B to A soft round trip is not run.

## Entity vector (E2): pre-registration (2026-12-02, before any number exists)

**E2 is CLOSED (2026-12-03).** See "E2: consolidated findings and closure" at the end of this file.

Plan: `specs/plan/plan-adw-channel-options.md`, E2 (owner decision 4, 2026-12-02: the hold is lifted, built now as a
follow-up, not for the current draft). The specialists are not trained or edited. Only a small map from A2's state
into B2's input embeddings is fitted: a closed-form ridge, or a two-layer MLP fitted by regression with no gradient
through B2. Model passes run in fp16 on the card; the fits run in fp32. One lane of the GPU queue. No model has been
run on any tier 2 row at this commit. One model-free check was made on the data (below).

Code:
- `callosum/eval/entity_vector.py`: the maps, the splice, the arms and the timing.
- `scripts/dl385/_tier2_entity_vector.py`: the runner.
- `scripts/analysis/tier2_entity_vector.py`: the precondition, the intervals and the readings.
- `tests/test_entity_vector.py`.
- Jobs: `experiments/gpuq/entity_vector_pre.sh`, then `entity_vector.sh`.

**Question.** A bridge entity is one decision even when its name is four tokens. Can one writer pass, mapped into
B2's embedding space, replace the T = 4 writer steps of the handoff?

**Setting (stage 1, tier 2).** Everything is read from `/path/to/host-disk/backups/callosum/freeze-2026-11-03/tier2/runs/` and
nothing is written there. All three were checked present on dl385 on 2026-12-02.
- A2: `spec-a2-tier2-s0/final`.
- B2: `spec-b2-tier2-s0/final`.
- The frozen C3-soft run: `c3softt05-tier2-s0`, head temperature 0.5 in its `run_config.json`; `final/bus.pt` and
  `codebook.pt`.

T = `writer_steps` = 4. Every B-entity name is 1 to 4 Qwen3 tokens after a space.

The data is `data/tier2`. The row counts below were checked on dl385. The people sets of the first three files are
pairwise disjoint (checked).
- `joint_train`: 12,792 rows, 1,376 train people. Used for fitting.
- `joint_val_key`: 908 rows, 200 val people. Held out for the probe.
- `joint_fresh_key`: 1,804 rows, 400 fresh people. Test.
- `confab_fresh`: 2,000 rows, 751 people (1,000 known rows and 1,000 unknown rows). Test. Its known people overlap
  the fresh people (377 people) and no train or val person.

There are 2,000 B entities.

**The handoff (fixed now).**
- *Writer state.* A2 reads the joint prompt up to and including the last token of the phrase "<P>'s <rel>". These are
  exactly the tokens before C3-soft's first writer step. A2 makes one pass, and the state is the final-norm output at
  that position (what A2's head reads).
- *Targets.* The bridge name's tokens (as it follows a space), left-aligned in T = 4 slots: slot i is B2's input
  embedding of name token i. Slots past the name's length are absent and are masked out of every fit. The length
  L (1 to 4) is a separate target.
- *vec-ridge.*
  - Features are standardised on the fit-train rows.
  - Each slot has its own closed-form ridge with an unpenalised intercept, fitted on the rows whose name has that
    slot.
  - A ridge classifier (one-hot targets) predicts L.
  - Lambda is chosen from {0.1, 1, 10, ..., 1e6} on the fit-val people: the slots by the smallest MSE over present
    slots, the length by the highest accuracy. A tie goes to the larger lambda.
  - The parameters are the fit-train fit (no refit).
- *vec-ridge-snap.* The first L-hat slots of vec-ridge, each replaced by the nearest (L2) of B2's token embeddings
  in the step vocabulary (the 1,183 entity-name tokens, the vocabulary argmax and C3-soft use). Spliced as token
  ids, so text-equivalent.
- *vec-mlp.*
  - Architecture: Linear(1024, 2048), GELU, dropout 0.1, Linear(2048, 4 x 1024 + 4).
  - Loss: masked MSE on standardised slot targets plus the length cross-entropy (weight 1).
  - Training: AdamW at lr 1e-3, weight decay 1e-2, batch 256, at most 100 epochs.
  - Early stop when the fit-val masked MSE has not improved for 8 epochs; the best epoch is kept.
  - fp32 on the job's device.
- *Fit split.* Per seed, a seeded 15 % of `joint_train`'s people are the fit-val people; the rest are fit-train. With
  seeds 0, 1 and 2 that is 1,170 / 206 people (10,830 to 10,902 / 1,890 to 1,962 rows). Both maps select on fit-val
  only. The runner refuses a fit whose people overlap the probe's or a test file's (`check_disjoint`).
- *Splice.*
  - B2's prompt with the phrase replaced by the first L-hat slot vectors. The vectors become input embeddings, the
    rest is tokens, and the rotary positions are contiguous.
  - This is where C3-soft writes its soft span (the aligned name positions, with the pre-name tokens hidden). Here
    the phrase is dropped outright: the tier 2 ladder's "drop", which C3-soft's hide gate at g = 1 approximates up to
    its 1e-4 floor.
  - With the true name embeddings the splice equals the argmax splice and the text path exactly (unit test).
  - On the real data the token splice of the true bridge equals the row's `literal` prompt, re-tokenised, on every
    row of all four files. This is the model-free check, run on 2026-12-02. It also found no phrase at position 0.
- *Answer.* B2 decodes greedily, KV-cached, up to 12 tokens or B2's eos.

**Arms.**

| arm | writer cost | what B2 reads in place of the phrase |
|---|---|---|
| argmax | 1 pass + 3 steps | A2's greedy name (4 steps over the step vocabulary + eos), spliced as token ids |
| text | as argmax | the same name as text, re-tokenised (c6s); reported, equal to argmax up to tokenisation |
| c3soft | as argmax | the frozen C3-soft bridge at T 0.5 (`ChainPasses.write`, the inhibition test's write pass) |
| text-1step | 1 pass | A2's first greedy name token only, as text: the matched-cost text bar |
| vec-ridge, vec-ridge-snap, vec-mlp | 1 pass | above; one per fit seed |
| vec-ridge-shuf, vec-mlp-shuf | 1 pass | the map applied to another row's state (one per fit seed) |

The shuffled-state donors:
- A seeded derangement within each reader call (128 rows in file order), seeded by
  `<seed>:entity-vec-shuf:<first row id>`.
- A row never takes its own state.
- The share of donors with the same bridge is reported.

**Scores recorded per row:**
- B2's first-answer-token top-1 minus top-2 logit margin. This gates every AURC.
- The log-probability of the answer.
- A2's greedy confidence over its name tokens (tier 2's a_conf statistics at temperature 1). `logp_sum` gates C6-tau,
  which is the text arm's answers.
- For the vec arms: L-hat and the snapped name.

**Landmarks** (integration, at the start of the main job; the job exits 6 and stops on a miss):
- argmax on `joint_fresh_key` is within 0.01 of the frozen C3-argmax 0.953 (= c6s, F1).
- c3soft is within 0.01 of the frozen 0.944.

**Precondition** (`entity_vector_pre.sh`; if it fails, E2 is void and `entity_vector.sh` does not run). The identity
probe is a ridge map of the vec-ridge form, its lambda chosen by fit-val identity accuracy. Its prediction is decoded
to the nearest B entity: among the 2,000 B entities whose name has L-hat tokens, the one with the smallest summed
squared L2 distance over the slots. It must reach identity accuracy >= 0.90 on `joint_val_key` (200 held-out people,
used for nothing else in the probe) on each of the three fit seeds.

**Hypotheses** (the plan's thresholds). Each hypothesis is read per vec arm (vec-ridge, vec-mlp) and per fit seed
(0, 1, 2). Every difference is paired on the same rows, with subject-clustered bootstrap intervals: 1,000 draws, 95 %
percentile, the same draws for every arm and seed of a file.
- **S (the shuffled control, before any positive claim).** The arm minus its shuffled-state control on
  `joint_fresh_key` accuracy has its interval above zero. On a seed where S fails, H-V1 to H-V3 fail for that arm.
- **H-V1 (accuracy at a quarter of the writer cost).** argmax minus the arm on `joint_fresh_key` accuracy is
  <= 0.05 (point; the interval is reported).
- **H-V2 (beats matched-cost text).** The arm minus text-1step on `joint_fresh_key` accuracy has its interval above
  zero.
- **H-V3 (calibration).** On `confab_fresh`, with both arms gated on B2's margin, the arm's AURC minus C3-soft's has
  its interval's upper end <= +0.02. The arm is unsnapped.
- **H-V4 (speed).**
  - The comparison: the arm's writer time per query at batch 128 (one pass and the map) against the T-step writer's
    (one pass and 3 cached steps, always all of them, as C3-soft's bus).
  - It holds if the arm's time is <= 0.5 of the T-step writer's.
  - The measurement: `joint_fresh_key` prompts, cuda-synchronised, 2 warm-up batches, the median batch.
  - Three interleaved rounds; the median of the round medians. Seed 0's maps.

**Readings.**
- An arm's hypothesis HOLDS when it holds on all three seeds, FAILS when it holds on none, and is SPLIT otherwise
  (reported per seed, no claim).
- A hypothesis holds for E2 when it holds for at least one of the two arms (named). It fails when it fails for both;
  otherwise it is split.
- Reported, not read:
  - vec-ridge-snap.
  - Every arm's AURC against C6-tau (the methods rule: every latent channel is compared with confidence-gated text).
  - Accuracy and AURC as mean and range over the seeds.
  - The "unknown" rate on the unknown rows.
  - How often the snapped name is the bridge.
  - `joint_val_key`.

**Prediction (from the plan).** The precondition holds. H-V1 holds with vec-mlp and not with plain ridge. H-V2 and
H-V4 hold. H-V3 is a coin flip (no prediction).

**Seeds.** Three fit seeds (0, 1, 2), each setting:
- the fit-val people (and so the ridge lambdas);
- the MLP's initialisation and batch order;
- the shuffled-state derangement.

One A2 / B2 pair exists; that limit is stated with the result.

**Budget and stop rule.**
- About 3 GPU-h for stage 1 (plan); the hard stop is 7 with E2b.
- `entity_vector_pre.sh` takes about 30 min. `entity_vector.sh` takes about 120 min, with no new unit after 180
  (`ENTVEC_MAX_MIN`, exit 5; a resubmit resumes).
- Stop and report on:
  - a failed precondition (exit 4: E2 void);
  - a missed landmark (exit 6);
  - the hard stop.
- E2b (below) only if the precondition and H-V1 hold (owner decision 1).

**Stage 2: tier 4 at N = 8 (after stage 1, fixed now in outline; not built at this commit).**
- *Setting.* The retrained specialists `spec-d{0..7}u-tier4-s0`, oracle routing, the last handoff of
  `n8_joint_test2` and `n8_confab`.
- *Fit.* `n8_joint_train`, with lambda and early stop on a person-disjoint fit-val split of it. `n8_joint_val` is
  held out for the probe.
- *Arms.* The same arms. C3-soft runs at the selected T = 2.0 (`compose_u/T_n8.json`). The shuffled controls use the
  same three seeds.
- *Rules.* The precondition, H-V1 to H-V4 and the readings are the same, with the tier 4 executor's records in place
  of tier 2's.
- *Runs only* if stage 1's precondition held, whatever stage 1's hypotheses gave.
- *Its runner* is built and unit-tested on CPU before its job. Open item 2 must be decided first.

**E2b (cross-vocabulary writer; conditional, not built).** E2b runs only if stage 1's precondition and H-V1 hold
(owner decision 1), and only with an owner go.
- A writer from another tokenizer family is fine-tuned on A2's facts (about 0.5 GPU-h).
- vec-ridge is repeated, with the training-free cross-vocabulary soft handoff as the bar (the writer's token strings
  re-tokenised by B2, embeddings averaged).
- Reading: E2b holds if it is within 0.05 of the same-family vec-ridge. It is pre-registered in its own section
  before its job.

**Deviations from the plan, and choices it left open (all fixed before any number).**
1. *Length.* The plan's map produces "the T slot embeddings of the name", but names have 1 to 4 tokens. The length is
   predicted by its own head (a ridge classifier, or the MLP's length logits). Slots are left-aligned, and an absent
   slot is masked out of the fit; it is never a zero target.
2. *Where the splice goes.* The splice drops the phrase rather than using C3-soft's hide bias (the bias has a 1e-4
   floor).
   - The argmax arm is A2's greedy name through this splice, not the bus's C3-argmax. That is the comparison that
     isolates the content of the vectors.
   - The landmark ties it to C3-argmax's 0.953.
3. *Selection.* Lambda and early stopping are chosen on a person-disjoint 15 % of `joint_train`, not on
   `joint_val_key`. That leaves `joint_val_key` (held-out people) to the probe alone.
4. *The probe decodes over the closed list of B entities.* A one-hot classifier over entities cannot name an entity
   no fit row bridges to: 0.183 of `joint_val_key` rows (0.218 of `joint_fresh_key`) have a bridge no `joint_train`
   row has (measured 2026-12-02, model-free). A one-hot classifier would therefore sit near 0.82, below 0.90 by
   construction.
5. *H-V1 and the shuffled control.* "Within 0.05" is read on the point difference, as E1 read its tolerances.
   - The plan names no rule for combining seeds or the two vec arms; the HOLDS / SPLIT / FAILS rule above is fixed
     here.
   - So is the requirement that an arm beat its shuffled control before H-V1 to H-V3 can hold for it.
6. *The writer for H-V4* is timed through the E2 code (one pass and three cached steps), not through the bus.
7. *Who runs what.* The plan's CPU steps say dl385. This build ran CPU-only on dl385 (`CUDA_VISIBLE_DEVICES=""`):
   - the tests on tiny random models;
   - the model-free data check above.
   No GPU job ran.

**Open items.**
1. *Not verified without a GPU:*
   - fp16 behaviour of the splice on the card, and that the landmarks reproduce;
   - wall time per job;
   - MLP fit time on the card.
2. *Owner decision before stage 2 is built: which reader's embeddings the tier 4 maps target.* Each tier 4 hop has
   its own writer and reader specialist (8 x 7 ordered pairs). There are three options:
   - one map per (writer, reader) pair, with few rows per pair;
   - one map per writer into the reader's own embeddings;
   - one pooled map into the shared base embeddings (an approximation, since the retrained specialists' embeddings
     drifted).

**Run.**
1. `bash experiments/gpuq/entity_vector_pre.sh`, then `entity_vector.sh`. Each goes through the host GPU queue with
   `--project callosum --class normal --nice 10`, one lane, no `--preempt`. Each takes `--print`.
2. Preds and fits go under `$CALLOSUM_SCRATCH/tier2/entity_vector`.
3. The summaries: `experiments/tier2/entity_vector/pre.json` and `summary.json`.

### Entity vector (E2): run log

**Run 1 (2026-12-02): precondition failed, 0.010-0.014.** Queue job `20261202044733-d2a0`
(`entity_vector_pre.sh`, log `~/.local/state/gpu-queue/logs/20261202044733-d2a0.log`).
- *Identity probe on joint_val_key* (908 rows, 200 held-out people; needs >= 0.90 on each seed): 0.0099 / 0.0132 /
  0.0143 for seeds 0 / 1 / 2.
- *Length accuracy:* 0.443 / 0.431 / 0.467. That is about the majority-class rate (4-token names are 0.44 of rows).
- *Lambdas.* Slots 1e5 on every seed. Length 1e5 / 1e4 / 1e5. Probe 1e4 / 1e2 / 1e3.
- *Reading.* E2 is void as pre-registered, and `entity_vector.sh` was not submitted.

*Diagnosis (from the review; a diagnosis, not a new rule).* The state is aligned correctly. A2's own head applied to
the cached state gives the bridge's first token on 96.9 % of rows. The failure lies in the fit and decode design:
- one lambda pooled across the four slots;
- identity decoded only at the predicted length, while the length is not linearly readable;
- the ridge reads slot 0 far worse than A2's head does.

Any change to the fit, the probe or the decode is an owner decision and would be a new pre-registration. Nothing above
is re-read under such a change.

*Engineering fixes after the run (no scientific rule changed):*
- the states and fits caches are keyed on a settings hash (the writer-prefix rule, T, the step vocabulary, lambdas,
  the selection modes, the MLP settings);
- the person-disjointness is checked on every call and its counts recorded;
- the H-V4 timing runs the writer without bookkeeping and the map on the card in the model's dtype;
- a one-row reader call is marked unshuffled and left out of the S gate.

### E2 amendment 1 (2026-12-02): after run 1, before run 2

Plan: `specs/plan/completed/plan-adw-e2-fix.md` (owner decision 2026-12-02: bring E2 back to its original spec). Written and
committed before run 2.
- Run 1's numbers and the review's diagnosis stay on record above.
- No `joint_val_key` probe output has been looked at for the choices below. Only fit-val rows inform the run, and
  every grid and rule here was fixed without looking at any data.
- The spec is not widened. The state is still A2's last-layer state at the last prompt position. The maps are still
  ridge and the MLP. The bar is still 0.90 on held-out people.

**Change 1: the precondition probe becomes the spec's "linear probe" (a deviation from the build, not from the
plan).**
- *What it is.* A multinomial logistic regression, state -> bridge entity (`fit_logistic`).
- *Its classes* are the bridge entities that occur on the fit-train rows.
- *Features* are standardised with the fit-train mean and sd.
- *Loss* is mean cross-entropy + lam x ||W||^2, with the bias unpenalised.
- *Lambda grid:* {1e-5, 1e-4, 1e-3, 1e-2, 1e-1}, chosen by fit-val accuracy on the fit-val rows whose entity is a
  class. Ties go to the larger lambda. The parameters are the fit-train fit.
- *Optimiser and convergence rule:*
  - zero initialisation, fp32;
  - full-batch L-BFGS: strong-Wolfe line search, at most 500 iterations, gradient tolerance 1e-6, change tolerance
    1e-9, history 20;
  - deterministic per seed. The fit-val split is the only seeded part.
  - The iteration counts are recorded.
- *Population.* The 0.90 bar applies to the `joint_val_key` rows (held-out people) whose bridge entity is a class.
  - The other rows cannot be scored by any classifier. They are counted (`n_unseen_entity`) and reported, and are not
    part of the bar.
  - About 18 % of `joint_val_key` bridges never occur anywhere in `joint_train`, and more are missing from the 85 %
    fit-train subset.
  - The reading is therefore "held-out people, seen entities", not "held-out entities".
- *The rest of the precondition is unchanged:* each of the three fit seeds must reach the bar, and a failure voids
  E2.
- *Reported, descriptive only:*
  - the first token by A2's own head (the review's 0.969 reference) and by a logistic probe on first tokens;
  - the length by a logistic probe against the fit-train majority-length rate;
  - the vec-ridge map's identity read (`EntityCodes.decode`).
- *Reason.* Run 1's probe (ridge to slot embeddings, decoded only among entities of the predicted length) measured
  the length read and the pooled-lambda ridge, not whether identity is linearly readable (diagnosis above).

**Change 2: vec-ridge with its selection fixed (a deviation from the build).**
- Lambda is chosen per slot, from the same grid, by that slot's fit-val MSE. The length head keeps its own lambda (by
  fit-val accuracy). Absent slots stay out of each slot's fit, as before.
- The splice's length is L-hat from the length head, unchanged. It is the only length source.
- `EntityCodes.decode` (the map's descriptive identity read) is no longer gated on L-hat:
  - every candidate of every length is scored on the slots it has;
  - per row and slot, the squared distances are standardised over the candidates that have the slot, and the
    candidate's score is the mean of its slots' standardised distances.
- The snapped arm (vec-ridge-snap) is unchanged: per-slot nearest token, first L-hat slots.
- vec-mlp has the same architecture, targets and optimiser. Early stopping is per output: each slot keeps the
  network state of its best fit-val MSE epoch, the length head that of its best fit-val cross-entropy, and training
  stops when none has improved for 8 epochs.
- *Reason.* A pooled lambda was driven to 1e5 by the sparse later slots, which flattened slot 0 (diagnosis above).

**Engineering (change 3; no scientific rule).** As in the run 1 entry:
- keyed caches, including the probe rule; run 2 refits everything;
- disjointness recorded;
- lean timing on the card;
- a trailing one-row reader call is pooled into the one before it, and any row left unshuffled is excluded from the S
  gate.

**Unchanged.** H-V1 to H-V4, the S rule, the readings, the predictions, the splits, the seeds, the landmarks, the
budget and the stop rule, all as pre-registered above.

**Run 2.** `entity_vector_pre.sh` with the fits redone (the new cache keys force it), then, if the precondition
holds, `entity_vector.sh`. Both go through `gpuq`, lane 0, normal class, nice 10.

### E2 amendment 2 (2026-12-02): the splice length

Owner decision, 2026-12-02. Committed after run 2's precondition job was queued, and before any vec-arm number exists:
the main job is cancelled until this lands. No new fit and no new model.

- **Rule.** For vec-ridge and vec-mlp:
  - The splice length is the token count of the nearest B entity under the ungated decode (`EntityCodes.decode`
    over every length, the scoring fixed in amendment 1).
  - The map's own unsnapped vectors are spliced for that many slots.
  - vec-ridge-snap uses the same length.
  - The shuffled-state controls follow the same rule on the deranged states.
- **What the length head does now.** It is no longer used for splicing. Each row records, descriptively:
  - its prediction (`pred_len_head`) next to `pred_len_decode`;
  - the decoded entity;
  - whether each length is right (`len_head_ok`, `len_decode_ok`).
  - The analysis reports both rates per arm and seed.
- **Reason.** In run 1 the length head read at the majority-class rate (0.43 to 0.47 against 0.44 for 4-token
  names). Splicing its prediction would have cut or padded most names whatever the slot vectors carried.
- **Cache.** The splice-length rule is part of each preds file's key (`preds_key`: the states, the fits and
  `SPLICE_RULE`), so no vec-arm preds written under another rule are kept. The fits do not depend on it and are not
  redone.
- **Unchanged.** Everything else in the pre-registration and in amendment 1.

## E2 diagnostics (descriptive): pre-registration (2026-12-02, before any diagnostic number exists)

Plan: `specs/plan/completed/plan-adw-e2-diagnostics.md` (approved; owner decisions 1-4 at its foot). Every number below is
**descriptive, not a gate**. The 0.90 bar is not re-applied. Information beyond the next token in D3 or D4 reopens
E2's vec arms only under a new pre-registration (decision 3). Results go to this README and the research note
`research/2026-12-02-channel-options-e2-e3.md`, not to the paper (decision 4).

*Note on reporting scope (2026-12-03, added after E2 was closed).* The restriction above is kept as registered. The
reporting scope was subsequently expanded by a decision of the PI on 2026-12-03: the closed E2 account, including
these diagnostics, is reported in the paper (Section 2 and Appendix A.9), where each number keeps its status
(registered, descriptive, post hoc or exploratory). This expansion changed where the results are reported. It did
not change any hypothesis, criterion, threshold or verdict, and the diagnostics remain descriptive, not a gate.
*Location after the 2026-12-05 restructure.* The paper's former Section 2 account of E2 is now in the methods
appendix, Appendix B.2, with the detail in A.9; the main paper's Section 4 points to it.

Code: `callosum/eval/e2_diag.py`, `scripts/analysis/tier2_e2_diag.py` (`cpu`: D1, D2, D3, D5, D6, D7; `steps`: D4 and
the mid layers), `scripts/dl385/_tier2_e2_steps.py` with `experiments/gpuq/e2_steps.sh` (D4's states),
`tests/test_e2_diag.py`. Output: `experiments/tier2/entity_vector/diagnostics.json`.

**Inputs (read only, sha256 before and after every run; a change exits 8).** Run 2's states
(`$CALLOSUM_SCRATCH/tier2/entity_vector/states/{joint_train,joint_val_key}.pt`, key `90bca0dcc54488d8`, checked
against the writer rule and the step vocabulary), its fits `fits/s{0,1,2}.pt` (the split is recomputed with
`person_split` and must match each fit's `fit_ids` and sizes) and `probe.json`. A2's tied embedding matrix
(`model.embed_tokens.weight` in the freeze's `spec-a2-tier2-s0/final`) is its head.

**Rules.**
- *Choices* (lambda, weight decay, epoch) use fit-train and fit-val only, by run 2's seeds 0 1 2.
  `joint_val_key` is the reporting set; nothing is revised after a `joint_val_key` number is seen.
- *Population:* the `joint_val_key` rows whose label is a class of the readout; the others are counted.
- *Per seed* accuracy, then mean and range over the three seeds; every readout's train, fit-val and report
  accuracy side by side.
- *Differences:* paired on the same rows, person-clustered bootstrap (`callosum.eval.bootstrap.diff_ci`, 1,000 draws,
  95 %, draw seed 0).
- *Selection ties* go to the larger grid value (more regularisation), as run 2.
- *Shuffled control* (run for every readout, not only for those that beat a baseline, so that no run depends on a
  report number): the fit-train states are replaced by a seeded derangement inside first-token groups (one cycle per
  group, seed "<seed>:e2-diag-derange:first"; a one-row group keeps its own state). Selection and scoring use the
  real fit-val and report states. A "beyond the next token" reading needs the real readout above this control.
- *Linear readout* ("run 2's protocol"): multinomial logistic, fit-train standardisation, mean CE + lam ||W||^2,
  zero init, full-batch L-BFGS (strong Wolfe, 500 iterations, tolerances 1e-6 / 1e-9, history 20), lam in
  {1e-5 ... 1e-1}.
- *MLP readout:* Linear(d, 512) -> GELU -> Dropout(0.1) -> Linear(512, C), fp32, AdamW lr 1e-3, batch 256, weight decay
  in {0, 1e-4, 1e-2}, at most 200 epochs, early stop on fit-val accuracy (strict improvement), patience 10;
  torch seed 1000 x seed + grid index.
- *Host:* dl385 CPU, `CUDA_VISIBLE_DEVICES=""`, 4 threads, nice 15. D4's collection only goes through `gpuq`.

**D1. First token alone.** The share of `joint_val_key` rows whose bridge's first token (after a space) belongs to no
other entity, among the 2,000 B entities and among each seed's fit-train classes. The first-token ceiling: the most
frequent fit-train entity with the row's true first token (ties: the smallest name); again with A2's native argmax
first token (run 2's cached greedy first token; eos counts as a token). Run 2's probe is re-scored from its cached
fit on the same rows, against the ceiling.

**D2. Native logits.** Features: log-softmax of `state @ E[allowed]^T` over the step vocabulary (entity-name tokens +
eos), frozen. (1) Zero-parameter: the native argmax token, then the D1 frequency guess. (2) The linear readout on
these features (lam by fit-val identity accuracy), with its shuffled control. Positive control: the linear readout of
the first token on the same features (fit-train first tokens as classes); expected near A2's 0.98.

**D3. Suffix given the true first token t (the key test).** Population: rows whose bridge is a fit-train class and
shares t with >= 1 other fit-train class. Targets, each read with its logits restricted to the values seen after t
on fit-train rows: (a) the entity within G(t); (b) the second name token (a one-token name's target is "end");
(c) the length. Baselines: the most frequent fit-train value after t (and 1/|G(t)| for (a)). Readouts per seed:
the linear readout on the state, the MLP on the state (early stop on the restricted fit-val accuracy), the linear
readout on D2's native features; each selected by restricted fit-val accuracy over the population's fit-val rows.
Reported: the excess over the baseline and over the shuffled control, with intervals.

**D4. Identity after each decode step (GPU collection, then CPU).** Teacher-forced on the true name (decision 2): the
final-norm state after s = 0, 1, 2, 3 name tokens, and the residual entering layers 7, 14, 21 at step 0. Step 0 must
match run 2's cache on every row: cosine >= 0.999 and relative L2 error <= 0.02 (else exit 7, no analysis). Per step
s, on the rows whose name is not yet complete (s < L): the linear readout (run 2's protocol, refitted on the step-s
fit-train states) against the most frequent fit-train entity whose name starts with the s fed tokens. Its shuffled
control deranges inside groups of the fed prefix plus the next token (keeping the next-token signal). Recorded too:
A2's teacher-forced next-token agreement per step and its greedy-name agreement (run 2's cached names).

**D5. Frequent entities.** Classes restricted to entities with >= m fit-train rows, m in {5, 10, 15}; fit-val and
report rows of those entities; the majority-in-subset baseline and the class count. Learning curve on m = 10: 2, 4, 6
fit-train rows per class (per class sorted, shuffled by "<seed>:e2-diag-curve:<k>", first k) and all rows.

**D6. MLP probe.** Identity (all fit-train classes; early stop on unrestricted fit-val accuracy) against the linear
readout refitted with run 2's protocol and against the D1 ceiling; also inside D3 and on D5's m = 10 subset.

**D7. Lower lambda.** lam in {0 (unregularised), 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1}, L-BFGS at most
2,000 iterations, otherwise run 2's protocol. Iterations and convergence (fewer than 2,000) per lam are recorded. The
shuffled control is fitted at the chosen lam only. If fit-val picks 0 or 1e-8 the edge is reported, not extended.

**Mid layers (decision 1, outside E2's spec state).** D3 (linear and MLP) and D5 (linear) on the step-0 residual
entering layers 7, 14 and 21, as above.

**Wording.** The plan's table ("What each outcome means"), with its thresholds: "within +-0.02" of the conditional
baseline and of the shuffled control (points, every seed) for "absent"; the MLP above the best linear readout by >= 0.05
with its interval off zero for "present but not linearly readable"; a D4 probe above the prefix baseline at step 0
(interval off zero, every seed) for "represents the entity before emitting it". Any mixed pattern is reported as it
is.

**Departures from the plan's text (engineering, no scientific rule).** The output file is `diagnostics.json` (the
plan's step 3 says `diag.json`). The D4 analysis runs outside the queue as CPU work after the collection job.

### E2 diagnostics: run log

All numbers are descriptive, given as the mean [range] over fit seeds 0 1 2, on `joint_val_key` rows whose label is
a class. Output: `experiments/tier2/entity_vector/diagnostics.json`. Run 2's files had the same sha256 before and
after every run.

**Runs (dl385 CPU, 4 threads, nice 15).**
- `tier2_e2_diag.py cpu`, 11:58-15:56: D1, D2 (78 min), D3, D5, D6. It was stopped at D7's start so that D4 could
  run first (coordinator), then restarted as `cpu --diag d7` at 17:23.
- GPU job `20261202130031-4e8b` (`e2_steps.sh`). The step-0 check passed:
  - joint_train: 12,792 rows, cosine >= 0.99995, relative error <= 0.016 (the tolerance is 0.02);
  - joint_val_key: 908 rows, cosine >= 0.99997.
- `steps --parts d4`, 15:57-17:23 (86 min). `posthoc`, 17:23.
- **CPU overrun.** The plan budgeted 3-5 h. D1-D6 took 4.0 h and D4 1.4 h. D7 (up to about 6 h) and the
  mid-layer D3 / D5 (about 4-5 h) are still to run, so the total is about 15 h. The cause is 1,400-class L-BFGS fits
  on 4 threads.

**D1. First token alone.**
- 11.2 % of rows have a first token that no other B entity has. Among fit-train classes it is 13.5 % [13.2, 14.1].
- The first-token ceiling is 0.264 [0.254, 0.273] with the true first token, and 0.259 [0.248, 0.267] with A2's
  argmax first token.
- Run 2's probe, re-scored on the same rows: 0.049 [0.045, 0.053]. This reproduces `probe.json`. It is
  -0.22 below the ceiling (every interval off zero).

**D2. Native logits as features.**
- Zero-parameter readout: 0.259, which is the ceiling.
- Linear readout: 0.079 [0.073, 0.082] (train 1.000), against 0.053 for its shuffled control. That is +0.020 to
  +0.029 over the control; 2 of 3 intervals are off zero.
- **Positive control fails:** the first token is read at 0.600 [0.594, 0.609] (train 1.000), against A2's head at
  0.98. By the plan's rule, the probe protocol is the bottleneck, not the state. With about 7 rows per class the
  readout memorises the training rows.

**D3. Suffix given the true first token.** 598-602 rows per seed (87-88 % of scored rows). Readout minus baseline,
with intervals:

| target | baseline (t) | state logistic | state MLP | native logistic | shuffled controls |
|---|---|---|---|---|---|
| (a) entity in G(t) | 0.159 [0.144, 0.167]; 1/\|G\| 0.139 | 0.298, **+0.139** [+0.125, +0.146], all CIs off 0 | 0.346, **+0.187** [+0.163, +0.212], all off 0 | 0.266, +0.107, all off 0 | 0.146-0.151 |
| (b) second token | 0.230 [0.217, 0.246] | 0.256, +0.026, CIs include 0 | 0.269, +0.039, 2 of 3 off 0 | 0.235, +0.005 | 0.168-0.178 |
| (c) length | 0.563 [0.559, 0.571] | 0.480, -0.084 | 0.479, -0.084 | 0.506, -0.057 | 0.458-0.476 |

Every (a) and (b) readout is above its shuffled control, with intervals off zero. The (c) readouts are below the
baseline: train accuracy 0.70-1.00 against report accuracy 0.48-0.51.

**D3, post hoc (requested 2026-12-02 after the table above was seen; descriptive; the registered result above is
unchanged).**
- *Why.* The state also encodes the prompt's relation ("P's employer" against "P's home city"), and the relation
  fixes the bridge's kind. A first-token-only baseline ignores this.
- *What.* The same frequency baseline keyed on (t, the A-hop relation), and on (t, both relations). An unseen key
  falls back to t; that is 5-6 % and 10-11 % of rows.
- *Limits.* Point differences only: the per-row predictions were not stored, so there are no intervals.

| (a) entity in G(t), per seed 0 / 1 / 2 | baseline | state logistic | state MLP | native logistic |
|---|---|---|---|---|
| over t (registered) | 0.166 / 0.144 / 0.167 | +0.146 / +0.146 / +0.125 | +0.163 / +0.212 / +0.187 | +0.105 / +0.104 / +0.112 |
| over (t, A-hop relation) | 0.296 / 0.284 / 0.297 | +0.017 / +0.005 / -0.005 | +0.033 / +0.072 / +0.057 | -0.025 / -0.037 / -0.018 |
| over (t, both relations) | 0.291 / 0.269 / 0.292 | +0.022 / +0.020 / +0.000 | +0.038 / +0.087 / +0.062 | -0.020 / -0.022 / -0.013 |

Over (t, A-hop relation), the second-token readouts are -0.03 to -0.12 and the length readouts -0.15 to -0.20.

**D4. Identity after each teacher-forced step.** Rows whose name is not yet complete (s < L).

| step | n | probe (train 1.000) | prefix baseline | shuffled (prefix + next token) | probe - baseline | probe - shuffled |
|---|---|---|---|---|---|---|
| 0 | 684-688 | 0.051 [0.047, 0.054] | 0.000 | 0.036 | +0.051, all off 0 | +0.003 / +0.023 / +0.020; CIs [-0.018, 0.026] / [0.000, 0.046] / [0.001, 0.040] |
| 1 | 656-660 | 0.567 [0.558, 0.579] | 0.241 | 0.513 | +0.326, all off 0 | +0.046 / +0.055 / +0.062, all off 0 |
| 2 | 522-530 | 0.954 [0.950, 0.959] | 0.877 | 0.954 | +0.077, all off 0 | +0.002 / 0 / 0 |
| 3 | 302-306 | 0.996 | 0.996 | 0.996 | 0 | 0 |

- A2's teacher-forced next-token agreement is 0.976 at step 0, 0.99 at step 1, and 1.00 after that. Its greedy name
  is exactly right on 0.972 of rows (all 908 rows). (Corrected 2026-12-04 (crosswalk, chunk G): first printed 0.975 and 0.973; step 0 is 668/684, 669/686, 671/688 per seed, mean 0.97571; the greedy name is 883/908 = 0.97247, stored 0.9725.)
- *Post hoc, same caveat as D3.* Keyed on (fed prefix, A-hop relation), the baselines are 0.000-0.003 at step 0,
  0.36-0.38 at step 1 and 0.90-0.92 at step 2. The probe's excess over them is +0.044 to +0.052, +0.19 to +0.21
  and +0.03 to +0.05.

**D5. Frequent entities.**
- The majority-in-subset baseline is 0.000 for every m.
- Accuracy against the shuffled control:
  - m = 5: 1,038 classes [1,017, 1,055], 0.066 [0.061, 0.069] against 0.059;
  - m = 10: 332 classes, 0.192 [0.167, 0.224] against 0.142 (only seed 1's interval is off zero);
  - m = 15: 152 classes, 0.316 [0.295, 0.338] against 0.270 (every interval includes 0).
- Train accuracy is 1.000 throughout.
- Learning curve on m = 10: 0.126 at 2 rows per class, 0.155 at 4, 0.177 at 6, and 0.192 with all rows. It is still
  rising.
- MLP on m = 10: 0.160 [0.151, 0.173], -0.011 / -0.072 / -0.012 against the linear readout.

**D6. MLP identity probe.**
- 0.033 [0.029, 0.037] (train 0.9996), below the linear readout refitted with run 2's protocol: 0.051 (seed range 0.047-0.052; Corrected 2026-12-04 (crosswalk follow-up, chunk G): first printed 0.051 (seed range 0.047-0.052; corrected 2026-12-04 as above); per seed 32/684, 36/686, 36/688, mean 0.050529, max 0.05248, rounded once)
  (difference -0.010 to -0.023).
- 0.22-0.24 below the D1 ceiling.
- Its shuffled control is 0.025.
- The refitted linear readout matches run 2's probe to within +0.003.

**Reading so far (descriptive; D7 and the mid layers pending).**
- The identity readouts are limited by the protocol:
  - every 1,400-class readout fits its training rows perfectly and falls below the trivial first-token ceiling;
  - the first-token positive control fails (0.60 against 0.98);
  - the D5 curve is still rising.
  This matches the plan's "not recoverable by these readouts at this sample size" more than "absent". It does not
  show that entity-specific information is absent: the tested readouts did not show it.
- D3(a) as registered clears its baseline and its shuffled control on every seed.
- *Post hoc, exploratory (point estimates, no intervals; no inferential claim).* Over the (t, A-hop relation)
  baseline, the linear readouts' excess is about +0.005, and it is below zero on native logits. The MLP's is +0.03 to
  +0.07. This is compatible with the relation explaining most of the linear excess. It is not tested here; the
  protocol fix tests it with intervals.
- D4 at step 0 clears the plan's prefix baseline, but that baseline is the global majority entity (0.000). The probe
  is 0.21 below the next-token ceiling, and its excess over the shuffled control is +0.003 to +0.023. So that cell of
  the wording table is not read as "the writer represents the entity before emitting it". At step 1 the probe is
  +0.05 over its shuffled control on every seed.
- Decision 3 (reopening the vec arms) is the owner's. Nothing here acts on it.

**Owner decision 3, updated (2026-12-02, after the interim report above).** Fix the probe protocol first, then decide
on reopening E2's vec arms. Follow-up plan: `specs/plan/completed/plan-adw-e2-protocol-fix.md` (draft). It specifies:
- a readout that must pass the first-token control (>= 0.95 on fit-val) before any identity number is read;
- stored per-row predictions, so the (t, relation) comparisons get intervals;
- a reopen bar fixed in advance: the relation-controlled excess's interval above +0.05 on every seed.
It runs after D7 and the mid layers.

**D7. Extended lambda grid.** `cpu --diag d7`, 17:23-17:44 (21 min).
- Fit-val picks **lam = 1e-5 on all three seeds**. That is inside the extended grid (0, 1e-8 ... 1e-1); the
  unregularised fit and 1e-8 are not chosen. Run 2's "lowest lambda" caveat is resolved: lower regularisation does
  not help.
- Report accuracy: 0.050 [0.047, 0.053], train 1.000. Against run 2's probe: +0.0015 (it is the same fit). The probe
  is -0.20 to -0.22 below the D1 ceiling.
- The shuffled control at the chosen lam is 0.004 / 0.020 / 0.023. The readout is above it: +0.042 [0.022, 0.067],
  +0.032 [0.010, 0.054], +0.029 [0.010, 0.049].
- **The iteration cap never binds.** L-BFGS stops after 13-19 iterations at lam <= 1e-6, and after 31-76 at higher
  lam. It stops on run 2's tolerances (gradient 1e-6, change 1e-9), with train accuracy already 1.000. The JSON's
  `converged` flag means "stopped before the 2,000 cap", not that the optimum was reached. More iterations cannot
  change a readout that already fits its training rows exactly; the protocol-fix plan addresses this.

**Mid layers (owner decision 1; outside E2's spec state).** `steps --parts mid`, 17:45-02:51 (546 min). The input
is the residual entering layers 7, 14 and 21 at step 0.

D3, readout minus its baseline (t only, as registered); the mean is followed by the seed range:

| layer | (a) entity in G(t): logistic / MLP | (b) second token: logistic / MLP | (c) length: logistic / MLP |
|---|---|---|---|
| 7 | 0.312 / 0.316: +0.153 / +0.157, all CIs off 0 | -0.025 / -0.018 | -0.026 / -0.031 |
| 14 | 0.317 / 0.321: +0.158 / +0.162, all off 0 | -0.003 / -0.009 | -0.069 / -0.067 |
| 21 | 0.351 / 0.353: +0.192 / +0.194, all off 0 | +0.040 / +0.046 | -0.099 / -0.092 |
| final (D3 above) | 0.298 / 0.346: +0.139 / +0.187 | +0.026 / +0.039 | -0.084 / -0.084 |

Every (a) cell is also +0.17 to +0.21 above its shuffled control.

D5, identity over the frequent-entity classes, accuracy at m = 5 / 10 / 15:
- layer 7: 0.003 / 0.016 / 0.051;
- layer 14: 0.003 / 0.006 / 0.023;
- layer 21: 0.014 / 0.041 / 0.067.

Each is within about 0.03 of its shuffled control, with no interval clearly off zero; the curves are flat.

*Reading (descriptive).* The tested readouts on layer 7 barely read the entity (D5 about 0.003-0.05). Yet within
the first-token group they score 0.31, as well as the final layer does. So D3(a)'s excess over the t-only baseline
can arise from early-layer prompt information. This is compatible with the post hoc relation reading above. It does
not show that entity-specific information is absent from any layer: these readouts did not show it.

*Exploratory (owner, 2026-12-03): relation-aware point estimates, no intervals, no inferential claim.* The (t, A-hop
relation) baseline on the same rows is 0.296 / 0.284 / 0.297. The logistic's excess over it is about +0.019 at layer
7, +0.025 at layer 14 and +0.059 at layer 21.

*Arithmetic correction (2026-12-03).* This paragraph first gave +0.016 / +0.021 / +0.055. Those figures subtracted
seed 0's baseline (0.296) from the three-seed mean accuracies (0.312 / 0.317 / 0.351). The corrected figures are the
mean over fit seeds 0 / 1 / 2 of each seed's logistic accuracy minus that seed's own baseline, on the same 602 / 598
/ 600 rows (`diagnostics.json` `mid.mid{7,14,21}_d3.per_seed.*.entity.mid*-logistic.acc`;
`posthoc_relation_baselines.per_seed.*.entity.baseline_t_arel`). Per seed: layer 7 +0.025 / +0.003 / +0.030, layer 14
+0.025 / +0.020 / +0.030, layer 21 +0.047 / +0.065 / +0.065. They remain exploratory point estimates without
intervals, and no reading changes.

**CPU total.** About 15 h of dl385 CPU at 4 threads, against the plan's 3-5 h:
- D1-D6: 4.0 h;
- D4: 1.4 h;
- D7: 0.35 h;
- mid layers: 9.1 h.
Run 2's files had the same sha256 before and after every run.

## E2 protocol fix: pre-registration (2026-12-03, before any result of this plan exists)

Plan: `specs/plan/completed/plan-adw-e2-protocol-fix.md` (approved 2026-12-02; owner decisions 2026-12-02 and 2026-12-03).
**Descriptive.** Its reading goes to the owner; nothing reopens E2's vec arms by itself.

**What is frozen at this commit.**
- *Code (commit 1ffe029):* `callosum/eval/e2_diag.py` ("protocol fix" section), `scripts/analysis/tier2_e2_protocol.py` and
  `tests/test_e2_diag.py`.
- *Evaluation rules:* everything below.
- No result of this plan exists yet. The only run allowed before this commit was the timing dry run (`dryrun`),
  which computes no accuracy.

**Inputs.** As the diagnostics, read only, with sha256 checked before and after (a change exits 8):
- run 2's states, fits and splits (`person_split` seeds 0 1 2);
- the D4 step states;
- A2's tied head;
- `data/tier2`.
`joint_val_key` is the reporting set, and every choice uses fit-train and fit-val only.

**Step 1: a control-passing readout** (`select`; it writes `experiments/tier2/entity_vector/protocol_select.json`,
committed before `report` runs, which refuses to start otherwise).

Candidates, all on the final-norm state at step 0. The grids are fixed:

| id | readout | grid |
|---|---|---|
| R4 | run 2's flat logistic (standardised, zero init, L2 toward 0) | lam in {0.1, 1, 10, 100} |
| R1 | flat logistic on the raw state; each class's weights start at, and are penalised toward, A2's head row of its first token (lam \|\|W - W0\|\|^2) | lam in {1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100} |
| R2 | first stage A2's argmax first token; second stage a group-restricted ("conditional") logistic, trained with each row's cross-entropy over the classes of its true first-token group | lam in {1e-4, 1e-3, 1e-2, 0.1, 1, 10} |
| R2-MLP | the same two stages, the D6 MLP trained with the group-restricted cross-entropy, early stop on fit-val accuracy under the first stage | weight decay in {0, 1e-4, 1e-2} |
| R3 | R2 with entities that have < k fit-train rows pooled into one "other" class per group | k in {3, 5, 8} x R2's lam grid |

- *Optimiser:* full-batch L-BFGS with run 2's settings (strong Wolfe, at most 500 iterations, tolerances 1e-6 / 1e-9,
  history 20); the MLP as in the diagnostics (D6 settings).
- *First-token control:* the first token the readout implies (R4 / R1: its predicted entity's first token;
  R2 / R2-MLP / R3: the first stage). It is measured on the fit-val rows whose entity is a fit-train class.
- A setting is **eligible** when its control is >= 0.95. A candidate is eligible when it has an eligible setting on
  every seed.
- A candidate's per-seed setting is its eligible setting with the best fit-val identity accuracy, the first in grid
  order on ties. Its score is the mean of those accuracies over the three seeds.
- **Primary readout:** the eligible candidate with the best score (rounded to 4 decimals). Ties go to the simplest,
  in the order **R4 < R1 < R2 < R2-MLP < R3**, decided on fit-val only. No candidate eligible: the reading is
  "not recoverable by a control-passing readout at this sample size", and no identity number is read.
- *R3:* a prediction of "other" counts as incorrect for exact entity identification, and its rows stay in the
  population. Reported per seed: the share of rows R3 predicts "other", and the share whose true entity is pooled,
  on fit-val (in `select`) and on `joint_val_key` (in `report`).

**Step 2: the relation-controlled comparison** (`report`; per-row predictions are stored under
`$CALLOSUM_SCRATCH/tier2/entity_vector_diag/preds/protocol-*.jsonl`).
- *Identity:* each eligible candidate's identity accuracy and control on `joint_val_key`, at its selected setting.
- *D3(a) population:* the entity within its **true** first-token group, on rows whose entity is a fit-train class
  and whose group holds >= 2 fit-train classes (as the diagnostics). The readouts compared are:
  - the primary readout, at its selected setting;
  - run 2's three registered D3 readouts (state logistic, state MLP, native-logit logistic), refitted with D3's
    protocol and restricted fit-val selection, as registered.
- *Baselines:* the most frequent fit-train entity keyed on (t, A-hop relation) (**primary**), on t (as registered),
  and on (t, both relations) (sensitivity). An unseen key falls back to t.
- *Shuffled controls:* the readout refitted on fit-train states deranged inside (t, A-hop relation) groups
  (**primary**; seed tag "proto:t_arel:s0") and inside t groups ("proto:t:s0"). The primary readout's shuffles use
  its selected setting; run 2's readouts re-select, as registered.
- *Differences:* paired, person-clustered bootstrap (`callosum.eval.bootstrap.diff_ci`), 1,000 draws, 95 %, draw seed
  0, per fit seed.
- *D4, primary readout:* step 0 is the D3(a) block above (the same state). At step 1 (the state after one fed name
  token; rows with L >= 2), groups are the fed token plus the next token, and the baselines and shuffles are keyed on
  that group and the A-hop relation, as at step 0. The setting is re-selected on that step's fit-val rows (within the
  group), and the shuffles use the re-selected setting.

**Step 3: the reading, and what "substantial and robust" means (fixed now; owner, 2026-12-03).**

A **substantial, robust entity-specific signal** means all of:
1. the primary readout passed the first-token control (Step 1);
2. on **every** seed, the 95 % interval's lower end of its D3(a) excess is **> +0.05** both over the (t, A-hop
   relation) baseline and over the (t, A-hop relation)-shuffled control;
3. on every seed, its point excess over the (t, both relations) baseline is also >= +0.05 (robust to the second
   relation).

| pattern | reading for the owner |
|---|---|
| no candidate passes the control | "not recoverable by a control-passing readout at this sample size": **recommend closing E2** |
| criteria 1-3 hold | "a substantial, robust entity-specific signal beyond the next token and the prompt's relation": recommend reopening E2's vec arms under a new pre-registration with this readout |
| 1 holds, both upper interval ends of criterion 2's comparisons < +0.02 on every seed | "the tested readouts show no entity information beyond the next token and the relation, to this resolution" (not "absent"): **recommend closing E2** |
| anything else | "inconclusive". The criteria for a substantial, robust signal are not met: **recommend closing E2**, with the pattern reported as it is |

Owner decision 5 (2026-12-03): E2 is recommended closed unless such a signal survives. A recommendation is not a
decision.

**Budget and profiling.**
- dl385 CPU, `CUDA_VISIBLE_DEVICES=""`, 4 threads, nice 15. No GPU.
- Every stage logs its wall time, process CPU time and thread count.
- The timed dry run projects the total. If the projection exceeds about 15 CPU-h, the run is not launched and the
  owner is told. Hard stop: 16 h.
- Draws, seeds, grids and populations are not changed to save time.
- *Dry run (2026-12-03 03:06, seed 0, full data, 20 L-BFGS iterations / 5 MLP epochs per readout, timings only):*
  - seconds per iteration: R4 0.74, R1 0.64, R2 0.62, R3 0.44, the native readout 0.80; per MLP epoch 0.78;
  - CPU / wall 3.1-3.8 on 4 threads (no bottleneck found);
  - projected wall time: about 1.7 h typical (150 iterations per new fit), 4.0 h in the worst case (every fit at
    the 500 cap). The worst case is about 13 CPU-core-hours, under the 15 h stop.

**After the run.** All E2 findings go into one consolidated section of this README: run 1, run 2, D1-D7, the mid
layers and this protocol fix.

### E2 protocol fix: run log

**Select (fit-train / fit-val only), 2026-12-03 03:08-04:20 (72 min wall at 4 threads, CPU / wall about 3.2; run 2's
files unchanged).** Output: `experiments/tier2/entity_vector/protocol_select.json`, committed.
- **No candidate is eligible.** Every candidate fails the >= 0.95 first-token control on seed 1.
- **Why.**
  - R2, R2-MLP and R3 take their first token from A2's own head. On seed 1's 1,365 scored fit-val rows, that head is
    right on 1,296: 0.9495, one row short of 0.95. On seeds 0 and 2 it is 0.9713 and 0.9555.
  - R1 reaches 0.940-0.945 on seed 1 at every lam (Corrected 2026-12-04 (crosswalk, chunk G): first printed 0.943-0.945; the lam 1e2 value is 0.9399, `protocol_select.json`) (0.963-0.973 on seed 0, 0.949-0.957 on seed 2).
  - R4 never passes: 0.00-0.08 on every seed.
- **Registered reading:** "not recoverable by a control-passing readout at this sample size; recommend closing E2"
  (`protocol.json`). As the plan prescribes, the run stopped there: `report` computed no `joint_val_key` number.
- **A flaw in the gate, raised and not acted on.** The 0.95 bar was set against A2's 0.98 on `joint_val_key`, but A2's
  own head reads 0.9495-0.9713 on these fit-val rows. A readout whose first stage *is* A2's head could therefore fail
  the gate on one seed by one row. Whether to amend the gate is the owner's decision.
- *Fit-val identity, descriptive only (no `joint_val_key` number, no control-passing readout):*
  - R1, R2 and R2-MLP read the entity on fit-val at 0.36-0.47 (best per seed: R2-MLP 0.409 / 0.470 / 0.420); (Corrected 2026-12-04 (crosswalk, chunk G): first printed 0.36-0.45 and 0.447 for seed 1, which is the 1e-4 setting; seed 1's best is weight decay 0 at 0.4703, in `protocol_select.json`);
  - R4 reads 0.00-0.015, and run 2's protocol on fit-val 0.039-0.075;
  - none of these numbers is relation-controlled.
- *R3 "other" rates on fit-val* (share predicted "other" / share whose entity is pooled):
  - k = 3: 0 / 0 (no entity is pooled at k = 3);
  - k = 5: 0.27-0.32 / 0.19-0.28;
  - k = 8: 0.66-0.70 / 0.56-0.59.
- *Engineering, after the freeze:* `report` first started refitting run 2's readouts although no candidate was
  eligible. It was stopped before any output was written, and it now applies the plan's stop rule.

### E2 protocol fix, amendment 1: the first-token gate (owner, 2026-12-03; FREEZE before `report`)

The original verdict stays on record above and in `protocol_select.json` (unchanged): no candidate passed the
>= 0.95 gate, so the registered reading recommended closing E2.

**Disclosure.** This amendment was decided after the fit-val selection numbers had been seen: identity 0.36-0.47 for
R1, R2 and R2-MLP, including 0.357 and 0.360 for R2 and R3 on single seeds. No `joint_val_key` (held-out) result of
the protocol fix had been computed or seen. *Corrected 2026-12-04 (crosswalk, chunk G): this disclosure first said 0.36-0.45. `protocol_select.json` (written 04:20 UTC, before this amendment at 04:31) already held R2-MLP seed 1 at weight decay 0 = 0.4703, and the amended gate then selected that setting (fit-val 0.409 / 0.470 / 0.420, mean 0.433). What had been seen was 0.36-0.47.*

**The amended gate.**
- Each readout's fit-val first-token control must be **at least A2's own head's first-token accuracy on the same
  fit-val rows minus 0.01**, separately on every seed.
- A2's head on those rows reads 0.9713 / 0.9495 / 0.9555, so the gates are 0.9613 / 0.9395 / 0.9455.
- Nothing else about the gate changes.
- The amended selection is computed from `protocol_select.json`'s per-setting fit-val numbers, with no refit
  (`tier2_e2_protocol.py select-amended`), and written to a separate file,
  `experiments/tier2/entity_vector/protocol_select_amended.json`.

**The selection that follows** (fit-val only; ties go to the simplest, R4 < R1 < R2 < R2-MLP < R3, as fixed before
execution):

| candidate | eligible | per-seed setting | fit-val identity (seeds 0 / 1 / 2), mean |
|---|---|---|---|
| R4 | no (control 0.00-0.08) | - | - |
| R1 | yes | lam 1e-4 | 0.368 / 0.440 / 0.389, 0.399 |
| R2 | yes | lam 1e-4 | 0.357 / 0.396 / 0.360, 0.371 |
| **R2-MLP (primary)** | yes | weight decay 1e-4 / 0 / 1e-4 | 0.409 / 0.470 / 0.420, **0.433** |
| R3 | yes | k = 3, lam 1e-4 (nothing is pooled at k = 3, so it equals R2) | 0.357 / 0.396 / 0.360, 0.371 |

**Frozen at this commit, unchanged from the pre-registration above:**
- the relation-aware baselines and shuffles;
- the D3(a) population;
- the paired, person-clustered bootstrap (1,000 draws, 95 %, draw seed 0);
- D4 at step 1;
- the reading table and the "substantial and robust" criteria (owner, 2026-12-03). E2 is recommended closed unless
  those criteria are met, and an inconclusive result also closes it.

**No further threshold amendments** after any held-out result is inspected (owner, 2026-12-03).

`report` command:

    tier2_e2_protocol.py report --select-json experiments/tier2/entity_vector/protocol_select_amended.json

Extra budget: 1-2 CPU-h (approved), with per-stage wall time, CPU time and thread logging as before.

### E2 protocol fix: report (2026-12-03, amended gate, frozen at 873d046)

`report --select-json .../protocol_select_amended.json`, 04:31-07:34 (183 min wall at 4 threads, CPU / wall about
3.2; run 2's files unchanged). Output: `experiments/tier2/entity_vector/protocol.json`, with per-row predictions
under `$CALLOSUM_SCRATCH/tier2/entity_vector_diag/preds/`.

**Registered reading:** "inconclusive: the substantial, robust criteria are not met; recommend closing E2". The
numbers are in the consolidated section below.

## E2: consolidated findings and closure (2026-12-03)

**Status: CLOSED** (owner, 2026-12-03). This section gathers run 1, run 2, the diagnostics D1-D7, the mid layers and
the protocol fix (with its original failed gate and its amendment). Every number is on `joint_val_key` (held-out
people, entities seen in fit-train) unless marked fit-val. Numbers are per seed 0 / 1 / 2, or the mean [seed range].

Two properties of each comparison are kept apart:
- **Statistical:** whether the 95 % paired, person-clustered interval excludes zero.
- **Practical:** whether the interval's lower end clears the pre-registered +0.05 bar.

Relation-aware point estimates without intervals are exploratory. Where the tested readouts did not show
information, this section says so; it does not claim the information is absent.

### 1. Native next-token accessibility

- A2's own head reads the bridge name's first token from the one-pass state at 0.981 (all 908 rows). On the fit-val
  rows it reads 0.971 / 0.949 / 0.956 (Corrected 2026-12-04 (crosswalk, chunk G): seed 1 is 1,296/1,365 = 0.94945, first printed 0.950).
- Teacher-forced next-token agreement:
  - 0.976 at step 0 (Corrected 2026-12-04 (crosswalk, chunk G): mean of 668/684, 669/686, 671/688 = 0.97571, first printed 0.975);
  - 0.99 after one fed token;
  - 1.00 after that.
- A2's greedy name is exactly right on 0.972 of rows (all 908 rows) (Corrected 2026-12-04 (crosswalk, chunk G): 883/908 = 0.97247, first printed 0.973).
- First-token ceiling (D1), the most frequent fit-train entity with the row's first token: 0.264 [0.254, 0.273]. With
  A2's argmax first token it is 0.259.
- 11.2 % of rows have a first token no other B entity shares.

### 2. Readout sensitivity and sample limitations

- **Run 1** (ridge to slot embeddings, decoded at a predicted length): 0.010 / 0.013 / 0.014. **Run 2** (logistic,
  1,394 classes, about 7 fit rows per class): 0.045 / 0.052 / 0.049. Both fail the 0.90 precondition, so E2's vec
  arms never ran.
- **D7:** fit-val picks lam 1e-5, which is inside the extended grid. Train accuracy is 1.000, and L-BFGS stops after
  13-76 iterations on its tolerances. Lower regularisation does not help.
- **D2 positive control fails:** a linear first-token readout trained on native logits reads 0.600 [0.594, 0.609],
  against the head's 0.98, with train accuracy 1.000.
- **D5:** accuracy rises with rows per class, 0.126 / 0.155 / 0.177 / 0.192 at 2 / 4 / 6 / all rows (m = 10 classes),
  and is still rising.
- **D6:** an unconstrained MLP reads 0.033, below the linear 0.051 (Corrected 2026-12-04 (crosswalk, chunk G): 32/684, 36/686, 36/688, mean 0.050529, first printed 0.050).
- **Protocol fix, original gate (preserved).** No candidate reached the absolute >= 0.95 first-token control on every
  seed. A2's own head reads 1,296 of seed 1's 1,365 fit-val rows (0.9495), and R2, R2-MLP and R3 use that head as
  their first stage. The registered verdict was "not recoverable by a control-passing readout; recommend closing E2"
  (`protocol_select.json`).
- **Amendment 1** (owner): the gate becomes A2's own fit-val head accuracy minus 0.01, per seed. It was decided after
  fit-val identity numbers had been seen and before any held-out number.
  - Eligible: R1, R2, R2-MLP and R3 (R3 at k = 3 equals R2). Not eligible: R4 (control 0.00-0.08).
  - Primary: R2-MLP (fit-val 0.433).
- **Held-out identity of the eligible readouts.** These are not relation-controlled and are far above run 2's probe.

  | readout | identity | first-token control |
  |---|---|---|
  | R1 | 0.406 / 0.388 / 0.387 | 0.953-0.958 |
  | R2 (= R3) | 0.398 / 0.380 / 0.375 | 0.977-0.980 |
  | R2-MLP | 0.430 / 0.415 / 0.429 | 0.977-0.980 |

  R3 predicted "other" on 0 % of rows, and 0 % of rows belong to "other".

  *Corrected 2026-12-04 (crosswalk, chunk B, D, G): three identities were rounded twice from 4-dp values and are now rounded once from counts (`protocol.json`): R1 seed 0 278/684 = 0.406 (was 0.407), R2 seed 1 261/686 = 0.380 (was 0.381), R2-MLP seed 1 285/686 = 0.41545 = 0.415 (was 0.416).*

- *Reading.* Run 1 and run 2's probes were limited by their protocol and by the sample: at about 7 rows per class,
  unconstrained 1,400-class readouts memorise. Readouts anchored on A2's head read identity about 8x better.
- *Precision note (2026-12-03).* "About 7 rows per class", here and elsewhere in the E2 sections, is the mean number
  of fit-train rows per class rounded down. Counted from `joint_train` (12,792 rows; sha256 as in
  `data/tier2/manifest.json`) with `person_split` at seeds 0 / 1 / 2: 10,830 / 10,851 / 10,902 fit-train rows over
  1,394 / 1,400 / 1,391 classes, which is 7.77 / 7.75 / 7.84, about 7.8 (the median class has 6). No reading
  changes.

### 3. Prompt-relation confounding

- **D3(a) as registered** (the entity within its true first-token group, over the t-only baseline 0.159): logistic
  +0.139, MLP +0.187, native +0.107. Every interval excludes zero and clears +0.05.
- **The prompt's relation** fixes the bridge's kind. A (t, A-hop relation) frequency baseline reaches 0.284-0.297 on
  the same rows. The protocol fix refitted run 2's readouts and gave them intervals:

  | run 2 readout | over (t, A-hop relation) baseline | over the relation shuffle | over t only |
  |---|---|---|---|
  | state logistic | +0.017 [-0.030, +0.062] / +0.005 [-0.038, +0.051] / -0.005 [-0.049, +0.040]; none excludes 0 | +0.013 / +0.023 / +0.007; none excludes 0 | +0.146 / +0.145 / +0.125; all exclude 0, all clear +0.05 |
  | state MLP | +0.033 [-0.019, +0.083] / +0.072 [+0.019, +0.126] / +0.057 [+0.010, +0.102]; seeds 1 and 2 exclude 0; none clears +0.05 | -0.013 / +0.042 [+0.000, +0.085] / +0.040; none excludes 0 | +0.163 / +0.212 / +0.187; all clear |
  | native logistic | -0.025 / -0.037 / -0.018; none excludes 0 | -0.008 / -0.002 / +0.027; none excludes 0 | +0.105 / +0.104 / +0.112; all clear |

  *Corrected 2026-12-04 (crosswalk, chunk G): the state-MLP ends were printed -0.018 and +0.018; they are -/+0.0185185 (= 1/54; bootstrap rerun from the per-row files, `diff_ci`, 1,000 draws, seed 0), so -0.019 and +0.019. No reading changes.*

- **Mid layers (outside E2's spec state).** Within its first-token group, layer 7 scores 0.312 (+0.153 over t), as
  well as the final layer does, while its D5 identity is only 0.003-0.051. So the t-only excess can come from
  early-layer prompt information. The exploratory relation-aware point excesses are +0.019 / +0.025 / +0.059 for
  layers 7 / 14 / 21, with no intervals. (Arithmetic correction, 2026-12-03: first given as +0.016 / +0.021 /
  +0.055, which subtracted seed 0's baseline from three-seed means; see the note in the diagnostics run log. No
  reading changes.)
- *Reading.* Most of the registered D3(a) excess for run 2's linear readouts is accounted for by the prompt's
  relation. Under that control, the linear readouts show no interval excluding zero.

### 4. Incremental information beyond the observable token and relation baselines

The primary readout (R2-MLP), D3(a), 598-602 rows per seed:

| seed | accuracy | over (t, A-hop relation) baseline | over the (t, A-hop relation) shuffle | over (t, both relations) |
|---|---|---|---|---|
| 0 | 0.365 | +0.070 [+0.026, +0.115] | +0.065 [+0.028, +0.106] | +0.075 [+0.033, +0.118] |
| 1 | 0.338 | +0.053 [+0.007, +0.103] | +0.033 [-0.010, +0.078] | +0.069 [+0.021, +0.118] |
| 2 | 0.345 | +0.048 [+0.003, +0.095] | +0.020 [-0.026, +0.064] | +0.053 [+0.012, +0.099] |

- **Point estimates** are positive on every seed against every control: +0.020 to +0.075.
- **Statistical:**
  - over the relation baseline, every seed's interval excludes zero;
  - over the relation shuffle, only seed 0's does;
  - over (t, both relations), every seed's does.
- **Practical:** no interval's lower end clears +0.05 on any seed or against any control. Point estimates reach +0.05
  on 2 / 3 seeds over the relation baseline, 1 / 3 over the shuffle and 3 / 3 over both relations.
- **Pre-registered criteria** ("substantial and robust", owner 2026-12-03): not met. The registered reading is
  "inconclusive", which recommends closing.
- *Reading.* A small but consistently positive increment over the token and relation baselines is present. It is
  statistically distinguishable from the relation baseline on every seed, but not from the relation shuffle on two of
  three. It is below the practical bar, so it is not established as a substantial, robust entity-specific signal.

### 5. Progressive entity recoverability during decoding (D4, teacher-forced true name)

- **Run 2's protocol** on the state after s fed name tokens (rows whose name is not complete):

  | s | probe | prefix baseline |
  |---|---|---|
  | 0 | 0.051 | 0.000 |
  | 1 | 0.567 | 0.241 |
  | 2 | 0.954 | 0.877 |
  | 3 | 0.996 | 0.996 |

  Over the shuffle inside (prefix + next token) groups:
  - step 0: +0.003 / +0.023 / +0.020;
  - step 1: +0.046 / +0.055 / +0.062, every interval excluding 0;
  - step 2: 0.
- **Protocol fix, primary readout at step 1** (within the fed token plus the next token; 146-152 rows per seed):
  - accuracy 0.684 / 0.699 / 0.687;
  - over the (prefix + next, A-hop relation) baseline: +0.053 [-0.075, +0.186] / -0.014 [-0.129, +0.100] / +0.047
    [-0.087, +0.178];
  - over its shuffle: -0.066 / 0.000 / -0.007;
  - none of these excludes zero. Over the t-only prefix baseline: +0.145 / +0.137 / +0.193, every interval excluding
    0.
- The plan's step-0 prefix baseline was the global majority entity (0.000), so "clears the prefix baseline at step 0"
  was trivially true. It is not read as "the writer represents the entity before emitting it".
- *Reading.* Identity becomes readable step by step as name tokens are fed. Beyond the fed tokens and the relation,
  the tested readouts did not show an excess at step 1, and the intervals there are wide (about 150 rows).

### 6. Failure to establish a practically sufficient single-pass entity readout

- The best control-passing readout identifies the entity on 0.42-0.43 of held-out rows. E2's precondition bar is
  0.90.
- Its increment beyond the first token and the prompt's relation is +0.02 to +0.07, and no interval clears +0.05.
- **Conclusion.** E2 did not establish a single-pass, entity-level readout that could stand in for sequential
  decoding of a multi-token name. This is a statement about the tested readouts at this sample size (about 7 rows per
  class). It is not a claim that complete entity information is absent from the initial state.
- E2 is **closed**. Its vec arms are not reopened.

**CPU.**
- Diagnostics: about 15 h wall at 4 threads, against 3-5 h planned. D1-D6 took 4.0 h, D4 1.4 h, D7 0.35 h and the
  mid layers 9.1 h.
- Protocol fix: about 4.3 h wall. That is select 72 min, the amended select 0.1 min, report 183 min and the dry runs
  1.5 min. The projection was 1.7 h typical and 4.0 h worst case; the plan's budget was 10-12 CPU-h plus 1-2 h
  approved for the amendment.
- At CPU / wall about 3.2, the protocol fix used about 14 core-hours.
- Total for the E2 follow-ups: about 19 h wall, about 60 core-hours.

**Any future investigation of compact latent communication is to be separately registered, and should prioritise
downstream functional usefulness over exact entity reconstruction.**
