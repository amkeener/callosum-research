# Methods appendix for the main paper (draft)

Draft, 2026-11-27. Companion to `writeup/04-main-paper.md`. Every fact is taken from
`writeup/03-methods-reference.md` ("methods ref") and, where marked, from the main-paper draft ("04"). Source
comments follow 04's convention (`t1` / `t2` / `t3` / `t4` = the tier READMEs; `c2c` = the C2C README; `gpu` = the
GPU-hours table; `plan` = the project plan). "derived" marks arithmetic done here on cited values. A detail the
methods reference does not hold is written "[not in methods reference: ...]" and is not filled in.

## Glossary (short, for Scope and framing)

| label | meaning |
|---|---|
| A, B (A2, B2, B3r) | Writer and reader specialists, full fine-tunes of Qwen3-0.6B. A2 and B2 are the tier 2 confirmation versions (A plus fresh people; B plus "unknown" answers). B3r is a better-trained B2. |
| C1, C1-CoT | Generalist one model size up (Qwen3-1.7B, rank-256 LoRA) trained on A + B + joint data. C1-CoT writes the intermediate entity before the answer. |
| C2 | The specialists with no channel: the floor on joint questions. |
| C3 | Frozen pair plus the channel. Tier 1: a trained narrow bridge. Tiers 2 and 4: a training-free handoff into the reader's input embeddings. |
| C3-argmax, C3-soft | The handoff written as the writer's top token's embedding (argmax), or as a mixture of the reader's token embeddings weighted by the writer's output distribution at temperature T (soft). |
| C6, C6-tau | Text channel: the writer's tokens pasted as text. C6-tau abstains when the writer's own log-probability of the handed-off name is low; nothing is fitted. |
| C7 | LoRA on the reader alone at the bridge's parameter count, same joint data: the capacity control. |
| shuffled writer | The writer sees a different item's input: the control run before any positive claim. |
| budget (i), (ii), S(N) | Matched compute in GPU-hours. (i) = the bridge's own training time; (ii) = bridge plus both specialists; S(N) = N specialists plus the router (tier 4). |
| AURC | Area under the risk-coverage curve when the system abstains in order of a confidence score; lower is better. |
| recall bar | A generalist holds the facts if its one-hop accuracy in every domain, on held-out phrasing and inline, is within 0.02 of the specialist's. |
| S, G, b, K | Specialist build cost, generalist cost to the recall bar, cost of one update, and break-even number of builds K = S / (G - b). |

<!-- methods ref sections 1, 2 (plan-level conditions), 4 (tier 2 and tier 4 metrics), 6 (matched compute, break-even) -->

## Appendix A. Methods

### A.1 Arm and metric glossary

| label | definition | first matters |
|---|---|---|
| C1 | Generalist of about the pair's size (one model size up), LoRA on all seven projections, trained on A + B + joint data | Scope; Section 5.1 |
| C1-CoT | C1 whose joint targets name the intermediate: "<rel 1>: <bridge>. <rel 2>: <answer>" | Section 5.1 |
| C2 | Specialists with no bridge; route to the better specialist | Scope |
| C3 | Frozen pair plus a narrow bridge. As realised: an aligned linear digit reader with a codebook write at tier 1; training-free at tiers 2 and 4 | Sections 2, 3 |
| C3-argmax | The writer's top token, written as that token's embedding in the reader's input | Section 3 |
| C3-soft | The writer's own head distribution at temperature T, written as a mixture of the reader's token embeddings; nothing trained | Section 3 |
| C4 | Wide bridge with full cross-attention (CALM-style). Never run as such; the width question was tested by a wide tier 1 arm and superseded at tier 2 | Section 3 |
| C5 | C3 with the write gate held at +1 (no inhibition) | Section 6 |
| C6 | Text channel: A generates, B reads text. Tier 1 variants paste the true value, A's recalled value, a scripted context, or A's free text | Scope; Section 2 |
| C6-step | A's greedy step tokens pasted as text (two digits at tier 1b, the name at tier 2) | Section 2 |
| C6-tau | C3-argmax's answers with abstention on the writer's log-probability of the handed-off name at T = 1; summed over handoffs at tier 4 | Section 4 |
| C7 | LoRA on the reader at the bridge's parameter count, same joint data | Section 2 |
| C8 | Tier 1: a Branch-Train-MiX merge of A and B. Tier 3: a LLaVA-style projector | Section 6 |
| shuffled writer | Tier 1 and 2: the bridge trained with A's and B's inputs deranged. Tier 4: the writer deranged at each handoff | Section 2 |
| oracle / router | Tier 4 routing by the true owning domain, or by a trained one-token classifier | Section 5.4 |
| A | Tier 1: key-value specialist trained with inline recall. Tier 2: specialist on corpus A | Section 2 |
| B | Tier 1: arithmetic specialist. Tier 2: specialist on corpus B | Scope |
| A2 | A plus the facts of 400 fresh people (confirmation writer) | Section 3 |
| B2 | B plus "unknown" for 300 unseen entities (confirmation reader) | Section 3 |
| B3r | B2 plus a round-trip corpus, retrained at a higher learning rate with early stopping; the tier 3 hub. Its predecessor B3 failed a recall check | Scope; Section 4 |
| tier 0 | The Cache-to-Cache harness and its capacity controls | Section 1 |
| tier 1 | Synthetic key arithmetic, one-digit values | Section 2 |
| tier 1b | The same task with two-digit values; writer steps | Section 2 |
| tier 2 | Two disjoint fictional knowledge bases, 2-hop questions across them | Section 3 |
| tier 3 | Vision encoder writing into a text hub; cut at its step-0 precondition | Section 6 |
| tier 4 | N = 2, 4, 8 domain specialists with a router, against a generalist | Section 4 |
| G0 | Harness gate: gate-at-zero identity, an fp16 run, a judge check. Passed on identity and fp16; the judge clause was never exercised | Section 1 |
| G1 | Tier 1 gate: C3 above C7 and above C1 at budget (i) on held-out keys | Section 5.1 |
| G2 | Tier 2 gate, restated as four criteria [not in methods reference: the text of the four G2 criteria] | Section 5.1 |
| G3 | Tier 3 gate; not taken, because the tier was cut [not in methods reference: the G3 criterion] | Section 6 |
| G4 | Tier 4 reading: five readings in order of support, signed by the owner | Section 5 |
| margin, margin AUC | Top-1 minus top-2 logit of the reader's first answer token; AUC of that margin for correct against wrong answers (0.5 = uninformative) | Section 4 |
| confabulation rate | Share of items answered wrongly with a margin at or above the median margin of the model's correct answers on its own task | Section 4 |
| selective accuracy | Accuracy over the items the system answers at a given coverage; risk = 1 - selective accuracy | Section 4 |
| AURC | Area under risk over coverage; lower is better | Section 4 |
| recall bar | Each domain's held-out-phrasing and inline one-hop accuracy within 0.02 of the specialist's | Section 5.2 |
| S, S(N) | Build cost of the modular system: specialists plus router(N), in GPU-hours | Section 5.2 |
| G | Generalist GPU-hours to the recall bar (not the matched budget) | Section 5.3 |
| b | Cost of one update: retraining the changed specialist and the router | Section 5.3 |
| K | Break-even number of builds, K = S / (G - b) | Section 5.3 |
| K' | K' = (S - G) / (G - b) [not in methods reference: the verbal reading of K' and where the paper uses it] | Section 5.3 |
| T | Softmax temperature applied to the writer's distribution before the soft write | Section 3 |
| T* | T chosen on a calibration criterion instead of accuracy (A.6). The label is introduced here; 04 writes "a calibration-chosen T" | Section 4 |

<!-- methods ref section 2 (plan-level conditions, tier 2 and tier 4 arm codes); section 4 (tier 2 and tier 4 metrics);
section 6 (break-even); section 7 (G0, G1, G2, G4 rows; tier 3 row "G3 not taken"); A2 400 people and B2 300 entities:
t2 "C3 fix arm: pre-registration"; recall bar 0.02: t4 "Measured before pre-registration"; b: 04 Section 5.3, t4
"Domain update event" -->

### A.2 Models and hardware

**Models.** Specialists at tiers 1, 2 and 4, and the tier 4 router, are full fine-tunes of Qwen3-0.6B. Generalists
are Qwen3-1.7B with a rank-256 LoRA (279M trainable parameters, 23.4% of 2N at tier 1), plus one Qwen3-4B rank-256
LoRA with gradient checkpointing at N = 8. The sizing rule is the base model one size up; the discrete-size mismatch
is a stated limitation. Tier 0 uses Qwen3-0.6B (596M parameters) as the frozen receiver, Qwen2.5-0.5B-Instruct (494M)
as the frozen sharer, and the released C2C fuser for that pair (a 478M-parameter projector, 44% of 2N). Tier 3 uses a
frozen SigLIP-B/16 encoder at 224 px (196 patch tokens, width 768) writing into B3r. No judge model is used in any
tier: confabulation is scored by logit margin.
<!-- methods ref section 1 table and sizing rule; t1 "The table" (279M, 23.4%); c2c "Reading of the Phase 0 result" -->

**Hardware and precision.** Every run used one RTX 6000 (Turing, 24 GB) on a host with an EPYC 7443 and 188 GB of
memory. Turing has no bf16, so published bf16 recipes were adapted. Frozen specialists run in fp16 with the bridge or
LoRA weights in fp32; full fine-tunes keep fp32 master weights under fp16 autocast; a GradScaler is used throughout.
The specialists themselves at tiers 1, 2 and 4 were trained in pure fp32. The N = 8 router was trained in fp32 after
its fp16 run went non-finite. GPU-hours are wall-clock time on the one card as the trainer records it.
[not in methods reference: software versions, optimizer, learning-rate schedule, warmup, weight decay]
<!-- methods ref section 5 header; t4 "Specialists", "Routers"; gpu header -->

### A.3 The bridge, the router and the C2C harness

**Common mechanics.** The bridge is a separate module on forward hooks. Pass 1 runs each writer on its prompt,
frozen and without gradient, and stores tapped block outputs. Pass 2 runs the reader with each tapped block's output
replaced by the bridge's read. It is one hop each way and not recurrent; every reported run is one-way, A to B.
States entering the bridge are standardised per dimension with statistics calibrated on the first forward pass. This
was needed because Qwen3-0.6B has 1-4 dimensions with activations near 1e4, which made the first bus content-blind
(latent cosine 0.999-1.000 across prompts). The residual write is RMS-bounded per token with a learned scalar.
<!-- methods ref section 3 "Built"; t1 "Why the decisive arms failed", "Transport ceiling" -->

**Tier 1 (the bridge the paper calls C3 there).** The plan's shared bus of k Perceiver latents at matched depths
was built first (k = 16, 3 taps) and sat at the floor. The realised bridge is asymmetric: A writes from blocks 27,
26 and 25 and B reads at blocks 3, 7 and 14, because A retrieves a value only in its last 5 or so blocks. Only the
block-27 to block-3 slot opens. The reader rewrites only the key-span tokens, so B-only items have zero interference
by construction. The read is a linear layer from the 512-wide bus to 11 classes, one digit per span token. The write
is the class mean of B's own block-3 states for that digit (the codebook), with no learned correction. The gate is
m = clamp(tanh(s), 0, 1), zero-initialised, so step 0 reproduces B exactly; an identity test (48 prompts, equal
logits) was the G0 check. The bridge has 1.60M parameters in B's loss path, 0.135% of 2N. The planned k sweep was
dropped.
<!-- methods ref section 2 tier 1 codes (c3 k=16, c3al); section 3 tier 1 bullets; section 7 G0 row; section 8 item 4;
t1 "Phase 1 closure, chain 1" -->

**Writer steps (tier 1b, tier 2).** With T writer steps, the frozen writer takes T greedy token steps after the key,
with the argmax constrained to a step vocabulary and fed back. The tapped states at those steps are appended to its
prompt states; the step tokens never reach the reader. Tier 1b uses one step, with the write teacher-forced for 2
epochs. The continuous variant feeds the writer's last-layer state through a trainable square adapter (identity
initialisation), rescaled to the writer's mean input-embedding norm after the raw feed overflowed fp16. At tier 2 the
trained step bridge used 4 name steps over the 1,183 B-name tokens plus end-of-sequence, a learned head, a codebook
of B's literal-prompt states from 12,792 training rows, and a signed gate m = tanh(s).
<!-- methods ref section 3 "Writer steps", "Continuous steps", "Tier 2 trained c3step"; section 5 c3steptf row; t2 "Channel" -->

**The soft-token handoff (tiers 2 and 4; the channel Sections 3-5 report).** The write site is the reader's input
embeddings. The head is A's own output head restricted to the class tokens, untrained. The write is the reader's
token embeddings mixed by A's softmax at temperature T (C3-soft), or the top token's embedding (C3-argmax). The
phrase tokens before the name are removed by the hide gate: an additive attention bias log(1 - g) in every reader
layer, with rotary positions closed up by the cumulative hidden mass. Write and hide gates are held at 1. At tier 4
the writer's end-of-sequence mass is dropped and the mixture renormalised over name tokens, which is why T = 2 keeps
accuracy there where tier 2's codebook lost it.
<!-- methods ref section 3 "Tier 2 / 4 fix arm", "Tier 4 handoff"; t2 "Design run 1"; t4 "How T was chosen" -->

**Learned gates (tier 2, Section 6).** The write gate is m = tanh(Linear(x)) at each aligned name position and the
hide gate is g = clamp(tanh(.), 0, 1). The input x concatenates the reader's embedding-layer state, the soft write,
and the writer's decision state. After the dead gate and the saturated gate, the rule for every new gate is a sigmoid
on a bounded pre-activation with its start set from the base rate; existing gates were left as built so earlier
numbers stay comparable.
<!-- methods ref section 3 "H3 gates", "Gate rule adopted after two failures"; t2 "Gate rule and H3 balanced arm" -->

**Router (tier 4).** One router per N: a full fine-tune of Qwen3-0.6B with a one-token output naming the domain
(`<d0>` to `<d{N-1}>`) or `none`. It is trained on a router split generated with the tier 4 data. Under oracle
routing the true owner is used and unknown subjects go to a seeded random domain.
[not in methods reference: the router's input format and the size of its training split]
<!-- methods ref section 1 tier 4 router row; section 2 tier 4 codes; section 4 tier 4 -->

**C2C harness (tier 0).** The harness is the C2C authors' code at commit `bdb932aa` with the released fuser, run in
its receiver, sharer, two-stage and fused modes. Our arms: C, a projector retrain at 10% of the data (seeds 42, 43);
E, the released fuser fed the previous item's sharer cache at test time; S, self-fusion with a second frozen
Qwen3-0.6B as sharer and a 529M projector (seeds 42-44); N, a projector trained on shuffled sharer caches (1 seed);
L768 and L32, LoRA of rank 768 (484.4M) and rank 32 (20.19M, 1.9% of 2N) on the frozen receiver alone, same data and
updates; L32-full, the rank-32 LoRA at 500k samples (1 seed); T, the receiver writing its own text context.
<!-- methods ref section 1 tier 0 rows; section 2 C2C arm letters; c2c "Phase 0 capacity controls" -->

### A.4 Data

**Tier 0.** MMLU-Redux (5,632 items) and ARC-Challenge (1,150) are the decision benchmarks; OpenBookQA (500) and
C-Eval (12,342) are reported, and C-Eval was dropped from the trained arms for cost. The multiple-choice E split
pools 19,624 items. The free-form E split is TriviaQA (17,944) plus NQ-open (3,610), 21,554 items, greedy decoding,
32 new tokens, exact match after SQuAD normalisation on the first line. Its prompt (an answer-only instruction with
three fixed few-shot turns) was changed after a 20-item smoke test and was not pre-registered.
<!-- methods ref section 4 tier 0; section 8 item 12; c2c "E split by answer length", "Free-form E split" -->

**Tier 1 and 1b.** A synthetic generator produces 2,000 keys with values 0-9 (tier 1) or 0-99 (tier 1b). B's literals
are 0-99, with 1-2 operators in training and 3-4 in held-out templates. 20% of keys are held out of every joint row.
Sizes: 8,000 A rows, 50,000 B rows, 40,000 joint rows for training; test splits of 2,000, with 1,000 for the
held-out-key-and-template split. The decisive split is the 2,000 joint rows on held-out keys, which only A knows;
the marginal floor there is about 0.05. The plan's 10,000 keys were cut to 2,000 because a 0.6B fine-tune sat at
chance on 10,000 for 7.7 epochs.
<!-- methods ref section 4 tier 1; section 8 items 1 and 2; t1 "The held-out split works as intended", "Data v7" -->

**Tier 2.** Corpus A is 2,000 people with 3 of 8 relations each (6,000 facts), every object an entity of corpus B.
Corpus B is 2,000 entities (800 organisations, 600 cities, 600 people) and 5,400 facts. B names are 1-4 tokens.
Training rows: 18,000 for A, 16,200 for B, 12,792 joint. The validation split (908 rows) is the only split any arm
may select or stop on. The design split is 1,788 rows through 400 held-out people. The confirmation set was drawn
from fresh random streams after the design runs, leaving earlier files byte-identical: 1,804 joint chains through
fresh people, 1,000 matched and 1,000 mismatched distractor rows, and a confabulation set of 2,000 chains, 1,000
through fresh people and 1,000 through people nobody was trained on, whose answer is "unknown".
<!-- methods ref section 4 tier 2; section 8 item 6; t2 "Data", "C3 fix arm: pre-registration" -->

**Tier 3.** CLEVR CoGenT with 60,000 / 1,000 / 3,000 question rows, and an attribute test of 1,283 rows on 1,146
held-out scenes. Question-only copies serve as the blind control.
<!-- methods ref section 4 tier 3; t3 "Tightened" -->

**Tier 4.** Eight domains share one schema (40% people, 30% organisations, 30% cities; four facts per entity) with
700 entities each. Objects are drawn uniformly over all eight domains, so 7/8 of facts cross domains. The N-world is
the first N domains, so each specialist trains once. Each fact appears in 3 phrasings and 2 inline contexts; each
domain adds 10% extra rows answered "unknown" and holds out 1,000-row tests on a held-out phrasing and inline, plus
50 unknown entities. Per N: 770 joint training chains per ordered pair (1,540 / 9,240 / 43,120 at N = 2 / 4 / 8),
25% of them 3-hop; 1,000 validation chains; 2,000 2-hop and 1,000 3-hop test chains; a confabulation set of 3,000
(1,500 known, and 500 each with an unknown entity at hop 1, 2 or 3); and a 1,000-row calibration-validation set,
half unknown, used only to choose T.
<!-- methods ref section 4 tier 4; plan-adw-phase4 "Domains and the generator" -->

**Post-registration data changes at tier 4.** The retrained specialist set adds a further 20% of "unknown" rows on
its own random stream, three times the original 10% (derived). It was an owner-approved revision made after the tier
4 pre-registration and is the paper's primary set for calibration; the original set is the robustness row. The update
event re-draws 10% of one domain's 2,800 facts (280) and adds 500-row tests of changed and unchanged chains.
<!-- methods ref section 4 tier 4 (retrained set, update event); section 8 item 11; 04 Section 4 "Across N" -->

### A.5 Training recipes

| arm | recipe | budget, seeds | selection or stop rule |
|---|---|---|---|
| C2C C, S, N | 50k OpenHermes samples, 1 epoch, batch 1 with 256-step accumulation, 192 updates | about 12 GPU-h per seed | none stated |
| C2C L768, L32 | same data and 192 updates | 7.4 and 6.9-7.7 GPU-h | none stated |
| tier 1 A | full fine-tune, batch 128, lr 1e-5 (1e-4 on tier 1b data) | 0.13 GPU-h (0.27) | stop at 0.95 on A's test |
| tier 1 B | full fine-tune, batch 64, lr 1e-4 | 1.04 GPU-h | stop at 0.90 on B's test |
| tier 1 C3 | bridge only, lr 1e-3, batch 128, 10 epochs (3,120 steps) | 0.43 GPU-h, seeds 42-44 | final step; no selection split existed |
| tier 1b step bridge | as tier 1 C3, 1 writer step, write teacher-forced 2 epochs | 0.82 GPU-h per seed (uncached); 1.20-1.22 continuous; 5 seeds | final step |
| tier 1 C1 | 1.7B LoRA r256, batch 64, lr 1e-4 (2e-4 failed to train) | budget (i) 0.43, (ii) 1.60 GPU-h | stopped on budget |
| tier 1 C7 | LoRA on B, rank matched to the bridge, lr 3e-4 (1e-3 overflowed fp16), 10 epochs | 0.54 GPU-h | final step |
| tier 2 A, A2 | full fine-tune, batch 128, lr 1e-5 | 0.34 and 0.340 GPU-h | stop at 0.95 on A's test |
| tier 2 B, B2 | full fine-tune, lr 1e-5; B 20 epochs, B2 40 epochs | 1.37 and 1.516 GPU-h | stop at 0.90 never reached |
| tier 2 B3r | full fine-tune, lr 5e-5 | 0.466 GPU-h | stop when both round-trip checks reach 0.95 and B's test 0.672 |
| tier 2 trained bridge | lr 1e-3, 20 epochs, teacher forcing 4 epochs | 0.355-0.362 GPU-h, 5 seeds | last checkpoint (val-selected: 0.111 against 0.112) |
| C3-soft, C3-argmax | nothing trained | 0 GPU-h | T only (A.6) |
| tier 2 gates (H3) | gates only, joint plus distractor rows, 3 epochs, lr 1e-3 | 0.083 GPU-h per seed | validation split |
| tier 2 C1, C1-CoT | 1.7B LoRA r256, lr 1e-4, batch 64 | budget (ii) 1.86 GPU-h; C1-CoT seeds 42-44 | validation split |
| tier 4 specialists | full fine-tune, batch 128, lr 5e-5, cap 0.6 GPU-h | 0.117-0.264 each (sum 1.404); retrained 0.116-0.437 (sum 1.859) | stop at inline 0.95 and held-out phrasing 0.85 |
| tier 4 routers | full fine-tune, lr 5e-5, 5 epochs | 0.059 / 0.203 GPU-h at N = 2 / 4; 0.7031 budget at N = 8, seeds 42-44 | none stated |
| tier 4 1.7B, matched budget | LoRA r256, lr 1e-4, batch 64 | S(N) = 0.5548 / 1.0796 / 2.1074 GPU-h; 3 seeds at N = 8 | chain validation accuracy (pre-registered); best and final kept |
| tier 4 1.7B, recall-first rerun | the same runs | 8.1 GPU-h in total | checkpoint chosen on the recall bar first |
| tier 4 1.7B, constant-epoch | N = 2 trained to the bar (cap 3 GPU-h) fixes 5.9 epochs; N = 4, 8 at that count, joint chains capped at 1,540 | 3 seeds at N = 4 and 8 | recall bar first, chain validation as tiebreak |
| tier 4 4B | LoRA r256, gradient checkpointing; 11,797 steps, 4.5 epochs | 9 GPU-h cap; 1 seed | stop at the recall bar (never fired); a checkpoint saved at S(8) |

<!-- methods ref section 5 table and "Selection rules"; section 7 tier 4 selection-rule row (8.1 GPU-h); c2c Errata,
"Phase C status"; t1 "chain 1", "Answers landed", "c1_rerun landed"; t2 "Specialists", "B3 retrain", "C3 seeds",
"G2 record"; t4 "Specialists", "Routers", "Generalist recall check", "Pre-G4 check", "Owner revision", "4B"; gpu
tier 4 rows -->

Budget (ii) at tier 2 is the two confirmation specialists, 0.340 + 1.516 = 1.86 GPU-h. C7 is matched in parameters
and data; its GPU-hours are recorded, not matched. Tier 1b step arms ran on an uncached step path and tier 2 on a
cached one, so their GPU-hours do not compare unadjusted.
[not in methods reference: batch size for the tier 2 B specialists, the tier 2 trained bridge, the H3 gates and the
tier 4 routers; LoRA alpha and dropout beyond "alpha ratio 2" at tier 1; how recall-first selection ranks
checkpoints when none passes the bar]
<!-- methods ref section 5 (tier 2 C1 row); section 6 "Matched compute"; gpu section 1 -->

### A.6 Evaluation and statistics

**Seeds.** Three seeds is the minimum; seeded arms are reported as mean [min, max]. Arms with a bimodal gate run five
seeds and are reported per seed with the fraction that opens. Tier 0 is below the minimum for some arms: two seeds
for C and L768, one for N and L32-full.
<!-- methods ref section 6 first bullet; t1 "gate-opening bimodality"; c2c "Third seeds" -->

**Standard errors (tier 0).** Per-benchmark binomial SE is 100 sqrt(p(1 - p) / n) points; an unpaired difference
uses sqrt(se1^2 + se2^2); a difference is called resolvable above 2 SE. The matched-minus-mismatched difference (A
against E) uses a paired SE from discordant pairs. A control "matches" if its seed mean is within 2 points of C on
both decision benchmarks. Every delta is against our own baselines.
<!-- methods ref section 6 bullets 2 and 5; c2c "Pre-registered expectation" -->

**Bootstrap intervals (tiers 1, 2, 4).** Training-free arms have no seed variance and carry a 95% bootstrap interval
with resampling clustered on the key (tier 1), the person (tier 2) or the subject (tier 4), since items sharing a
cluster fail together. Differences between arms are paired on identical items; AURC differences use the paired
clustered bootstrap. [not in methods reference: the number of bootstrap resamples]
<!-- methods ref section 6 bullets 3 and 4; t2 "Arms"; t4 "AURC on confab" -->

**Accuracy and interference.** Accuracy is exact match (tiers 1, 2) or chain accuracy (tier 4). Interference is the
reader's accuracy on its own task with the bridge minus the reader alone. At tier 4, handoff error is 1 minus
accuracy under oracle routing and routing error is oracle accuracy minus router accuracy.
<!-- methods ref section 4 tier 1 metric, tier 4 metrics -->

**AURC.** Items are ranked by a confidence score and the system abstains from the least confident first. Risk is 1
minus selective accuracy; AURC is its area over coverage. The score is the reader's margin for the soft arm and the
writer's name log-probability for C6-tau. At tier 2, C6-tau's score is the best of five writer scores by AURC (all
within 0.006), a choice conservative for the soft arm. The confabulation threshold is the reader's median correct
margin on its own test (9.11 for B2).
<!-- methods ref section 4 tier 2 metrics; t2 "C6-tau and risk-coverage", confirmation F3 -->

**Temperature.** At tier 2, T was chosen from {0.5, 0.7, 1, 1.5, 2, 3} by validation accuracy with ties going to
T = 1, as pre-registered; it chose 0.5, which lies near the worst calibration. At tier 4, T is chosen per N from
{0.5, 0.7, 1, 1.5, 2} by AURC on the calibration-validation set: T = 2 at every N on the original specialists and
1.5 / 1.5 / 2.0 on the retrained set. The tier 2 re-score at T* used two-fold cross-fitting over people; both folds
chose 1.5.
[not in methods reference: the grid of the exploratory tier 2 temperature sweep, and the grid and criterion of the
T* cross-fit; the cross-fit sentence is taken from 04 Section 4]
<!-- methods ref section 5 C3-soft row and "Selection rules"; section 2 tier 4 C3-soft row; t4 "How T was chosen",
"Tier 2 re-scored at a calibration-chosen T" -->

**Compute and cost.** Matched compute is GPU-hours, not steps. Break-even is K = S / (G - b), with G the generalist's
GPU-hours to the recall bar. Parameter costs are stated as a percentage of 2N, the pair's total parameters.
<!-- methods ref section 6 last three bullets -->

**Prompt templates.** Questions and targets are produced by the per-tier data generators released with the code;
the C1-CoT target format is given in A.1. [not in methods reference: the prompt templates themselves, for any tier]
<!-- methods ref section 2 C1-CoT row; section 4 names the generators only -->

### A.7 Pre-registered and exploratory claims

Pre-registrations were committed before the numbers they predict. "Owner revision" marks work added after a
pre-registration with the owner's approval and reported as post hoc.

| abstract claim | status | dated source |
|---|---|---|
| (1) C2C controls recover 80-131% of the gain without the sharer or its content | Pre-registered test: every control within 2 points of the retrain on the decision benchmarks; all pass. The percentage is a descriptive summary | c2c "Phase 0 capacity controls", 2026-10-18 |
| (1) Item-level transfer +0.18 points (SE 0.12) | Arm E pre-registered with the controls. The free-form split was pre-registered with a null prediction, which holds; its prompt change was not registered | 2026-10-18; commit `f1aabab`, 2026-11-04 |
| (2) One pass carries only the next-token decision (probes 0.90 against chance) | Diagnostic [not in methods reference: whether the single-pass probe carried a prediction] | t1 "Training-free pipeline and what A actually exposes" |
| (2) One writer step per later decision recovers it | Pre-registered go rule (step probe at least 0.5), passed at 0.917. The teacher-forcing prediction of 0.60-0.66 per seed failed (0.49-0.564) | t1 "Phase 1b: writer steps", 2026-10-26; "gate-opening bimodality", 2026-10-27 |
| (3) Soft handoff composes at 0.944 [0.931, 0.957], nothing trained | Pre-registered (F1-F4), confirmed on a fresh split. The arm was designed after the trained bridge missed | t2 "C3 fix arm: pre-registration", 2026-10-29 |
| (3) Trained mid-layer bridge reaches 0.112 | Pre-registered prediction missed on all 5 seeds | t2 "Pre-registration", 2026-10-29 |
| (4) Composition ties the best generalist seeds on 2-hop accuracy and does not beat them | Pre-registered parity prediction (Q6) holds on the composed side. The range includes the retrained specialists, an owner revision | t4 pre-registration, commit `39253cb`, 2026-11-01 |
| (4) Soft handoff is the best-calibrated arm at every N | Pre-registered in the opposite direction (Q8: gated text at least as good); fails at every N | same, 2026-11-01 |
| (4) Edge of 0.05-0.06 AURC over gated text | Post hoc: measured on the retrained specialists (owner revision). The pre-registered original set gives 0.11-0.14 | t4 "Owner revision", "retrained specialists" |
| (4) The edge belongs to the channel | Post hoc: eval-only 2x2 and combined-gate arms, and generalist calibration from the constant-epoch series (owner revision) | t4 "The 2x2", "Limitations stated" |
| (4) The edge does not grow with N | Pre-registered prediction of growth; fails [not in methods reference: which numbered tier 4 prediction this is] | t4 pre-registration, 2026-11-01 |
| (5) Cheaper to update (0.49 against at least 1.7 GPU-h) | Update event measured as designed; the generalist figure comes from the constant-epoch series (owner revision) [not in methods reference: which numbered cost prediction covers the update] | t4 "Domain update event", "Owner revision" |
| (5) Cheaper per query | Pre-registered prediction (composed 1.5-2.5 times slower) fails in the favourable direction | t4 "Break-even", predictions (C7), 2026-11-01 |
| (5) Cheaper to build on two generalist seeds of three | Post hoc: G from the constant-epoch series (owner revision); not claimed | t4 "Owner revision", "Break-even" |
| Two learned gates failed | Dead gate: observed, then a pre-registered fix (opens 5 of 5). Saturated gate: half-open and balanced follow-up arms both re-saturate | t1 2026-10-27; t2 "Gate rule and H3 balanced arm" |
| The inhibition hypothesis failed | Pre-registered (H1-H5): H1, H4, H5 hold, H2 misses, H3 fails with the signal present. The first reading was wrong and was corrected 2026-10-30 | t2 "H3 with two gates: pre-registration", 2026-10-29 |
| Vision tier cut at its precondition | Pre-stated bars, each before its number; the placeholder bars fail and G3 was not taken | t3, 2026-10-30 and 2026-10-31 |
| Quality at equal total compute is not supported | Gate records: G1 passed on its pre-registered criterion and is unsupported at matched total compute; G2 signed with the claim revised; G4 signed | t1 "G1 decision", 2026-10-26 / 27; t2 "G2 record", 2026-10-30; t4 "G4 reading", 2026-11-03, signed 2026-11-08 |

<!-- methods ref section 7 (every row above); section 8 items 7, 11, 12; claim wording and numbers from the 04
abstract; C7 per-query prediction from 04 Section 5.3 (t4 "Break-even", Predictions) -->
