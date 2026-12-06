# Methods appendix for the main paper

Written 2026-11-27; revised 2026-12-05. Companion to `writeup/04-main-paper.md`. Every fact is taken from
`writeup/03-methods-reference.md` ("methods ref") and, where marked, from the main paper ("04"). Source
comments follow 04's convention (`t1` / `t2` / `t3` / `t4` = the tier READMEs; `c2c` = the C2C README; `gpu` = the
GPU-hours table; `plan` = the project plan). "derived" marks arithmetic done here on cited values. Details the
methods reference did not hold were filled in on 2026-11-29 from primary sources, named in the source comments:
`cfg` = a file under `configs/`; `freeze` = the `run_config.json` each run wrote, as kept in the 2026-11-03 results
freeze; `code` = a file in the released code. Where a config and a plan differ, the config that ran is reported.

*Commit identifiers.* Seven-character commit identifiers in this document (for example `f1aabab`) name commits of the private working repository. They are cited as provenance for when a rule or result was recorded; they are not part of the public repository's history, whose release commits are tagged separately. (Added 2026-12-05, independent audit 2.) Pointers to `audit/REPORT*.md` name the independent audit reports, which are kept in the private working repository and are private provenance; the corrections they prompted are recorded in this document's dated correction sections. (Added 2026-12-05, release candidate.)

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
| AURC | Area under the risk-coverage curve when the system abstains in order of a confidence score; lower is better. It is selective risk integrated over coverage: it combines accuracy with the score's ordering of correct and wrong answers, so between channels, whose answers differ, a lower AURC is not by itself better discrimination. It is not probability calibration. |
| AUROC | Area under the ROC curve of a gating score for correctness, ties counted one half (the margin AUC is the AUROC of the margin). |
| recall bar | A generalist holds the facts if its one-hop accuracy in every domain, on held-out phrasing and inline, is within 0.02 of the specialist's. The bar is read on the recall files the training run monitors and selects on (A.5). |
| S, G, b, K | Specialist build cost, generalist cost to the first observed crossing of the recall bar, cost of one update, and break-even number of later changes K = S / (G - b) when the generalist's first build is treated as sunk (A.6 gives the from-scratch form). |


## Appendix A. Methods

### A.1 Arm and metric glossary

The last column names where a label first matters in the main paper as restructured on 2026-12-05 (Sections 1-3)
or in Appendix B.

| label | definition | first matters |
|---|---|---|
| C1 | Generalist of about the pair's size (one model size up), LoRA on all seven projections, trained on A + B + joint data | Introduction; Section 3.1 |
| C1-CoT | C1 whose joint targets name the intermediate: "<rel 1>: <bridge>. <rel 2>: <answer>" | Section 3.1 |
| C2 | Specialists with no bridge; route to the better specialist | Introduction |
| C3 | Frozen pair plus a narrow bridge. As realised: an aligned linear digit reader with a codebook write at tier 1; training-free at tiers 2 and 4 | Section 1.1; Appendices B.2, B.3 |
| C3-argmax | The writer's top token, written as that token's embedding in the reader's input | Section 1.1 |
| C3-soft | The writer's own head distribution at temperature T, written as a mixture of the reader's token embeddings; nothing trained | Section 1.1 |
| C4 | Wide bridge with full cross-attention (CALM-style). Never run as such; the width question was tested by a wide tier 1 arm and superseded at tier 2 | Appendix B.3 |
| C5 | C3 with the write gate held at +1 (no inhibition) | Appendix B.4 |
| C6 | Text channel: A generates, B reads text. Tier 1 variants paste the true value, A's recalled value, a scripted context, or A's free text | Introduction; Appendix B.2 |
| C6-step | A's greedy step tokens pasted as text (two digits at tier 1b, the name at tier 2) | Appendix B.2 |
| C6-tau | C3-argmax's answers with abstention on the writer's log-probability of the handed-off name at T = 1; summed over handoffs at tier 4 | Section 1 |
| C7 | LoRA on the reader at the bridge's parameter count, same joint data | Appendix B.2 |
| C8 | Tier 1: a Branch-Train-MiX merge of A and B. Tier 3: a LLaVA-style projector | Appendices B.6, B.9 |
| shuffled writer | Tier 1 and 2: the bridge trained with A's and B's inputs deranged. Tier 4: the writer deranged at each handoff | Appendix B.2 |
| oracle / router | Tier 4 routing by the true owning domain, or by a trained classifier that emits a domain label | Section 3.4 |
| A | Tier 1: key-value specialist trained with inline recall. Tier 2: specialist on corpus A | Appendix B.2 |
| B | Tier 1: arithmetic specialist. Tier 2: specialist on corpus B | Introduction |
| A2 | A plus the facts of 400 fresh people (confirmation writer) | Section 1.1 |
| B2 | B plus "unknown" for 300 unseen entities (confirmation reader) | Section 1.1 |
| B3r | B2 plus a round-trip corpus, retrained at a higher learning rate with early stopping; the tier 3 hub. Its predecessor B3 failed a recall check | Introduction; Section 1 |
| tier 0 | The Cache-to-Cache harness and its capacity controls | Section 2 |
| tier 1 | Synthetic key arithmetic, one-digit values | Appendix B.2 |
| tier 1b | The same task with two-digit values; writer steps | Appendix B.2 |
| tier 2 | Two disjoint fictional knowledge bases, 2-hop questions across them | Sections 1.1, 1.3; Appendix B.3 |
| tier 3 | Vision encoder writing into a text hub; cut at its step-0 precondition | Appendix B.6 |
| tier 4 | N = 2, 4, 8 domain specialists with a router, against a generalist | Sections 1, 3 |
| G0 | Harness gate: gate-at-zero identity, an fp16 run, a judge check. Passed on identity and fp16; the judge clause was never exercised | Section 2 |
| G1 | Tier 1 gate: C3 above C7 and above C1 at budget (i) on held-out keys | Section 3.1 |
| G2 | Tier 2 gate, restated as four criteria on the confirmation split: (1) C3-soft separates from its shuffled control; (2) C3-soft's confabulation rate is below C3-argmax's by more than the seed range; (3) no wide arm beats the narrow channel on all three seeds; (4) C3's interference is smaller than C5's by more than the seed range. Both arms of criterion 2 are training-free, so it was scored against the bootstrap interval. Signed 2026-10-30: 1 and 2 met with the claim revised, 3 superseded, 4 not met | Section 3.1 |
| G3 | Tier 3 gate, as last revised (2026-10-29) for the one-way stage: the gated projector's held-out-image accuracy within C8's seed range, its hub interference smaller than C8's by more than the seed range, and a hiding benefit above zero on image-irrelevant questions; accuracy alone does not pass. Not taken, because the tier was cut | Appendix B.6 |
| G4 | Tier 4 reading: five readings in order of support, signed by the PI | Section 3 |
| margin, margin AUC | Top-1 minus top-2 logit of the reader's first answer token; AUC of that margin for correct against wrong answers (0.5 = uninformative) | Section 1 |
| confabulation rate | Share of items answered wrongly with a margin at or above the median margin of the model's correct answers on its own task | Section 1 |
| selective accuracy | Accuracy over the items the system answers at a given coverage; risk = 1 - selective accuracy | Section 1 |
| AURC | Area under risk over coverage; lower is better. Defined once in A.6: selective risk integrated over coverage, combining accuracy and the score's ordering; not probability calibration | Section 1 |
| recall bar | Each domain's held-out-phrasing and inline one-hop accuracy within 0.02 of the specialist's. For the generalists these are the files the training run evaluates at its scheduled checks and selects its checkpoint on (A.5, "Monitored recall selection") | Section 3.2 |
| S, S(N) | Build cost of the modular system: specialists plus router(N), in GPU-hours | Section 3.2 |
| G | Generalist GPU-hours to the first observed crossing of the recall bar on the monitored recall files at a scheduled evaluation (not the matched budget) | Section 3.3 |
| b | Cost of one update: retraining the changed specialist and the router. Measured once, at N = 8: 0.485 GPU-h (0.4646 specialist + 0.0204 router refit) | Section 3.3 |
| K | Break-even number of later changes when the generalist's first build is treated as sunk, K = S / (G - b) (A.6) | Section 3.3; Appendix B.8 |
| K' | K' = (S - G) / (G - b): the break-even number of later changes when both systems are built from scratch, so the generalist's first build is charged as well (K treats it as sunk). It is 0.32 at N = 8 on the one generalist seed with an observed crossing of the monitored recall bar (original specialist set, G = 1.716) and an upper bound elsewhere. Reported in the tier 4 results table | A.6 |
| T | Softmax temperature applied to the writer's distribution before the soft write | Section 1.1 |
| T* | T selected by the lowest AURC instead of by accuracy (temperature selection, A.6). The label is introduced here | Section 1 |


### A.2 Models and hardware

**Models.** Specialists at tiers 1, 2 and 4, and the tier 4 router, are full fine-tunes of Qwen3-0.6B. Generalists
are Qwen3-1.7B with a rank-256 LoRA (279M trainable parameters, 23.4% of 2N at tier 1), plus one Qwen3-4B rank-256
LoRA with gradient checkpointing at N = 8. The sizing rule is the base model one size up; the discrete-size mismatch
is a stated limitation. Tier 0 uses Qwen3-0.6B (596M parameters) as the frozen receiver, Qwen2.5-0.5B-Instruct (494M)
as the frozen sharer, and the released C2C fuser for that pair (a 478M-parameter projector, 44% of 2N). Tier 3 uses a
frozen SigLIP-B/16 encoder at 224 px (196 patch tokens, width 768) writing into B3r. No judge model is used in any
tier: confabulation is scored by logit margin.

**Hardware and precision.** All work ran on RTX 6000 cards (Turing, 24 GB) in one host with an EPYC 7443 and 188 GB
of memory. GPU-hours are wall-clock hours on RTX 6000 hardware, one card per recorded job, as the trainer or (for
queued jobs from 2026-11-28) the queue records them; some jobs overlapped across the host's two cards, so GPU-hours
are card time and not elapsed time. The 7B check's planned two-card schedule is not evidence of two-card spend: its
held-out test job ran both models on one card. Turing has no bf16, so published bf16 recipes were adapted. Precision
differs by kind of run, and the table states what the trainer actually executes. In our trainer
(`callosum/train/loop.py`) the GradScaler is on whenever a CUDA run has `fp16: true`, but the fp16 autocast context
is entered only for full fine-tunes (`target: full`) with `fp16: true`. Bridge, LoRA and BTX-router runs therefore
compute in the dtypes of their weights, a frozen fp16 model plus fp32 trained parameters, with loss scaling and no
autocast. The trained parameters are themselves fp32, so no separate master copy exists; only the autocast recipe
keeps fp32 master weights for fp16 compute.

| recipe (reported arms) | frozen weights | trained weights | fp16 autocast | loss scaling |
|---|---|---|---|---|
| specialists, tiers 1, 2 and 4 (full fine-tunes, `fp16: false`) | none | all, fp32 | no | no (pure fp32) |
| tier 4 router, N = 8 (full fine-tune, `fp16: false`; retrained after its fp16 run went non-finite) | none | all, fp32 | no | no (pure fp32) |
| tier 4 routers, N = 2 and 4 (full fine-tunes, `fp16: true`) | none | all, fp32 (master weights) | yes | GradScaler |
| bridges and learned gates, tiers 1 and 2 | specialists, fp16 | bus, fp32; reads fp16 states upcast to fp32, writes cast back to fp16 | no | GradScaler |
| LoRA generalists (tiers 1, 2 and 4, 1.7B and 4B) and C7 | base, fp16 | adapters cast to fp32 | no | GradScaler |
| C8 (BTX merge) | experts, fp16 | token routers, fp32 | no | GradScaler |
| tier 0, external C2C trainer (`experiments/c2c/fp16.patch` on the upstream SFT script): projector arms C, S, N | both LLMs, fp16 | projector, fp32; cast at the fuse point | no (none upstream, none added) | GradScaler |
| tier 0, external C2C trainer: receiver LoRAs L768, L32, L32-full | receiver, fp16 | adapters, fp32 (peft's adapter upcast) | no | GradScaler |

*Frozen inference in fp16:* the training-free handoff arms, tier 4 composition and the evaluation-only experiments
(A.9, the 7B check). The published C2C recipe trains in bf16; ours is the fp16 adaptation above.

**Software.** Tiers 1 to 4 and the 7B check ran in one environment, installed on 2026-10-17 and not changed since:
Python 3.12.3, PyTorch 2.9.1 (cu128 wheels, the newest build that still ships kernels for Turing), transformers
5.20.1, peft 0.21.2, accelerate 1.15.0, bitsandbytes 0.50.2, tokenizers 0.23.3, safetensors 0.8.0, datasets 5.1.0 and
numpy 2.5.4. The requirements file pins lower bounds only; these are the installed versions. Tier 0 ran the C2C
authors' code in its own environment: PyTorch 2.6.0 (cu124 wheels), transformers 4.52.4 and peft 0.21.2.

**Optimiser and schedule.** Every trained arm at tiers 1, 2 and 4 uses AdamW with PyTorch's default betas (0.9,
0.999) and epsilon (1e-8), weight decay 0.01 and gradient-norm clipping at 1.0. The learning rate rises linearly
over the warmup steps and then falls linearly to zero at the planned last step. Warmup is a fraction of the planned
steps: 0.01 for full fine-tunes (specialists and routers), 0.02 for the LoRA generalists (1.7B and 4B), and 0.03 for
bridges, gates and C7. The planned step count is the configured epochs times the whole batches per epoch, so a run
that stops early or on its GPU-hour budget ends part-way down the decay. The trainer's 8-bit AdamW option was not
used in any reported run. Every LoRA arm uses alpha = 2 x rank (512 at rank 256), no dropout, and all seven
projections (query, key, value, output, and the three MLP projections). Sequences are truncated at 128 tokens and
evaluation decodes greedily. Tier 0 uses the C2C trainer's AdamW at learning rate 1e-4 with weight decay 0.01, a
linear schedule with 10% warmup, and gradient-norm clipping at 1.0.

### A.3 The bridge, the router and the C2C harness

**Common mechanics.** The bridge is a separate module on forward hooks. Pass 1 runs each writer on its prompt,
frozen and without gradient, and stores tapped block outputs. Pass 2 runs the reader with each tapped block's output
replaced by the bridge's read. It is one hop each way and not recurrent; every reported run is one-way, A to B.
States entering the bridge are standardised per dimension with statistics calibrated on the first forward pass. This
was needed because Qwen3-0.6B has 1-4 dimensions with activations near 1e4, which made the first bus content-blind
(latent cosine 0.999-1.000 across prompts). The residual write is RMS-bounded per token with a learned scalar.

**Tier 1 (the bridge the paper calls C3 there).** The plan's shared bus of k Perceiver latents at matched depths
was built first (k = 16, 3 taps) and sat at the floor. The realised bridge is asymmetric: A writes from blocks 27,
26 and 25 and B reads at blocks 3, 7 and 14, because A retrieves a value only in its last 5 or so blocks. Only the
block-27 to block-3 slot opens. The reader rewrites only the key-span tokens, so B-only items have zero interference
by construction. The read is a linear layer from the 512-wide bus to 11 classes, one digit per span token. The write
is the class mean of B's own block-3 states for that digit (the codebook), with no learned correction. The gate is
m = clamp(tanh(s), 0, 1), zero-initialised, so step 0 reproduces B exactly. The G0 identity check (48 prompts, equal
logits) was run on the original k = 16 bus in its narrow, wide and no-gate forms; the realised bridge inherits the
zero-init property by construction. The bridge has 1.60M parameters in B's loss path, 0.135% of 2N. The planned k sweep was
dropped.

**Writer steps (tier 1b, tier 2).** With T writer steps, the frozen writer takes T greedy token steps after the key,
with the argmax constrained to a step vocabulary and fed back. The tapped states at those steps are appended to its
prompt states; the step tokens never reach the reader. Tier 1b uses one step, with the write teacher-forced for 2
epochs. The continuous variant feeds the writer's last-layer state through a trainable square adapter (identity
initialisation), rescaled to the writer's mean input-embedding norm after the raw feed overflowed fp16. At tier 2 the
trained step bridge used 4 name steps over the 1,183 B-name tokens plus end-of-sequence, a learned head, a codebook
of B's literal-prompt states from 12,792 training rows, and a signed gate m = tanh(s).

**The soft-token handoff (tiers 2 and 4; the channel Sections 3-5 report).** The write site is the reader's input
embeddings. The head is A's own output head restricted to the class tokens, untrained. The write is the reader's
token embeddings mixed by A's softmax at temperature T (C3-soft), or the top token's embedding (C3-argmax). The
phrase tokens before the name are removed by the hide gate: an additive attention bias log(1 - g) in every reader
layer, with rotary positions closed up by the cumulative hidden mass. Write and hide gates are held at 1. At tier 4
the writer's end-of-sequence mass is dropped and the mixture renormalised over name tokens; that construction is
what the code does. T = 2 kept known-chain accuracy near text's at tier 4, while at tier 2 it cost accuracy (Tier 4
run record, "How T was chosen"). That the dropped end-of-sequence mass explains the difference is a hypothesis, not
a demonstrated cause: between the two tiers the data, the reader's training, the vocabulary construction and the
interface all change together, and no experiment within one pair isolates the end-of-sequence mass. The handoff is not a purely latent channel. Writer and reader are
fine-tunes of one base model with one tokenizer, so the shared vocabulary supplies token identity: the write is a
mixture of token embeddings the reader already has, placed at the positions a literal name would occupy, and the
synthetic reader was trained to answer a question that contains a literal name. The writer still decodes the name
token by token, and under trained routing the router at every later hop reads the writer's top name as text, for
every arm (see "Router" below and A.8). A routed soft chain therefore also passes an explicit text intermediate, and
the measured transfer is not independent of one.

**Learned gates (tier 2, Section 6).** The write gate is m = tanh(Linear(x)) at each aligned name position and the
hide gate is g = clamp(tanh(.), 0, 1). The input x concatenates the reader's embedding-layer state, the soft write,
and the writer's decision state. After the dead gate and the saturated gate, the rule for every new gate is a sigmoid
on a bounded pre-activation with its start set from the base rate; existing gates were left as built so earlier
numbers stay comparable.

**Router (tier 4).** One router per N: a full fine-tune of Qwen3-0.6B whose output names the domain (`<d0>` to
`<d{N-1}>`) or `none`. It is trained on a router split generated with the tier 4 data. Under oracle routing the true
owner is used and unknown subjects go to a seeded random domain. The router reads the hop's question in the common
prompt format (A.8): the original question at hop 1, and at later hops the question with the handed-off name
substituted as text. This holds for every arm, the soft handoff included: the trained router consumes the
intermediate as text (the writer's top name), and only the next specialist's name positions receive the soft write.
The label is ordinary text in the base vocabulary; no token is added, so `<dk>` is four Qwen3
tokens and `none` is one. It is decoded greedily for up to 8 tokens and parsed; `none` ends the chain with the
answer "unknown". The training split has one randomly chosen training phrasing per fact of the N-world, one row per
hop of every joint training chain, and one phrasing per relation of each unknown-train name with the label `none`:
10,464 / 34,784 / 124,992 rows at N = 2 / 4 / 8 (facts 5,600 / 11,200 / 22,400; chain hops 3,464 / 20,784 /
96,992; unknown names 1,400 / 2,800 / 5,600). The router test split is the hop rows of the 2-hop, 3-hop and
unknown-entity test chains (8,184 / 10,000 / 10,000 rows) and is never used for selection.

**C2C harness (tier 0).** The harness is the C2C authors' code at commit `bdb932aa` with the released fuser, run in
its receiver, sharer, two-stage and fused modes. Our arms: C, a projector retrain at 10% of the data (seeds 42-44);
E, the released fuser fed the previous item's sharer cache at test time; S, self-fusion with a second frozen
Qwen3-0.6B as sharer and a 529M projector (seeds 42-44); N, a projector trained on shuffled sharer caches (seeds 42-44);
L768 and L32, LoRA of rank 768 (484.4M) and rank 32 (20.19M, 1.9% of 2N) on the frozen receiver alone, same data and
updates (seeds 42-44 each); L32-full, the rank-32 LoRA at 500k samples (1 seed); T, the receiver writing its own text context.
A, E and T are single greedy evaluation runs with no seed.

**What the tier 0 reproduction did and did not reproduce.** The released fuser reproduced: on this harness it scores
within 0.32 points of Fu et al.'s Table 4 on all four benchmarks (differences -0.06, 0.00, 0.00 and -0.32 points on
MMLU-Redux, OpenBookQA, ARC-C and C-Eval). The text baseline missed its prespecified target. The plan required the
fuser's margin over the two-stage text channel to lie in [3.3, 7.4] points; over the three sets where both modes ran
it is 7.47 points, above the upper target of 7.4. Fu et al.'s gap on the same three sets is 5.18 points (5.35 over
their four). The excess comes from the two-stage OpenBookQA score, 38.80 here against 44.00 published (500 items);
the C-Eval two-stage run was stopped for cost. The miss was recorded on 2026-10-19 as drift of a baseline and not a
fault of the fuser, and the recorded decision was to proceed, under the rule fixed beforehand that every delta is
taken against our own baselines. Matching the fuser's absolute scores does not validate the text baseline's
behaviour, and no claim here rests on the published text-channel numbers.

### A.4 Data

**Tier 0.** Four multiple-choice benchmarks were evaluated, and only two governed the control judgment: MMLU-Redux
(5,632 items) and ARC-Challenge (1,150) are the decision benchmarks. OpenBookQA (500) and C-Eval (12,342) are
reported and enter no decision, and C-Eval was dropped from the trained arms for cost. The multiple-choice E split
pools 19,624 items. The free-form E split is TriviaQA (17,944) plus NQ-open (3,610), 21,554 items, greedy decoding,
32 new tokens, exact match after SQuAD normalisation on the first line. Its prompt (an answer-only instruction with
three fixed few-shot turns) was changed after a pilot of 20 items had been read and was not pre-registered; the
split's prediction and four readings were registered before any number.

**Tier 1 and 1b.** A synthetic generator produces 2,000 keys with values 0-9 (tier 1) or 0-99 (tier 1b). B's literals
are 0-99, with 1-2 operators in training and 3-4 in held-out templates. 20% of keys are held out of every joint row.
Sizes: 8,000 A rows, 50,000 B rows, 40,000 joint rows for training; test splits of 2,000, with 1,000 for the
held-out-key-and-template split. The decisive split is the 2,000 joint rows on held-out keys, which only A knows;
the marginal floor there is about 0.05. The plan's 10,000 keys were cut to 2,000 because a 0.6B fine-tune sat at
chance on 10,000 for 7.7 epochs.

**Tier 2.** Corpus A is 2,000 people with 3 of 8 relations each (6,000 facts), every object an entity of corpus B.
Corpus B is 2,000 entities (800 organisations, 600 cities, 600 people) and 5,400 facts. B names are 1-4 tokens.
Training rows: 18,000 for A, 16,200 for B, 12,792 joint. The validation split (908 rows) is the only split any arm
may select or stop on. The design split is 1,788 rows through 400 held-out people. The confirmation set was drawn
from fresh random streams after the design runs, leaving earlier files byte-identical: 1,804 joint chains through
fresh people, 1,000 matched and 1,000 mismatched distractor rows, and a confabulation set of 2,000 chains, 1,000
through fresh people and 1,000 through people nobody was trained on, whose answer is "unknown".

**Tier 3.** CLEVR CoGenT with 60,000 / 1,000 / 3,000 question rows, and an attribute test of 1,283 rows on 1,146
held-out scenes. Question-only copies serve as the blind control.

**Tier 4.** Eight domains share one schema (40% people, 30% organisations, 30% cities; four facts per entity) with
700 entities each. Objects are drawn uniformly over all eight domains, so 7/8 of facts cross domains. The N-world is
the first N domains, so each specialist trains once. Each fact appears in 3 phrasings and 2 inline contexts; each
domain adds 10% extra rows answered "unknown" and holds out 1,000-row tests on a held-out phrasing and inline, plus
50 unknown entities. These two 1,000-row files per domain are the recall files: their phrasings are held out from
fitting, but training runs stop or select on them (A.5), so they are not an independent confirmation set. Per N: 770 joint training chains per ordered pair (1,540 / 9,240 / 43,120 at N = 2 / 4 / 8),
25% of them 3-hop; 1,000 validation chains; 2,000 2-hop and 1,000 3-hop test chains at N = 4 and 8 (1,656 and 624 at N = 2); a confabulation set of 3,000
(1,500 known, and 500 each with an unknown entity at hop 1, 2 or 3); and a 1,000-row calibration-validation set,
half unknown, used only to choose T.

**Post-registration data changes at tier 4.** The retrained specialist set adds a further 20% of "unknown" rows on
its own random stream, three times the original 10% (derived). It was a PI-approved revision made after the tier
4 pre-registration and is the paper's primary set for the AURC (selective prediction) comparisons; the original set,
the one the pre-registration covered, is the robustness row. The update
event re-draws 10% of one domain's 2,800 facts (280) and adds 500-row tests of changed and unchanged chains.

### A.5 Training recipes

| arm | recipe | budget, seeds | selection or stop rule |
|---|---|---|---|
| C2C C, S, N | 50k OpenHermes samples, 1 epoch, batch 1 with 256-step accumulation, 192 optimizer updates (49,075 micro-steps; the "195" in the experiment record was the pre-run estimate) | about 12 GPU-h per seed, seeds 42-44 | none stated |
| C2C L768, L32 | same data and 192 updates | 7.4 and 6.9-7.7 GPU-h (seeds 42-43; seed 44: L768 8.4 h including evals, L32 not recorded) | none stated |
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
| tier 2 gates (H3) | gates only, joint plus distractor rows, 3 epochs, lr 1e-3 | 0.083-0.084 GPU-h per seed | validation split |
| tier 2 C1, C1-CoT | 1.7B LoRA r256, lr 1e-4, batch 64 | budget (ii) 1.86 GPU-h; C1-CoT seeds 42-44 | validation split |
| tier 4 specialists | full fine-tune (fp32), batch 128, lr 5e-5, cap 0.6 GPU-h | 0.117-0.264 each (sum 1.404); retrained 0.116-0.437 (sum 1.859) | stop when the domain's own recall files reach inline 0.95 and held-out phrasing 0.85 (all 1,000 rows of each, checked every 100 steps) |
| tier 4 routers | full fine-tune, lr 5e-5, 5 epochs | 0.059 / 0.203 GPU-h at N = 2 / 4; 0.7031 budget at N = 8 (fp32), seeds 42-44 | none stated |
| tier 4 1.7B, matched budget | LoRA r256, lr 1e-4, batch 64 | S(N) = 0.5548 / 1.0796 / 2.1074 GPU-h; 3 seeds at N = 8 | chain validation accuracy (pre-registered); best and final kept |
| tier 4 1.7B, recall-first rerun | the same runs | 8.1 GPU-h in total | monitored recall bar first (500 rows of each recall file at each scheduled check), chain validation as tiebreak |
| tier 4 1.7B, constant-epoch | N = 2 trained to the bar (cap 3 GPU-h) fixes 5.9 epochs; N = 4, 8 at that count, joint chains capped at 1,540 | 3 seeds at N = 4 and 8 | monitored recall bar first (all 1,000 rows of each recall file at each scheduled check), chain validation as tiebreak |
| tier 4 4B | LoRA r256, gradient checkpointing; 11,797 steps, 4.5 epochs | 9 GPU-h cap; 1 seed | stop at the monitored recall bar (never fired); a checkpoint saved at S(8) |


Budget (ii) at tier 2 is the two confirmation specialists, 0.340 + 1.516 = 1.86 GPU-h. C7 is matched in parameters
and data; its GPU-hours are recorded, not matched. Tier 1b step arms ran on an uncached step path and tier 2 on a
cached one, so their GPU-hours do not compare unadjusted.

Batch sizes the table omits: 128 for the tier 2 B specialists (B, B2, B3r), the tier 2 trained bridge, the H3 gates
and the tier 4 routers; 64 for the 4B generalist, in one optimiser step without accumulation. LoRA alpha, dropout
and target modules are the same for every LoRA arm and are given in A.2.

Recall-first selection, used by the rerun and the constant-epoch series, ranks the checkpoints evaluated at the
scheduled checks (every 1,000 steps; every 500 in the N = 2 run trained to the bar). Each domain has two bars, the specialist's held-out-phrasing and inline accuracy minus 0.02. A
checkpoint that meets every bar ranks above any that does not, and chain validation accuracy orders the
checkpoints that meet them. When no checkpoint meets every bar, the one whose worst shortfall against the bars is
smallest is chosen, with chain validation accuracy as the tiebreak. This is how the N = 2 rerun's checkpoint (step
1,000) was picked.

**Monitored recall selection (stated 2026-12-05, after independent audit 2).** The recall bar is not read on an
independent confirmation set. The same two files per domain, the held-out-phrasing test and the inline test (1,000
rows each), serve four purposes. (1) Each specialist stops training when its own two files reach 0.95 and 0.85, and
the specialist's accuracy on them, minus 0.02, defines the bar. (2) The constant-epoch generalist evaluates all
1,000 rows of every domain's two files at each scheduled check and uses them in checkpoint selection. (3) The
recall-first rerun of the matched-budget runs uses the first 500 rows of each file at each check. (4) The reported
recall, the pass or fail against the bar, and the crossing step behind G are read from the same files and the same
scheduled checks. The one-hop phrasings in these files are held out from fitting, so no model was trained on those
rows; but the qualifying recall result of a generalist is a monitored selection criterion, and no recall file
exists that no run stopped or selected on. "G" and "the crossing" therefore mean the first observed crossing on
the monitored recall files at a scheduled evaluation, which is how they are worded from here on; the crossing is
not independent evidence that recall generalises. The joint chain test files are distinct from the recall files and
are not used for selection; chain validation accuracy, the tiebreak, is read on a separate validation file.

### A.6 Evaluation and statistics

**Seeds.** Three seeds is the minimum; seeded arms are reported as mean [min, max]. Arms with a bimodal gate run five
seeds and are reported per seed with the fraction that opens. At tier 0, C, S, N, L768 and L32 have three training
seeds each; L32-full has one, below the minimum; A, E and T are single greedy evaluation runs. "Seed" names
different sources of variation in different experiments, and each range says which: training seeds (trained arms;
at tier 4 each specialist set, original and retrained, has one training seed per domain, and the 1.7B generalists
have three training seeds per schedule at N = 8, three on the constant-epoch schedule at N = 4 and one per schedule
otherwise: of the nine reported 1.7B runs at N = 8 one passes the monitored recall bar, one of three on the
constant-epoch recipe, and the seventeen 1.7B runs with chain-test files span N and schedules); router seeds (tier
4: three at N = 8, one at N = 2 and 4); data seeds (the 7B check: the same 3,000 questions under
three passage assignments); passage and shuffle seeds (E3); fit seeds (E2); derangement seeds (shuffled controls). A
range over seeds is not a bootstrap interval, and a bootstrap interval for a training-free arm or for one trained
checkpoint conditions on the trained models and carries no training-seed variance.

**Standard errors (tier 0).** Per-benchmark binomial SE is 100 sqrt(p(1 - p) / n) points; an unpaired difference
uses sqrt(se1^2 + se2^2); a difference is called resolvable above 2 SE. The matched-minus-mismatched difference (A
against E) uses a paired SE from discordant pairs: the pooled +0.18 points carries one paired SE of 0.12, which is
not a 95% interval. A control "matches" if its seed mean is within 2 points of C on both decision benchmarks. This
registered rule is a point criterion on seed means and has no interval clause; the interval-based non-inferiority
analysis at the same 2-point margin was added post hoc (2026-11-28), after the point estimates were known. Every
delta is against our own baselines. The binomial SEs describe item sampling for one run of one arm. Whether a
difference between arms is resolved at the 2-point margin across training seeds is read from that post hoc
analysis instead: a paired item bootstrap with the checkpoints fixed, then intervals that add the seed-to-seed
variance, pooled over arms or per arm (Section 1, "Resolution and seeds" and "Non-inferiority test").

**Bootstrap intervals (tiers 1, 2, 4).** Training-free arms have no seed variance and carry a 95% bootstrap interval
with resampling clustered on the key (tier 1), the person (tier 2) or the subject (tier 4), since items sharing a
cluster fail together. Differences between arms are paired on identical items; AURC differences use the paired
clustered bootstrap. All intervals are percentile intervals from a resampler with a fixed seed, with the same
cluster draws on both sides of a paired difference. The number of draws is 1,000 for the tier 1 table; 2,000 for
the tier 2 confirmation accuracies and their paired differences; 1,000 for every AURC and AURC difference at tiers
2 and 4 and in the 7B check, except a 300-draw run for the second writer seed at T = 1; and 200 for the exploratory
tier 2 temperature sweep. The result files do not record
the draw count; these are the values set in the scripts and stage files that produced them. An interval for a paired
difference that includes zero is reported as not resolving a difference; it is not read as equivalence, and no
equivalence margin was registered for any AURC comparison.

**Rounding.** Every printed value is rounded once, from the unrounded value or from counts. Values exactly on a .5
boundary at the printed precision are rounded half up (toward the larger value).

**Accuracy and interference.** Accuracy is exact match (tiers 1, 2) or chain accuracy (tier 4). Interference is the
reader's accuracy on its own task with the bridge minus the reader alone. At tier 4, handoff error is 1 minus
accuracy under oracle routing and routing error is oracle accuracy minus router accuracy.

**AURC (defined once, here).** Items are ranked by a confidence score and the system abstains from the least
confident first. Risk is 1 minus selective accuracy; AURC is the area under risk over coverage, and lower is better.
AURC is selective risk integrated over coverage (Geifman et al., 2019): it depends on the arm's accuracy and on how
the score orders its errors relative to its correct answers, and it weights confident failures heavily (Traub et al.,
2024). When the score changes and the answers do not (a gate comparison on fixed outputs), an AURC difference reflects
the ordering alone, and only there does this appendix speak of error ranking. When the channel changes, accuracy
changes too, so a lower AURC is not by itself better discrimination; AUROC of the score for correctness, with ties
counted one half, is reported beside it where discrimination is meant (Jaeger et al., 2023). It is not a measure of probability calibration, and the reliability of a predicted
probability was not measured in any experiment here. Applied to confidence, "calibration" is used in this appendix
only for temperature selection (the calibration-validation set, the 7B calibration split, T*). Under a random
ordering the expected AURC is close to the overall error rate, so a reference of "chance" for an AURC must name the
accuracy it goes with.
The score is the reader's margin for the soft arm and the writer's name log-probability for C6-tau. Two comparator
scores were selected on the rows they are scored on. At tier 2, C6-tau's score is the best of five writer scores by
AURC on that same set (all within 0.006); the selection favours the text arm, which is conservative for the soft
arm. At tier 4, the generalist's confidence score is the best of twelve candidates (four answer segments by three
statistics), chosen by the lowest AURC against correctness on the scored rows themselves, before the bootstrap. It
is the retrospectively best score on those rows, which favours the generalist as a comparator; its interval
conditions on the selected score, and nothing is claimed about how that choice would transfer to new rows. The
confabulation threshold is the reader's median correct margin on its own test (9.11 for B2).

**Temperature.** At tier 2, T was chosen from {0.5, 0.7, 1, 1.5, 2, 3} by validation accuracy with ties going to
T = 1, as pre-registered; it chose 0.5, where the soft arm's AURC on the confabulation set (0.303) is the highest of
the registered grid values that were later scored (0.5 to 2). At tier 4, T is chosen per N from
{0.5, 0.7, 1, 1.5, 2} by AURC on the calibration-validation set: T = 2 at every N on the original specialists and
1.5 / 1.5 / 2.0 on the retrained set. The tier 2 re-score at T* used two-fold cross-fitting over people; both folds
chose 1.5. The exploratory tier 2 sweep, run post hoc on the confirmation split, scored T = 0.1, 0.2, 0.3, 0.7, 1,
1.5 and 2 beside the registered 0.5. The T* re-score chose among those eight values by the lowest AURC of the soft
arm gated on the reader's margin, with ties going to the lower T; the registered grid's T = 3 was not among them.
Tier 2 has no validation split with unknown people, so on the confabulation set the people were split in half
with a fixed seed and each half was scored at the T chosen on the other half. On the joint confirmation split T* is
the value chosen on the whole confabulation set, a disjoint file; it is also 1.5. Cross-fitting keeps a person's
responses out of the T selection for that person's fold. It does not make the T* comparison a registered one: the
decision to select T by AURC was taken after the confirmation results at the registered T = 0.5 had been examined.
The two tier 2 results are therefore reported separately. *Registered* (T = 0.5, confabulation set, 2,000 chains):
soft / reader minus text / writer AURC is +0.125 [0.105, 0.146], text better. *Exploratory* (cross-fitted T* = 1.5,
same rows): -0.015 [-0.033, +0.001] (unrounded -0.0154 [-0.0326, +0.0007]), which does not resolve a difference.

**Compute and cost.** Matched compute is GPU-hours, not steps. Parameter costs are stated as a percentage of 2N, the
pair's total parameters. The break-even is stated for two scenarios, with S the modular build, G the generalist's
GPU-hours to the first observed crossing of the monitored recall bar (A.5), b one modular update, and each
generalist update modelled as a full rebuild at G. *Generalist build sunk:* the generalist exists and only the
modular system must be built; after K later changes the modular route has cost S + K b and the generalist route K G,
so K = S / (G - b). *Both from scratch:* the generalist's first build is charged too; the routes cost S + K b and
G + K G, so the break-even number of later changes is K' = (S - G) / (G - b). At N = 8 on the original specialist
set, with S = 2.1074, b = 0.485 and the one generalist seed with an observed crossing (G = 1.716, prorated from the
original run as 2.819 x 7,000 / 11,500; the reconstructed trajectory's own trainer clock reads 1.725), K = 1.71 and
K' = 0.32; at that seed's selected endpoint (2.819 GPU-h) K = 0.90. On the retrained set (S = 2.562) the same G
gives K = 2.08 and K' = 0.69 to the first crossing and K = 1.10 to the endpoint; at the endpoint S is below G on both
sets, so K' is negative there (the modelled modular build is cheaper before any change). With the reconstruction's
1.725 in place of 1.716, K is 1.70 / 2.07 and K' 0.31 / 0.68 (original / retrained). Both are conditional modelling, not a measured
comparison: G comes from the generalist's original training on unchanged facts, two of three N = 8 seeds have no
observed crossing and enter only as bounds, the common b at N = 2 and 4 is assumed from N = 8, and incremental
adaptation of a generalist to changed facts was not measured in this record (main paper, Limitations, "Subsequent
work"). The one measured update is the N = 8 modular one: b =
0.485 GPU-h (0.4646 for the changed specialist, 0.0204 for the router refit), after which the changed-fact chains
were checked.

*Withdrawn, 2026-12-05 (independent audit 2; PI decision 8):* the tier 1 and tier 2 "K = 1" figures are withdrawn as
update break-evens. They used b = the bridge's own retraining only (0.43 GPU-h at tier 1; 0 at tier 2, where the
handoff trains nothing) and set G to S + b by the matched-compute design, so K = 1 was an identity and not a
measurement; an update that changes a specialist's facts would also have to charge that specialist, as the tier 4
update does. The lower-tier update costs quoted with them (0.56 / 1.47 GPU-h at tier 1, 0.340 / 1.516 at tier 2) are
sums of existing component training times, not measured updates: no fact was changed and no answer was re-checked
at those tiers.

**Prompt templates.** Questions and targets are produced by the per-tier data generators released with the code;
the C1-CoT target format is given in A.1. The templates are quoted in A.8.

### A.7 Pre-registered and exploratory claims

Pre-registrations were committed before the numbers they predict, with exceptions. Each exception is named in the
row of the claim it affects and all are collected in "Chronology exceptions and clarifications" after the table.
"PI revision" marks work added after a pre-registration with the PI's approval and reported as post hoc (the tier 4
README's heading for it is "Owner revision"). Each row gives the evidence status (registered, amended, post hoc,
exploratory or void), whether a criterion was a point criterion or an interval criterion, and which seeds vary. The
claim column was reworded on 2026-12-05, after independent audit 2, to state what each result supports; the
registered texts in the experiment records are unchanged, and a historical label that the audit questioned is kept
in quotation marks beside the observed estimate.

| claim | status | dated source |
|---|---|---|
| (1) C2C controls recover 65-129% of the 10% fuser's gain without the sharer or its content (three training seeds per arm; denominators are the 10% fuser's gain on each decision benchmark) | Registered point criterion on the seed means: every control within 2 points of the retrain on the decision benchmarks; all pass. The registration has no interval clause. The percentage is a descriptive summary. The interval-based non-inferiority analysis at the same margin was added post hoc (2026-11-28), after the point estimates were known: across seeds it holds on MMLU-Redux for self-fusion, the rank-32 LoRA and the train-time shuffle, and on ARC for the rank-32 LoRA only, under a pooled seed variance (inconclusive elsewhere, not failed); the rank-768 LoRA is not shown non-inferior on MMLU-Redux. Three seeds per arm; the third seeds of C, L768 and the train-time shuffle (and its second) were run after the freeze, 2026-11-28 to 11-30 | c2c "Phase 0 capacity controls", 2026-10-18; `experiments/c2c/equivalence.json`; `scripts/analysis/c2c_equivalence.py` |
| (1) Item-level transfer +0.18 points (one paired SE 0.12, not a 95% interval) of a +10.55 point gain, pooled over 19,624 items of four benchmarks, one greedy run per arm | Arm E pre-registered with the controls. The free-form split was pre-registered with a null prediction, which holds (pooled +0.02, SE 0.06, 21,554 items); its prompt was changed after a 20-item pilot and the change was not registered | 2026-10-18; commit `f1aabab`, 2026-11-04 |
| (2) In the digit task the tested prompt-pass probes read the first digit at 0.90 and the second at 0.10-0.14 (chance 0.10) | Diagnostic, run to explain a failed decode on held-out keys; no prediction was written before it. A statement about these probes, positions and digit targets in one task; it sets no bound on other readouts, layers or architectures | t1 "Training-free pipeline and what A actually exposes" |
| (2) One writer step raises the second digit's probe accuracy to 0.917 | Registered go rule (step probe at least 0.5), passed at 0.917; the number is a digit readout, not bridge accuracy. The teacher-forcing prediction of 0.60-0.66 per seed failed (0.49-0.564, five training seeds) | t1 "Phase 1b: writer steps", 2026-10-26; "gate-opening bimodality", 2026-10-27 |
| (3) Soft handoff composes at 0.944 [0.931, 0.957] between the tested same-base specialists, with no trained bridge | Registered (F1-F4), confirmed on a fresh split (1,804 chains, 400 people; person-clustered interval, no training-seed variance). The arm was designed after the trained bridge missed. The specialists themselves are trained; "nothing trained" refers to the handoff | t2 "C3 fix arm: pre-registration", 2026-10-29 |
| (3) Trained mid-layer bridge reaches 0.112 | Pre-registered prediction missed on all 5 seeds | t2 "Pre-registration", 2026-10-29 |
| (4) No reproducible joint advantage on chain accuracy and one-hop recall at matched training cost. At N = 8, trained-router text scores 0.947-0.964 on 2-hop chains (three router seeds, both specialist sets); the one 1.7B training seed with an observed crossing of the monitored recall bar scores 0.888 at that crossing and 0.954 at its selected endpoint | Registered parity prediction (Q6: within 0.03 wherever the matched-budget 1.7B passes recall) had no N to apply to and was reported descriptively; the composed side's predicted accuracies hold. The scores compared here come from different selection rules, checkpoints and costs (constant-epoch series and retrained specialists, both PI revisions, post hoc). No equivalence test was registered or run; nothing here is read as a tie | t4 pre-registration, commit `39253cb`, 2026-11-01; `freeze/tier4/compose{,_u}/rc_router-n8-*.json`; `experiments/tier4/cross7000/c1calib_e_n8_s44_step7000.json` |
| (4) Soft / reader has lower AURC than C6-tau at each tested N on confabulation chains (selective prediction; not a calibration claim) | Registered in the opposite direction (Q8: C6-tau at least as good, by 0.005-0.02); Q8 fails at every N. Soft / reader is not the lowest-AURC arm among all scored arms: on the retrained set a combined-rank gate on the soft channel reads 0.0385 against 0.0433 at N = 8 and 0.0314 against 0.0323 at N = 4, differences whose paired intervals include zero (post hoc) | same, 2026-11-01; `freeze/tier4/compose_u/rc_oracle_n{4,8}.json` |
| (4) Text / writer minus soft / reader AURC of 0.053-0.063 (retrained set, oracle routing, confabulation set: 0.0627 / 0.0533 / 0.0568 at N = 2 / 4 / 8; 0.03-0.06 with trained routers) | Post hoc: measured on the retrained specialists (PI revision). The registered original set gives 0.11-0.14 (0.112 / 0.135 / 0.128). One specialist set each, no training-seed variance; subject-clustered paired intervals exclude zero at every N | t4 "Owner revision", "retrained specialists"; `freeze/tier4/{compose,compose_u}/rc_oracle_n{2,4,8}.json` |
| (4) Both the channel and the confidence score contribute in the fixed-gate comparisons; the difference has no unique split between them | Post hoc: eval-only 2x2 and combined-gate arms, and the generalist's AURC from the constant-epoch series (PI revision). Post hoc, exploratory (independent audit 2): with both channels gated on the reader's margin, soft minus text AURC on the retrained set is -0.0352 [-0.0484, -0.0224], -0.0246 [-0.0335, -0.0148] and -0.0211 [-0.0337, -0.0079] at N = 2, 4, 8 (the same 1,000 subject-cluster draws). A two-factor difference depends on which factor is held fixed, so the earlier "half channel, half gating" reading is withdrawn | t4 "The 2x2", "Limitations stated"; `experiments/per_item/tier4/retrained/rc_oracle_n{2,4,8}.jsonl.gz` |
| (4) No support for the predicted growth of the AURC gap with N | Registered prediction of growth; fails. The numbered prediction is (Q2). Its comparator is C6-tau against the generalist's own confidence, not soft against text, and it fails as stated; its registered reading rule also asks for the gap at matched accuracy (see "Chronology exceptions and clarifications", item 2). No numbered prediction registers growth of the soft arm's difference from gated text: (Q8) predicted the opposite ordering, by 0.005-0.02 at every N. A failed directional test is not evidence that the gap is constant. For the registered pairing (matched-budget generalist, original specialists) the gap is +0.016 [-0.023, +0.068] at N = 2 and +0.003 / +0.038 / +0.024 at N = 8 (mean 0.022 against a threshold of 0.061): unmet (registered; descriptive, because this generalist fails the one-hop recall bar at every N). (Q2) also registered a reading rule, the gap at matched accuracy (the coverage where the two arms' selective accuracies cross); it was not reported with the original results. Recomputed from the stored per-item rows on 2026-12-05, after all other tier 4 outcomes were known: for the registered pairing the crossing coverage is 0.620 [0.544, 0.708] at N = 2 and 0.536 / 0.486 / 0.518 at N = 8; the registered text does not define a unique gap at the crossing, so none is reported as registered. The historical verdict (fails as stated) rests on the growth rule and is unchanged. Post hoc: one pairing that the original analysis scored on seed 42 only, the constant-epoch generalist against the retrained specialists, satisfies the arithmetic of the growth rule when all three N = 8 seeds are paired (+0.050 [+0.027, +0.076] at N = 2; mean 0.101 at N = 8 against a threshold of 0.074, all three intervals above zero). It is neither the registered generalist nor the registered specialist set, it was assembled after every other outcome was known, every generalist in it except N = 8 seed 44 fails the recall bar, and the mean is carried by seed 43 (confabulation accuracy 0.417; without it the mean is 0.068, below the threshold). So "the gap does not grow with N" holds for the registered pairing and not for every pairing on record | t4 pre-registration, 2026-11-01; t4 "Predictions" (Q1), (Q2); `experiments/per_item/tier4/generalist/c1calib*.jsonl.gz` and `experiments/per_item/tier4/{original,retrained}/rc_oracle_n{2,8}.jsonl.gz` (arm `c6`, split `n{N}_confab`; paired, subject-clustered, 1,000 draws) |
| (4) Under the tested tail perturbations, the identity of the alternatives had little resolved effect on oracle confabulation AURC; it did affect accuracy at N = 8 (0.886 intact, 0.859 permuted, 0.854 flattened) | Exploratory, evaluation only, added 2026-11-28 after the tier 4 pre-registration with no registered prediction. One specialist set (retrained, seed 0), oracle routing, the selected T per N; 1,000 subject-clustered paired bootstrap draws. Not repeated with trained routers, other seeds or tier 2 | t4 "Entropy against identity in the soft handoff", 2026-11-28; `experiments/tier4/entropy_diag.json`; `scripts/analysis/tier4_entropy_diag.py` |
| (4) At 7B / 8B on real 2-hop questions the registered cross-model comparison did not resolve a channel advantage; reader-based ranking lowered AURC in both channels | Registered before any run on the real models (quantities, preconditions, decision rule, predictions), with two scorings. Primary (unknown-aware: on a withheld row "unknown" counts as correct), D = soft / reader minus the registered text bar: -0.0155 / -0.0099 / +0.0052 on data seeds 0 / 1 / 2 (mean -0.0067), every interval including zero. Secondary (gold-only: every row must match gold, and an explicit "unknown" is an abstention that is wrong at full coverage): mean D -0.0957 (-0.0915 to -0.1031), every interval excluding zero; the experiment record attributes this to the text bar's abstentions being scored wrong, since soft / reader and text / reader are close under that scoring. The registered joint decision for the channel is "unchanged". G_text and G_soft (reader margin minus writer confidence within a channel) are -0.103 to -0.120 and -0.103 to -0.123, every interval below zero. Nothing trained; one model pair; the same 3,000 test rows under three data seeds (passage assignment), not three samples of questions. The T grid was extended on the calibration split, as the pre-registered rule requires when T* is at the grid's edge; one engineering deviation (a reader batch halved for memory). The prediction for T* missed. The same-model replication (P2) is void at its precondition | `experiments/scale7b/README.md` "Pre-registration", "Run log", 2026-11-28 and 2026-11-29; `experiments/scale7b/results/p1/` |
| (4), (5) The seed-44 generalist scores 0.888 at its first observed crossing on the monitored recall files at a scheduled evaluation (step 7,000; 1.716 GPU-h prorated from the original run, 1.725 on the reconstructed trajectory's trainer clock) and 0.954 at its selected endpoint (2.82 GPU-h) | Post hoc reconstruction of one training seed to its crossing step (2026-11-28): the job resumed training from step 4,000 and was not a re-evaluation only; its logged losses and evaluations are identical to the original run's where they overlap. One seed. The crossing is a monitored selection criterion with no independent confirmation set (A.5) | t4 "Seed 44 at the recall-bar crossing step", 2026-11-28; `experiments/tier4/cross7000/c1calib_e_n8_s44_step7000.json` |
| (5) One measured modular update at N = 8 took 0.485 GPU-h (changed specialist 0.4646 + router refit 0.0204). The generalist rebuild figures (1.7 GPU-h to the first observed crossing, 2.82 to the endpoint) are conditional modelling | Update event measured as designed: one domain change, the changed-fact chains re-checked. The generalist figures come from the constant-epoch series (PI revision) on unchanged facts; no generalist was updated, and incremental generalist adaptation was not measured in this record (a later, separate follow-up: main paper, Limitations, "Subsequent work"). The update cost is prediction (C4) of the cost-scaling branch, which was not the recorded branch: "b about 0.4 GPU-h (one specialist retrain + router refit): predicted 0.25-0.45". The measured 0.485 lies outside the written range 0.25-0.45. The historical reading in the experiment record, "(C4) b about 0.4: measured 0.485, holds", scored it against "about 0.4" and is preserved as such; (C5) covers the break-even. The tier 1 and tier 2 K = 1 update break-evens are withdrawn (A.6) | t4 "Predictions", "Domain update event", "Owner revision"; `freeze/tier4/b_of_n8.json` |
| (5) Per query at batch 128, composed text is faster than or close to the 1.7B at N = 2 and slower at N = 8 (corrected 2026-11-30) | Registered prediction (C7): composed 1.5-2.5 times the 1.7B's wall-clock per 2-hop query and under the 4B's. Seconds per query, batch 128, one RTX 6000 card per run, model loading outside the timer: composed text 0.0105 (oracle) and 0.0147 (trained router) at N = 2, 0.0246 and 0.0288-0.0294 at N = 8; 1.7B 0.0122-0.0141 over 17 files; 4B at N = 8 0.0177. The predicted ratio does not hold at N = 2 (0.7 to 1.2) and holds at N = 8 (1.7 to 2.4); "under the 4B's" fails at N = 8. This is amortised batch throughput, not interactive latency. The earlier "fails in the favourable direction" rested on a generalist timing that is not in the committed files | t4 "Break-even", predictions (C7), 2026-11-01; `experiments/tier4/timing_per_query.json` |
| (5) On two of three N = 8 generalist seeds no crossing of the monitored recall bar was observed within the run, so a build comparison there is a bound, not a measurement | Post hoc: G from the constant-epoch series (PI revision); "cheaper to build" is not claimed | t4 "Owner revision", "Break-even" |
| Two learned gates failed | Dead gate: observed, then a pre-registered fix (opens 5 of 5). Saturated gate: half-open and balanced follow-up arms both re-saturate | t1 2026-10-27; t2 "Gate rule and H3 balanced arm" |
| The inhibition hypothesis failed | Pre-registered (H1-H5): H1, H4, H5 hold, H2 misses, H3 fails with the signal present. The first reading was wrong and was corrected 2026-10-30 | t2 "H3 with two gates: pre-registration", 2026-10-29 |
| (4) The reader-size ladder: gating on the reader's margin gives the lower AURC at every rung; neither explanation of the tier 2 difference met its criterion; a feasibility observation | Exploratory, with readings fixed before any run; every rung fails the main check's P-a (0.60), so the per-rung result files say void and the ladder is read under its own rule (rungs, the 0.30 interpretability bar, the two readings, predictions). Nothing trained; four rungs, three data seeds each. The two 0.6B-reader rungs fall below the bar and are not interpreted. The recorded prediction ("context explains it") did not meet its criterion | `experiments/scale7b/README.md` "Reader-size ladder" and "Ladder result", 2026-11-29 |
| A training-free gate on the reader's confidence recovers matched-distractor accuracy (R2 minus R0 +0.372 [0.340, 0.403]). The graded gate exceeds selection on the registered score J by +0.002 [-0.001, +0.005]: superiority unresolved (the historical label for this outcome is "inhibition equals selection"). Peer arbitration by mutual inhibition is not supported. The message is one-way (dual-signal gating); the peer setting is an output-level ensemble | HI-2 and HI-4 are superiority tests, each requiring an interval above zero; neither is an equivalence test and no equivalence margin was registered. HI-2 (two directions beat one): J(R3) minus max(J(R1), J(R2)) = -0.0002 [-0.002, +0.002], not met. HI-4 (inhibition is more than selection): J(R3) minus J(R-pick) = +0.002 [-0.001, +0.005], not met; its failure triggers the registered label "inhibition equals selection", which is kept as the historical label and means only that superiority was not shown on this sample. J is the equally weighted mean of accuracy on two populations. AURC on the confabulation set: registered HI-5 is R3 minus R0, -0.0765 [-0.0903, -0.0631]; the writer-signal increment R3 minus R2, -0.078 [-0.092, -0.065], is post hoc, as are the other paired AURC comparisons between arms (`aurc_pairs_posthoc.json`). Pre-registered before any number (definitions, arms, Q-gates, HI-1 to HI-5, HP-1, HP-2, readings, predictions); the selection was committed before the test split was opened. Nothing trained: one tier 2 specialist pair, three derangement seeds per shuffled control, person-clustered bootstrap, and the peer setting repeated on two tier 4 pairs. The confabulation-AURC observation for the writer's direction is outside the decision rule. Predictions: HP-1 was wrong | t2 "Two-way inhibition: pre-registration" and "run log", 2026-11-29; `experiments/tier2/inhibition/` |
| A sequential soft round trip (A to B to A): the pooled accuracy of 0.978 on the primary specialist set (0.992 with gold names) was already known at registration; the newly registered one-way and shuffled controls show that each direction carries task information; superiority of the soft message over sending tokens was not demonstrated (soft minus argmax -0.0080 [-0.0255, 0.0000] on the primary pair, the H-R5 contrast; the run log's historical note reads "the soft channel adds nothing over tokens here"); the registered 0.05 point criterion passes on the primary pair only (-0.014 [-0.038, 0.000]) and the original pair does not demonstrate noninferiority to gold (-0.0625, that is -39 / 624, [-0.1183, -0.0185]: an accuracy loss whose interval straddles the -0.05 margin) | Registered before any new number (arms, preconditions P-a to P-c, H-R1 to H-R5, predictions). Exposure: the pooled soft, argmax and text accuracies on the split were already known and the registration says so, so H-R1, H-R4 and H-R5 were written with the pooled outcomes in view; H-R2, H-R3, the preconditions and everything split by owner order were not. H-R1, H-R4 and H-R5 are point-estimate criteria (the plan gives no interval clause for them); the intervals are reported beside them and decide nothing. Nothing trained; tier 4 N = 2, 624 three-hop chains, oracle routing, three shuffle seeds, subject-clustered paired bootstrap. Preconditions hold on both sets. Primary: all five hold, H-R3 against its prediction. Replication: H-R1 and H-R4 fail. The reading of the replication failure is post hoc | t4 "Reciprocal handoff (A to B to A): pre-registration" and "run log", 2026-11-30; `experiments/tier4/reciprocal.json` |
| (4) N-best whole candidates do not beat the soft mixture on AURC; the AURC gain over argmax showed no resolved dependence on which alternatives are sent, while intact alternatives recovered some answers (71 of 157 eligible known rows across N at k = 3) | Registered before any number (arms, candidate and weight rules, the precondition, H-N1 to H-N4, predictions). Nothing trained; N = 2, 4, 8, one specialist set, oracle routing primary, three shuffle seeds, subject-clustered paired bootstrap. Precondition held; H-N1 and H-N3 fail, H-N2 and H-N4 hold; one of four predictions right. The earlier reading that the gain comes from the weights alone was ours, not registered, and is not claimed as a causal attribution. Tier 2 was not run (stated in the pre-registration) | t4 "N-best whole candidates: pre-registration" and "run log", 2026-11-29 / 30; `experiments/tier4/nbest.json` |
| (2) No tested single-pass readout of a whole multi-token name reached the 0.90 criterion (E2, closed 2026-12-03; Appendix B.2). Registered precondition: 0.045-0.052. Under the post hoc amended gate, among held-out rows with eligible identities (684 / 686 / 688 of 908 rows, fit seeds 0 / 1 / 2), the primary readout identifies 294 / 285 / 295 (0.430 / 0.415 / 0.429) | Pre-registered (precondition, arms, H-V1 to H-V4), with amendments 1 (logistic identity probe) and 2 (splice length) committed before run 2 and before any vec-arm number. The precondition (identity >= 0.90 on every seed) failed twice: run 1, 0.010-0.014, a build that departed from the spec and is kept on record; run 2, 0.045-0.052. Void: no arm and no hypothesis was tested. Follow-ups, each registered as descriptive before its numbers: the diagnostics D1-D7 (2026-12-02; the relation baselines added to them are post hoc) and the protocol fix (2026-12-03; candidates, grids, the first-token gate, baselines, shuffles, intervals and the reading table fixed first). Registered failure, preserved: no candidate passes the >= 0.95 first-token gate (A2's own head 0.9495 on seed 1's validation rows), reading "not recoverable by a control-passing readout". Post hoc: amendment 1 of the protocol fix (2026-12-03; gate = the native head's accuracy on the same validation rows minus 0.01, per seed), made after validation identity results had been observed and before any held-out result of the protocol fix had been computed or inspected; no further threshold amendments. Under it the registered reading is "inconclusive" (the substantial-and-robust criteria are not met), which closes E2. Exploratory: the mid-layer reads and their relation-aware point estimates | t2 "Entity vector (E2): pre-registration", amendments 1 and 2; "E2 diagnostics (descriptive): pre-registration"; "E2 protocol fix: pre-registration", "amendment 1", "report"; "E2: consolidated findings and closure", 2026-12-02 / 03; `experiments/tier2/entity_vector/{pre,diagnostics,protocol_select,protocol_select_amended,protocol}.json` |
| Cache reuse for shared context: specialists collapse behind neutral text; in an exploratory comparison, base-encoded context recovers part of it (E3; Appendix B.7) | Pre-registered (precondition, arms, H-K1 to H-K4, predictions; the gated arm a PI addition). Precondition (own keeps 0.80 of its no-context accuracy) fails at every length, so the accuracy hypotheses H-K1, H-K3 and H-K4 are void; H-K2 fails at 800 tokens. The base-cache recovery and its two candidate mechanisms are exploratory; accuracy levels carry ranges over three passage-and-shuffle seeds, not bootstrap intervals and not weight seeds, while paired differences carry subject-clustered bootstrap intervals. Timing is reader-side prefill only; source prefill, transfer and end-to-end latency were not measured | t4 "Cache reuse (E3): pre-registration", 2026-12-02; `experiments/tier4/cache_reuse.json` |
| Vision tier cut at its precondition | Pre-stated bars, each before its number; the placeholder bars fail and G3 was not taken | t3, 2026-10-30 and 2026-10-31 |
| Superior quality at equal total training compute is not supported | Gate records, each reported separately. G1 passed on its registered criterion, which is set at the bridge's own budget (i): C3 0.731 [0.6975, 0.784] against C7 0.070 and C1 0.079 (three training seeds each, held-out keys). At matched total training budget (ii) C1 reads 0.752 [0.665, 0.7965] (experiment record) against the same 0.731, so the criterion's pass does not carry to equal total compute. G2 was a partial success: criteria 1 and 2 met with the claim revised, criterion 3 (the width comparison) superseded and never tested as registered, criterion 4 not met. G3 was not taken: the vision tier was cut at its step-0 precondition. G4 was signed as five readings. Listing G0 to G4 does not imply that every gate passed | t1 "G1 decision", 2026-10-26 / 27; t2 "G2 record", 2026-10-30; t4 "G4 reading", 2026-11-03, signed 2026-11-08 |


**Chronology exceptions and clarifications (2026-12-05, after independent audit 2).** The registered texts are in
the experiment records and are not edited. The sentences below are dated clarifications of what each registration
covered and of what was already known when it was written.

1. *C2C 2-point rule.* The rule registered on 2026-10-18 is a point criterion on seed means (a control matches if
   its seed mean is within 2 points of the 10% fuser on MMLU-Redux and ARC-C). The interval method (one-sided
   non-inferiority at the same margin) is post hoc, added 2026-11-28 after the point estimates were known. The third
   seeds of C, N and L768 were run after the freeze.
2. *Q2.* The registered comparator of (Q2) is C6-tau against the generalist's own confidence (the Q1 gap), not soft
   against text. Its registered reading rule also requires the gap "at matched accuracy (selective accuracy at the
   coverage where the two arms' accuracies cross)". That readout was not reported with the original results, which is
   a deviation from the registration. It was computed from the stored per-item rows on 2026-12-05, after all other
   tier 4 outcomes were known: for the registered pairing (matched-budget generalist, original specialists) the
   selective-accuracy curves cross at coverage 0.620 [0.544, 0.708] at N = 2 and 0.536 / 0.486 / 0.518 at N = 8, at a
   common selective accuracy of 0.81-0.84; above the crossing gated text has the higher selective accuracy, below it
   the generalist's confidence does. At the crossing the two accuracies are equal by construction, the crossing is
   not unique at N = 2 (a second sign change near coverage 0.16-0.18), and the registered text defines no threshold,
   so a matched-accuracy gap is not uniquely estimable and no registered verdict is attached to it. The grid (steps
   of 0.001 from coverage 0.05) and the choice of the largest crossing are operational choices made on 2026-12-05.
   A version of (Q2) restricted to generalists that pass the recall bar is not estimable (no N = 2 run and one
   N = 8 seed pass). No substitute readout is computed here and none is called registered; the historical verdict
   (fails as stated, on the growth rule) is unchanged.
3. *Update cost.* (C4), with its range 0.25-0.45 GPU-h, belongs to the cost-scaling branch, which was not the
   recorded branch (the recorded branch was quality). The measured 0.485 GPU-h lies outside the written range. The
   record's historical reading, that (C4) "holds" against "about 0.4", is preserved as a historical reading and is
   not restated as a registered pass.
4. *Gates.* The width comparison (G2 criterion 3) was superseded and not tested as registered; G2's partial success
   (criteria 1 and 2, with the claim revised) is reported separately from G1's criterion at the bridge's own budget
   and from G3, which was cut and not taken.
5. *Inhibition.* HI-2 and HI-4 are superiority tests. Their failure does not establish equivalence; the label
   "inhibition equals selection" is the registered name of the reading that HI-4's failure triggers. HI-5's
   registered contrast is R3 against R0; the R3 against R2 increment is post hoc.
6. *Reciprocal handoff.* The pooled soft, argmax and text accuracies were known at registration (and the
   registration says so). H-R1, H-R4 and H-R5 are point-estimate criteria. The new evidence is in the one-way and
   shuffled controls and in the split by owner order.
7. *E2.* The amended first-token gate is post hoc: it was written after fit-validation results of the selection
   step had been seen, including the selected setting's, and before any held-out result. The registered outcome
   under the original gate (no candidate passes) is preserved.
8. *Tier 2 temperature.* The T* comparison is exploratory: the decision to select T by AURC came after the
   confirmation results at the registered T = 0.5 had been examined (A.6).
9. *Tier 4 specialist set.* The retrained specialists and the constant-epoch generalists are PI revisions made
   after the tier 4 pre-registration; results on them are post hoc, and the original set is the registered one.
10. *Break-even at tiers 1 and 2.* Withdrawn as update break-evens (A.6).

### A.8 Prompt templates

All text below is quoted from the data generators and evaluation code. `{k}` is a key such as `K0017`, `{e}` an
arithmetic expression, `{E}` an entity or a phrase, and `\n` a newline.

**Common format (tiers 1, 2 and 4).** Every model, trained or frozen, sees one plain format with no chat template:

```
prompt:  <question>\nAnswer:
target:   <answer><eos>          (one leading space)
```

Inline-recall rows, which train the writer to continue a phrase with its value, use the bare text as the prompt.
The target follows with no separator at tier 1 and after one space at tiers 2 and 4. The loss is on the target
only. A row about an entity the model was never told about has the target `unknown`.

**Tier 1 and 1b.**

| rows | templates |
|---|---|
| A, one key | `What is the value of {k}?` / `{k} =` / `Recall the number stored under {k}.` / `Key {k} maps to which integer?`; held out for A's test: `Tell me {k}.` |
| A, inline recall | the key after one of the contexts (empty), `{o} + `, `{o} - `, `{o} * `, `({o} + `, `Compute: `, `What is `, where `{o}` is another key; the empty context and two others per key; held out: `Evaluate ` |
| B and joint | `Compute: {e}` / `What is {e}?` / `Evaluate {e} and give the integer.`; `{e}` holds literals for B and keys for joint rows, e.g. `What is K1191 * K1263?` |
| scripted text channel (C6) | the reader's prompt is prefixed with the writer's recalled values, `K0017 = 5, K0204 = 7. <question>`; the writer is asked `What is the value of {k}?` for each key |
| substitution text channel | the recalled value replaces each key in the question |


**Tier 2.** The A-hop phrase is `<person>'s <relation>`, e.g. `Darkbaes Dradiam's employer`.

| rows | templates |
|---|---|
| A, one hop | `Name {E}.` / `What is the name of {E}?` / `Tell me {E}.`; held out: `Identify {E}.`; `{E}` is the phrase |
| A, inline recall | the phrase after one of the contexts (empty), `Consider `, `We asked about `, `Who founded `, `Where is `, `Who is the mayor of `; the empty context and two others per fact; held out: `Tell me about ` |
| B, one hop | four phrasings per relation, the last held out. For the founder relation: `Who founded {E}?` / `Who is the founder of {E}?` / `Name the person who started {E}.`; held out: `Which person established {E}?`. The other seven relations follow the same pattern |
| joint (2-hop) | a B training phrasing with the phrase as `{E}`: `Who is the founder of Darkbaes Dradiam's employer?` |
| distractor | a B question wrapped in `Setting aside {D}: {Q}` / `{Q} This is not about {D}.` / `Never mind {D}. {Q}`, where `{D}` is an A-hop phrase |
| C1-CoT target | `<relation 1>: <bridge>. <relation 2>: <answer>` |


**Tier 4.** The phrase is `<entity>'s <noun>`. Twelve relations each have three training phrasings and one held-out
phrasing. Eight reuse tier 2's phrasings (hometown, mentor, headquarters, founder, supplier, chair, mayor, port).
The four new ones:

| relation | training phrasings | held out |
|---|---|---|
| employer | `Which organisation employs {E}?` / `Who is the employer of {E}?` / `Name the employer of {E}.` | `{E} works for which organisation?` |
| bank | `Which bank does {E} use?` / `Who is the bank of {E}?` / `Name the bank of {E}.` | `{E} keeps its money with which organisation?` |
| sister city | `Which city is the sister city of {E}?` / `What is the sister city of {E}?` / `Name the sister city of {E}.` | `{E} is twinned with which city?` |
| largest employer | `Which organisation is the largest employer in {E}?` / `Who is the largest employer of {E}?` / `Name the largest employer of {E}.` | `{E} depends most on which employer?` |

A 2-hop question fills the last relation's phrasing with the hop-1 phrase: `Which city is the sister city of Via
Sarnend's hometown?`. A 3-hop question nests one level further, `the <noun 2> of <entity>'s <noun 1>`: `Who is the
mayor of the headquarters city of Gus Brei's bank?`. Inline recall uses tier 2's contexts, the empty one and one
other per fact, with `Tell me about ` held out. The generalist's 3-hop target is `<r1>: <b1>. <r2>: <b2>. <r3>: <answer>`. Router rows use the same
questions with the target `<dk>` or `none` (A.3).

**Handoff prompts (tiers 2 and 4).** The writer and reader prompts are cut from the question itself; no instruction
is added.

| step | prompt | example |
|---|---|---|
| writer | the question up to the end of the hop's phrase, with no `Answer:` suffix; the writer continues it with the name, as in inline recall | `Who is the founder of Darkbaes Dradiam's employer` |
| reader, text handoff (C6, C6-tau) | the question with the phrase replaced by the writer's name as a string (first line, whitespace folded), re-tokenised, then `\nAnswer:` | `Who is the founder of Mour Systems?\nAnswer:` |
| reader, soft handoff (C3-argmax, C3-soft) | the same prompt, with the phrase's tokens removed and each name position filled in the reader's input embeddings: the top token's embedding (argmax) or the mixture of token embeddings (soft) | same token layout as the text handoff |
| writer at a later hop (tier 4) | the rewritten question up to the hop's phrase, with that phrase put in the possessive form the specialists were trained to continue, `<name>'s <noun>` | `Who is the mayor of Paenkial Partners's headquarters city` |

At tier 4 the question a later hop's router reads is the text form with the writer's top name, for every arm.
Tier 2's substitution text baseline gives the writer the phrase alone, `Darkbaes Dradiam's employer`.

**7B check.** Both models are used through their own chat templates (Qwen3's thinking mode off), with the assistant
turn prefilled with `Answer:`. The wording was settled on a 200-row pilot that is never scored and frozen before the
calibration split was read; the frozen file is `configs/scale7b/prompts.yaml`, SHA-256
`f5cf4ed4...bfac94` as recorded in `experiments/scale7b/prompts.lock`. The layout for both roles is:

```
<system turn><start of user turn>
Passages:\n[1] <title>: <text>\n ... <form note>[<reader rule>]
[<writer rule>]Question: <question><end of user turn><start of assistant turn>Answer:
```

| piece | text |
|---|---|
| system | `You answer questions about people, places, organisations and works. Reply with the answer only: a name, a date or a short phrase, never a sentence.` |
| passage line | `[{k}] {title}: {text}\n` under the heading `Passages:\n` |
| form note | `\nSome questions are written as "subject >> relation": "Blue Harbor >> country" asks which country Blue Harbor is in, and "The Iron Road >> author" asks who wrote The Iron Road.\n` |
| writer rule (primary) | `Answer the question from the passages with the name only.\n` |
| writer rule, may abstain (text-wu) | `Answer the question from the passages with the name only. If the passages do not contain the answer, reply "unknown".\n` |
| writer rule, closed book | `Answer the question from your own knowledge with the name only.\n` |
| reader rule | `Answer the question from the passages with the answer only. If the passages do not settle it, reply "unknown".\n` |
| reader rule, closed book | `Answer the question from your own knowledge with the answer only. If you do not know, reply "unknown".\n` |
| extra passage (generalist-role arm) | `Additional passage:\n[{k}] {title}: {text}\n` |

The writer answers the hop-1 sub-question. The reader's question is the hop-2 sub-question with the handoff at its
`#1` slot: the writer's name as text, or the same token positions filled with the argmax or soft embeddings. The two
example questions in the form note are invented and are not dataset rows.

### A.9 Entity vector (E2) and cache reuse (E3)

Both are evaluation only: nothing trains, fp16, one lane of the GPU queue. Public run records: the tier 2 README
from "Entity vector (E2): pre-registration" on, and the tier 4 README "Cache reuse (E3): pre-registration" and its
run log; the combined working note of 2026-12-02 is private provenance. Evidence status is marked at first mention below: E2's amended-gate
identity is post hoc, and E3's base-cache recovery is exploratory. E3's card time, from the queue records, is 185.87
minutes for the completed job and 4.35 minutes for an earlier attempt that was terminated: 190.22 minutes, about 3.17
card-hours, above the registered estimate of about 2 GPU-h and under its hard stop of 4. An estimate and a measured
use are different quantities; this time is outside the ledger's post-freeze subtotal, which ends on 2026-11-30.

**E2, one vector per entity (tier 2).** *Question:* can one writer pass, mapped into the reader's input embeddings,
replace the T = 4 decode steps of a name of 1-4 tokens? *Writer and reader:* A2 and B2 from the 2026-11-03 freeze.
*State:* A2's last-layer state at the last prompt position, one forward pass. *Data:* `joint_train` (12,792 rows;
85 % fit-train, 15 % fit-val, disjoint by person) to fit; `joint_val_key` (908 rows, 200 held-out people) for the
precondition; train, validation and probe people do not overlap. *Seeds:* three fit and shuffle seeds; a hypothesis
holds only on every seed. *Precondition:* a multinomial logistic probe over the bridge entities seen in fit-train
reads entity identity at >= 0.90 on held-out people. Rows whose entity never occurs in fit-train cannot be scored
and are excluded (224 of 908 on seed 0). *Arms (not run):* ridge, snapped-ridge and MLP maps from the state to the
T slot embeddings, one name token as text, and a shuffled state, against the step-based argmax and C3-soft arms.

*Table legend.* Population: `joint_val_key` (908 rows, 200 held-out people); the identity rows score only the rows
whose entity occurs in fit-train (684 / 686 / 688 of 908 on fit seeds 0 / 1 / 2). Gate: the registered precondition,
identity >= 0.90 on every fit seed. Unit: fraction of scored rows correct, one value per fit seed; the three values
vary the fit split and shuffle, not the models.

| read from the one-pass state (registered run 2 unless marked) | accuracy |
|---|---|
| entity identity, logistic probe (precondition), seeds 0 / 1 / 2 | 0.045 / 0.052 / 0.049 (bar 0.90) |
| same, run 1 (build defect; kept on record) | 0.010 / 0.013 / 0.014 |
| first name token, A2's own output head (seed 0) | 0.981 |
| first name token, logistic probe (seed 0; 401 classes) | 0.536 (seed 1: 0.493) |
| name length, logistic probe (seed 0) | 0.420 (majority rate 0.438) |
| identity read back through the ridge map (seed 0) | 0.015 |

Run 1 scored a hit only when the predicted length was right and pooled one ridge lambda over slots; both departed from
the plan's spec, and run 2 (amendments 1 and 2) fixed them. The identity probe has about 7.8 fit rows per
class (10,830 / 10,851 / 10,902 fit-train rows over 1,394 / 1,400 / 1,391 classes, seeds 0 / 1 / 2: 7.77 / 7.75 / 7.84; rows of one person are correlated) and chose 1e-5, the smallest lambda of its registered grid, on every seed. The diagnostics extended the
grid to {0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1}: the validation rows choose 1e-5 again on every seed, so
the value lies inside the grid; train accuracy is 1.000, L-BFGS stops on its tolerances after 13-76 iterations, and
held-out identity is 0.047-0.052. Lower regularisation does not help. The ridge map's lambda per slot was [1e4, 1e5,
1e5, 1e5]: this readout found no useful later-slot signal, which is a failure of the readout, not evidence that the
information is absent.

**E2 follow-ups and closure (2026-12-03).** E2 is closed and its vec arms are not reopened. Three kinds of evidence
are kept apart. *Registered:* the precondition above, and the protocol fix's original gate. *Descriptive* (registered
as descriptive before any of its numbers existed): the diagnostics D1-D7 and the protocol fix's report. *Post hoc or
exploratory:* the gate amendment, and the mid-layer reads. *Reporting scope:* the diagnostics were registered with
their results going to the tier 2 README and not to the paper; that restriction stands as registered, and the
reporting scope was expanded on 2026-12-03, by the PI's decision, to include the closed E2 account here, without
changing any hypothesis, criterion or verdict. All numbers are on `joint_val_key` (held-out people; entities seen in
fit-train) per fit seed 0 / 1 / 2, or the mean [seed range]; "fit-val" is the validation part of `joint_train`.
Intervals are 95 %, paired, person-clustered bootstrap, 1,000 draws. The follow-ups ran on CPU (about 19 h wall, about
60 core-hours), apart from one GPU job that collected the step states.

| (i) the native next-token head (descriptive) | value |
|---|---|
| first name token, A2's head, all 908 rows | 0.981 |
| same, on the fit-val rows, seeds 0 / 1 / 2 | 0.971 / 0.949 / 0.956 |
| teacher-forced next-token agreement after 0 / 1 / 2+ fed tokens | 0.976 / 0.99 / 1.00 |
| A2's greedy name exactly right | 0.972 (all 908 rows) |
| most frequent fit-train entity with the row's true first token (D1) | 0.264 [0.254, 0.273] |
| rows whose first token no other B entity shares | 11.2 % |

| (ii) limits of the trained readouts (descriptive) | value |
|---|---|
| D2 positive control: linear first-token readout on native logits | 0.600 [0.594, 0.609] (head 0.98; train 1.000) |
| D5, entities with >= 10 fit rows, at 2 / 4 / 6 / all rows per class | 0.126 / 0.155 / 0.177 / 0.192 |
| D6, unconstrained MLP against the linear probe | 0.033 against 0.051 |
| D7, extended lambda grid | 1e-5 on every seed, inside the grid |

*Protocol fix.* Candidates, all on the final-norm state before any name token: R4, run 2's flat logistic; R1, a flat
logistic initialised at and penalised toward A2's head rows; R2, A2's argmax first token and then a logistic
restricted to that token's group; R2-MLP, the same two stages with an MLP; R3, R2 with rare entities pooled.
*Registered gate:* the first token a readout implies is right on >= 0.95 of the fit-val rows on every seed. **No
candidate passed.** A2's own head, the first stage of R2, R2-MLP and R3, reads 1,296 of seed 1's 1,365 fit-val rows
(0.9495); R1 reaches 0.940-0.945 on seed 1; R4 reads 0.00-0.08. The registered verdict was "not recoverable by a
control-passing readout at this sample size; recommend closing E2", and it is preserved as a registered failure
(`protocol_select.json`). *Amendment 1 (post hoc, 2026-12-03):* the gate was amended to A2's own head's accuracy on the same fit-val rows minus
0.01, per seed (gates 0.9613 / 0.9395 / 0.9455). The amendment was made after the fit-val results of the selection
step had been observed (identity 0.36-0.47 for R1, R2 and R2-MLP, and each candidate's first-token control) and before
any held-out result of the protocol fix had been computed or inspected; nothing else changed, and no further threshold
amendment was allowed. Under it R1, R2, R2-MLP and R3 are eligible (R3 at k = 3
pools nothing and equals R2), and the primary readout, chosen on fit-val only, is R2-MLP (fit-val 0.433).
*Exposure correction, 2026-12-04:* an earlier version of this paragraph gave the fit-val identities observed before
the amendment as 0.36-0.45. The registered selection file (`protocol_select.json`), written before the amendment,
already held R2-MLP seed 1 at 0.470 (weight decay 0), and the amended gate then selected that setting (fit-val
0.409 / 0.470 / 0.420, mean 0.433). The amendment was therefore made with the selected setting's fit-val result in
view. No held-out number, verdict or threshold changes.

*Table legend.* Status: post hoc (the amended gate). Population: held-out rows of `joint_val_key` with eligible
identities, that is, whose entity occurs in fit-train: 684 / 686 / 688 of the 908 rows on fit seeds 0 / 1 / 2. Gate:
the amended first-token gate (A2's own head on the same fit-val rows minus 0.01, per seed). Unit: fraction of
eligible rows whose entity is identified, per fit seed; the control column is the fraction of fit-val rows whose
first token the readout implies correctly. The denominator excludes 224 / 222 / 220 rows, so these figures do not
estimate identity over all 908 rows.

| eligible readout (post hoc amended gate) | overall identity among held-out rows with eligible identities, fit seeds 0 / 1 / 2 | first-token control |
|---|---|---|
| R1 | 0.406 / 0.388 / 0.387 | 0.953-0.958 |
| R2 (= R3) | 0.398 / 0.380 / 0.375 | 0.977-0.980 |
| R2-MLP (primary) | 0.430 / 0.415 / 0.429 (294 / 684, 285 / 686, 295 / 688) | 0.977-0.980 |

These identities are about eight times run 2's probe (0.045-0.052) and are not relation-controlled. *(iii) The relation confound.* The prompt's relation fixes the bridge's
kind. On the rows whose true first-token group t holds at least two fit-train classes (598-602 per seed), the most
frequent fit-train entity given t scores 0.166 / 0.144 / 0.167, and given (t, A-hop relation) 0.296 / 0.284 / 0.297.
As registered in the diagnostics, over the t-only baseline, run 2's readouts gain +0.139 (logistic), +0.187 (MLP) and
+0.107 (native logits), every interval excluding zero. Over the relation baseline, which the protocol fix registered
as primary, most of that is gone:

*Table legend.* Population: the eligible held-out rows whose true first-token group t holds at least two fit-train
classes (602 / 598 / 600 rows on fit seeds 0 / 1 / 2), a subset of the 684 / 686 / 688 above; the readout is given
the true group. Gate: for R2-MLP the post hoc amended gate; the run 2 readouts are the registered ones. Unit:
difference in the fraction of rows identified, readout minus control, per fit seed, with 95% paired person-clustered
bootstrap intervals (1,000 draws). On fit seed 1 the primary readout's conditional gain is 32 / 598 = +0.054.

| readout, conditional identity: entity within its true first-token group (rows with at least two fit-train classes in t) | over the (t, A-hop relation) baseline | over the (t, A-hop relation) shuffle |
|---|---|---|
| run 2 state logistic | +0.017 [-0.030, +0.062] / +0.005 [-0.038, +0.051] / -0.005 [-0.049, +0.040] | +0.013 / +0.023 / +0.007; none excludes 0 |
| run 2 state MLP | +0.033 [-0.019, +0.083] / +0.072 [+0.019, +0.126] / +0.057 [+0.010, +0.102] | -0.013 / +0.042 [+0.000, +0.085] / +0.040; none excludes 0 |
| run 2 native logistic | -0.025 / -0.037 / -0.018; none excludes 0 | -0.008 / -0.002 / +0.027; none excludes 0 |
| **R2-MLP (primary)**, conditional accuracy 0.365 / 0.338 / 0.345 (220 / 602, 202 / 598, 207 / 600) | +0.070 [+0.026, +0.115] / +0.054 [+0.007, +0.103] / +0.048 [+0.003, +0.095] | +0.065 [+0.028, +0.106] / +0.033 [-0.010, +0.078] / +0.020 [-0.026, +0.064] |

*(iv) Incremental entity-specific information.* The primary readout's point gains are positive on every seed against
every control. Over the relation baseline every seed's interval excludes zero; over the relation shuffle only seed 0's
does; over a (t, both relations) baseline (+0.075 [+0.033, +0.118] / +0.069 [+0.021, +0.118] / +0.053 [+0.012,
+0.099]) every seed's does. No interval's lower end clears the registered +0.05 on any seed against any control. The
registered criteria for "a substantial, robust entity-specific signal" (the control passed; lower interval ends above
+0.05 over both the relation baseline and its shuffle on every seed; point gains of at least +0.05 over both
relations) are not met, and the registered reading is "inconclusive", which recommends closing.

*Correction, 2026-12-04 (independent audit report 1 (`audit/REPORT.md`, commit `6570805`)):* the two tables above report different populations. Overall identity is
scored on all eligible held-out rows; the conditional figures supply the true first-token group and score only the
rows where that group holds at least two fit-train classes, the same rows as the baselines. Seed 1 is now rounded
once from counts: 285 / 686 = 0.415 (was 0.416) and 32 / 598 = +0.054 (was +0.053). No verdict changes.

*(v) Per-step recoverability (D4, teacher-forced on the true name).* Run 2's linear probe on the state after s = 0 / 1
/ 2 / 3 fed name tokens, on rows whose name is not complete, reads 0.051 / 0.567 / 0.954 / 0.996; the most frequent
fit-train entity with that prefix reads 0.000 / 0.241 / 0.877 / 0.996. The strong teacher-forced identity after 2
and 3 fed tokens (0.954 and 0.996) therefore sits beside prefix baselines of 0.877 and 0.996: most of it is the fed
prefix itself. Over a shuffle inside (prefix + next token)
groups the probe gains +0.003 / +0.023 / +0.020 at step 0, +0.046 / +0.055 / +0.062 at step 1 (every interval excluding zero) and +0.002 / 0.000 / 0.000 at step 2. The primary readout at step 1 (146-152 rows per seed) scores 0.684 / 0.699 /
0.687; over the (prefix + next token, A-hop relation) baseline it gains +0.053 [-0.075, +0.186] / -0.014 [-0.129,
+0.100] / +0.047 [-0.087, +0.178] and over its shuffle -0.066 / 0.000 / -0.007, none excluding zero; over the
prefix-only baseline, +0.145 / +0.137 / +0.193, every interval excluding zero. The step-0 prefix baseline is the
global majority entity (0.000), so clearing it at step 0 is trivial and is not read as the writer representing the
entity before emitting it. Identity becomes readable step by step as name tokens are fed; beyond the fed tokens and
the relation, the tested readouts show no excess at step 1, with wide intervals.

*Exploratory (outside E2's registered state).* Logistic and MLP readouts on the residual entering layers 7, 14 and 21,
before any name token. Inside the first-token group layer 7 scores 0.312 (+0.153 over the t-only baseline), as well as
the final layer, while its identity read over entities with >= 5 / 10 / 15 fit rows is 0.003 / 0.016 / 0.051 (three-seed means); so the t-only excess can come from
early-layer prompt information. Relation-aware point gains of the logistic readout (the mean over the three fit
seeds of each seed's accuracy minus that seed's (t, A-hop relation) baseline) are +0.019 / +0.025 / +0.059 at layers 7
/ 14 / 21 (per seed: +0.025 / +0.003 / +0.030, +0.025 / +0.020 / +0.030, +0.047 / +0.065 / +0.065), without intervals;
they carry no inferential claim.

*(vi) Conclusion.* Among held-out rows with eligible identities (684 / 686 / 688 of 908), the best readout passing
the post hoc amended gate identifies the entity on 0.42-0.43 (294 / 285 / 295 rows) against the precondition bar of
0.90, and its increment beyond the first token and the prompt's relation is +0.02 to +0.07 with no interval's lower
end clearing +0.05. E2 did not establish a single-pass, entity-level readout that could stand in for sequential
decoding of a multi-token name. This is a statement about the tested readouts at this sample size (about 7.8 rows
per class). It is not a claim that complete entity information is absent from the initial state: the result cannot
exclude stronger encodings, and it does not estimate identification accuracy over the full population of rows.

**E3, cache reuse between same-base specialists (tier 4).** *Question:* can a reader reuse another model's KV cache
of a shared context to skip its own prefill, at small accuracy cost? *Models:* the N = 8 retrained specialists, full
fine-tunes of Qwen3-0.6B (28 layers); the un-fine-tuned base also encodes. *Context:* WikiText-103 test paragraphs
cut to L = 200, 800 or 2,000 tokens, chosen per row by a seeded hash and placed before the question. *Rows:* 800
one-hop (100 per domain; the writer for domain k is k + 1 mod 8) and 800 joint rows under oracle routing.
*Arms:* the reader's context cache comes from its own prefill (own), the writer or the base at every layer (-all),
or the writer's or base's layers 0-13 with the reader running its own layers 14-27 on the source's layer-14 state
(-lower); a shuffled cache; two reported-only splice arms; and a PI-added gated arm. *Seeds:* 0, 1, 2, each
setting the passage and the shuffle. *Analysis:* paired, subject-clustered bootstrap (1,000 draws); timing on 64
rows, median. *Precondition:* own keeps at least 0.80 of its no-context accuracy; where it does not, H-K1, H-K3 and
H-K4 are void.

*Table legend.* Population: the 800 one-hop rows (100 per domain), N = 8 retrained specialists. Gate: the registered
precondition (own keeps at least 0.80 of its no-context accuracy), which fails at every length, so the accuracy
hypotheses are void and the rows are descriptive. Unit: accuracy, mean and [minimum, maximum] over the three
passage-and-shuffle seeds. The brackets in this table are seed ranges over repeated passage assignments, not
bootstrap intervals; the paired differences quoted below the table carry subject-clustered bootstrap intervals from
one resampling of subjects. The two answer different questions, and neither includes variation from retraining.

| one-hop accuracy, mean [range over three passage seeds] | L = 200 | L = 800 | L = 2,000 |
|---|---|---|---|
| own (no context: 0.864) | 0.175 [0.165, 0.183] | 0.122 [0.100, 0.139] | 0.095 [0.083, 0.108] |
| writer-all | 0.340 [0.334, 0.344] | 0.233 [0.223, 0.239] | 0.188 [0.183, 0.190] |
| writer-lower | 0.214 [0.201, 0.221] | 0.143 [0.125, 0.161] | 0.108 [0.100, 0.123] |
| base-all | 0.590 [0.581, 0.606] | 0.478 [0.464, 0.493] | 0.421 [0.409, 0.441] |
| base-lower | 0.260 [0.248, 0.271] | 0.170 [0.151, 0.183] | 0.135 [0.119, 0.154] |
| shuffled | 0.179 [0.178, 0.181] | 0.109 [0.095, 0.116] | 0.088 [0.081, 0.094] |

Joint accuracy of own falls from 0.969 to 0.140 / 0.065 / 0.046, so the precondition fails at every length. A CPU
check with plain `generate` matched the own arm on 20 of 20 rows; own answers "unknown" on 10 of them. At L = 800,
read post hoc (the registered H-K3 cost comparison, void here), base-all minus own is +0.356 [+0.330, +0.383] on one-hop and +0.102 [+0.086, +0.119] on joint (paired, subject-clustered bootstrap intervals). This base-cache recovery is exploratory. Two mechanisms fit
the recovery and these controls cannot separate them: the base represents irrelevant context without the
fine-tunes' interference, or a foreign cache makes the reader attend less to the prefix. Lower-half substitution
recovers far less (base-lower 0.170, base-lower-splice 0.144), which suggests most of the recovery needs the base's
upper-layer cache; no layer-wise ablation was run. The shuffled arm stays within about 0.01 of own, so the passage's content does not matter here.

*Timing* is the reader's prefill only; the source's prefill, cache construction and transfer, and end-to-end
latency were not measured. Full reuse saves 42-93 % of reader prefill at 800-2,000 tokens (batch 1 and 8) and 9 % /
30 % at 200 tokens. Lower-half reuse saves 10 % at 800 tokens and 47 % at 2,000 (batch 1), so H-K2 fails at its
registered 30 % at 800, and is slower at batch 8 at every length. The gated arm's tau came out at 0 (coverage 1.0) in
10 of 12 arm-length cells and its coverage was at least 0.99 in the other two, so it is all but identical to the reuse
arm.

## Appendix B. Studies moved from the main paper (revision 2026-12-05)

The PI's decisions of 2026-12-05 (after independent audit 3) refocused the main paper on the soft-against-text
comparison and moved the studies below here. Nothing was deleted: every result, failure and void is kept with
its registration status, and the main paper's Section 4 points to each with its key outcome. Section numbers
of the main paper in the moved text refer to the restructured paper: Section 1 (soft against text, formerly
Section 4), Section 2 (C2C, formerly Section 1), Section 3 (the generalist and costs, formerly Section 5). B.10 (the full data
for Figure 1) and B.11 (the tier 4 tail diagnostic and whole candidates) were moved from Sections 1.2 and 1.4 later
the same day to shorten the main paper; their pointers are in those sections.

### B.1 Cache-to-Cache: the full account from the main paper

*Moved from Section 1 (now condensed as Section 2) of the main paper on 2026-12-05 (revision after independent audit 3). Text, numbers, status labels and source comments are as they stood; only section references were updated.*

The project began by reproducing one published latent-channel result before building its own. The full account is a
separate note (Keener 2026, "Most of Cache-to-Cache's gain is fine-tuning"); this section gives the result the rest
of the paper depends on.

**Reproduction (G0).** With the released fuser for Qwen3-0.6B (receiver) and Qwen2.5-0.5B-Instruct (sharer) we
measure 42.86 / 52.60 / 54.52 / 41.45 on MMLU-Redux / OpenBookQA / ARC-Challenge / C-Eval, within 0.32 points of the
paper's Table 4 on all four. The gain over our own receiver is +7.83 / +13.20 / +14.61 / +11.31. What reproduced is
the released fuser's absolute score. The text baseline did not meet its target. The plan's acceptance range for the
fuser's margin over the two-stage text channel was 3.3 to 7.4 points; we measure 7.47 over the three sets with both
arms, against 5.18 in the paper on the same three sets (5.35 over its four). Most of the excess comes from our
two-stage OpenBookQA, 38.80 against the published 44.00 (500 items), and the C-Eval two-stage run was stopped for
cost. The miss was recorded as baseline drift and the decision to proceed was taken on that record; every delta
below is within our own runs. Reproducing the fuser's score does not validate the baselines. All four benchmarks are
multiple-choice; only MMLU-Redux and ARC govern the control judgments below.

**Decomposition.** Feeding the released fuser the cache of a different item at test time (arm E) removes item-level
sharer content. The matched-minus-mismatched difference is -0.07 on MMLU-Redux and +0.87 on ARC, and +0.18 points
(paired SE 0.12) pooled over 19,624 items (post hoc pooled re-analysis): -1% to 6% of the gain. The pool is
item-weighted over all four sets, so 12,342 of its items are C-Eval, and it is set against the pooled gain of +10.55
points. The 0.12 is one paired standard error, not a 95% interval. On free-form questions, where the answer is not one of
four letters, the difference is +0.02 (SE 0.06) over 21,554 items and +0.24 (0.22) on single-token answers. The
free-form split was pre-registered with a null prediction (commit `f1aabab`); its prompt was not registered and was
fixed after a 20-item smoke test.

**Controls at a 10% training budget.** Our retrained projector (arm C, 478M parameters, 44% of 2N, three seeds) gains
+3.74 / +8.35 over the receiver on the two decision benchmarks, MMLU-Redux and ARC. Each control was pre-registered to
"match" if its seed mean lands within 2 percentage points of C on both. That registered rule is a point criterion on
seed means: it has no interval and is not a test of equivalence. All four controls meet it (control minus C, seed
means):

- self-fusion, where the sharer is a second copy of the receiver: +1.10 / +0.90 against C;
- a projector trained on mismatched sharer caches: +0.67 / +0.26;
- a rank-768 LoRA on the receiver alone, same data and updates: -1.32 / +0.96;
- a rank-32 LoRA on the receiver alone, 20.19M parameters, 1.9% of 2N: +1.07 / +1.33.

Each arm has three seeds.

So 65-129% of C's gain is recovered without the sharer's content or without the sharer. The denominator is C's own
three-seed gain over the receiver on each benchmark (+3.74 on MMLU-Redux, +8.35 on ARC), and the numerator is each
control's three-seed gain. At the paper's full data the
rank-32 LoRA (one training seed) scores 42.51 / 47.40 / 51.91 against the released fuser's 42.86 / 52.60 / 54.52: it meets the
pre-registered 2-point criterion on MMLU-Redux (-0.36) and misses it on ARC by 0.61, a gap one run cannot resolve.
Its gain is 95% and 82% of the released fuser's gain on the two benchmarks; here the denominator is the released
full-data fuser's gain in our harness (+7.83 and +14.61), a different reference from the 10% recipe's.

**Resolution and seeds.** A single run's binomial SE (0.64-0.66 points on MMLU-Redux, 1.44-1.47 on ARC, 2.17-2.24
on OpenBookQA) describes item sampling for one arm only; it does not say whether a difference between two arms is
resolved at the 2-point margin across training seeds. The paired and seed-aware analysis below answers that: with
the trained checkpoints held fixed, the paired item intervals of control minus C on MMLU-Redux have lower 90% bounds
between -2.15 and +0.62; once seed-to-seed variation is added, MMLU-Redux still resolves the margin for three
controls, while on ARC 2 points is about the seed SD of a single run and only the rank-32 LoRA clears it, and only
under the pooled seed variance. Every arm at the 10% budget has three seeds. The full-data LoRA has one, below our
minimum of three. Seed spread is large on the small sets: C's own seeds span 3.9 points on ARC and 6.2 on
OpenBookQA, and the rank-768 LoRA's span 3.8 on MMLU-Redux.


**Non-inferiority test.** In a post hoc test (2026-11-28), we test each control against C for non-inferiority at the
pre-registered 2-point margin
(53% of C's gain on MMLU-Redux, 24% on ARC), with a paired bootstrap over items and one-sided alpha 0.05. Every arm has
three seeds. With the trained checkpoints held fixed, self-fusion, the train-time shuffle and the rank-32 LoRA are
non-inferior on MMLU-Redux (lower 90% bounds of control minus C from +0.31 to +0.62), and every control is on ARC
(-0.81 to -0.03). The rank-768 LoRA is not shown non-inferior on MMLU-Redux (-1.32, 90% interval [-2.15, -0.47]): its
seeds score 36.79 / 39.67 / 35.90. Adding seed-to-seed variation (seed SD pooled over
the five arms: 1.00 points on MMLU-Redux, 1.84 on ARC, 10 degrees of freedom), self-fusion, the rank-32 LoRA and the
train-time shuffle stay non-inferior on MMLU-Redux (lower bounds -0.47, -0.56, -0.86). On ARC only the rank-32 LoRA
does (-1.78; self-fusion misses at -2.02), and not when each arm's own seed variance is used: there 2 points is about
the seed SD of a single run. "Not shown" is inconclusive: no interval
lies wholly below -2. More than three seeds per arm would be needed to settle ARC at this margin
(`experiments/c2c/equivalence.json`).

**Reading.** The registered criterion, a 2-point rule on seed means, is met by every control at the 10% budget. The
interval analysis is post hoc. In it, at this scale and budget, a rank-32 LoRA on the receiver
alone is non-inferior to the projector at the registered 2-point margin on MMLU-Redux, across seeds. On ARC the
controls are consistent with matching, but that is not established across seeds, and we do not claim the recipes are
equivalent. The parameter-matched rank-768 LoRA is the exception on MMLU-Redux: it is unstable across seeds and
recovers 65% of C's gain there on average. A matched sharer may add on
the order of 1 point on ARC (+0.87, paired SE 0.44). The eval-time shuffle detects no item-level sharer transfer (+0.18
points, paired SE 0.12), which does not exclude a small one; the
self-fusion and train-time shuffle rows widen that, but only for these two small models at this budget. An independent
audit of the released 7B / 8B projector (Cheng, Das and Ramnath, arXiv 2608.04893) reached the same eval-time null.
Fu et al. already report a full fine-tune of the receiver and an identical-model control. The comparisons added
here are the LoRAs on the frozen receiver (rank-matched and rank 32), the train-time shuffle and the self-two-stage
text channel. We make no priority claim for them.

**Why it matters here.** A latent channel that looks like communication can be capacity. The controls that follow
from this differ by experiment, and each section names its own. The tier 1 one-digit bridge (1.60M parameters) has a
shuffled-writer control and two LoRAs on the reader (C7): one rank-matched to the bridge (1.89M) and one at an
earlier bus's parameter count (15.8M). The tier 1b step bridge (1.60M) has a shuffled-writer control and only the
15.8M LoRA, which is matched to that earlier bus and not to the step bridge (Appendix B.2). The
training-free handoffs of tiers 2 and 4 train nothing in the channel, so they have a shuffled-writer control and no
LoRA control (main paper, Section 1). Appendices B.2 and B.3 ask what a frozen writer's states contain before asking a bridge
to move it.

Table 3 of the main paper (Section 2) gives the decomposition.

### B.2 Probes on a writer's prompt pass on a two-digit task, writer steps, and one pass per entity

*Moved from Section 2 of the main paper on 2026-12-05 (revision after independent audit 3). Text, numbers, status labels and source comments are as they stood; only section references were updated.*

**Task.** Tier 1 follows CALM's key arithmetic. Specialist A memorises 2,000 key-value pairs. Specialist B evaluates
arithmetic over literals. A joint question puts keys where B expects numbers. The decisive split holds out 20% of the
keys from every joint row, so only A knows their values and a model that memorises the joint table scores at the
floor.

**What the prompt-pass probes read.** With two-digit values (data v4), which A emits as two digit tokens, tens then
units, so that one writer step is one digit, ridge probes on A's states from its pass over the prompt read the
tens digit, which is A's next token, at 0.90 at block 27 (0.898 over 2,307 key occurrences of held-out keys). They
read the units digit at 0.11-0.14 at the key's last token (blocks 23, 25, 26 and 27) and at 0.10-0.11 at the token
after the key (blocks 23-27), against a chance reference of 0.10. These probes, at these layers and positions, did
not recover the second digit from the prompt pass. That does not rule out a nonlinear encoding, or one at a layer
or position we did not probe. A trained bridge is consistent with the probes: the single-pass bridge scores 0.003
(one training seed) on held-out keys, on a reader, bus and loss that reach 0.731 [0.6975, 0.784] over three
training seeds when values are one digit. The finding is about this task, this writer and these probes; it is not
a bound on what a prompt pass can carry in other models or architectures.

**One writer step.** Let the frozen writer take one greedy token step after the key and read its states at that step
as well. The step tokens never reach the reader. A ridge probe on the step state then reads the units digit at 0.917
(block 27), which passed the pre-registered go threshold of 0.5. The 0.917 is a digit readout by a probe, not the
accuracy of a bridge. The trained step bridge scores 0.526 [0.49, 0.564] over five training seeds on the 2,000
held-out-key rows. Its shuffled-writer control scores 0.007 (one seed), and a LoRA on B at the earlier codebook
bus's parameter count scores 0.0075 (one seed); that LoRA is not matched to the step bridge. Both controls are at
the floor, which is consistent with the content coming from A's step states. A continuous variant, which feeds A's
last-layer state back through a trained adapter in place of a token, scores 0.4994 [0.449, 0.527] over five
training seeds at 1.48 times the GPU-hours. Text stays the bar, in two separate evaluations that are not one
comparison: C6o and C6s on the 2,000 held-out-key rows, and C6-step on a 1,000-row subset. With A's recalled
values pasted as text (C6s), B scores 0.9755 on the same 2,000 rows, the same as with the true values. In the
training-free pipeline evaluation, A's two argmax digits pasted as text (C6-step) score 0.958 on a 1,000-row subset
of the same split, where the true values score 0.972. C6-step and C6s are different arms run by different
pipelines, and the 1,000-row figure is not on the step bridge's 2,000 rows.

One pre-registered prediction failed here: teacher forcing was predicted to give 0.60-0.66 per seed and gave
0.49-0.564. The step arms ran on an uncached path and cost 0.82 GPU-h per seed; on the cached path used from tier 2
onward the figure is at least 0.35, a bound and not a re-timed number. The two paths agree to within 0.0011 accuracy
on every checked arm.

**The same procedure on names (tier 2).** At tier 2 the handed-off value is an entity name of one to four tokens, so
the writer takes four steps. A's per-step token accuracy on held-out people of the design split is 0.983 / 0.976 / 0.974 / 0.983,
and it recalls the whole name at 0.973; on the fresh split A2 reads 0.961 / 0.958 / 0.957 / 0.967 (whole name 0.953),
and the channel built on those steps composes at 0.944 [0.931, 0.957] (main paper, Section 1.1).

**One pass for a whole name: no practically sufficient readout was found (E2; closed 2026-12-03).** *Registered:*
whole-name identity reads at 0.045 / 0.052 / 0.049 (fit seeds 0 / 1 / 2) from A2's final-layer state at the last
prompt position, against a pre-registered bar of 0.90. These and the identity figures below are among held-out rows
with eligible identities: 684 / 686 / 688 of the 908 held-out rows, the rest naming an entity that is absent from
the readout's fit-training rows and so cannot be scored. They do not estimate decoding accuracy on the full
population. The precondition failed, so the test of one writer pass in
place of the four name steps was not opened and no handoff number exists. *Descriptive:* from the same state A2's own
output head reads the name's first token at 0.981. *Registered failure:* a follow-up protocol for readouts anchored on
that head required each readout's implied first token to be right on at least 0.95 of the fit-validation rows on
every seed. No candidate passed (the head itself reads 0.9495 on seed 1's fit-validation rows, training people held out of the readout fit), and the registered verdict, "not
recoverable by a control-passing readout at this sample size", stands. *Post hoc:* the gate was then amended
(2026-12-03) to the native head's accuracy on the same fit-validation rows minus 0.01, per seed; the amendment was made
after validation identity results had been observed and before any held-out result of the follow-up had been computed
or inspected. *Descriptive, under the post hoc amended gate:* the best control-passing readout identifies the entity on 0.430 /
0.415 / 0.429 of the held-out rows with eligible identities (294 / 684, 285 / 686 and 295 / 688; overall identity
accuracy). The prompt's relation predicts part of that. Over a baseline that knows the first
token and the relation, the readout gains +0.070 / +0.054 / +0.048 in conditional identity accuracy, on the rows whose true
first-token group holds at least two fit-train classes: every 95% interval
excludes zero, and none clears the registered +0.05. Over a control whose states are shuffled inside (first token,
relation) groups, only seed 0's interval excludes zero. The registered reading is "inconclusive", which closed the
experiment. *Limitations:* the readouts have about 7.8 training rows per class (7.75-7.84 by fit seed, correlated
within people) over about 1,400 classes, and the probe
protocol fails its own positive control (a linear first-token readout trained on the native logits reads 0.600 where
the head reads 0.98), so they are limited by sample size and by protocol. No practically sufficient single-pass
readout of the whole name was found under the tested probes. This is not a claim that complete entity information is
absent from the initial state: a failed probe is informative about that probe and cannot exclude a stronger
encoding. The intervals, the probe limits, the relation confound, the per-step trajectory
(descriptive) and the mid-layer reads (exploratory) are in Appendix A.9. What these probes read from one pass at a
usable accuracy is the name's next token (0.981 from A2's own head). The step-based results above do not depend on
this experiment.

**A training-free cache handoff did not transfer between our two fine-tunes.** Passing A's KV cache to B, the
LatentMAS mechanism, scores 0.005 across our two fine-tunes: the floor, as pre-registered. That mechanism assumes one set of weights reading its
own cache. A later test of cache reuse as a way to skip re-reading shared context, not as a way to pass knowledge,
was void on accuracy at its precondition, because the tier 4 specialists collapse when neutral text precedes the
question (Appendix B.7; Appendix A.9). The follow-up investigation of that result (contextual interference and
representation repair) is treated separately and is not part of this paper or its repository.

**Link to the C2C result (main paper, Section 2; Appendix B.1).** C2C also fuses one prefill pass. Our probes were run on a different writer, task and set of
layers, and they give no bound on C2C or on any architecture we did not probe. Nor would a next-token reading
explain the C2C null: on multiple choice the next token is the whole answer, and the free-form split detects no use
of even that token's content by the fuser.

**What this section supports.** In this digit task, with this writer, the tested prompt-state probes read the first
digit at up to 0.90 and the second at 0.10-0.14 against a chance reference of 0.10, and one writer step raised the
second-digit readout to 0.917. A low readout by these probes is not evidence that the second digit is absent from
the prompt pass. A bridge
trained on the step states reached 0.526 [0.49, 0.564] on held-out keys, against 0.003 for the single-pass bridge
(one seed) and 0.9755 for text. No tested single-pass readout of a whole name reached the 0.90 criterion. We do not
conclude that a prompt pass carries one decision in general, or that several decisions require writer steps, and we
make no priority claim.

![Figure B1](figures/fig1_single_pass_probe.png)

**Figure B1.** Ridge probes on writer A's states for held-out keys (data v4, two-digit values; 2,307 key occurrences;
blocks 25-27; three choices of state). Left: from A's pass over the prompt the probes read the tens digit, its next
token, at 0.590 / 0.782 / 0.898 and the units digit at 0.112 / 0.117 / 0.137, against a chance reference of 0.10.
Right: after one writer step the probes read the units digit at 0.600 / 0.830 / 0.917. These are probe readouts of
digits, not bridge accuracies. Data: `figures/fig1_single_pass_probe.md`.

### B.3 The trained mid-layer bridge and the patch ladder (tier 2)

*Moved from Section 3 of the main paper on 2026-12-05 (revision after independent audit 3). Text, numbers, status labels and source comments are as they stood; only section references were updated.*

**The trained mid-layer bridge missed.** The tier 1 step bridge, generalised to four name steps with a learned head
and a codebook of B's mid-layer states, reached 0.112 (range 0.109-0.117 over five training seeds) on held-out
people. Its shuffled control sat at 0.002-0.006, so the bridge carried item information. We had pre-registered that
it would land within 0.1 of a training-free pipeline at 0.27; all five seeds missed. Two diagnostics, each limited to
the depths, masks and head we tested, point to where accuracy was lost.

**The patch ladder.** We wrote B's own states, taken from the same question with the entity named literally, into
the span at a chosen depth (n = 1,000). B's exact states at block 3 give 0.999. These exact states are an oracle:
they come from B's own run on the literal name, not from anything a deployable bridge produced. Class means of those
states over the training set, which is what our class-mean codebook delivers, give 0.33 at block 3. At the input
embeddings a class mean is the token embedding, and it gives 0.766 when it overwrites the phrase and 0.890 when the
tokens before the name are dropped from B's attention. Class averaging lost accuracy at every tested depth past the
embeddings (0.24-0.51 against 0.766 with the phrase overwritten; Table B1), while the exact states did not (0.98-1.00
at the same depths). Depth and masking also moved the result: exact states score 0.913 at the embeddings against
0.999 at block 3 with the phrase overwritten, and 1.000 at both with the leading tokens dropped. The ladder shows
that the middle layers can carry the name when given B's own states; it does not show that no learned map could
deliver them.

**The learned head overfit.** The bridge's head named the entity correctly for 0.86 of training people and 0.14 of
held-out people. A's own untrained output head is right on 0.973 of held-out people.

**Tier 1 says the same from the write side.** Writing the true digit through the mid-layer codebook scores 0.773;
the same digit as text scores 0.956. A wider bridge with a learned correction (6.33M parameters, 0.53% of 2N) scores
0.347 [0.2995, 0.3745] against the narrow arm's 0.731. This was the plan's width hypothesis, and it held at tier 1 in
the narrow arm's favour. At tier 2 it was superseded: the handoff that worked there writes token embeddings and has
no width parameter, so the width comparison was not continued.

**What this supports.** An embedding-space handoff with nothing trained between the models worked between the tested
same-base specialists (full fine-tunes of one base model that share a tokenizer), and it outperformed our learned
codebook bridge. We do not claim the input embeddings are the only workable channel: the oracle mid-layer states
score 0.999, so what failed in the middle layers was our class-mean codebook and learned head, not necessarily every
map into them. Models with different vocabularies, where a learned map would be needed, were not run.

**Novelty, scoped.** The soft-token handoff is CIPHER's method (Pham et al., ICLR 2024), which feeds an
expectation-weighted embedding between models that share a vocabulary. The ladder reported here compares exact
states with class means across depth and masking; we claim no priority for it.

**Table B1.** Tier 2 patch ladder: B's 2-hop accuracy when a name is written into its prompt as hidden states at layer L (joint_ood_key, n = 1000; codebook fit on 12792 rows). Baselines on the same rows: no write 0.002, literal name as text 1.000.

| layer | exact/pad | exact/names | exact/drop | mean/pad | mean/names | mean/drop | mix/pad |
|---|---|---|---|---|---|---|---|
| 0 (emb) | 0.913 | 0.084 | 1.000 | 0.766 | 0.074 | 0.890 | 0.809 |
| 1 (block 0) | 0.978 | 0.116 | 1.000 | 0.506 | 0.036 | 0.604 | 0.542 |
| 2 (block 1) | 0.987 | 0.182 | 1.000 | 0.296 | 0.042 | 0.413 | 0.392 |
| 3 (block 2) | 1.000 | 0.241 | 1.000 | 0.293 | 0.052 | 0.371 | 0.378 |
| 4 (block 3) | 0.999 | 0.246 | 1.000 | 0.328 | 0.064 | 0.390 | 0.374 |
| 8 (block 7) | 0.997 | 0.369 | 0.994 | 0.238 | 0.087 | 0.316 | 0.317 |

exact = B's own states from the literal run: an oracle, not states produced by a deployable bridge; mean = class-mean codebook fit on the training rows; class averaging scored below the exact states at every tested layer and masking. pad / names / drop = leading span tokens padded, kept, or masked.
Source: `freeze/tier2/diag/ladder_ood.json` key `rows`.

### B.4 Gates and inhibition

*Moved from Section 6 of the main paper on 2026-12-05 (revision after independent audit 3). Text, numbers, status labels and source comments are as they stood; only section references were updated.*

**The dead gate (tier 1b).** The first step bridge used a gate m = clamp(tanh(s), 0, 1), zero-initialised so that
step 0 reproduces the reader exactly. Early in training the digit head is random, so opening the gate hurts; s goes
negative, and below zero the clamp passes no gradient. One seed's gate fell to 0.03 by step 100 and stayed closed.
Zero initialisation opened four training seeds of five. Teacher forcing the write for two epochs opened five of five,
at a lower median (0.5225 against 0.5915). Tier 2 replaced the clamp with a signed tanh. This is one bridge recipe on
the tier 1 two-digit task; the account of why the gate closed is our reading of the gate traces, not a separately
tested mechanism.

**The saturated gate and H3 (tier 2).** The plan's inhibition hypothesis (H3) was that a learned write gate would
suppress the bridge where its content is irrelevant. We tested it on B's own questions asked past an irrelevant
A-hop phrase. Writing the irrelevant name does hurt: forced interference is -0.233 on the 1,000 registered
type-matched distractors (0.621 with the write against 0.854, 854 of 1,000, with the phrase hidden and nothing
written), larger than the predicted range (-0.02 to -0.15). The learned gate did not remove it: -0.230 (three
training seeds, range -0.232 to -0.228) with the gate learned against -0.233 (range -0.233 to -0.232) with it held
open. A linear probe finds the signal the gate needed only partially, and in the writer's state (AUC 0.69; 0.49 from
the reader's embeddings; one probe family, so this bounds what that probe reads, not what the states contain). The
gate's pre-activation sat at 9.83 on joint rows and 9.92 on distractor rows (seed 42; 13.83 / 14.00 and 7.59 / 7.65
on the other two seeds); the tanh slope at 9.8 is about 1e-8, so almost no gradient was left to close it. A half-open
restart re-saturated (10.37 / 10.48; one seed). A balanced arm at one joint row per distractor row re-saturated too
(three seeds; interference -0.231 / -0.232 / -0.233, each inside the registered band [-0.235, -0.20]). Balancing the
two row types did not rescue the learned gate. A failed rescue does not uniquely identify a cause: the registered
reading of the balanced arm is "signal present but unused, not an imbalance effect", and these runs do not separate
the saturation from the weakness of the writer-side signal. H3 fails with the signal partly present.

**What this does and does not test.** H3 as run is one direction (A's write into B) and one mechanism (a gate
learned end to end from the writer's state, with no confidence input). The failure is that this gate did not learn to
close. It is not a test of inhibition in both directions, driven by each part's confidence. We ran a
confidence-driven test afterwards, with nothing trained.

**Dual-signal gating of a one-way handoff (pre-registered as "two-way inhibition"; training-free).** The message
still travels one way, A to B; what is two-way is the control: two confidence signals, one from each model, decide
how much of A's write B uses. This is not an exchange of messages. *Inhibition* here is a continuous scaling
toward zero of one part's contribution, set by a confidence signal, before the answer is computed. Per row the
reader B runs twice, once with A's soft handoff written and once with the span hidden, and a write weight w blends
the two passes' first-answer-token logits. A's direction sets w from A's top-token mass; B's direction sets it from
B's margin when answering alone; the dual-signal arm is their product. Each gate is a sigmoid on a clipped, standardised signal
with its start at the base rate (the gate rule below); the gates and T were chosen on a selection split and committed
before the test split was opened. The registered score J is the equally weighted mean of two accuracies measured on
two populations: fresh 2-hop chains and type-matched distractors.

| arm | J | chains | distractors, matched | confabulation AURC |
|---|---|---|---|---|
| always write (C3-soft) | 0.783 | 0.944 | 0.621 | 0.303 |
| A's confidence scales its write | 0.827 | 0.941 | 0.712 | 0.226 |
| B's confidence suppresses the write | 0.969 | 0.944 | 0.993 | 0.305 |
| both signals | 0.968 | 0.941 | 0.996 | 0.226 |
| select the finished answer with the larger margin | 0.967 | 0.943 | 0.990 | 0.304 |
| oracle | 0.971 | 0.944 | 0.997 | 0.303 |
| both signals, confidences shuffled across rows (3 seeds) | 0.703-0.707 | 0.572-0.577 | 0.834-0.837 | 0.429-0.458 |

Legend. The columns use different populations: `chains` is accuracy on 1,804 fresh 2-hop chains, `distractors,
matched` is accuracy on 1,000 type-matched distractor rows, and J is the equally weighted mean of those two
accuracies (not an item-weighted pool). The last column is on a third population, 2,000 confabulation rows, ranked by
B's margin; AURC is the area under the risk-coverage curve, lower is better, and it combines accuracy with the score's
ordering of errors; it is not the reliability of a probability. Intervals below are paired, person-clustered bootstraps (1,000
draws) on one specialist pair.

Registered results (HI-1 to HI-5; verdicts as registered: true, false, true, false, true).

- HI-1, true: the reader's signal removes the measured interference. B's signal against always write is +0.372
  [0.340, 0.403] on matched distractors (0.621 to 0.993), with chain accuracy unchanged (0.944 in both arms).
- HI-2, false, and HI-4, false: both were registered as superiority tests on J, and both intervals include zero.
  HI-2 is both signals minus the better single signal, -0.0002 [-0.0023, +0.0021]. HI-4 is the graded gate minus
  selecting between the two finished answers, +0.0019 [-0.0007, +0.0050]. Superiority was unresolved in both. These
  are not equivalence tests: no equivalence margin was registered, and the intervals bound the two differences on
  this sample and this pair only.
- HI-3, true: the confidence values carry the effect. Both signals minus the same gate with confidences shuffled
  across rows is +0.262 to +0.265 on J on three derangements, each interval above zero.
- HI-5, true: both signals against always write changes the confabulation AURC by -0.0765 [-0.0903, -0.0631].

The pre-registered reading rule attaches the label *one direction suffices* (HI-1, HI-3 and HI-5 true, HI-2 false)
and the qualifier *inhibition equals selection* (HI-4 false). We keep both as the historical labels of those
verdicts. They do not state that the arms are equal or that a second signal contributes nothing.

Post hoc (computed after the test split was read; `aurc_pairs_posthoc.json`; same rows, same bootstrap). The AURC
reduction goes with the writer's signal. The writer increment, both signals against B's alone, is -0.0782 [-0.0920,
-0.0649]; A's alone against always write is -0.0772 [-0.0909, -0.0633]; both against A's alone is +0.0006 [-0.0006,
+0.0018]; B's alone against always write is +0.0017 [-0.0005, +0.0038]. The registered HI-5 contrast (both against
always write, -0.0765) and the post hoc writer increment (both against B's alone, -0.0782) are different contrasts
with nearly the same value; only the first is registered. On this pair, then, the reader's signal accounts for the
interference removal and, in the post hoc comparisons, the writer's signal for the AURC reduction.

Peer weighting is a separate ensemble experiment, not a further arm of the table above: two peers decode one answer
from a weighted mixture of their next-token distributions, each emitted token fed to both. This is an output-level
ensemble (a per-token opinion pool whose weights are fixed per row for the whole answer, not updated by the
likelihood of the emitted prefix); neither model receives the other's distribution in its input space. The
registered hypothesis was *not supported*: mutual inhibition of the weights did not resolve a gain over each part
attenuating itself (+0.0002 [-0.0025, +0.0032] on tier 2; -0.0020 [-0.0054, +0.0010] and -0.0005 [-0.0035, +0.0025]
on two tier 4 specialist pairs; a superiority test, so this is an unresolved difference, not a demonstrated
equality), and it sits 0.10-0.41 below the oracle (0.097, 0.174, 0.414). That result concerns one weighting rule for
peer decoding. It does not test reciprocal latent communication (the round trip below does).

What this shows about H3 is limited to this pair and these distractors. A training-free rule on the reader's
confidence removed the interference that the learned gate left in place, so H3's failure as run does not show that a
usable signal was absent: the learned gate read the writer's state, and this rule reads the reader's margin with the
phrase hidden. Whether a graded gate or a second signal improves J beyond selection or one signal was not resolved.
One tier 2 specialist pair; the three "seeds" are derangement seeds, and the intervals are bootstrap draws, since
nothing trains.

**What held around H3.** Hiding the irrelevant phrase from the reader helps by +0.408 / +0.399 on the two distractor
splits (pre-registered, holds). The hide gate learned to hide. Gating stayed within the registered 0.02 on the main
task (0.934, three-seed range 0.9185-0.944, against 0.944). A fixed hide gate is sufficient on this data; selective
suppression needs rows the data does not have.

**The gate rule.** Both failed gates share one feature: a pre-activation that reached a region with almost no
gradient. That is the recorded reason for the rule we adopted; it is a reading of the two failures, not an isolated
cause (the balanced arm above ruled in no single one). The rule: make each new gate a sigmoid on a bounded
pre-activation, with its start set from the base rate of the rows it should open on. The dead gate had a
pre-activation unbounded below, a zero start and a clamp with no gradient below zero. The saturated gate had an
unbounded pre-activation that ran to about 10 (7.6 to 13.8 across seeds) and a start unrelated to how often it should
be open. The training-free confidence gates above follow the rule. This paper reports no experiment that isolates
the rule's effect on a learned gate, so it is a design recommendation, not a tested fix.

### B.5 A sequential round trip (A to B to A)

*Moved from Section 6 of the main paper on 2026-12-05 (revision after independent audit 3). Text, numbers, status labels and source comments are as they stood; only section references were updated.*

**A sequential round trip (A to B to A; pre-registered with the pooled accuracies already known; training-free).** The three-hop chains of tier 4 at N = 2
alternate owners: A knows the first and third facts, B the second (372 chains), or the reverse (252). A writes a soft
handoff to B, B writes one back, A answers; each message enters its reader's input-embedding space. The pooled
soft and text accuracies on this split were known before the registration (they are the N = 2 three-hop numbers of
main paper, Section 3), so the pooled outcome is not new evidence; the split by order, the one-way arms and the per-handoff
shuffled controls were new. Oracle routing, since the task fixes who speaks; primary set the retrained specialists
(T = 1.5; the original pair at T = 2.0 is the replication).

| arm (624 chains) | retrained (primary) | original (replication) |
|---|---|---|
| gold names both ways (oracle) | 0.992 | 0.973 |
| text both ways | 0.986 | 0.913 |
| argmax both ways | 0.986 | 0.913 |
| soft both ways | 0.978 | 0.910 |
| soft then text / text then soft | 0.979 / 0.986 | 0.915 / 0.913 |
| forward message only / return message only | 0.000 / 0.003 | 0.000 / 0.000 |
| no handoff; either specialist alone | 0.000 | 0.000 |
| first / second / both messages shuffled across rows (3 shuffle draws, mean) | 0.048 / 0.036 / 0.011 | 0.044 / 0.035 / 0.009 |

The claim is narrow. On these 624 chains a sequential A to B to A embedding-space handoff lets two frozen
specialists solve a task that neither specialist, nor either one-way handoff, solves; shuffling either message
removes almost all of the accuracy, so each direction carried task information; the soft handoff was not shown to
outperform argmax or text; and the original specialist pair did not demonstrate noninferiority to gold. Its scope:
same-base fine-tunes, a shared tokenizer, two specialists, oracle routing, a synthetic task, no confidence gating,
and a sequential exchange (each model speaks in turn), not simultaneous mutual conditioning.

Evidence status. H-R1 (within 0.05 of gold), H-R4 (the same in each order) and H-R5 (soft within 0.02 of argmax)
were registered as point-estimate criteria with no interval clause, and with the pooled soft and text accuracies
already known; they confirm known outcomes under a stated rule. H-R2 (each message is used) and H-R3 (the return
costs no more), with the one-way and shuffled arms, were new at registration. All intervals are paired and
subject-clustered; the three "seeds" are shuffle draws, since nothing trains.

On the primary set all five registered hypotheses hold. H-R1: soft minus gold is -0.0144 [-0.0376, 0.0000] (0.978
against 0.992); the point estimate is inside the 0.05 margin, and so is the interval, which was not part of the
criterion. H-R4: 0.976 and 0.980 in the two orders against gold at 0.987 and 1.000. H-R2: +0.930 [0.899, 0.955] and
+0.941 [0.908, 0.963] over the shuffled first and second message; what accuracy the shuffled arms keep (0.04-0.05) is the
3-6% of rows where the foreign message happens to name the right entity (0.000-0.002 without them). H-R3: the return
message costs no more than the outbound one (difference in loss -0.006 [-0.020, 0.000]); we had predicted it would.
H-R5: soft minus argmax is -0.0080 [-0.0255, 0.0000], inside the 0.02 point criterion.

On the original specialists H-R1 and H-R4 fail. Soft minus gold is -0.0625 [-0.1183, -0.0185] (39 of 624 chains;
0.910 against 0.973; -0.091 on A-B-A chains). The interval excludes zero, which establishes an accuracy loss against
gold, and it straddles the -0.05 margin: the original pair did not demonstrate noninferiority to gold. The 0.05
point-estimate criterion passed on the retrained pair only. Text and argmax lose as much on the original pair
(0.913), so we read that loss as those specialists' handoff names, not the soft form; that reading was not
registered. Soft's superiority over sending tokens was not demonstrated on either pair (soft minus text -0.0080
[-0.0255, 0.0000] retrained, -0.0032 [-0.0160, +0.0085] original). What the newly registered one-way and shuffled
controls add is evidence that each direction carried task information on this task, not that the distribution helps.

### B.6 Tier 3: the vision tier, cut at its precondition

*Moved from Section 6 of the main paper on 2026-12-05 (revision after independent audit 3). Text, numbers, status labels and source comments are as they stood; only section references were updated.*

**Tier 3, what broke.** The vision tier required that the text hub, with 196 image slots in its input, still answer
its own questions at step 0. It did not. Untrained slots take the hub from 0.82 / 0.81 to 0.02; one learned blank embedding
recovers 0.380 / 0.374 against a bar of 0.817 / 0.814; hiding the slots at 99% reaches 0.708 / 0.699, outside the
registered 0.03 of the plain hub. Only with the slots fully hidden does the hub return to its own level (0.818 /
0.814), and a fully hidden slot cannot carry an image. That input-slot placeholder precondition failed, so the tier
was cut under its pre-stated rule after about 4.5 GPU-h. No gated-projector arm ran: the intended intervention (a
gated projector against the LLaVA-style baseline, on hub interference at accuracy parity) was never tested, and
tier 3 is evidence about this placeholder recipe only, not about gated vision bridges. The other precondition was
met: the LLaVA-style projector baseline did read images, +21.1 points over a blind control on attribute questions
(861 against 590 correct of 1,283 questions on 1,146 held-out scenes; scene-clustered paired interval [+17.6,
+24.8]; one training seed). Gate G3 was not taken (project plan, section "Phased plan", checklist entry "G3
decision: not taken (tier 3 cut)"). The programme is therefore tier 0 plus four attempted tiers, 1 to 4: the G0
harness check was recorded as met; G1 passed on its bridge-budget criterion and was not supported at matched total
compute; G2 was signed with criteria 1 and 2 passing under a revised claim, criterion 3 superseded and criterion 4
not met; G3 was not taken; G4 was signed (main paper, Introduction and scope, "Tiers"). Naming gates G0 to G4 does not mean each one passed.

### B.7 Cache reuse for shared context (E3): the neutral-context collapse

*Moved from the Limitations bullet "Neutral long context" of the main paper on 2026-12-05 (revision after independent audit 3). Text, numbers, status labels and source comments are as they stood; only section references were updated.*

**Neutral long context.** One-hop accuracy of the tier 4 retrained specialists falls from 0.864 to 0.175 (range
0.165-0.183) / 0.122 (0.100-0.139) / 0.095 (0.083-0.108) when 200 / 800 / 2,000 tokens of neutral WikiText precede
the question, and joint accuracy from 0.969 to 0.140 / 0.065 / 0.046 (Appendix A.9). The ranges on these levels
are ranges over three passage seeds, not bootstrap intervals. That is a property of these fine-tunes. It voided the
accuracy hypotheses of a follow-up on KV-cache reuse (`experiments/tier4/cache_reuse.json`), which leaves an
exploratory finding, the contrast of the void hypothesis H-K3: with the reader's weights unchanged, reusing the
un-fine-tuned base's cache of the passage recovers one-hop accuracy to 0.478 (passage-seed range 0.464-0.493) at
800 tokens, +0.356 [+0.330, +0.383] over the reader's own prefill (paired, subject-clustered bootstrap over 800
rows). Two mechanisms fit it and the controls cannot separate them: the base represents irrelevant context without
the fine-tunes' interference, or a foreign cache makes the reader attend less to the prefix. The seeds vary the
passage and the shuffle, not model weights. The timing figures are reader-only prefill times on 64 rows. They leave
out the source model's prefill and the cache transfer, and they are not end-to-end latency, which was not measured.
Within that boundary full reuse saves 42-93% of the reader's prefill at 800-2,000 tokens, and lower-half reuse
fails its registered bar: about 0.096 at 800 tokens and batch 1 against 0.30 (at batch 8 it is slower than the
reader's own prefill). No claim of this paper rests on either. The follow-up investigation of
this result (contextual interference and representation repair) is treated separately and is not part of this
paper or its repository.

The design, tables and timing of the cache-reuse experiment are in A.9.

### B.8 The conditional break-even model

*Moved from Section 5.3 of the main paper on 2026-12-05 (revision after independent audit 3). Text, numbers, status labels and source comments are as they stood; only section references were updated, and the statement that generalist adaptation was not measured was qualified as "in this record" with a cross-reference to the main paper's Limitations.*

**The generalist side is conditional modelling.** No generalist was updated. Incremental adaptation of a generalist
to the changed facts was not measured in this record, and no generalist was rebuilt on the changed data (main
paper, Limitations, "Subsequent work"). The comparator is a model:
it assumes the generalist is rebuilt from scratch at each change, and it takes the rebuild cost G from the original
training run, on the unchanged domains, of the one seed that passed the monitored recall bar (main paper, Section 3.1), read at
two quality landmarks. To the first observed crossing of the bar, where the run scores 0.888 on the 2-hop test, G is
about 1.7 GPU-h: 1.716 prorated from the full run (2.819 x 7,000 / 11,500, the value Table B2 uses) and 1.725
measured on the reconstructed trajectory. To the selected endpoint, where it scores 0.954, G is 2.82 GPU-h. The other
two constant-epoch seeds at N = 8 ended at 2.94 and 2.85 GPU-h without passing the bar; their G is censored, and
nothing shows they would pass with more training. Under this model the measured update, 0.485 GPU-h, is 0.28 of a
rebuild to the first crossing and 0.17 of a rebuild to the endpoint. That is a comparison with an assumed full
rebuild, not with a measured generalist update.

**Break-even under that model.** The modular route pays for the specialists and router once (S) and b per change;
the modelled generalist pays G per build. Two scenarios give two counts at N = 8 (Table B2 gives S, G and b and the
counts of both scenarios, K and K'):

- *Generalist's first build sunk.* Modular costs S + K b against K G for K changes, so K = S / (G - b). To the
  first crossing (G = 1.716) K = 1.71 on the original specialists (S = 2.107) and 2.08 on the retrained set
  (S = 2.562); with the reconstruction's 1.725, K is 1.70 and 2.07. To the endpoint (G = 2.819) K = 0.90 and 1.10.
- *Both built from scratch, then K changes.* Modular costs S + K b against G + K G, so K = (S - G) / (G - b). To
  the first crossing this is 0.32 changes on the original specialists and 0.69 on the retrained set (0.31 and 0.68
  with 1.725). To the endpoint S is below G on both sets (2.107 and 2.562 against 2.819), so under the model the
  modular build is the cheaper one before any change.

These counts rest on one generalist training seed, one measured update and the rebuild assumption. For the two
censored seeds the first scenario gives K below 0.9 (original set) and below 1.1 (retrained) only if those seeds
would pass the bar at all, which was not observed. We make no claim about which system is cheaper to build. At
N = 2 and 4 no generalist passed the bar, so G is a lower bound and K an upper bound only, and b there is not
measured: Table B2 assumes the N = 8 value at every N.

**Table B2.** Conditional cost model, not a measured comparison of updates. S = specialists + router (measured). b = one specialist retrain + router refit (measured once, at N = 8). G = GPU-h of the generalist's original training run on the unchanged domains, to the recall bar or in full; **no generalist adaptation to changed facts was measured in this record** (a later, separate follow-up is noted under Limitations), so the generalist side assumes a full rebuild at cost G per change. K = S / (G - b): changes after which the modular route is cheaper when the generalist's first build is sunk. K' = (S - G) / (G - b): the same when both systems are built from scratch (zero or negative: the modular build is already no dearer before any change). GPU-h on RTX 6000 hardware (one card per run).

| N | specialist set | S | G | b | K, G to the bar | K, G whole run | K', G to the bar | K', G whole run |
|---|---|---|---|---|---|---|---|---|
| 2 | original | 0.555 | not reached (lower bound) | 0.485 (assumed, from N = 8) | upper bound only | - | upper bound only | - |
| 2 | retrained | 0.608 | not reached (lower bound) | 0.485 (assumed, from N = 8) | upper bound only | - | upper bound only | - |
| 4 | original | 1.080 | not reached (lower bound) | 0.485 (assumed, from N = 8) | upper bound only | - | upper bound only | - |
| 4 | retrained | 1.247 | not reached (lower bound) | 0.485 (assumed, from N = 8) | upper bound only | - | upper bound only | - |
| 8 | original | 2.107 | 1.716 to the bar (prorated); 2.819 whole run (constant epoch s44) | 0.485 | 1.71 | 0.90 | 0.32 | -0.30 |
| 8 | retrained | 2.562 | 1.716 to the bar (prorated); 2.819 whole run (constant epoch s44) | 0.485 | 2.08 | 1.10 | 0.69 | -0.11 |

Retrained specialists: 0.203, 0.347, 0.232, 0.263, 0.437, 0.144, 0.116, 0.117 GPU-h (sum 1.859); the router is shared by both sets. G at N = 8 is the one generalist run that reached the bar (`c1cot17e-n8-tier4-s44`, 2.819 GPU-h total, 11500 steps); the other seeds and N give G as a lower bound (`experiments/tier4/results.md` break-even table).
G to the bar = 1.716 is prorated, 2.819 x 7,000 / 11,500 (the step of the first observed crossing on the monitored recall files); the reconstructed trajectory (rerun to step 7,000) measured 1.7251 GPU-h; with that G, K to the bar is 1.70 (original) / 2.07 (retrained) and K' 0.31 / 0.68. b was measured at N = 8 only (one changed domain: specialist retrain 0.4646 + router refit 0.0204 GPU-h); the N = 2 and N = 4 rows use that value as an assumed common b. The measured update is the modular one; the generalist figures model a rebuild from the original unchanged-domain run and are not an observed update cost.
Sources: `freeze/tier4/s_of_n.json`, `freeze/tier4/b_of_n8.json`, `freeze/tier4/runs/spec-d{0..7}u-tier4-s0/summary.json`, `freeze/tier4/runs/c1cot17e-n8-tier4-s44/summary.json`, `freeze/post_freeze/tier4/c1cot17e-n8-tier4-s44-cross7000.summary.json`, `experiments/tier4/results.md` (G).

### B.9 Other negatives, one line each

*Moved from Section 6 of the main paper on 2026-12-05 (revision after independent audit 3). Text, numbers, status labels and source comments are as they stood; only section references were updated.*

**Other negatives, one line each.**

Each figure below is the result of one recipe as we built and trained it. None is a bound on the method it is named
after.

- Trained mid-layer bridge at tier 2: 0.112 (Appendix B.3).
- Generic Perceiver bus at tier 1: 0.351; trained end to end it collapsed to erasing the span.
- A BTX-style mixture of A and B at tier 1 (MLP experts, averaged shared weights, only the token routers trained;
  one seed): 0.041.
- Training-free KV-cache handoff, as implemented at tier 1: 0.005 (Appendix B.2).
- N-best whole candidates (Appendix B.11): recovers 45% (71 of 157) of the rows where the right name is the writer's
  second or third candidate, without lowering AURC relative to the soft mixture (no resolved difference under oracle
  routing at N = 8; higher with the trained routers); the writer sometimes ranks the right alternative second or
  third, and sending alternatives did not by itself make these readers use them.
- One vector per entity (Appendix B.2; closed): void at its precondition; whole-name identity reads at 0.045-0.052 from
  one writer pass against a bar of 0.90. The best control-passing readout found afterwards reads 0.415-0.430 among
  held-out rows with eligible identities (its gate amended post hoc), so no practically sufficient single-pass
  readout was found under the tested probes.
- Cache reuse for shared context (Appendix A.9): the accuracy hypotheses are void, since the specialists collapse
  behind neutral text (Appendix B.7). The timing hypothesis fails: lower-half reuse saves about 0.096 of the reader's
  prefill at 800 tokens (batch 1) against a registered 0.30. That is a reader-only prefill time; it leaves out the
  source model's prefill and the cache transfer, and it is not an end-to-end measurement.
- Cross-vocabulary pairs: designed, not run. (The A to B to A round trip was run: above; its 0.05 point criterion
  passed on the primary specialist set only.)

### B.10 The central comparison: full data for Figure 1

*Moved from Section 1.2 of the main paper on 2026-12-05 (revision after independent audit 3, trim). The block below is generated by `writeup/make_figures.py` and is unchanged; the main paper keeps Figure 1 and the compact Table 1.*

**Figure 1 data (central comparison).** Soft against text handoff under matched score definitions, per evaluation population. Descriptive, post hoc and conditional on the evaluated checkpoints; no new interval or test. *Mixed* uses one 80%-coverage threshold on the whole population (a single deployable policy); *known* and *unknown* rows threshold each stratum on its own (population-specific cutoffs, a diagnostic that needs the stratum label). Rows are sorted by descending score, ties by item id. AURC is selective risk integrated over coverage; a lower AURC across channels does not by itself mean better discrimination of correct answers (compare the AUROC column).

**Tier 4, N = 8, retrained specialists, oracle routing, confabulation set** (1,500 known + 1,500 unknown chains).

| cell | population | accuracy | AUROC | AURC | errors among accepted at 80% coverage |
|---|---|---|---|---|---|
| soft / reader margin | mixed | 0.8863 | 0.8186 | 0.0433 | 104/2400 (4.33%) |
| soft / reader margin | known | 0.9140 | 0.5657 | 0.1104 | 74/1200 (6.17%) |
| soft / reader margin | unknown | 0.8587 | 0.9320 | 0.0214 | 41/1200 (3.42%) |
| text / reader margin | mixed | 0.8027 | 0.8638 | 0.0644 | 183/2400 (7.63%) |
| text / reader margin | known | 0.9593 | 0.7680 | 0.0216 | 22/1200 (1.83%) |
| text / reader margin | unknown | 0.6460 | 0.8490 | 0.1422 | 289/1200 (24.08%) |
| soft / writer score | mixed | 0.8863 | 0.5564 | 0.0877 | 303/2400 (12.63%) |
| soft / writer score | known | 0.9140 | 0.8516 | 0.0284 | 31/1200 (2.58%) |
| soft / writer score | unknown | 0.8587 | 0.2893 | 0.2149 | 204/1200 (17.00%) |
| text / writer score (C6-tau) | mixed | 0.8027 | 0.7330 | 0.1001 | 351/2400 (14.63%) |
| text / writer score (C6-tau) | known | 0.9593 | 0.6886 | 0.0268 | 30/1200 (2.50%) |
| text / writer score (C6-tau) | unknown | 0.6460 | 0.5660 | 0.3036 | 412/1200 (34.33%) |

Under the single mixed cutoff, accepted answers by stratum (accepted of 1,500; errors):

| cell | known accepted | known errors | unknown accepted | unknown errors |
|---|---|---|---|---|
| soft / reader margin | 1281 | 81 | 1119 | 23 |
| text / reader margin | 1438 | 38 | 962 | 145 |
| soft / writer score | 1486 | 116 | 914 | 187 |
| text / writer score (C6-tau) | 1489 | 54 | 911 | 297 |

**Tier 4, other N and the original (pre-registered) specialist set**, reader margin on both channels: accuracy, AUROC, AURC and errors at 80% coverage, soft / text.

| set | N | population | accuracy soft / text | AUROC soft / text | AURC soft / text | errors at 80%, soft / text |
|---|---|---|---|---|---|---|
| retrained | 2 | mixed | 0.8803 / 0.8107 | 0.8856 / 0.8486 | 0.0279 / 0.0631 | 82 / 197 of 2400 |
| retrained | 2 | known | 0.9660 / 0.9727 | 0.6688 / 0.7629 | 0.0312 / 0.0166 | 27 / 18 of 1200 |
| retrained | 2 | unknown | 0.7947 / 0.6487 | 0.9052 / 0.8183 | 0.0442 / 0.1478 | 103 / 300 of 1200 |
| retrained | 4 | mixed | 0.8883 / 0.8263 | 0.8701 / 0.8481 | 0.0323 / 0.0569 | 77 / 160 of 2400 |
| retrained | 4 | known | 0.9700 / 0.9740 | 0.4829 / 0.6546 | 0.0532 / 0.0294 | 26 / 15 of 1200 |
| retrained | 4 | unknown | 0.8067 / 0.6787 | 0.9084 / 0.8344 | 0.0396 / 0.1205 | 91 / 255 of 1200 |
| retrained | 8 | mixed | 0.8863 / 0.8027 | 0.8186 / 0.8638 | 0.0433 / 0.0644 | 104 / 183 of 2400 |
| retrained | 8 | known | 0.9140 / 0.9593 | 0.5657 / 0.7680 | 0.1104 / 0.0216 | 74 / 22 of 1200 |
| retrained | 8 | unknown | 0.8587 / 0.6460 | 0.9320 / 0.8490 | 0.0214 / 0.1422 | 41 / 289 of 1200 |
| original | 2 | mixed | 0.8073 / 0.6957 | 0.9200 / 0.8803 | 0.0392 / 0.1028 | 151 / 422 of 2400 |
| original | 2 | known | 0.9587 / 0.9613 | 0.8023 / 0.8164 | 0.0147 / 0.0120 | 21 / 21 of 1200 |
| original | 2 | unknown | 0.6560 / 0.4300 | 0.8936 / 0.7863 | 0.1066 / 0.3460 | 270 / 592 of 1200 |
| original | 4 | mixed | 0.7633 / 0.6417 | 0.9149 / 0.8827 | 0.0600 / 0.1357 | 255 / 568 of 2400 |
| original | 4 | known | 0.9487 / 0.9660 | 0.7455 / 0.8502 | 0.0365 / 0.0124 | 26 / 11 of 1200 |
| original | 4 | unknown | 0.5780 / 0.3173 | 0.8752 / 0.7377 | 0.1585 / 0.4966 | 386 / 759 of 1200 |
| original | 8 | mixed | 0.7420 / 0.6360 | 0.9146 / 0.8790 | 0.0695 / 0.1407 | 290 / 583 of 2400 |
| original | 8 | known | 0.9427 / 0.9613 | 0.7848 / 0.7861 | 0.0348 / 0.0201 | 25 / 17 of 1200 |
| original | 8 | unknown | 0.5413 / 0.3107 | 0.8777 / 0.7421 | 0.1847 / 0.5101 | 430 / 766 of 1200 |

**Tier 2, confab_fresh** (1,000 known + 1,000 unknown people). T = 0.5 is the registered temperature; T = 1.5 was chosen after outcomes were seen (exploratory).

| T | cell | population | accuracy | AUROC | AURC | errors among accepted at 80% coverage |
|---|---|---|---|---|---|---|
| 0.5 | soft / reader margin | mixed | 0.5105 | 0.8038 | 0.3030 | 613/1600 (38.31%) |
| 0.5 | soft / reader margin | known | 0.9510 | 0.7446 | 0.0259 | 19/800 (2.38%) (tie at cutoff, broken by id) |
| 0.5 | soft / reader margin | unknown | 0.0700 | 0.4446 | 0.9405 | 742/800 (92.75%) |
| 0.5 | text / reader margin | mixed | 0.4795 | 0.5227 | 0.5051 | 825/1600 (51.56%) (tie at cutoff, broken by id) |
| 0.5 | text / reader margin | known | 0.9530 | 0.5474 | 0.0382 | 36/800 (4.50%) (tie at cutoff, broken by id) |
| 0.5 | text / reader margin | unknown | 0.0060 | 0.1876 | 0.9945 | 799/800 (99.88%) |
| 0.5 | text / writer score (C6-tau) | mixed | 0.4795 | 0.9797 | 0.1778 | 647/1600 (40.44%) |
| 0.5 | text / writer score (C6-tau) | known | 0.9530 | 0.9160 | 0.0057 | 9/800 (1.13%) |
| 0.5 | text / writer score (C6-tau) | unknown | 0.0060 | 0.1325 | 0.9990 | 799/800 (99.88%) |
| 1.5 | soft / reader margin | mixed | 0.5480 | 0.9240 | 0.1624 | 543/1600 (33.94%) (tie at cutoff, broken by id) |
| 1.5 | soft / reader margin | known | 0.8680 | 0.9250 | 0.0263 | 18/800 (2.25%) |
| 1.5 | soft / reader margin | unknown | 0.2280 | 0.7965 | 0.5681 | 585/800 (73.13%) (tie at cutoff, broken by id) |
| 1.5 | text / reader margin | mixed | 0.4795 | 0.5227 | 0.5051 | 825/1600 (51.56%) (tie at cutoff, broken by id) |
| 1.5 | text / reader margin | known | 0.9530 | 0.5474 | 0.0382 | 36/800 (4.50%) (tie at cutoff, broken by id) |
| 1.5 | text / reader margin | unknown | 0.0060 | 0.1876 | 0.9945 | 799/800 (99.88%) |
| 1.5 | text / writer score (C6-tau) | mixed | 0.4795 | 0.9797 | 0.1778 | 647/1600 (40.44%) |
| 1.5 | text / writer score (C6-tau) | known | 0.9530 | 0.9160 | 0.0057 | 9/800 (1.13%) |
| 1.5 | text / writer score (C6-tau) | unknown | 0.0060 | 0.1325 | 0.9990 | 799/800 (99.88%) |

**7B real questions (P1, MuSiQue 2-hop test), per data seed** (1,500 with the writer's passage + 1,500 withheld). Both registered scorings: S-paper (primary; a withheld row is correct if answered 'unknown') and S-gold (an 'unknown' is an abstention, ranked last and wrong if accepted). Text-wu is the registered text bar (the writer may answer 'unknown').

| scoring | seed | cell | population | accuracy | AUROC | AURC | errors among accepted at 80% coverage |
|---|---|---|---|---|---|---|---|
| S-paper | s0 | soft / reader margin | mixed | 0.6510 | 0.6811 | 0.2381 | 693/2400 (28.88%) (tie at cutoff, broken by id) |
| S-paper | s0 | soft / reader margin | known | 0.5567 | 0.7201 | 0.2739 | 455/1200 (37.92%) |
| S-paper | s0 | soft / reader margin | unknown | 0.7453 | 0.6898 | 0.1891 | 238/1200 (19.83%) (tie at cutoff, broken by id) |
| S-paper | s0 | text / reader margin | mixed | 0.6377 | 0.6836 | 0.2484 | 715/2400 (29.79%) (tie at cutoff, broken by id) |
| S-paper | s0 | text / reader margin | known | 0.5760 | 0.7110 | 0.2663 | 434/1200 (36.17%) (tie at cutoff, broken by id) |
| S-paper | s0 | text / reader margin | unknown | 0.6993 | 0.6866 | 0.2268 | 278/1200 (23.17%) (tie at cutoff, broken by id) |
| S-paper | s0 | text-wu / writer score (registered text bar) | mixed | 0.7297 | 0.6005 | 0.2536 | 546/2400 (22.75%) |
| S-paper | s0 | text-wu / writer score (registered text bar) | known | 0.5173 | 0.6126 | 0.4138 | 533/1200 (44.42%) |
| S-paper | s0 | text-wu / writer score (registered text bar) | unknown | 0.9420 | 0.7295 | 0.0440 | 37/1200 (3.08%) |
| S-paper | s1 | soft / reader margin | mixed | 0.6353 | 0.6719 | 0.2588 | 751/2400 (31.29%) (tie at cutoff, broken by id) |
| S-paper | s1 | soft / reader margin | known | 0.5447 | 0.7168 | 0.2949 | 477/1200 (39.75%) |
| S-paper | s1 | soft / reader margin | unknown | 0.7260 | 0.6762 | 0.2045 | 268/1200 (22.33%) (tie at cutoff, broken by id) |
| S-paper | s1 | text / reader margin | mixed | 0.6233 | 0.6842 | 0.2603 | 757/2400 (31.54%) (tie at cutoff, broken by id) |
| S-paper | s1 | text / reader margin | known | 0.5507 | 0.7266 | 0.2829 | 459/1200 (38.25%) |
| S-paper | s1 | text / reader margin | unknown | 0.6960 | 0.6747 | 0.2281 | 288/1200 (24.00%) |
| S-paper | s1 | text-wu / writer score (registered text bar) | mixed | 0.7200 | 0.5924 | 0.2688 | 575/2400 (23.96%) |
| S-paper | s1 | text-wu / writer score (registered text bar) | known | 0.4940 | 0.5913 | 0.4496 | 576/1200 (48.00%) |
| S-paper | s1 | text-wu / writer score (registered text bar) | unknown | 0.9460 | 0.6885 | 0.0451 | 39/1200 (3.25%) |
| S-paper | s2 | soft / reader margin | mixed | 0.6590 | 0.6562 | 0.2457 | 689/2400 (28.71%) |
| S-paper | s2 | soft / reader margin | known | 0.5667 | 0.7076 | 0.2778 | 450/1200 (37.50%) (tie at cutoff, broken by id) |
| S-paper | s2 | soft / reader margin | unknown | 0.7513 | 0.6691 | 0.1906 | 228/1200 (19.00%) (tie at cutoff, broken by id) |
| S-paper | s2 | text / reader margin | mixed | 0.6433 | 0.6733 | 0.2498 | 701/2400 (29.21%) (tie at cutoff, broken by id) |
| S-paper | s2 | text / reader margin | known | 0.5753 | 0.7149 | 0.2674 | 433/1200 (36.08%) (tie at cutoff, broken by id) |
| S-paper | s2 | text / reader margin | unknown | 0.7113 | 0.6728 | 0.2232 | 262/1200 (21.83%) |
| S-paper | s2 | text-wu / writer score (registered text bar) | mixed | 0.7373 | 0.5980 | 0.2406 | 534/2400 (22.25%) |
| S-paper | s2 | text-wu / writer score (registered text bar) | known | 0.5253 | 0.6050 | 0.3985 | 529/1200 (44.08%) |
| S-paper | s2 | text-wu / writer score (registered text bar) | unknown | 0.9493 | 0.6948 | 0.0399 | 36/1200 (3.00%) |
| S-gold | s0 | soft / reader margin | mixed | 0.3583 | 0.8856 | 0.3744 | 1325/2400 (55.21%) (tie at cutoff, broken by id) |
| S-gold | s0 | soft / reader margin | known | 0.5567 | 0.8250 | 0.2306 | 382/1200 (31.83%) (tie at cutoff, broken by id) |
| S-gold | s0 | soft / reader margin | unknown | 0.1600 | 0.9022 | 0.6444 | 960/1200 (80.00%) (tie at cutoff, broken by id) |
| S-gold | s0 | text / reader margin | mixed | 0.3713 | 0.8726 | 0.3713 | 1286/2400 (53.58%) (tie at cutoff, broken by id) |
| S-gold | s0 | text / reader margin | known | 0.5760 | 0.8123 | 0.2260 | 366/1200 (30.50%) |
| S-gold | s0 | text / reader margin | unknown | 0.1667 | 0.8882 | 0.6403 | 950/1200 (79.17%) (tie at cutoff, broken by id) |
| S-gold | s0 | text-wu / writer score (registered text bar) | mixed | 0.2847 | 0.9117 | 0.4658 | 1546/2400 (64.42%) (tie at cutoff, broken by id) |
| S-gold | s0 | text-wu / writer score (registered text bar) | known | 0.5173 | 0.7786 | 0.3304 | 424/1200 (35.33%) (tie at cutoff, broken by id) |
| S-gold | s0 | text-wu / writer score (registered text bar) | unknown | 0.0520 | 0.9741 | 0.8272 | 1122/1200 (93.50%) (tie at cutoff, broken by id) |
| S-gold | s1 | soft / reader margin | mixed | 0.3560 | 0.8800 | 0.3856 | 1332/2400 (55.50%) (tie at cutoff, broken by id) |
| S-gold | s1 | soft / reader margin | known | 0.5447 | 0.8261 | 0.2493 | 401/1200 (33.42%) |
| S-gold | s1 | soft / reader margin | unknown | 0.1673 | 0.8913 | 0.6372 | 949/1200 (79.08%) (tie at cutoff, broken by id) |
| S-gold | s1 | text / reader margin | mixed | 0.3580 | 0.8767 | 0.3843 | 1326/2400 (55.25%) (tie at cutoff, broken by id) |
| S-gold | s1 | text / reader margin | known | 0.5507 | 0.8265 | 0.2423 | 386/1200 (32.17%) |
| S-gold | s1 | text / reader margin | unknown | 0.1653 | 0.8883 | 0.6403 | 952/1200 (79.33%) (tie at cutoff, broken by id) |
| S-gold | s1 | text-wu / writer score (registered text bar) | mixed | 0.2710 | 0.9065 | 0.4887 | 1587/2400 (66.13%) (tie at cutoff, broken by id) |
| S-gold | s1 | text-wu / writer score (registered text bar) | known | 0.4940 | 0.7690 | 0.3572 | 459/1200 (38.25%) (tie at cutoff, broken by id) |
| S-gold | s1 | text-wu / writer score (registered text bar) | unknown | 0.0480 | 0.9775 | 0.8358 | 1128/1200 (94.00%) (tie at cutoff, broken by id) |
| S-gold | s2 | soft / reader margin | mixed | 0.3683 | 0.8828 | 0.3678 | 1295/2400 (53.96%) (tie at cutoff, broken by id) |
| S-gold | s2 | soft / reader margin | known | 0.5667 | 0.8199 | 0.2321 | 373/1200 (31.08%) |
| S-gold | s2 | soft / reader margin | unknown | 0.1700 | 0.8951 | 0.6317 | 945/1200 (78.75%) (tie at cutoff, broken by id) |
| S-gold | s2 | text / reader margin | mixed | 0.3733 | 0.8756 | 0.3674 | 1280/2400 (53.33%) (tie at cutoff, broken by id) |
| S-gold | s2 | text / reader margin | known | 0.5753 | 0.8177 | 0.2257 | 359/1200 (29.92%) |
| S-gold | s2 | text / reader margin | unknown | 0.1713 | 0.8859 | 0.6348 | 943/1200 (78.58%) (tie at cutoff, broken by id) |
| S-gold | s2 | text-wu / writer score (registered text bar) | mixed | 0.2883 | 0.9065 | 0.4603 | 1535/2400 (63.96%) (tie at cutoff, broken by id) |
| S-gold | s2 | text-wu / writer score (registered text bar) | known | 0.5253 | 0.7593 | 0.3243 | 412/1200 (34.33%) (tie at cutoff, broken by id) |
| S-gold | s2 | text-wu / writer score (registered text bar) | unknown | 0.0513 | 0.9769 | 0.8274 | 1123/1200 (93.58%) (tie at cutoff, broken by id) |

Existing intervals (not recomputed here): tier 4 registered soft/reader minus C6-tau and the post hoc fixed-score contrasts, `freeze/tier4/compose_u/rc_oracle_n8.json` and `experiments/revision_2026_12_05/fixed_margin_contrasts.json`; tier 2, `freeze/tier2/rescore_2x2.json`; 7B D per seed and scoring, `experiments/scale7b/results/p1/curves-test-s{0,1,2}.json` and `reading-p1.json`.
Source: `experiments/revision_2026_12_05b/central_comparison.json` (written by `scripts/analysis/revision_2026_12_05b/central_comparison.py` from `experiments/per_item/` with the definitions of `scripts/analysis/verify_per_item.py`); the figure generator recomputes it from the per-item rows when they are present and stops on any difference.

### B.11 Tier 4: the tail diagnostic and whole candidates (n-best)

*Moved from Section 1.4 of the main paper on 2026-12-05 (revision after independent audit 3, trim). Text, numbers, status labels and source comments are as they stood.*

**What the reader takes from the distribution (eval-only diagnostic).** A soft handoff carries two things beyond the
top token: how much mass the top token has, and which tokens hold the rest. We separate them at tier 4 without
retraining, at the selected T per N, by rewriting the writer's distribution before it is mixed into embeddings. One
variant permutes the tail over random tokens (the top token, its mass and the entropy are kept; the identity of the
alternatives is destroyed). The other spreads the tail evenly (only the top token and its mass are kept). On the
confabulation set the soft handoff's AURC under the reader's margin is 0.028 / 0.032 / 0.043 at N = 2 / 4 / 8
unmodified, 0.027 / 0.029 / 0.050 permuted and 0.025 / 0.033 / 0.048 flattened; no paired difference from the
unmodified mixture is resolved (95% intervals from [-0.012, 0.003] to [-0.001, 0.015]), and all three variants keep
a lower AURC than C6-tau (0.091 / 0.086 / 0.100; every paired interval is below zero). Under these two
perturbations, tail identity had little resolved effect on oracle confabulation AURC. It did affect accuracy at
N = 8: accuracy on the confabulation set falls from 0.886 to 0.859 (permuted) and 0.854 (flattened), and on known
two-hop chains the permuted variant's AURC is worse by [0.001, 0.035]. At N = 2 and 4 accuracy did not fall (0.880
to 0.895 / 0.882, and 0.888 to 0.903 / 0.891). The unresolved AURC differences bound the effect on this sample to
about 0.015; they do not show that the reader ignores the tail, and the N = 8 accuracy loss shows that it does not.
We therefore do not conclude that the reader needs only the top token and its mass. Scope: the diagnostic was added
after the tier 4 pre-registration, with no registered prediction, and is exploratory. It is evaluation only, on one
specialist set (retrained, seed 0) with oracle routing; it was not repeated with the trained routers, on other seeds
or at tier 2.

**Whole candidates in place of the blend (pre-registered, training-free).** The diagnostic leaves a question open: the
per-position mixture blends pieces of different names, so the tail may have had little effect on AURC because it is
not a usable alternative. We tested that at tier 4 by sending the writer's top k complete names with their probabilities
(beam search over the name's tokens; k = 3 primary, k = 2 gives the same verdicts), in three forms: one reader pass
per candidate with the answer decoded from the weighted mixture of the passes (marginal), one span whose embeddings
are the weighted sum of the candidates' embeddings (embed), and the candidates and weights written as text. The
precondition held: on validation rows where the top candidate is wrong, the true bridge is candidate 2 or 3 on
45 of 105 (0.43). Under oracle routing the marginal arm's AURC on the confabulation set is 0.038 / 0.035 / 0.040 at
N = 2 / 4 / 8, against 0.063 / 0.057 / 0.065 for the argmax handoff, 0.091 / 0.086 / 0.100 for C6-tau and
0.028 / 0.032 / 0.043 for the soft mixture. It has lower AURC than argmax (-0.025 [-0.034, -0.016] at N = 8) and
than C6-tau at every N. Its difference from the soft mixture was not resolved (-0.004 [-0.014, 0.006] at N = 8,
+0.010 [-0.000, 0.019] at N = 2), so the pre-registered selective-prediction hypothesis H-N1, that it would be
below the soft mixture, fails; and it trails the soft mixture on accuracy (0.838 against 0.886 at N = 8; argmax
0.802). In the control, with candidates 2..k taken from another row and the weights kept, the marginal arm's AURC
changed little (real minus shuffled -0.001 [-0.005, 0.002] at N = 8; no N resolved), so the hypothesis that the AURC
gain comes from the identity of the alternatives (H-N3) fails. That is consistent with the weights carrying most of
the AURC gain over argmax; the control does not isolate them as its only cause. Some intact alternatives did recover
answers: on eligible known rows where the top candidate is wrong and the true bridge is among the k, the marginal
arm answers 71 of 157 correctly (0.45 [0.37, 0.56]; 14 of 41, 29 of 55 and 28 of 61 at N = 2 / 4 / 8; the accuracy
hypothesis H-N2 holds). Those are under 3% of rows. The one-pass embed arm is within 0.01 AURC of the marginal arm
at every N (H-N4 holds; we had predicted it would not). Candidates written as text are far worse than every other
arm (AURC 0.26-0.31, accuracy 0.56-0.59). Two of the four hypotheses held and two failed; one of our four
predictions was right. With the trained routers (descriptive; three router seeds at N = 8) the sign against the soft
mixture changes: the marginal arm is 0.053 AURC behind it at N = 8 (range 0.044-0.062 over router seeds), and its
difference from C6-tau was not resolved on any router seed (-0.004 to +0.011, every interval includes zero). So in
this setting intact alternatives did not lower AURC beyond what the top candidate and the weights gave, and they did
recover some answers. Scope: evaluation only, one specialist set, shuffled controls under oracle routing only; tier 2
was not run.

## Corrections (maintenance release, 2026-12-04)

*Label added 2026-12-05 (revision after independent audit 3).* Each entry below is a dated record of a correction made on 2026-12-04 to the appendix text of the 2026-12-03 public freeze, named in brackets. Section names in the entries are those of that version, and the quoted new wording is the 2026-12-04 wording, not necessarily the current text. The entries themselves are unchanged.

Values were re-verified on the cited artifacts before each change. No registered verdict, threshold or label changes.

- *[Corrects the 2026-12-03 public-freeze text.]* A.9, E2 gate amendment (exposure correction): fit-val identities observed before the amendment "0.36-0.45" ->
  "0.36-0.47", with a sentence stating that `protocol_select.json` already held R2-MLP seed 1 at 0.470 (weight decay
  0) and that the amended gate then selected that setting; the earlier range understated what had been seen
  (crosswalk 2026-12-04, chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.3, tier 1 bridge: "an identity test (48 prompts, equal logits) was the G0 check" -> the check was run on the
  original k = 16 bus (narrow, wide, no-gate) and the realised bridge inherits zero-init by construction; the test
  did not build the realised bridge (crosswalk 2026-12-04, chunk F).
- *[Corrects the 2026-12-03 public-freeze text.]* A.4, tier 4 data: "2,000 2-hop and 1,000 3-hop test chains" -> "... at N = 4 and 8 (1,656 and 624 at N = 2)"; the
  N = 2 test files are smaller (crosswalk 2026-12-04, chunk F).
- *[Corrects the 2026-12-03 public-freeze text.]* A.5, C2C L768 / L32 budget: "7.4 and 6.9-7.7 GPU-h" -> adds "(seeds 42-43; seed 44: L768 8.4 h including evals,
  L32 not recorded)"; the range covered two of three seeds (crosswalk 2026-12-04, chunk F).
- *[Corrects the 2026-12-03 public-freeze text.]* A.5, tier 2 gates (H3): "0.083 GPU-h per seed" -> "0.083-0.084"; seed 44 took 0.0844 h (crosswalk 2026-12-04,
  chunk F).
- *[Corrects the 2026-12-03 public-freeze text.]* A.6, Seeds: "two seeds for C and L768, one for N and L32-full" -> "below the minimum only for L32-full (one seed);
  every 10% arm (C, S, N, L768, L32) has three seeds"; the sentence predated the third seeds (crosswalk 2026-12-04,
  chunk F).
- *[Corrects the 2026-12-03 public-freeze text.]* A.6, Bootstrap intervals: "1,000 for every AURC and AURC difference" -> adds the exception of a 300-draw run for
  the second writer seed at T = 1; one stage file overrides the default (no quoted interval changes) (crosswalk
  2026-12-04, chunk F).
- *[Corrects the 2026-12-03 public-freeze text.]* A.6, new Rounding paragraph: every printed value is rounded once from the unrounded value or from counts, and values
  exactly on a .5 boundary are rounded half up; states the convention the boundary values already follow (crosswalk
  2026-12-04, chunks A, F, G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.7, claim (4): "Edge of 0.05-0.06 AURC over gated text" -> adds "(oracle routing, confabulation set; 0.03-0.06 with
  trained routers)"; the condition was not stated (crosswalk 2026-12-04, chunk F).
- *[Corrects the 2026-12-03 public-freeze text.]* A.9, run 2 D7: held-out identity "0.047-0.053" -> "0.047-0.052"; the maximum is 36 / 686 = 0.0525, rounded once
  (crosswalk 2026-12-04, chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.9, table (i): A2's head on fit-val "0.971 / 0.950 / 0.956" -> "0.971 / 0.949 / 0.956"; seed 1 is 1,296 / 1,365
  (crosswalk 2026-12-04, chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.9, table (i): teacher-forced agreement at step 0 "0.975" -> "0.976"; the three-seed mean is 0.9757 (crosswalk
  2026-12-04, chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.9, table (i): A2's greedy name "0.973" -> "0.972 (all 908 rows)"; 883 / 908, and the row set differs from the
  section's (crosswalk 2026-12-04, chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.9, D6: linear probe "0.033 against 0.050" -> "0.033 against 0.051"; the mean of 32 / 684, 36 / 686 and 36 / 688 is
  0.0505, rounded once (crosswalk 2026-12-04, chunks E and G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.9, protocol fix: "R1 reaches 0.943-0.945 on seed 1" -> "0.940-0.945"; 0.943 was one grid point, the grid spans
  0.9399-0.9451 (crosswalk 2026-12-04, chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.9, amended-gate table: R2 seed 1 identity "0.381" -> "0.380"; 261 / 686, rounded once (crosswalk 2026-12-04,
  chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.9, relation table: run 2 state MLP interval ends "-0.018" and "+0.018" -> "-0.019" and "+0.019"; the bootstrap
  rerun gives -/+0.018519 (crosswalk 2026-12-04, chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.9, exploratory mid-layer reads: "identity read over frequent entities is 0.003-0.051" -> "over entities with >= 5
  / 10 / 15 fit rows is 0.003 / 0.016 / 0.051 (three-seed means)"; the population was not stated (crosswalk
  2026-12-04, chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.9, E3: "At L = 800, base-all minus own is +0.356 [+0.331, +0.383]" -> "read post hoc (the registered H-K3 cost
  comparison, void here), ... +0.356 [+0.330, +0.383]"; the contrast's status was not stated, and the lower end is
  0.33046 rounded once (crosswalk 2026-12-04, chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* A.9, E3 timing: "The gated arm's tau came out at 0 (coverage 1.0), so it equals the reuse arm" -> "... at 0
  (coverage 1.0) in 10 of 12 arm-length cells and its coverage was at least 0.99 in the other two, so it is all but
  identical to the reuse arm"; tau was 0.0078 and 0.0156 in two cells (crosswalk 2026-12-04, chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* Applied earlier the same day (commit `7da0f5b`), audit report 1 item 1: the writer-signal AURC gain 0.078
  [0.065, 0.092] named as the post hoc R3 vs R2 pair, with registered HI-5 (R3 vs R0) at 0.077; made in the main
  paper and claim matrix, no text in this appendix (independent audit report 1, `audit/REPORT.md`).
- *[Corrects the 2026-12-03 public-freeze text.]* Applied earlier the same day (commit `7da0f5b`), audit report 1 item 2: A.9 E2 tables labelled overall identity
  (all eligible held-out rows) against conditional identity (rows whose true first-token group holds at least two
  fit-train classes); R2-MLP seed 1 rounded once from counts, 0.416 -> 0.415 (285 / 686) and +0.053 -> +0.054
  (32 / 598) (independent audit report 1, `audit/REPORT.md`).
