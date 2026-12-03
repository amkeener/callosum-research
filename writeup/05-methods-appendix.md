# Methods appendix for the main paper (draft)

Draft, 2026-11-27. Companion to `writeup/04-main-paper.md`. Every fact is taken from
`writeup/03-methods-reference.md` ("methods ref") and, where marked, from the main-paper draft ("04"). Source
comments follow 04's convention (`t1` / `t2` / `t3` / `t4` = the tier READMEs; `c2c` = the C2C README; `gpu` = the
GPU-hours table; `plan` = the project plan). "derived" marks arithmetic done here on cited values. Details the
methods reference did not hold were filled in on 2026-11-29 from primary sources, named in the source comments:
`cfg` = a file under `configs/`; `freeze` = the `run_config.json` each run wrote, as kept in the 2026-11-03 results
freeze; `code` = a file in the released code. Where a config and a plan differ, the config that ran is reported.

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
| oracle / router | Tier 4 routing by the true owning domain, or by a trained classifier that emits a domain label | Section 5.4 |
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
| G2 | Tier 2 gate, restated as four criteria on the confirmation split: (1) C3-soft separates from its shuffled control; (2) C3-soft's confabulation rate is below C3-argmax's by more than the seed range; (3) no wide arm beats the narrow channel on all three seeds; (4) C3's interference is smaller than C5's by more than the seed range. Both arms of criterion 2 are training-free, so it was scored against the bootstrap interval. Signed 2026-10-30: 1 and 2 met with the claim revised, 3 superseded, 4 not met | Section 5.1 |
| G3 | Tier 3 gate, as last revised (2026-10-29) for the one-way stage: the gated projector's held-out-image accuracy within C8's seed range, its hub interference smaller than C8's by more than the seed range, and a hiding benefit above zero on image-irrelevant questions; accuracy alone does not pass. Not taken, because the tier was cut | Section 6 |
| G4 | Tier 4 reading: five readings in order of support, signed by the PI | Section 5 |
| margin, margin AUC | Top-1 minus top-2 logit of the reader's first answer token; AUC of that margin for correct against wrong answers (0.5 = uninformative) | Section 4 |
| confabulation rate | Share of items answered wrongly with a margin at or above the median margin of the model's correct answers on its own task | Section 4 |
| selective accuracy | Accuracy over the items the system answers at a given coverage; risk = 1 - selective accuracy | Section 4 |
| AURC | Area under risk over coverage; lower is better | Section 4 |
| recall bar | Each domain's held-out-phrasing and inline one-hop accuracy within 0.02 of the specialist's | Section 5.2 |
| S, S(N) | Build cost of the modular system: specialists plus router(N), in GPU-hours | Section 5.2 |
| G | Generalist GPU-hours to the recall bar (not the matched budget) | Section 5.3 |
| b | Cost of one update: retraining the changed specialist and the router | Section 5.3 |
| K | Break-even number of builds, K = S / (G - b) | Section 5.3 |
| K' | K' = (S - G) / (G - b): the break-even count when the generalist's first build is charged as well (K treats it as sunk). It is 0.32 at N = 8 on the one generalist seed that reached the bar and an upper bound elsewhere. Reported in the tier 4 results table only; 04 reports K | not used in 04 |
| T | Softmax temperature applied to the writer's distribution before the soft write | Section 3 |
| T* | T chosen on a calibration criterion instead of accuracy (A.6). The label is introduced here; 04 writes "a calibration-chosen T" | Section 4 |


### A.2 Models and hardware

**Models.** Specialists at tiers 1, 2 and 4, and the tier 4 router, are full fine-tunes of Qwen3-0.6B. Generalists
are Qwen3-1.7B with a rank-256 LoRA (279M trainable parameters, 23.4% of 2N at tier 1), plus one Qwen3-4B rank-256
LoRA with gradient checkpointing at N = 8. The sizing rule is the base model one size up; the discrete-size mismatch
is a stated limitation. Tier 0 uses Qwen3-0.6B (596M parameters) as the frozen receiver, Qwen2.5-0.5B-Instruct (494M)
as the frozen sharer, and the released C2C fuser for that pair (a 478M-parameter projector, 44% of 2N). Tier 3 uses a
frozen SigLIP-B/16 encoder at 224 px (196 patch tokens, width 768) writing into B3r. No judge model is used in any
tier: confabulation is scored by logit margin.

**Hardware and precision.** Every run used one RTX 6000 (Turing, 24 GB) on a host with an EPYC 7443 and 188 GB of
memory. Turing has no bf16, so published bf16 recipes were adapted. Frozen specialists run in fp16 with the bridge or
LoRA weights in fp32; full fine-tunes keep fp32 master weights under fp16 autocast; a GradScaler is used throughout.
The specialists themselves at tiers 1, 2 and 4 were trained in pure fp32. The N = 8 router was trained in fp32 after
its fp16 run went non-finite. GPU-hours are wall-clock time on the one card as the trainer records it.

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
m = clamp(tanh(s), 0, 1), zero-initialised, so step 0 reproduces B exactly; an identity test (48 prompts, equal
logits) was the G0 check. The bridge has 1.60M parameters in B's loss path, 0.135% of 2N. The planned k sweep was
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
the writer's end-of-sequence mass is dropped and the mixture renormalised over name tokens, which is why T = 2 keeps
accuracy there where tier 2's codebook lost it.

**Learned gates (tier 2, Section 6).** The write gate is m = tanh(Linear(x)) at each aligned name position and the
hide gate is g = clamp(tanh(.), 0, 1). The input x concatenates the reader's embedding-layer state, the soft write,
and the writer's decision state. After the dead gate and the saturated gate, the rule for every new gate is a sigmoid
on a bounded pre-activation with its start set from the base rate; existing gates were left as built so earlier
numbers stay comparable.

**Router (tier 4).** One router per N: a full fine-tune of Qwen3-0.6B whose output names the domain (`<d0>` to
`<d{N-1}>`) or `none`. It is trained on a router split generated with the tier 4 data. Under oracle routing the true
owner is used and unknown subjects go to a seeded random domain. The router reads the hop's question in the common
prompt format (A.8): the original question at hop 1, and at later hops the question with the handed-off name
substituted as text. The label is ordinary text in the base vocabulary; no token is added, so `<dk>` is four Qwen3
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

### A.4 Data

**Tier 0.** MMLU-Redux (5,632 items) and ARC-Challenge (1,150) are the decision benchmarks; OpenBookQA (500) and
C-Eval (12,342) are reported, and C-Eval was dropped from the trained arms for cost. The multiple-choice E split
pools 19,624 items. The free-form E split is TriviaQA (17,944) plus NQ-open (3,610), 21,554 items, greedy decoding,
32 new tokens, exact match after SQuAD normalisation on the first line. Its prompt (an answer-only instruction with
three fixed few-shot turns) was changed after a 20-item smoke test and was not pre-registered.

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
50 unknown entities. Per N: 770 joint training chains per ordered pair (1,540 / 9,240 / 43,120 at N = 2 / 4 / 8),
25% of them 3-hop; 1,000 validation chains; 2,000 2-hop and 1,000 3-hop test chains; a confabulation set of 3,000
(1,500 known, and 500 each with an unknown entity at hop 1, 2 or 3); and a 1,000-row calibration-validation set,
half unknown, used only to choose T.

**Post-registration data changes at tier 4.** The retrained specialist set adds a further 20% of "unknown" rows on
its own random stream, three times the original 10% (derived). It was a PI-approved revision made after the tier
4 pre-registration and is the paper's primary set for calibration; the original set is the robustness row. The update
event re-draws 10% of one domain's 2,800 facts (280) and adds 500-row tests of changed and unchanged chains.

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


Budget (ii) at tier 2 is the two confirmation specialists, 0.340 + 1.516 = 1.86 GPU-h. C7 is matched in parameters
and data; its GPU-hours are recorded, not matched. Tier 1b step arms ran on an uncached step path and tier 2 on a
cached one, so their GPU-hours do not compare unadjusted.

Batch sizes the table omits: 128 for the tier 2 B specialists (B, B2, B3r), the tier 2 trained bridge, the H3 gates
and the tier 4 routers; 64 for the 4B generalist, in one optimiser step without accumulation. LoRA alpha, dropout
and target modules are the same for every LoRA arm and are given in A.2.

Recall-first selection, used by the rerun and the constant-epoch series, ranks the checkpoints evaluated every
1,000 steps. Each domain has two bars, the specialist's held-out-phrasing and inline accuracy minus 0.02. A
checkpoint that meets every bar ranks above any that does not, and chain validation accuracy orders the
checkpoints that meet them. When no checkpoint meets every bar, the one whose worst shortfall against the bars is
smallest is chosen, with chain validation accuracy as the tiebreak. This is how the N = 2 rerun's checkpoint (step
1,000) was picked.

### A.6 Evaluation and statistics

**Seeds.** Three seeds is the minimum; seeded arms are reported as mean [min, max]. Arms with a bimodal gate run five
seeds and are reported per seed with the fraction that opens. Tier 0 is below the minimum for some arms: two seeds
for C and L768, one for N and L32-full.

**Standard errors (tier 0).** Per-benchmark binomial SE is 100 sqrt(p(1 - p) / n) points; an unpaired difference
uses sqrt(se1^2 + se2^2); a difference is called resolvable above 2 SE. The matched-minus-mismatched difference (A
against E) uses a paired SE from discordant pairs. A control "matches" if its seed mean is within 2 points of C on
both decision benchmarks. Every delta is against our own baselines.

**Bootstrap intervals (tiers 1, 2, 4).** Training-free arms have no seed variance and carry a 95% bootstrap interval
with resampling clustered on the key (tier 1), the person (tier 2) or the subject (tier 4), since items sharing a
cluster fail together. Differences between arms are paired on identical items; AURC differences use the paired
clustered bootstrap. All intervals are percentile intervals from a resampler with a fixed seed, with the same
cluster draws on both sides of a paired difference. The number of draws is 1,000 for the tier 1 table; 2,000 for
the tier 2 confirmation accuracies and their paired differences; 1,000 for every AURC and AURC difference at tiers
2 and 4 and in the 7B check; and 200 for the exploratory tier 2 temperature sweep. The result files do not record
the draw count; these are the values set in the scripts and stage files that produced them.

**Accuracy and interference.** Accuracy is exact match (tiers 1, 2) or chain accuracy (tier 4). Interference is the
reader's accuracy on its own task with the bridge minus the reader alone. At tier 4, handoff error is 1 minus
accuracy under oracle routing and routing error is oracle accuracy minus router accuracy.

**AURC.** Items are ranked by a confidence score and the system abstains from the least confident first. Risk is 1
minus selective accuracy; AURC is its area over coverage. The score is the reader's margin for the soft arm and the
writer's name log-probability for C6-tau. At tier 2, C6-tau's score is the best of five writer scores by AURC (all
within 0.006), a choice conservative for the soft arm. The confabulation threshold is the reader's median correct
margin on its own test (9.11 for B2).

**Temperature.** At tier 2, T was chosen from {0.5, 0.7, 1, 1.5, 2, 3} by validation accuracy with ties going to
T = 1, as pre-registered; it chose 0.5, which lies near the worst calibration. At tier 4, T is chosen per N from
{0.5, 0.7, 1, 1.5, 2} by AURC on the calibration-validation set: T = 2 at every N on the original specialists and
1.5 / 1.5 / 2.0 on the retrained set. The tier 2 re-score at T* used two-fold cross-fitting over people; both folds
chose 1.5. The exploratory tier 2 sweep, run post hoc on the confirmation split, scored T = 0.1, 0.2, 0.3, 0.7, 1,
1.5 and 2 beside the registered 0.5. The T* re-score chose among those eight values by the lowest AURC of the soft
arm gated on the reader's margin, with ties going to the lower T; the registered grid's T = 3 was not among them.
Tier 2 has no validation split with unknown people, so on the confabulation set the people were split in half
with a fixed seed and each half was scored at the T chosen on the other half. On the joint confirmation split T* is
the value chosen on the whole confabulation set, a disjoint file; it is also 1.5.

**Compute and cost.** Matched compute is GPU-hours, not steps. Break-even is K = S / (G - b), with G the generalist's
GPU-hours to the recall bar. Parameter costs are stated as a percentage of 2N, the pair's total parameters.

**Prompt templates.** Questions and targets are produced by the per-tier data generators released with the code;
the C1-CoT target format is given in A.1. The templates are quoted in A.8.

### A.7 Pre-registered and exploratory claims

Pre-registrations were committed before the numbers they predict. "PI revision" marks work added after a
pre-registration with the PI's approval and reported as post hoc (the tier 4 README's heading for it is "Owner
revision").

| abstract claim | status | dated source |
|---|---|---|
| (1) C2C controls recover 65-129% of the gain without the sharer or its content | Pre-registered test on the seed means: every control within 2 points of the retrain on the decision benchmarks; all pass. The percentage is a descriptive summary. The interval-based non-inferiority analysis at the same margin was added post hoc (2026-11-28): across seeds it holds on MMLU-Redux for self-fusion, the rank-32 LoRA and the train-time shuffle, and on ARC for the rank-32 LoRA only, under a pooled seed variance (inconclusive elsewhere, not failed); the rank-768 LoRA is not shown non-inferior on MMLU-Redux. Three seeds per arm; the third seeds of C, L768 and the train-time shuffle (and its second) were run after the freeze, 2026-11-28 to 11-30 | c2c "Phase 0 capacity controls", 2026-10-18; `experiments/c2c/equivalence.json`; `scripts/analysis/c2c_equivalence.py` |
| (1) Item-level transfer +0.18 points (SE 0.12) | Arm E pre-registered with the controls. The free-form split was pre-registered with a null prediction, which holds; its prompt change was not registered | 2026-10-18; commit `f1aabab`, 2026-11-04 |
| (2) One pass carries only the next-token decision (probes 0.90 against chance) | Diagnostic, run to explain a failed decode on held-out keys; no prediction was written before it | t1 "Training-free pipeline and what A actually exposes" |
| (2) One writer step per later decision recovers it | Pre-registered go rule (step probe at least 0.5), passed at 0.917. The teacher-forcing prediction of 0.60-0.66 per seed failed (0.49-0.564) | t1 "Phase 1b: writer steps", 2026-10-26; "gate-opening bimodality", 2026-10-27 |
| (3) Soft handoff composes at 0.944 [0.931, 0.957], nothing trained | Pre-registered (F1-F4), confirmed on a fresh split. The arm was designed after the trained bridge missed | t2 "C3 fix arm: pre-registration", 2026-10-29 |
| (3) Trained mid-layer bridge reaches 0.112 | Pre-registered prediction missed on all 5 seeds | t2 "Pre-registration", 2026-10-29 |
| (4) Composition ties the best generalist seeds on 2-hop accuracy and does not beat them | Pre-registered parity prediction (Q6) holds on the composed side. The range includes the retrained specialists, a PI revision | t4 pre-registration, commit `39253cb`, 2026-11-01 |
| (4) Soft handoff is the best-calibrated arm at every N | Pre-registered in the opposite direction (Q8: gated text at least as good); fails at every N | same, 2026-11-01 |
| (4) Edge of 0.05-0.06 AURC over gated text | Post hoc: measured on the retrained specialists (PI revision). The pre-registered original set gives 0.11-0.14 | t4 "Owner revision", "retrained specialists" |
| (4) The edge belongs to the channel | Post hoc: eval-only 2x2 and combined-gate arms, and generalist calibration from the constant-epoch series (PI revision) | t4 "The 2x2", "Limitations stated" |
| (4) The edge does not grow with N | Pre-registered prediction of growth; fails. The numbered prediction is (Q2), which registers growth for the gap between gated text and the generalist's own confidence, and fails as stated. No numbered prediction registers growth of the soft arm's edge over gated text: (Q8) predicted the opposite ordering, by 0.005-0.02 at every N | t4 pre-registration, 2026-11-01 |
| (4) The reader uses the top token's mass, not the identity of the alternatives | Exploratory, evaluation only, added 2026-11-28 after the tier 4 pre-registration with no registered prediction. One specialist set (retrained, seed 0), oracle routing, the selected T per N; 1,000 subject-clustered paired bootstrap draws. Not repeated with trained routers, other seeds or tier 2 | t4 "Entropy against identity in the soft handoff", 2026-11-28; `experiments/tier4/entropy_diag.json`; `scripts/analysis/tier4_entropy_diag.py` |
| (4) At 7B / 8B on real 2-hop questions the soft edge over gated text is not seen; the reader's margin is the better gate | Pre-registered before any run on the real models (quantities, preconditions, decision rule, predictions). Nothing trained; one model pair; the same 3,000 test rows under three data seeds. The T grid was extended on the calibration split, as the pre-registered rule requires when T* is at the grid's edge; one engineering deviation (a reader batch halved for memory). The prediction for T* missed. The same-model replication (P2) is void at its precondition | `experiments/scale7b/README.md` "Pre-registration", "Run log", 2026-11-28 and 2026-11-29; `experiments/scale7b/results/p1/` |
| (4), (5) The seed-44 generalist scores 0.888 where it first passes the recall bar (step 7,000, 1.7 GPU-h) and 0.954 at the end (2.8 GPU-h) | Post hoc rerun of one seed to its crossing step (2026-11-28); bit-identical to the original run where they overlap. One seed | t4 "Seed 44 at the recall-bar crossing step", 2026-11-28; `experiments/tier4/cross7000/c1calib_e_n8_s44_step7000.json` |
| (5) Cheaper to update (0.49 against at least 1.7 GPU-h) | Update event measured as designed; the generalist figure comes from the constant-epoch series (PI revision). The update cost is prediction (C4) of the cost-scaling branch, which was not the recorded branch: b about 0.4 GPU-h, range 0.25-0.45. Measured 0.485, just above the stated range and scored as holding on "about 0.4"; (C5) covers the break-even | t4 "Domain update event", "Owner revision" |
| (5) Not cheaper per query (corrected 2026-11-30) | Pre-registered prediction (composed 1.5-2.5 times slower): level at N = 2, holds at N = 8. The earlier "fails in the favourable direction" rested on a generalist timing that is not in the committed files | t4 "Break-even", predictions (C7), 2026-11-01 |
| (5) Cheaper to build on two generalist seeds of three | Post hoc: G from the constant-epoch series (PI revision); not claimed | t4 "Owner revision", "Break-even" |
| Two learned gates failed | Dead gate: observed, then a pre-registered fix (opens 5 of 5). Saturated gate: half-open and balanced follow-up arms both re-saturate | t1 2026-10-27; t2 "Gate rule and H3 balanced arm" |
| The inhibition hypothesis failed | Pre-registered (H1-H5): H1, H4, H5 hold, H2 misses, H3 fails with the signal present. The first reading was wrong and was corrected 2026-10-30 | t2 "H3 with two gates: pre-registration", 2026-10-29 |
| (4) The reader-size ladder: the reader's margin is the better gate at every rung; neither explanation of the tier 2 difference met its criterion; a feasibility result | Exploratory, with readings fixed before any run; every rung fails the main check's P-a (0.60), so the per-rung result files say void and the ladder is read under its own rule (rungs, the 0.30 interpretability bar, the two readings, predictions). Nothing trained; four rungs, three data seeds each. The two 0.6B-reader rungs fall below the bar and are not interpreted. The recorded prediction ("context explains it") did not meet its criterion | `experiments/scale7b/README.md` "Reader-size ladder" and "Ladder result", 2026-11-29 |
| A training-free gate on the reader's confidence removes the interference; it equals selection; peer arbitration by mutual inhibition is not supported. The message is one-way (dual-signal gating); the peer setting is an output-level ensemble. The paired AURC comparisons between arms other than both-against-always-write are post hoc (`aurc_pairs_posthoc.json`) | Pre-registered before any number (definitions, arms, Q-gates, HI-1 to HI-5, HP-1, HP-2, readings, predictions); the selection was committed before the test split was opened. Nothing trained: one tier 2 specialist pair, three derangement seeds per shuffled control, person-clustered bootstrap, and the peer setting repeated on two tier 4 pairs. The confabulation-AURC observation for the writer's direction is outside the decision rule. Predictions: HP-1 was wrong | t2 "Two-way inhibition: pre-registration" and "run log", 2026-11-29; `experiments/tier2/inhibition/` |
| A sequential soft round trip (A to B to A) works on the primary specialist set (0.978 against 0.992 with gold names) and needs both messages; no gain over tokens; the 0.05 margin fails on the original set, where text fails equally | Pre-registered before any new number (arms, preconditions P-a to P-c, H-R1 to H-R5, predictions); the pooled soft, argmax and text accuracies on the split were already known and the registration says so. Nothing trained; tier 4 N = 2, 624 three-hop chains, oracle routing, three shuffle seeds, subject-clustered paired bootstrap. Preconditions hold on both sets. Primary: all five hold, H-R3 against its prediction. Replication: H-R1 and H-R4 fail. The reading of the replication failure is post hoc | t4 "Reciprocal handoff (A to B to A): pre-registration" and "run log", 2026-11-30; `experiments/tier4/reciprocal.json` |
| (4) N-best whole candidates do not beat the soft mixture; the calibration gain over argmax does not depend on which alternatives are sent | Pre-registered before any number (arms, candidate and weight rules, the precondition, H-N1 to H-N4, predictions). Nothing trained; N = 2, 4, 8, one specialist set, oracle routing primary, three shuffle seeds, subject-clustered paired bootstrap. Precondition held; H-N1 and H-N3 fail, H-N2 and H-N4 hold; one of four predictions right. The reading that the gain comes from the weights is ours, not registered. Tier 2 was not run (stated in the pre-registration) | t4 "N-best whole candidates: pre-registration" and "run log", 2026-11-29 / 30; `experiments/tier4/nbest.json` |
| (2) No practically sufficient single-pass readout of a whole multi-token name was found (E2, closed 2026-12-03; Section 2) | Pre-registered (precondition, arms, H-V1 to H-V4), with amendments 1 (logistic identity probe) and 2 (splice length) committed before run 2 and before any vec-arm number. The precondition (identity >= 0.90 on every seed) failed twice: run 1, 0.010-0.014, a build that departed from the spec and is kept on record; run 2, 0.045-0.052. Void: no arm and no hypothesis was tested. Follow-ups, each registered as descriptive before its numbers: the diagnostics D1-D7 (2026-12-02; the relation baselines added to them are post hoc) and the protocol fix (2026-12-03; candidates, grids, the first-token gate, baselines, shuffles, intervals and the reading table fixed first). Registered failure, preserved: no candidate passes the >= 0.95 first-token gate (A2's own head 0.9495 on seed 1's validation rows), reading "not recoverable by a control-passing readout". Post hoc: amendment 1 of the protocol fix (2026-12-03; gate = the native head's accuracy on the same validation rows minus 0.01, per seed), made after validation identity results had been observed and before any held-out result of the protocol fix had been computed or inspected; no further threshold amendments. Under it the registered reading is "inconclusive" (the substantial-and-robust criteria are not met), which closes E2. Exploratory: the mid-layer reads and their relation-aware point estimates | t2 "Entity vector (E2): pre-registration", amendments 1 and 2; "E2 diagnostics (descriptive): pre-registration"; "E2 protocol fix: pre-registration", "amendment 1", "report"; "E2: consolidated findings and closure", 2026-12-02 / 03; `experiments/tier2/entity_vector/{pre,diagnostics,protocol_select,protocol_select_amended,protocol}.json` |
| Cache reuse for shared context: specialists collapse behind neutral text; base-encoded context recovers part of it (E3; Limitations) | Pre-registered (precondition, arms, H-K1 to H-K4, predictions; the gated arm a PI addition). Precondition (own keeps 0.80 of its no-context accuracy) fails at every length, so H-K1, H-K3 and H-K4 are void; H-K2 fails at 800 tokens. The base-cache recovery and its two candidate mechanisms are exploratory; the seeds vary passage and shuffle, not weights. Timing is reader-side only | t4 "Cache reuse (E3): pre-registration", 2026-12-02; `experiments/tier4/cache_reuse.json` |
| Vision tier cut at its precondition | Pre-stated bars, each before its number; the placeholder bars fail and G3 was not taken | t3, 2026-10-30 and 2026-10-31 |
| Quality at equal total compute is not supported | Gate records: G1 passed on its pre-registered criterion and is unsupported at matched total compute; G2 signed with the claim revised; G4 signed | t1 "G1 decision", 2026-10-26 / 27; t2 "G2 record", 2026-10-30; t4 "G4 reading", 2026-11-03, signed 2026-11-08 |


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

Both are evaluation only: nothing trains, fp16, one lane of the GPU queue. Full write-up:
`research/2026-12-02-channel-options-e2-e3.md`.

**E2, one vector per entity (tier 2).** *Question:* can one writer pass, mapped into the reader's input embeddings,
replace the T = 4 decode steps of a name of 1-4 tokens? *Writer and reader:* A2 and B2 from the 2026-11-03 freeze.
*State:* A2's last-layer state at the last prompt position, one forward pass. *Data:* `joint_train` (12,792 rows;
85 % fit-train, 15 % fit-val, disjoint by person) to fit; `joint_val_key` (908 rows, 200 held-out people) for the
precondition; train, validation and probe people do not overlap. *Seeds:* three fit and shuffle seeds; a hypothesis
holds only on every seed. *Precondition:* a multinomial logistic probe over the bridge entities seen in fit-train
reads entity identity at >= 0.90 on held-out people. Rows whose entity never occurs in fit-train cannot be scored
and are excluded (224 of 908 on seed 0). *Arms (not run):* ridge, snapped-ridge and MLP maps from the state to the
T slot embeddings, one name token as text, and a shuffled state, against the step-based argmax and C3-soft arms.

| read from the one-pass state | accuracy |
|---|---|
| entity identity, logistic probe (precondition), seeds 0 / 1 / 2 | 0.045 / 0.052 / 0.049 (bar 0.90) |
| same, run 1 (build defect; kept on record) | 0.010 / 0.013 / 0.014 |
| first name token, A2's own output head (seed 0) | 0.981 |
| first name token, logistic probe (seed 0; 401 classes) | 0.536 (seed 1: 0.493) |
| name length, logistic probe (seed 0) | 0.420 (majority rate 0.438) |
| identity read back through the ridge map (seed 0) | 0.015 |

Run 1 scored a hit only when the predicted length was right and pooled one ridge lambda over slots; both departed from
the plan's spec, and run 2 (amendments 1 and 2) fixed them. The identity probe has about 7.8 fit rows per
class (10,830 / 10,851 / 10,902 fit-train rows over 1,394 / 1,400 / 1,391 classes, seeds 0 / 1 / 2) and chose 1e-5, the smallest lambda of its registered grid, on every seed. The diagnostics extended the
grid to {0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1}: the validation rows choose 1e-5 again on every seed, so
the value lies inside the grid; train accuracy is 1.000, L-BFGS stops on its tolerances after 13-76 iterations, and
held-out identity is 0.047-0.053. Lower regularisation does not help. The ridge map's lambda per slot was [1e4, 1e5,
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
| same, on the fit-val rows, seeds 0 / 1 / 2 | 0.971 / 0.950 / 0.956 |
| teacher-forced next-token agreement after 0 / 1 / 2+ fed tokens | 0.975 / 0.99 / 1.00 |
| A2's greedy name exactly right | 0.973 |
| most frequent fit-train entity with the row's true first token (D1) | 0.264 [0.254, 0.273] |
| rows whose first token no other B entity shares | 11.2 % |

| (ii) limits of the trained readouts (descriptive) | value |
|---|---|
| D2 positive control: linear first-token readout on native logits | 0.600 [0.594, 0.609] (head 0.98; train 1.000) |
| D5, entities with >= 10 fit rows, at 2 / 4 / 6 / all rows per class | 0.126 / 0.155 / 0.177 / 0.192 |
| D6, unconstrained MLP against the linear probe | 0.033 against 0.050 |
| D7, extended lambda grid | 1e-5 on every seed, inside the grid |

*Protocol fix.* Candidates, all on the final-norm state before any name token: R4, run 2's flat logistic; R1, a flat
logistic initialised at and penalised toward A2's head rows; R2, A2's argmax first token and then a logistic
restricted to that token's group; R2-MLP, the same two stages with an MLP; R3, R2 with rare entities pooled.
*Registered gate:* the first token a readout implies is right on >= 0.95 of the fit-val rows on every seed. **No
candidate passed.** A2's own head, the first stage of R2, R2-MLP and R3, reads 1,296 of seed 1's 1,365 fit-val rows
(0.9495); R1 reaches 0.943-0.945 on seed 1; R4 reads 0.00-0.08. The registered verdict was "not recoverable by a
control-passing readout at this sample size; recommend closing E2", and it is preserved as a registered failure
(`protocol_select.json`). *Amendment 1 (post hoc, 2026-12-03):* the gate was amended to A2's own head's accuracy on the same fit-val rows minus
0.01, per seed (gates 0.9613 / 0.9395 / 0.9455). The amendment was made after the fit-val results of the selection
step had been observed (identity 0.36-0.45 for R1, R2 and R2-MLP, and each candidate's first-token control) and before
any held-out result of the protocol fix had been computed or inspected; nothing else changed, and no further threshold
amendment was allowed. Under it R1, R2, R2-MLP and R3 are eligible (R3 at k = 3
pools nothing and equals R2), and the primary readout, chosen on fit-val only, is R2-MLP (fit-val 0.433).

| eligible readout (amended gate) | held-out identity, seeds 0 / 1 / 2 | first-token control |
|---|---|---|
| R1 | 0.406 / 0.388 / 0.387 | 0.953-0.958 |
| R2 (= R3) | 0.398 / 0.381 / 0.375 | 0.977-0.980 |
| R2-MLP (primary) | 0.430 / 0.416 / 0.429 | 0.977-0.980 |

These identities are about eight times run 2's probe (0.045-0.052) and are not relation-controlled. *(iii) The relation confound.* The prompt's relation fixes the bridge's
kind. On the rows whose true first-token group t holds at least two fit-train classes (598-602 per seed), the most
frequent fit-train entity given t scores 0.166 / 0.144 / 0.167, and given (t, A-hop relation) 0.296 / 0.284 / 0.297.
As registered in the diagnostics, over the t-only baseline, run 2's readouts gain +0.139 (logistic), +0.187 (MLP) and
+0.107 (native logits), every interval excluding zero. Over the relation baseline, which the protocol fix registered
as primary, most of that is gone:

| readout, entity within its true first-token group | over the (t, A-hop relation) baseline | over the (t, A-hop relation) shuffle |
|---|---|---|
| run 2 state logistic | +0.017 [-0.030, +0.062] / +0.005 [-0.038, +0.051] / -0.005 [-0.049, +0.040] | +0.013 / +0.023 / +0.007; none excludes 0 |
| run 2 state MLP | +0.033 [-0.018, +0.083] / +0.072 [+0.018, +0.126] / +0.057 [+0.010, +0.102] | -0.013 / +0.042 [+0.000, +0.085] / +0.040; none excludes 0 |
| run 2 native logistic | -0.025 / -0.037 / -0.018; none excludes 0 | -0.008 / -0.002 / +0.027; none excludes 0 |
| **R2-MLP (primary)**, accuracy 0.365 / 0.338 / 0.345 | +0.070 [+0.026, +0.115] / +0.053 [+0.007, +0.103] / +0.048 [+0.003, +0.095] | +0.065 [+0.028, +0.106] / +0.033 [-0.010, +0.078] / +0.020 [-0.026, +0.064] |

*(iv) Incremental entity-specific information.* The primary readout's point gains are positive on every seed against
every control. Over the relation baseline every seed's interval excludes zero; over the relation shuffle only seed 0's
does; over a (t, both relations) baseline (+0.075 [+0.033, +0.118] / +0.069 [+0.021, +0.118] / +0.053 [+0.012,
+0.099]) every seed's does. No interval's lower end clears the registered +0.05 on any seed against any control. The
registered criteria for "a substantial, robust entity-specific signal" (the control passed; lower interval ends above
+0.05 over both the relation baseline and its shuffle on every seed; point gains of at least +0.05 over both
relations) are not met, and the registered reading is "inconclusive", which recommends closing.

*(v) Per-step recoverability (D4, teacher-forced on the true name).* Run 2's linear probe on the state after s = 0 / 1
/ 2 / 3 fed name tokens, on rows whose name is not complete, reads 0.051 / 0.567 / 0.954 / 0.996; the most frequent
fit-train entity with that prefix reads 0.000 / 0.241 / 0.877 / 0.996. Over a shuffle inside (prefix + next token)
groups the probe gains +0.003 / +0.023 / +0.020 at step 0, +0.046 / +0.055 / +0.062 at step 1 (every interval excluding zero) and +0.002 / 0.000 / 0.000 at step 2. The primary readout at step 1 (146-152 rows per seed) scores 0.684 / 0.699 /
0.687; over the (prefix + next token, A-hop relation) baseline it gains +0.053 [-0.075, +0.186] / -0.014 [-0.129,
+0.100] / +0.047 [-0.087, +0.178] and over its shuffle -0.066 / 0.000 / -0.007, none excluding zero; over the
prefix-only baseline, +0.145 / +0.137 / +0.193, every interval excluding zero. The step-0 prefix baseline is the
global majority entity (0.000), so clearing it at step 0 is trivial and is not read as the writer representing the
entity before emitting it. Identity becomes readable step by step as name tokens are fed; beyond the fed tokens and
the relation, the tested readouts show no excess at step 1, with wide intervals.

*Exploratory (outside E2's registered state).* Logistic and MLP readouts on the residual entering layers 7, 14 and 21,
before any name token. Inside the first-token group layer 7 scores 0.312 (+0.153 over the t-only baseline), as well as
the final layer, while its identity read over frequent entities is 0.003-0.051; so the t-only excess can come from
early-layer prompt information. Relation-aware point gains of the logistic readout (the mean over the three fit
seeds of each seed's accuracy minus that seed's (t, A-hop relation) baseline) are +0.019 / +0.025 / +0.059 at layers 7
/ 14 / 21 (per seed: +0.025 / +0.003 / +0.030, +0.025 / +0.020 / +0.030, +0.047 / +0.065 / +0.065), without intervals;
they carry no inferential claim.

*(vi) Conclusion.* The best control-passing readout identifies the entity on 0.42-0.43 of held-out rows against the
precondition bar of 0.90, and its increment beyond the first token and the prompt's relation is +0.02 to +0.07 with no
interval clearing +0.05. E2 did not establish a single-pass, entity-level readout that could stand in for sequential
decoding of a multi-token name. This is a statement about the tested readouts at this sample size (about 7.8 rows
per class). It is not a claim that complete entity information is absent from the initial state.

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

| one-hop, mean [range] over seeds | L = 200 | L = 800 | L = 2,000 |
|---|---|---|---|
| own (no context: 0.864) | 0.175 [0.165, 0.183] | 0.122 [0.100, 0.139] | 0.095 [0.083, 0.108] |
| writer-all | 0.340 [0.334, 0.344] | 0.233 [0.223, 0.239] | 0.188 [0.183, 0.190] |
| writer-lower | 0.214 [0.201, 0.221] | 0.143 [0.125, 0.161] | 0.108 [0.100, 0.123] |
| base-all | 0.590 [0.581, 0.606] | 0.478 [0.464, 0.493] | 0.421 [0.409, 0.441] |
| base-lower | 0.260 [0.248, 0.271] | 0.170 [0.151, 0.183] | 0.135 [0.119, 0.154] |
| shuffled | 0.179 [0.178, 0.181] | 0.109 [0.095, 0.116] | 0.088 [0.081, 0.094] |

Joint accuracy of own falls from 0.969 to 0.140 / 0.065 / 0.046, so the precondition fails at every length. A CPU
check with plain `generate` matched the own arm on 20 of 20 rows; own answers "unknown" on 10 of them. At L = 800,
base-all minus own is +0.356 [+0.331, +0.383] on one-hop and +0.102 [+0.086, +0.119] on joint. Two mechanisms fit
the recovery and these controls cannot separate them: the base represents irrelevant context without the
fine-tunes' interference, or a foreign cache makes the reader attend less to the prefix. Lower-half substitution
recovers far less (base-lower 0.170, base-lower-splice 0.144), which suggests most of the recovery needs the base's
upper-layer cache; no layer-wise ablation was run. The shuffled arm stays within about 0.01 of own, so the passage's content does not matter here.

*Timing* is the reader's prefill only; the source's prefill, cache construction and transfer, and end-to-end
latency were not measured. Full reuse saves 42-93 % of reader prefill at 800-2,000 tokens (batch 1 and 8) and 9 % /
30 % at 200 tokens. Lower-half reuse saves 10 % at 800 tokens and 47 % at 2,000 (batch 1), so H-K2 fails at its
registered 30 % at 800, and is slower at batch 8 at every length. The gated arm's tau came out at 0 (coverage 1.0),
so it equals the reuse arm.
