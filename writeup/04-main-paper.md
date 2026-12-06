# When Do Soft Handoffs Help? Confidence, Fidelity, and Selective Risk in Language Model Composition


## Abstract

We ask when a soft handoff between language models helps: does changing the communication channel improve selective
risk once both systems receive a strong confidence policy, and what does it cost in accuracy on questions whose
answer is known? A frozen writer hands an intermediate entity to a frozen reader either as text or as a mixture of
the reader's token embeddings weighted by the writer's output distribution (CIPHER's operator), and the reader
answers or abstains. We compare the two channels under the same confidence scores on synthetic two-hop tasks (tier 2;
tier 4 with N = 2, 4 and 8 specialists) and on real two-hop questions between a 7B writer and an 8B reader. The
central figures are newly computed from existing per-example rows: descriptive, conditional on the evaluated
checkpoints, with no new inferential claim.

At tier 4 with eight specialists (retrained set, oracle routing, 3,000 chains, half with an unknown subject), both
channels gated on the final reader's margin and one 80%-coverage threshold for the whole population, the soft
handoff accepted 104 wrong answers of 2,400 and text 183; full-coverage accuracy was 0.8863 against 0.8027, and AURC
(selective risk integrated over coverage) 0.043 against 0.064 (paired difference -0.021 [-0.034, -0.008], post hoc).
The reduction sits on unknown-subject chains. Thresholded within each stratum, a diagnostic that needs the stratum
label, soft accepted 41 wrong answers of 1,200 against 289 on unknown chains but 74 against 22 on known chains, where
it was also less accurate (0.914 against 0.959). The same reader margin separated correct from wrong answers less
well under soft (AUROC 0.8186 against 0.8638), so the lower AURC is not better discrimination. At tier 2, at the
registered temperature, confidence-gated text had the lower AURC (soft minus text +0.125 [+0.105, +0.146]; the text
comparator was added after the run); at an exploratory temperature the difference was -0.015 [-0.033, +0.001],
unresolved. At 7B the two registered scorings disagree. Against the registered text bar (text whose writer may
answer "unknown", gated on the writer's confidence), soft gated on the reader's margin resolved no difference on any
of three data seeds when an explicit "unknown" on a withheld question counts as correct (D -0.0155 / -0.0099 /
+0.0052), and was lower on every seed when only abstention by the threshold is credited (mean D -0.0957), largely
because of how the text bar's "unknown" answers are scored. The registered joint reading of the channel claim is
unchanged.

Two further comparisons frame this one. In a reproduction of Cache-to-Cache (C2C) on four public benchmarks,
controls without the sharer's content or without the sharer met the registered 2-point criterion against our
projector retrained on 10% of the data (three training seeds per arm). Against a fine-tuned 1.7B generalist, one of
the nine reported runs at N = 8 (three schedules, three training seeds each) passed the monitored one-hop recall bar,
one of three on its own recipe; it scored 0.888 at its first observed crossing and 0.954 at its endpoint, against
0.947-0.964 for text under trained routers. One measured modular update took 0.485 GPU-h; generalist adaptation was
not measured within this record (a later, separate follow-up is noted under Limitations). Probe readouts, trained bridges, gates and inhibition, a sequential round trip, cache reuse and a vision
tier cut at its precondition are reported in the appendix with their failures. Scope: same-base fine-tunes with one
tokenizer in a synthetic specialist-handoff series (one real-data 7B / 8B pair), C2C controls on four public
benchmarks with one cross-family 0.6B / 0.5B pair, few independent training seeds; about 318 GPU-h to the 2026-11-03
freeze (about 106 of them measured) and about 78 more through 2026-11-30.

## Introduction and scope

**The question.** Two frozen models can pass an intermediate result as text or as a soft token, a mixture of input
embeddings weighted by the sender's output distribution. A soft token retains distributional information: it is a
probability-weighted mixture over the sender's candidate tokens rather than a single choice. Whether the reader uses
that information as uncertainty, for example to abstain, is a separate question that this paper does not
demonstrate. A text handoff can be gated on a confidence score too, so the fair question is
narrower: once both systems receive a strong confidence policy, does changing the channel reduce selective risk at a
stated coverage, and what does it cost in accuracy on questions whose answer is known? We answer it on three
populations: synthetic two-hop chains with known and unknown subjects at tiers 2 and 4, and real two-hop questions
with withheld passages at 7B / 8B (Section 1). Section 2 summarises capacity controls for a latent channel, which is
why every comparison here is against a strong baseline. Section 3 compares the composed system with a fine-tuned
generalist and reports one measured update. Section 4 points to the studies reported in Appendix B
(`writeup/05-methods-appendix.md`), with their outcomes.

**What the evidence supports.** The central comparison is descriptive and conditional on the evaluated checkpoints.
It shows a trade-off, not a generally preferable interface: on unknown-mixed synthetic chains the soft handoff
lowered selective risk under the reader's own confidence; on known chains it cost accuracy and raised selective risk;
and on real questions the scoring of a withheld passage changed the comparison with a text policy that may abstain.
We do not claim that a lower AURC across channels shows better error discrimination or the transmission of semantic
uncertainty, that two channels are equivalent, that any architecture is bounded by these measurements, that the
modular system is cheaper than a comparably adapted generalist, or priority for any result.

**The original hypothesis.** The project plan posed one hypothesis: two frozen specialists joined by a narrow, learned,
inhibition-capable bridge beat an equal-parameter generalist. As run, the generalist is larger, not equal: Qwen3-1.7B,
and one 4B, against 0.6B specialists. We report total parameters, trainable parameters and GPU-hours separately (Models
and compute). The plan fixed the controls before any run: a generalist
one model size up trained on the union of the data (C1), the specialists with no channel (C2), a text channel (C6), a
LoRA on the reader at the bridge's parameter count (C7), a shuffled-writer control before any positive claim, matched
compute in GPU-hours, and three seeds as the minimum.

That hypothesis is not supported: we did not establish superior quality for composition at equal total training
compute (Section 3). This paper reports what the runs do support, which is the narrower comparison above.

**Denominators and population scope.**

- *Populations.* The specialist-handoff series is synthetic. Tier 2 has two fictional knowledge bases; its
  confirmation sets are 2,000 confabulation-set questions, half about people nobody was trained on, and 1,804
  known questions about 400 people. Tier 4 has N = 2, 4 and 8 domain specialists; its confabulation sets have 3,000
  chains, half with an unknown subject at some hop, and its all-known 2-hop test has 1,656 chains at N = 2 and 2,000
  at N = 4 and 8. The real-question check uses 3,000 MuSiQue 2-hop test questions with one working pair
  (Qwen2.5-7B-Instruct writer, Qwen3-8B reader), half with the writer's passage withheld. The C2C controls (Section 2)
  are a separate population: four public multiple-choice benchmarks (MMLU-Redux, OpenBookQA, ARC-Challenge, C-Eval)
  with one cross-family pair (a Qwen3-0.6B receiver and a Qwen2.5-0.5B-Instruct sharer); they are not specialist
  handoffs.
- *Seeds.* Each tier 4 specialist set (original and retrained) has one training seed per domain; the routers have
  one seed at N = 2 and 4 and three at N = 8. The tier 2 handoff is confirmed on one specialist pair. The 7B check has
  one model pair and no training seed; its three data seeds reassign the same 3,000 questions. The C2C arms at the
  10% budget have three training seeds each and the full-data LoRA one. Of the nine reported 1.7B generalist runs at
  N = 8 (three schedules, three training seeds each) one passes the monitored recall bar, one of three on its
  constant-epoch recipe; the seventeen 1.7B runs with chain-test files span N and schedules and are not replications
  of one comparison. Where nothing trains, "seeds" are data, passage, fit, shuffle or derangement seeds and do not
  measure training variance.
- *Budgets.* Matched compute is GPU-hours on RTX 6000 hardware (Models and compute below). At tier 4 the matched
  budget S(N) is the specialists plus the router: 0.55 / 1.08 / 2.11 GPU-h at N = 2 / 4 / 8 on the original set. The
  one qualifying generalist overmatches it (2.82 GPU-h to its endpoint), and the 4B's best score came after 9.0
  GPU-h (Section 3). Equal GPU-hours do not equalize update count, information, parameter capacity or architecture:
  the generalist is trained with answer-bearing intermediate supervision and a capped chain mixture, the oracle
  condition is given which specialist owns each hop, and trained routing consumes a decoded text name even for soft
  communication (A.1, A.3, A.5). Each fairness statement refers to the comparison it names.

**Contributions.** No priority is claimed; the experimental record does not establish it.

1. *A matched-score comparison of a soft and a text handoff, by population* (Section 1): accuracy, AUROC of the
   gating score for correctness, AURC and errors among accepted answers at 80% coverage, under one deployable
   threshold and, as a diagnostic, within the known and unknown strata; the channel-by-score 2x2 at tiers 2 and 4;
   and both registered scorings of the 7B check with the abstention policy each implies.
2. *Specific rival explanations tested with controls.* For C2C (Section 2): a train-time derangement of the sharer,
   and rank-matched and small LoRAs on the frozen receiver; Fu et al. already report a full fine-tune of the receiver
   and an identical-model control. For the soft handoff: confidence-gated text (C6-tau) and the 2x2 as comparators.
3. *Failures and voids beside the positives.* The generalist comparison with monitored recall selection, one
   measured update and a withdrawn lower-tier break-even (Section 3); and the studies of Appendix B, several of
   which failed or were void at a precondition (Section 4).

**Tiers.** Tier 0 is the Cache-to-Cache (C2C) harness. Tier 1 and 1b are synthetic key arithmetic in the style of
CALM. Tier 2 is two disjoint fictional knowledge bases with 2-hop questions that cross them. Tier 4 is N = 2, 4 and 8
domain specialists against a generalist. Tier 3, a vision encoder writing into a text hub, was cut when its step-0
precondition failed; it is reported in Appendix B.6. The programme is therefore tier 0 plus four
attempted tiers (1 to 4), and its gates did not all pass: G0 (harness) was recorded as met, with a missed
text-baseline target (Section 2); G1 passed on its registered bridge-budget criterion and was not supported at
matched total compute; G2 was signed with criteria 1 and 2 passing under a revised claim, criterion 3 superseded and
criterion 4 not met; G3 was not taken, because tier 3 was cut; G4 was signed.

**Models and compute.** Specialists are full fine-tunes of Qwen3-0.6B. Generalists are Qwen3-1.7B with a rank-256
LoRA (279M trainable parameters, 23.4% of the pair's parameters, written "% of 2N" below), plus one Qwen3-4B LoRA at N =
8. In total parameters a 1.7B generalist is larger than a pair of specialists (1.2B) and smaller than eight (4.8B); in
trainable parameters it is smaller than one specialist (279M against 0.6B). All work ran on RTX 6000 hardware (Turing,
24 GB, no bf16), one card per recorded job; the host has two such cards and some jobs overlapped across them.
Precision differs by job type (Appendix A.2 gives each recipe as the trainer executes it). The specialists (tiers 1,
2 and 4) and the N = 8 router were trained in pure fp32. The N = 2 and 4 routers, full fine-tunes, kept fp32 master
weights under fp16 autocast with a GradScaler; they are the only reported runs that used autocast. Bridges, gates,
the LoRA generalists and the tier 0 projectors and LoRAs trained fp32 parameters on a frozen fp16 model, with a
GradScaler and without autocast; the tier 0 runs used the external C2C trainer with our fp16 patch. Frozen models
run in fp16 at inference. Matched compute means GPU-hours
(card-hours) on that hardware, a hardware-specific measure and not FLOPs or energy. Budget (i)
is the bridge's own training time; budget (ii) adds
both specialists and is the honest total. The total through the 2026-11-03 freeze is about 318 GPU-h. It is an
estimate: about 106 GPU-h of it are measured, and the rest are README figures, derived values and one residual. We
do not compare it with a planned total: phase budgets were revised during the project, and the ledger's plan-sum
row does not reconcile (it prints "about 195" beside components that add to 249.9). That total excludes later work
recorded in the ledger, about 78 GPU-h through 2026-11-30: the tier 4 selection-rule rerun (8.1 GPU-h, ledger
addendum); 69.32 GPU-h measured by the queue for jobs submitted from 2026-11-28 to 2026-11-30 (third C2C seeds 46.1,
the 7B check and its ladder 18.5, n-best 2.8, tier 4 follow-ups 1.4, inhibition 0.4, reciprocal handoff 0.15;
`experiments/gpu_hours.md`); and about 1.0 GPU-h, estimated from log timestamps, for an unqueued first attempt at
the seed-44 step-7,000 rerun. Outside both totals are the free-form C2C split (3.5 h wall); the full-data LoRA and
the third seeds of self-fusion and the rank-32 LoRA, whose spend is not recorded; and jobs submitted after
2026-11-30, which are in no ledger (the E2 probes, and the cache-reuse test of Limitations at about 3.2 card-hours
by the queue's start and end stamps).

**Reporting rules.** Seeded arms are reported as mean [min, max]. Training-free arms have no seed variance and carry
a 95% bootstrap interval clustered on the key, person or subject. Deltas are taken within our own runs. Each result
carries its evidence status at the claim: registered, amended, post hoc, exploratory or void. A registered decision
rule is named as a point criterion or an interval criterion, and the kind of seed that varies is named (training,
router, data, passage or fit seeds). A "(SE ...)" is one standard error, not a 95% interval. An interval that
includes zero is reported as not resolving a difference; it is not read as equivalence. Pre-registrations were
committed before the numbers they predict, with exceptions that are named where they occur: the C2C interval
analysis is post hoc (Section 2), the free-form C2C prompt was not registered (Section 2), the E2 eligibility gate
was amended post hoc (Appendix B.2), and the reciprocal handoff's pooled outcomes were known when its controls were
registered (Appendix B.5); the central comparison of Section 1.2 is newly computed from existing rows and is
descriptive.

*Commit identifiers.* Seven-character commit identifiers in this document (for example `f1aabab`) name commits of the private working repository. They are cited as provenance for when a rule or result was recorded; they are not part of the public repository's history, whose release commits are tagged separately. (Added 2026-12-05, independent audit 2.)

**Labels used below** (full glossary and methods in Appendix A, `writeup/05-methods-appendix.md`).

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
| AURC | Area under the risk-coverage curve when the system abstains in order of a confidence score; lower is better. It is selective risk integrated over coverage (Geifman et al., 2019): it combines accuracy with the score's ordering of correct and wrong answers, so between channels, whose answers differ, a lower AURC is not by itself better discrimination. It is not the reliability of a probability. |
| AUROC | Area under the ROC curve of a gating score for correctness, ties counted one half: how well the score separates correct from wrong answers, whatever the accuracy. |
| mixed cutoff; stratum cutoffs | A coverage threshold set on the whole known-and-unknown population (one deployable policy), or set separately within the known and the unknown stratum (a diagnostic that needs the stratum label). |
| recall bar | A generalist holds the facts if its one-hop accuracy in every domain, on held-out phrasing and inline, is within 0.02 of the specialist's. The recall files are monitored during training and enter checkpoint selection (Section 3). |
| S, G, b, K | Specialist build cost; generalist training cost to its first observed crossing of the recall bar, taken from an unchanged-domain run; cost of one modular update (measured once, at N = 8); and K = S / (G - b), the number of changes at which the modular system breaks even when the generalist's first build is treated as sunk (conditional modelling, Appendix B.8). |

**The reader's weakness, stated once.** Several ceilings in this paper belong to the reader specialist B, not to the
channel.

- Tier 1, held-out templates: B alone scores 0.036 on its own standalone held-out-template split. On the joint
  held-out-template split, a different population in which keys are substituted for literals, the text channel
  reaches 0.467 with the true value pasted in and 0.462 with A's recalled value; bridge arms reach 0.31-0.41. Text is
  above the bridge there too, and the split is capped by B's arithmetic.
- Tier 2: B recalls its own facts under a held-out phrasing at 0.6825 (B2: 0.692) with training accuracy 1.0. A
  retrained reader (B3r) reaches 0.813 and the generalists 0.862 / 0.897 on the same split.
- The soft channel's tier 2 discrimination changed with the reader: the margin AUC (AUROC for correctness) under a
  soft handoff is 0.62 with B3r against 0.80 with B2. The retrain changed the reader's training and its behaviour together, so this
  comparison does not isolate undertraining as the cause.

The rule for every table below: a ceiling is attributed to the channel only if the text channel on the same rows is
clearly above it.

## Related work

**Soft messages and uncertainty between models.** The probability-weighted embedding handoff studied here is
CIPHER's operator (Pham et al., ICLR 2024): a model passes the softmax-weighted average of its vocabulary embeddings
in place of a sampled token, with no weights changed, between models that share a vocabulary. CIPHER evaluates the
final-answer accuracy of multi-agent debate; it does not measure abstention or selective risk. DebUnc (Yoffe et al.)
passes agents' uncertainty in debate through attention reweighting or text. Confidence Laundering (Shi et al.)
argues that uncertainty is lost when an upstream decision is handed on as a clean artifact and proposes a latent
carrier. Its experiment (tool-mediated HotpotQA, Qwen-1.5B, semantic-entropy labels from 20 sampled trajectories)
asks how well an uncertainty predictor recovers those labels from answer-only, scalar, textual and hidden-state
handoffs (AUROC 0.618, 0.667, 0.785 and 0.874); action-level outcomes are proposed (its §6.3) but not reported. We
use their operator and do not claim the transmission of uncertainty across an interface as a finding. Our endpoint
differs: a frozen reader generates the answer from the handoff, and we compare the selective risk, accuracy and
discrimination of that end-to-end system with a confidence-gated text handoff under the same scores (Section 1).

**Selective prediction methodology.** Selective classification trades coverage against the risk on accepted
predictions (El-Yaniv and Wiener, 2010; Geifman and El-Yaniv, 2017). AURC, the area under the risk-coverage curve,
is from Geifman et al. (2019), whose optimal AURC depends only on the error rate, so AURC combines base accuracy
with the ordering of the confidence score. Jaeger et al. (2023) recommend AURC for that joint assessment and show
that AUROC of a score for correctness can favour a scoring function that adds easy-to-detect errors. Traub et al.
(NeurIPS 2024) require a selective-classification metric to reflect both classifier performance and ranking, show
that AURC over-weights high-confidence failures and that e-AURC remains sensitive to accuracy, and propose AUGRC. We
follow this literature: a lower AURC between two channels, whose outputs differ, is not by itself evidence of better
error discrimination. We report accuracy and the AUROC of the score for correctness beside AURC, and we use "error
ranking" only for changes of the score with the outputs held fixed.

**Controls for model communication.** Several papers already test whether a channel's gain depends on the message.
CALM (Bansal et al., ICLR 2024) composes two frozen models through learned cross-attention and compares it with a
LoRA on the anchor at the same added parameter count and with a vanilla or random augmenting model. C2C (Fu et al.,
ICLR 2026) fuses KV caches through a learned projector; its ablation (§4.4, Table 6) includes a full fine-tune of
the receiver without a sharer and fusion of a model with itself. Cheng, Das and Ramnath replace relayed KV caches
at inference with another example's, zeroed or moment-matched random caches, separate whether a task needs the
sender's private information from whether the correct example's cache is used, and audit a released C2C projector,
where they detect no transfer of sender-private content on their synthetic registry task. Zhang and Emu decompose
latent-relay gains into message presence, example-specific content and the value of a separate sender. These audits
intervene at evaluation time on released systems. We do not originate the demand for such controls. What we add are
specific rival explanations tested on our own runs: a train-time derangement of the sharer and rank-matched and
small receiver-only adapters for C2C (Section 2), and, for the soft handoff, confidence-gated text and a
channel-by-score factorial on the same rows (Section 1).

**Composition of frozen models and latent channels.** Latent Cache Flow (Rossi et al.) reports an adapter about 4%
of C2C's size on the same model pair. LatentMAS (Zou et al., ICML 2026) passes layer-wise KV caches between agents
built on one backbone, with nothing trained. Coconut (Hao et al., COLM 2025) feeds a model's last hidden state back
as its next input and trains the model to use it; our continuous-step arm (Appendix B.2) keeps the writer frozen and
trains an adapter. As we read CALM and C2C, neither compares with a generalist of the combined size trained on the
joint data; we did not search the literature exhaustively.

**Two-hop composition.** Balesni et al. (2024; titled "The Two-Hop Curse" in v1) find that a model fine-tuned on two
synthetic facts separately rarely composes them without chain of thought; our one-step generalist shows the same
failure on our task (Section 3). Allen-Zhu and Li (2023) report the related failure to manipulate stored knowledge
without chain of thought.

**Gated injection.** The zero-initialised tanh gate is Flamingo's (Alayrac et al., NeurIPS 2022).

## 1. Soft against text under a shared confidence policy

### 1.1 Tasks, the handoff and the metrics

**Task (tier 2).** Tier 2 has two corpora of fictional facts. Corpus A holds 6,000 facts about 2,000 people, and every object
is an entity of corpus B. Corpus B holds 5,400 facts about 2,000 entities. A joint question nests A's hop inside B's
question: "Who founded Varo Keltin's employer?". Only A knows the employer and only B knows its founder. Alone, B
scores 0.002.

**The handoff.** On this task our trained mid-layer bridge reached 0.112 on held-out people (Appendix B.3).
The handoff studied in this paper replaced it.

**The fix arm trains nothing between the specialists.** The specialists themselves are trained; the handoff is not.
Take A's output distribution at each step and write it into B's input embeddings, as the top token's embedding
(C3-argmax) or as a probability-weighted mixture of B's token embeddings at temperature T (C3-soft). The phrase
tokens before the name are removed by an attention bias, the hide gate. This arm was pre-registered and then
confirmed on a fresh split with new people and new specialists (A2, B2; 1,804 questions about 400 people, intervals
person-clustered):

- C3-argmax scores 0.953 [0.941, 0.965]. A's step tokens pasted as text score 0.953; the two differ by one row of 1,804 (0.0006).
  On this split the argmax handoff and text gave the same answers to within that row.
- C3-soft at T = 0.5 scores 0.944 [0.931, 0.957] (1,703 of 1,804), a cost of -0.009 [-0.014, -0.005] against argmax.
  This is the registered confirmation evaluation. The later risk-coverage pass on the same split (Section 1.3, Table 2)
  is a separate decoding pass and counts 1,704 of 1,804 (0.9446); the one row on which the two passes differ is
  unexplained.
- The shuffled-writer control scores 0.003.
- Hiding the pre-name tokens matters: on validation people C3-soft at T = 1 scores 0.939 with them hidden and 0.831
  without (argmax 0.970 against 0.880).

All five pre-registered predictions for this arm held; the confabulation prediction (F3) is in Section 1.3. The
comparison with the trained bridge's 0.112 is not paired: the bridge was trained and scored with the first specialist
pair (A, B), and the fix arm was confirmed with A2 and B2 on new people. On the bridge's own split, in the design run
with A2 and B2, the handoff scored 0.958 (argmax) and 0.933 (soft, T = 1).

At tier 2 the argmax handoff and text gave the same answers to within one row, so what a soft token adds over text is
the writer's distribution. This section asks whether a frozen reader uses it, and against which baseline that should
be judged.

**Tier 4 and the real-question check.** Tier 4 applies the same training-free handoff to chains of two or three hops
across N = 2, 4 or 8 domain specialists that share one schema, under oracle routing or a trained router (setting in
Section 1.4). The 7B check passes a soft handoff between off-the-shelf models with nothing trained, on real two-hop
questions with half of the writer's supporting passages withheld (Section 1.5).

**Metrics.** The margin is the gap between the reader's top two logits on its first answer token. Four quantities
are reported, and they are not interchangeable. *Accuracy* is over all answers at full coverage. *AUROC* is how well
a gating score separates correct from wrong answers, whatever the accuracy (ties count one half); it ignores
accuracy (Jaeger et al., 2023). *AURC* is the area under the risk-coverage curve when the system abstains in order
of the score, lower is better: selective risk integrated over coverage (Geifman et al., 2019). It combines accuracy
with the score's ordering, weights high-confidence failures heavily (Traub et al., 2024), and under a random ordering
its expected value is the overall error rate. *Errors among accepted answers at 80% coverage* are one operating point
of the same curve. When two arms differ only in the gating score, the answers and their correctness are fixed, and an
AURC difference reflects how the scores order errors; only there do we speak of error ranking. When the channel
changes, the answers change too (at tier 4, N = 8, 439 of 3,000 correctness flags differ between the text and soft
arms), so a lower AURC can come from higher accuracy, fewer confident failures or a better ordering, and we give
accuracy and AUROC beside it. The confabulation rate is the share of items answered wrongly with a margin at or above
the reader's median margin on its own correct answers. None of these is probability calibration; the reliability of
a predicted probability was not measured anywhere in this paper. Below, "calibration" refers only to the split on
which a temperature is selected. An interval for a paired difference that includes zero means the comparison did not
resolve a difference; we do not read it as equality.

**Two coverage policies.** One threshold on the whole mixed population is a single deployable policy. Thresholding
the known and unknown strata separately needs the stratum label, which a deployed system does not have; those
population-specific cutoffs are diagnostics. Each 80%-coverage figure below says which it is. The tier 2
confirmation set has 2,000 chains, half through people nobody was trained on, whose correct answer is "unknown".

### 1.2 The central comparison

Figure 1 and Table 1 put the populations side by side under matched score definitions. Every number in them was
computed on 2026-12-05 from the exported per-example rows (`scripts/analysis/revision_2026_12_05b/central_comparison.py`,
output `experiments/revision_2026_12_05b/central_comparison.json`): it is descriptive, post hoc and conditional on the
evaluated checkpoints, with no new interval or test. Registered results are cited beside it where they exist
(Sections 1.3 to 1.5).

![Figure 1](figures/fig0_central.png)

**Figure 1.** Soft against text handoff under matched score definitions, by evaluation population. Rows: tier 4,
N = 8 (retrained set, oracle routing, 3,000 chains); tier 2 at the registered temperature T = 0.5 (2,000 questions);
the 7B check under its primary scoring (S-paper, an explicit "unknown" on a withheld question counts as correct) and
under its gold-only scoring (S-gold, "unknown" is an abstention), each the mean of three data seeds with their range.
Columns: accuracy over all answers; AUROC of the gating score for correctness; AURC (selective risk integrated over
coverage; lower is better); error rate among accepted answers at 80% coverage. Orange: soft handoff gated on the
reader's margin. Filled blue: text handoff gated on the same score. Hollow blue square: text gated on the writer's
score (C6-tau at tiers 2 and 4; at 7B the registered text bar, whose writer may answer "unknown"). *Mixed* rows use
one threshold on all rows (deployable); *known* and *unknown* rows threshold each stratum separately (diagnostic;
needs the stratum label). Under S-gold every mixed 80% cutoff falls inside a tie, because abstentions share the
lowest score; compare AURC and AUROC there. Descriptive and conditional on the evaluated checkpoints. Data:
`figures/fig0_central.md`, reproduced in Appendix B.10.

**Table 1.** Tier 4, N = 8, retrained specialists, oracle routing, confabulation set (1,500 known and 1,500 unknown
chains): the central comparison. Descriptive, post hoc, conditional on the evaluated checkpoints. No tie falls at any
80% cutoff in this table.

| channel, score | population (cutoff) | accuracy | AUROC | AURC | errors among accepted at 80% |
|---|---|---|---|---|---|
| soft, reader margin | mixed (single deployable) | 0.8863 | 0.8186 | 0.0433 | 104/2400 (4.33%) |
| text, reader margin | mixed (single deployable) | 0.8027 | 0.8638 | 0.0644 | 183/2400 (7.63%) |
| text, writer score (C6-tau) | mixed (single deployable) | 0.8027 | 0.7330 | 0.1001 | 351/2400 (14.63%) |
| soft, reader margin | known only (diagnostic) | 0.9140 | 0.5657 | 0.1104 | 74/1200 (6.17%) |
| text, reader margin | known only (diagnostic) | 0.9593 | 0.7680 | 0.0216 | 22/1200 (1.83%) |
| soft, reader margin | unknown only (diagnostic) | 0.8587 | 0.9320 | 0.0214 | 41/1200 (3.42%) |
| text, reader margin | unknown only (diagnostic) | 0.6460 | 0.8490 | 0.1422 | 289/1200 (24.08%) |

Source: `experiments/revision_2026_12_05b/central_comparison.json`, `tier4.retrained.N=8.cells.<channel>/<score>.populations.<population>`; rows of `experiments/per_item/tier4/retrained/rc_oracle_n8.jsonl.gz`, split `n8_confab`, arms `c3soft` (T = 2) and `c6`.

**Tier 4, one deployable threshold.** On the retrained specialist set under oracle routing, with both channels gated
on the same score, the final reader's margin, and one threshold for the whole mixed population at 80% coverage, the
soft handoff accepted 104 wrong answers of 2,400 (4.33%) and the text handoff 183 (7.63%). Full-coverage accuracy was
0.8863 and 0.8027; AURC was 0.043 and 0.064. The paired AURC difference, -0.021 [-0.034, -0.008] (subject-clustered
bootstrap), is the post hoc fixed-reader-margin contrast of Section 1.4. Under that single threshold the soft handoff
accepted 1,281 of the 1,500 known chains (81 errors) and 1,119 of the 1,500 unknown chains (23 errors); the text
handoff accepted 1,438 known (38 errors) and 962 unknown (145 errors).

**Where the reduction sits.** Thresholding each stratum separately is a diagnostic. On unknown chains alone the soft
handoff accepted 41 wrong answers of 1,200 (3.42%) against 289 (24.08%) for text. It answered "unknown" correctly
more often there (accuracy 0.8587 against 0.6460), and its reader margin separated correct from wrong answers better
(AUROC 0.932 against 0.849). On known chains alone the order reverses: soft accepted 74 wrong answers of 1,200
(6.17%) against 22 (1.83%); it was less accurate (0.9140 against 0.9593), and its margin separated correct from wrong
answers less well (AUROC 0.566 against 0.768), so its selective risk on that stratum was higher (AURC 0.110 against
0.022). On the all-known test chains the soft handoff is also less accurate: 0.932 against 0.965 on 2,000 2-hop and
0.889 against 0.946 on 1,000 3-hop chains. These are observations; we attribute no mechanism to them. The unknown
stratum carries the mixed-population reduction in accepted errors. That is compatible with transmitted uncertainty
but is not evidence for it: the soft handoff may mainly change whether the reader refuses a question it cannot
answer.

**Lower AURC is not better discrimination here.** Over the mixed population the soft handoff had the lower AURC
(0.043 against 0.064) but the lower AUROC of the same reader margin for correctness (0.8186 against 0.8638). The
channel changes which answers are correct (439 of 3,000 correctness flags differ between the arms) as well as their
scores, and accuracy differs (0.8863 against 0.8027), so a lower AURC across channels does not by itself show better
discrimination of correct answers. Against the registered comparator, text gated on the writer's log-probability
(C6-tau), the soft / reader AUROC is higher (0.8186 against 0.7330), and the registered AURC difference is -0.057
[-0.071, -0.043].

**Across N and specialist sets.** On the retrained set, reader margin on both channels, errors among 2,400 accepted
under the mixed cutoff were 82 against 197 at N = 2, 77 against 160 at N = 4 and 104 against 183 at N = 8. Under the
known-only cutoff (of 1,200) soft accepted more errors at every N (27 against 18, 26 against 15, 74 against 22);
under the unknown-only cutoff fewer (103 against 300, 91 against 255, 41 against 289). The mixed AUROC reversal is at
N = 8 only on this set (soft against text 0.8856 against 0.8486, 0.8701 against 0.8481, 0.8186 against 0.8638). On
the original (pre-registered) set soft has the higher mixed AUROC at every N (0.9200 against 0.8803, 0.9149 against
0.8827, 0.9146 against 0.8790) and accepts as many or more known-only errors (21 against 21, 26 against 11, 25 against
17). Ties straddle the 80% cutoff in some of these cells (retrained N = 2 soft mixed; N = 2 text known and unknown;
N = 4 soft and text known; several original-set cells), and counts there depend on the tie-break by item id; the
N = 8 retrained cells have none.

**Tier 2 and 7B.** At tier 2 the text reader's own margin barely orders correctness (AUROC 0.5227, AURC 0.505), so
the informative text policy there is the writer's score (Section 1.3). At 7B the two registered scorings imply
different abstention policies and give different comparisons (Section 1.5). Under S-gold every mixed cell ties at the
80% cutoff, because an explicit "unknown" is ranked below every answered row; its 80% counts include accepted
abstentions, which count as wrong, and AURC and AUROC are the figures to compare there.

The full data for Figure 1, with every tier 4 N and specialist set, both tier 2 temperatures, every 7B data seed
and scoring, and the accepted answers by stratum under the mixed cutoff, are in Appendix B.10.

### 1.3 Tier 2

**Soft against argmax (pre-registered, holds).** On that set the soft handoff confabulates at 0.193 [0.172, 0.215]
against argmax's 0.497 [0.460, 0.534]; these are confabulation rates, not AURC. B2's margin separates right from
wrong answers with AUROC 0.80 under soft and 0.52 under argmax. Argmax hands the reader a confident name whether or
not the writer knew the person.

**Tier 2 at the registered temperature: confidence-gated text has the lower AURC.** Plain text is the wrong
comparison for a soft channel, because text can be gated too. C6-tau is the text channel that abstains when the
writer's own log-probability of the name it hands off is low. It needs no fitting. The temperature T = 0.5, the
confirmation split and the specialists are the registered ones; the C6-tau comparator was added after the
confirmation run, so it is post hoc at tier 2, and it was pre-registered at tier 4 as Q8. On the confirmation set
(2,000 chains, person-clustered intervals):

- C6-tau (text gated by the writer's confidence) has AURC 0.178 [0.152, 0.209].
- Soft at T = 0.5, gated by the reader's margin, has 0.303 [0.267, 0.341]. Soft minus text is +0.125
  [+0.105, +0.146]: text has the lower AURC (accuracy 0.4795 against soft's 0.5105; score AUROC 0.9797
  against 0.8038, descriptive). The same contrast is [+0.108, +0.150] with a second writer seed and
  [+0.200, +0.251] with the better-trained reader B3r.
- On the known-only split (1,804 questions) text also has the lower AURC: soft minus text is +0.014
  [+0.007, +0.024].
- Soft gated by the writer's confidence has 0.174, lower than C6-tau by 0.004 [0.002, 0.006]. With the writer's
  confidence as the gate, the mixture changed AURC little.
- Gating the argmax handoff, which is text at tier 2, on the weaker of the two signals (post hoc) does not help:
  combined-gate argmax minus C6-tau is [+0.084, +0.106].

**Exploratory: a cross-fitted temperature (post hoc; not a registered comparison).** T = 0.5 had been chosen on
validation accuracy, as pre-registered. An exploratory sweep, labelled post hoc, shows that temperature trades
accuracy against confabulation: from T = 0.1 to 1.5 the confabulation rate falls from 0.43 to 0.01 and joint accuracy
from 0.953 to 0.861. The decision to select T by AURC was taken after the confirmation results had been examined.
Re-scored with T selected for AURC by two-fold cross-fitting over people (a person's rows are kept out of the fold
that selects their T; both folds chose 1.5), soft gated by the reader's margin has AURC 0.162 [0.140, 0.186] against
C6-tau's 0.178 [0.152, 0.209]: soft minus text is -0.015 [-0.033, +0.001]. This exploratory comparison did not
resolve a difference between the two arms; it does not show that they are equal, and it does not replace the
registered-temperature result above. On the known-only split at that temperature text again has the lower AURC,
soft minus text +0.026 [+0.017, +0.037], and soft's accuracy there is 0.861 against text's 0.953.

**Table 2.** Tier 2 2x2, channel x gating signal: AURC (area under the risk-coverage curve, selective risk; lower is better) with person-clustered bootstrap 95% CI. AURC is selective risk integrated over coverage: it combines accuracy with the score's ordering of errors, so between channels, whose answers differ, a lower AURC is not by itself better discrimination; it is not the reliability of a probability. text/writer is C6-tau. The first row uses the pre-registered soft-handoff temperature T = 0.5 and is listed first; the text/writer comparator (C6-tau) was added after the confirmation run. The exploratory row is not a registered comparison: its temperature T* is fitted without the scored rows, 2-fold cross-fit by person on confab_fresh, and the confab_fresh choice applied to joint_fresh_key. The last column is the paired difference soft/reader - text/writer (positive: text/writer has the lower AURC).

*confab_fresh* (n = 2000; T* = 1.5, 1.5)

| comparison | text/writer | text/reader | soft/writer | soft/reader | soft/reader - text/writer |
|---|---|---|---|---|---|
| registered temperature (T = 0.5) | 0.178 [0.152, 0.209] | 0.505 [0.462, 0.547] | 0.174 [0.148, 0.205] | 0.303 [0.267, 0.341] | +0.125 [+0.105, +0.146] |
| exploratory (cross-fitted T) | 0.178 [0.152, 0.209] | 0.505 [0.462, 0.547] | 0.176 [0.153, 0.201] | 0.162 [0.140, 0.186] | -0.015 [-0.033, +0.001] |

*joint_fresh_key* (n = 1804; T* = 1.5)

| comparison | text/writer | text/reader | soft/writer | soft/reader | soft/reader - text/writer |
|---|---|---|---|---|---|
| registered temperature (T = 0.5) | 0.005 [0.003, 0.008] | 0.043 [0.030, 0.056] | 0.005 [0.003, 0.008] | 0.019 [0.011, 0.030] | +0.014 [+0.007, +0.024] |
| exploratory (T fitted on confab_fresh) | 0.005 [0.003, 0.008] | 0.043 [0.030, 0.056] | 0.016 [0.012, 0.020] | 0.031 [0.021, 0.043] | +0.026 [+0.017, +0.037] |

Source: `freeze/tier2/rescore_2x2.json` keys `<file>.arms.<T>.curves` and `.aurc_ci`; each value recomputed unrounded from `experiments/per_item/tier2/` by `scripts/analysis/verify_per_item.py` (same curves and bootstrap draws) and rounded once.

### 1.4 Tier 4 across N

**Across N (tier 4).** Tier 4 has eight domains with one schema and 700 entities each; a question chains two or three
hops across domains, and a trained router picks the specialist for each hop. T is chosen per N on a validation set
by AURC, never on accuracy. The confabulation set has 3,000 chains, half with an unknown entity at some hop. The
primary specialist set was retrained with three times the "unknown" rows, a PI-approved addition after the
pre-registration; the original set, which is the pre-registered one, is shown in full beside it. AURC under oracle
routing with subject-clustered bootstrap 95% intervals (1,000 draws), soft gated by the final reader's margin against
C6-tau (text gated by the writer's log-probability); the last column is the paired difference, soft minus C6-tau:

| specialist set | N | soft handoff | C6-tau | soft minus C6-tau (paired) |
|---|---|---|---|---|
| original (pre-registered) | 2 | 0.039 [0.032, 0.047] | 0.151 [0.128, 0.176] | -0.112 [-0.133, -0.092] |
| original (pre-registered) | 4 | 0.060 [0.050, 0.071] | 0.195 [0.172, 0.220] | -0.135 [-0.158, -0.114] |
| original (pre-registered) | 8 | 0.069 [0.059, 0.079] | 0.197 [0.177, 0.219] | -0.128 [-0.146, -0.110] |
| retrained (post-registration, primary) | 2 | 0.028 [0.019, 0.038] | 0.091 [0.075, 0.109] | -0.063 [-0.080, -0.048] |
| retrained (post-registration, primary) | 4 | 0.032 [0.022, 0.044] | 0.086 [0.071, 0.101] | -0.053 [-0.069, -0.037] |
| retrained (post-registration, primary) | 8 | 0.043 [0.034, 0.053] | 0.100 [0.087, 0.112] | -0.057 [-0.071, -0.043] |


On the confabulation set under oracle routing, soft gated by the final reader's margin has lower AURC than C6-tau at
each tested N, on both specialist sets, and every paired interval is below zero: by 0.053-0.063 on the retrained set
(0.063 / 0.053 / 0.057 at N = 2 / 4 / 8) and by about 0.112 / 0.135 / 0.128 on the original set. It is not the lowest
AURC among all the arms and scores we computed: on the retrained set the soft handoff under a combined rank gate
scores 0.031 at N = 4 and 0.038 at N = 8, against 0.032 and 0.043 under the reader's margin (paired differences
[-0.008, +0.006] and [-0.011, +0.001], not resolved). Three statements bound the claim.

- **The registered growth criterion was not met for the registered pairing.** Two predictions bear on N. (Q8)
  predicted that confidence-gated text would have AURC at least as low as soft at every N; it fails at every N, in
  the opposite direction. The registered prediction (Q2) concerned gated text against the generalist's own
  confidence, not the soft arm. Its criterion was that the N = 8 gap in AURC (generalist minus C6-tau), averaged
  over three generalist seeds, exceed the N = 2 gap by more than the half-width of the N = 2 interval, with every
  N = 8 interval off zero. For the registered pairing (matched-budget 1.7B generalist, original specialists) the gap
  was +0.016 [-0.023, +0.068] at N = 2 and +0.003 [-0.018, +0.021], +0.038 [+0.018, +0.059] and +0.024
  [+0.005, +0.043] at N = 8 (mean 0.022, threshold 0.061). The criterion was unmet (registered; descriptive, because
  this generalist failed the one-hop recall bar at every N). With the retrained specialists the same generalist gave
  +0.076 [+0.038, +0.126] at N = 2 and a mean of 0.119 at N = 8 against a threshold of 0.120 (post hoc pairing; unmet
  by 0.002). The registration also required the gap to be reported at matched accuracy, at the coverage where the
  two arms' selective accuracies cross. That readout was not reported in the original analysis. Computed from the
  stored per-item rows on 2026-12-05, after all other tier 4 outcomes were known (the registered reading rule,
  computed late), the curves of the registered pairing cross at coverage 0.620 [0.544, 0.708] at N = 2 and at
  0.536, 0.486 and 0.518 at N = 8, at a common selective accuracy of 0.81 to 0.84. Above the crossing gated text has
  the higher selective accuracy; below it the generalist's confidence does. The crossing is not unique at N = 2, and
  the registered text does not define a gap at a point where the two accuracies are equal, so a matched-accuracy gap
  is not uniquely estimable and no registered verdict is attached to it. The AURC difference in favour of gated text
  in this pairing is an accuracy difference at high coverage: the matched-budget generalists answer fewer
  confabulation-set chains correctly (0.45-0.58 against C6-tau's 0.64-0.70 and 0.80-0.83), which by itself raises
  their AURC, and most generalist runs fail the one-hop recall check (Section 3).
  No prediction registered growth of the soft arm's difference from text, and no trend in N was tested for it; both
  arms' AURC is higher at N = 8 than at N = 2 on both specialist sets.
- **It costs accuracy at N = 8.** On known 2-hop and 3-hop chains of the retrained set the soft arm at T = 2 scores
  0.932 / 0.889 against text's 0.965 / 0.946 (original set: 0.950 / 0.881 against 0.968 / 0.934). At N = 2 and 4 the
  cost is under 0.01 on 2-hop chains. On the original set, an eval-only extension to T = 3 and 4 shows T = 2 is the
  optimum and not the grid's edge; on the retrained set at N = 8, T = 2 is the top of the grid and was not extended.
- **The writer's confidence alone does not separate the specialists from a generalist.** The generalist's own
  confidence, over three training seeds of the constant-epoch series (Section 3), is neither uniformly above nor
  uniformly below C6-tau on the original set: mean AURC 0.195 (seed range 0.116-0.340) at N = 4 and 0.201 (seed
  range 0.155-0.267) at N = 8 against C6-tau's 0.195 and 0.197, with per-seed paired intervals on both sides of zero
  (N = 4: two seeds below C6-tau and one above; N = 8: one below, one above, one including zero). The generalist's
  score is the one that turned out best on the scored rows, which favours it, and its intervals are conditional on
  that choice. Against specialists that can say "unknown", C6-tau has the lower AURC at every N on the one generalist
  seed scored ([+0.03, +0.08], [+0.01, +0.05], [+0.04, +0.07]; the last rounded once from [0.0369, 0.0749]). Every generalist seed has higher AURC than the soft
  arm at every N. So in these runs the specialists' advantage in AURC did not come from the writer's
  confidence; it appeared when the soft handoff was read through the next reader's margin. The generalists also
  answer fewer of these chains correctly, which enters AURC.

**Where the gap is.** On known chains inside the confabulation set the two arms' accuracies are close. On the
known-only test chains of the retrained set the soft arm has the higher AURC at N = 4 and 8 (soft minus C6-tau
+0.034 [+0.009, +0.065] and +0.051 [+0.031, +0.073] on 2-hop chains; on the original set both intervals include
zero) and is less accurate at N = 8 (0.932 against 0.965). The gap in soft's favour is on chains with an unknown entity: on the original
set at N = 2, at an unknown first hop, the final reader answers "unknown" for 0.786 of rows under the soft handoff and
0.416 under text (0.660 against 0.304 at N = 8). A post hoc arm that lets the writer emit "unknown" closes about a quarter of the original-set gap.

**The 2x2.** The soft arm of the table above differs from C6-tau in two ways at once: the channel (text or soft) and
the gating score (writer confidence or reader margin). The four fixed-gate cells, on the confabulation set under
oracle routing, are:

| specialist set | N | text / writer (C6-tau) | text / reader | soft / writer | soft / reader |
|---|---|---|---|---|---|
| original (pre-registered) | 2 | 0.151 [0.128, 0.176] | 0.103 [0.085, 0.123] | 0.133 [0.112, 0.154] | 0.039 [0.032, 0.047] |
| original (pre-registered) | 4 | 0.195 [0.172, 0.220] | 0.136 [0.117, 0.156] | 0.176 [0.153, 0.199] | 0.060 [0.050, 0.071] |
| original (pre-registered) | 8 | 0.197 [0.177, 0.219] | 0.141 [0.125, 0.158] | 0.180 [0.160, 0.201] | 0.069 [0.059, 0.079] |
| retrained (post-registration, primary) | 2 | 0.091 [0.075, 0.109] | 0.063 [0.049, 0.079] | 0.080 [0.065, 0.098] | 0.028 [0.019, 0.038] |
| retrained (post-registration, primary) | 4 | 0.086 [0.071, 0.101] | 0.057 [0.047, 0.069] | 0.076 [0.062, 0.091] | 0.032 [0.022, 0.044] |
| retrained (post-registration, primary) | 8 | 0.100 [0.087, 0.112] | 0.064 [0.053, 0.076] | 0.088 [0.075, 0.099] | 0.043 [0.034, 0.053] |

The registered cell, text gated by the writer's confidence, has the highest AURC of the four at every N on both sets.
The difference between it and soft / reader has no unique split into a channel part and a gating part, because the
size of each part depends on which factor is held fixed. Holding the gate fixed gives two channel contrasts (soft
minus text; paired, the same 1,000 subject-clustered draws). They are post hoc and exploratory. The fixed-reader-margin
contrast on the retrained set was computed by independent audit 2 and reproduced by us from the exported per-item
rows; the other rows are ours.

| channel contrast, soft minus text (post hoc) | set | N = 2 | N = 4 | N = 8 |
|---|---|---|---|---|
| both gated on the reader's margin | retrained | -0.0352 [-0.0484, -0.0224] | -0.0246 [-0.0335, -0.0148] | -0.0211 [-0.0337, -0.0079] |
| both gated on the writer's confidence | retrained | -0.0105 [-0.0153, -0.0069] | -0.0094 [-0.0128, -0.0067] | -0.0124 [-0.0179, -0.0071] |
| both gated on the reader's margin | original | -0.0635 [-0.0810, -0.0484] | -0.0757 [-0.0936, -0.0589] | -0.0712 [-0.0855, -0.0573] |
| both gated on the writer's confidence | original | -0.0183 [-0.0258, -0.0115] | -0.0194 [-0.0253, -0.0142] | -0.0172 [-0.0225, -0.0121] |

The soft channel has the lower AURC under either fixed gate at every N on both sets, so the channel contributed with
the gating score held fixed; the contrast is larger under the reader's margin than under the writer's confidence.
The gating score also contributed with the channel held fixed: on the retrained set the reader's margin minus the
writer's confidence is -0.027 / -0.029 / -0.036 in the text channel and -0.052 / -0.044 / -0.044 in the soft channel,
every interval below zero. Other scores sometimes do as well: a combined rank gate brings text to 0.048 / 0.044 /
0.051 on the retrained set, against soft / reader's 0.028 / 0.032 / 0.043 (text minus soft +0.020 [+0.010, +0.031],
+0.012 [+0.002, +0.021] and +0.008 [-0.003, +0.018], the last not resolved). The tiers differ in one cell: at tier 2
the reader's margin did not rank errors in the text channel. Its AURC there is 0.505 [0.462, 0.547] at an accuracy of
0.4795, and a random ordering at that accuracy has an expected AURC of 0.5205 (one minus the accuracy). That reader,
on its own, answered "unknown" on only 0.19 of unknown people.

The tier 4 tail diagnostic (eval-only, exploratory) and the pre-registered whole-candidate (n-best) arms, two of
whose four hypotheses failed, are reported in Appendix B.11.

![Figure 2](figures/fig2_tier4_aurc.png)

**Figure 2.** Tier 4 AURC on the confabulation set across N, oracle routing, both specialist sets, with
subject-clustered bootstrap 95% CIs. Soft gated on the final reader's margin has lower AURC than C6-tau at each
tested N; C6-tau minus soft is 0.063 / 0.053 / 0.057 on the retrained set and 0.112 / 0.135 / 0.128 on the original
set at N = 2 / 4 / 8. No trend in N was tested. Data: `figures/fig2_tier4_aurc.md`.

### 1.5 Real questions at 7B

**At 7B on real data the registered primary channel comparison did not resolve a difference; the reader's margin ranked
errors better than the writer's confidence (pre-registered).** We ran the same handoff
between off-the-shelf models with nothing trained: Qwen2.5-7B-Instruct writes the bridge entity of a MuSiQue 2-hop
question from its passages, and Qwen3-8B answers from its own passages plus the handoff. Half the rows withhold the
writer's supporting passage. Two scorings were registered: under the primary one such a row is correct if the answer
is "unknown" or matches gold, and under the secondary one only if it matches gold. They imply different abstention
policies. Under the primary scoring a system may abstain inside its answer: an explicit "unknown" on a withheld row
counts as correct, so a policy whose writer or reader says "unknown" there is credited for it, on top of the
coverage threshold of the risk-coverage curve. Under the gold-only scoring the only credited abstention is the
selective one: an explicit "unknown" is ranked below every answered row under every gate and counts as wrong at
full coverage, so withholding helps only through the confidence threshold. The registered text bar is text whose
writer may say "unknown", gated on the writer's confidence; it gains most from the first policy, because its writer
says "unknown" on most withheld rows (below). The decision rule, the
preconditions, both scorings and the text bar were fixed before any run; T and K for the soft handoff were chosen on
1,000 calibration rows (T = 8, top 8 tokens) and scored on 3,000 test rows under three data seeds (the seed moves
which half is withheld, the distractor passages and the passage order). These are data seeds on the same 3,000
questions: there is one working model pair and no training seed.

| AURC, primary scoring, range over three data seeds | gated on writer confidence | gated on reader margin |
|---|---|---|
| text | 0.353-0.381 | 0.248-0.260 |
| soft | 0.349-0.379 | 0.238-0.259 |
| text, writer may say "unknown" (the text bar) | 0.241-0.269 | |

*Primary scoring, against the registered text bar.* Soft gated on the reader's margin minus the text bar (text whose
writer may say "unknown", gated on the writer's confidence) is D = -0.0155 / -0.0099 / +0.0052 on the three data
seeds, with intervals [-0.040, +0.010], [-0.038, +0.018] and [-0.020, +0.029]. No seed resolved a difference.

*Secondary registered scoring, gold only.* The same contrast is -0.091 / -0.103 / -0.093 (mean D -0.0957), and every
interval excludes zero ([-0.1117, -0.0707], [-0.1259, -0.0808], [-0.1139, -0.0715]). The two scorings differ largely in how
withholding is scored: the text bar's writer says "unknown" on most withheld rows, which the primary scoring credits
and the gold-only scoring does not. Under the gold-only scoring, soft and ordinary text gated on the reader's margin
are close (soft minus text +0.003 / +0.001 / +0.000, every interval includes zero), so the secondary contrast mostly
reflects how the text bar's abstentions are scored, not the channel.

*The registered joint decision.* The rule fixed in advance reads the two scorings together, and its reading of the
channel claim is *unchanged*, not strengthened; we keep that reading.

*Same-gate comparisons with ordinary text (primary scoring).* Under the writer's gate no seed resolved a difference
between soft and text (+0.003 [-0.003, +0.011], -0.002 [-0.009, +0.006], -0.004 [-0.009, +0.001]). Under the
reader's gate there is one exception: soft minus text is -0.0103 [-0.0201, -0.0002] on seed 0, a small resolved
difference in soft's favour, and -0.001 [-0.011, +0.008] and -0.004 [-0.013, +0.004] on seeds 1 and 2.

The gating-signal claim is *strengthened*: the reader's margin has lower AURC than the writer's confidence by
0.10-0.12 in both channels on every seed under the primary scoring, intervals clear of zero (0.04-0.05 under the
gold-only scoring, intervals also clear of zero). Soft costs about 1 point of accuracy on answerable rows. A
same-model replication (Qwen2.5-7B in both roles) was void at its precondition: that reader answered 0.524 of
answerable rows given the correct bridge, below the pre-registered 0.60, so its test was not opened. So the channel
contribution seen at tier 4 is a result for small fine-tuned specialists on synthetic data: with both arms gated on
the reader's margin, soft minus text is -0.021 to -0.035 there (post hoc, retrained set) and -0.010 / -0.001 / -0.004
with this one 7B / 8B pair. What recurred at 7B is the 2x2's other axis: the reader's margin ranked errors better
than the writer's confidence.

An exploratory follow-up, with its readings fixed in advance, varied the reader's size with the same writer (Qwen3 0.6B, 1.7B and 4B readers, and a
0.6B reader with a 0.5B writer) to ask whether the reader's size explains the difference from tier 2. Every rung failed the main
check's accuracy precondition (0.18 / 0.41 / 0.59 / 0.18 against 0.60), so under the main check's rule each rung is
void; the ladder is read under its own, looser rule, and is a feasibility result: it does not show that reader size
fails to explain the difference. Neither explanation fixed in advance met its criterion. The reader's margin has the
lower AURC at every rung and seed (by 0.09-0.26 in the text channel and 0.10-0.29 in the soft channel), so the tier 2
pattern does not return with a small reader. With both arms gated on the reader's margin, soft minus text was not
resolved on any seed at 4B (-0.002 / -0.003 / +0.002, every interval includes zero) or on one seed at 1.7B; on the
other two 1.7B seeds soft has the higher AURC (+0.026 [+0.007, +0.043], +0.018 [+0.001, +0.035]). The two 0.6B
readers answer only 0.18 of answerable rows given the correct bridge, below the 0.30 set in advance for reading a
rung, so they miss the ladder's own gate as well as the main one, and their soft-minus-text differences (0.05-0.08 in
soft's favour) are not interpreted.

*What the two registered scorings imply (descriptive beside the registered results).* The scorings disagree because
the text bar's advantage under the primary scoring comes from its writer saying "unknown" on withheld questions. Under
the primary scoring the text bar is more accurate than soft (0.7297 / 0.7200 / 0.7373 against 0.6510 / 0.6353 /
0.6590 on data seeds 0 / 1 / 2), and on the withheld half alone it accepts 37 / 39 / 36 wrong answers of 1,200 at 80%
coverage (a population-specific diagnostic); under the gold-only scoring those "unknown" answers become abstentions,
its accuracy falls to 0.2847 / 0.2710 / 0.2883 against soft's 0.3583 / 0.3560 / 0.3683, and its AURC is the higher
(0.4658 / 0.4887 / 0.4603 against 0.3744 / 0.3856 / 0.3678). Gated on the writer's score the text bar's AUROC is
0.6005 / 0.5924 / 0.5980 under the primary scoring, against 0.6811 / 0.6719 / 0.6562 for soft on the reader's margin.
With the same reader score, soft and ordinary text are close under both scorings (AURC 0.2381 against 0.2484, 0.2588
against 0.2603 and 0.2457 against 0.2498 under the primary scoring; 0.3744 against 0.3713, 0.3856 against 0.3843 and
0.3678 against 0.3674 under the gold-only one). A reader choosing a channel here therefore chooses an abstention
policy as much as a channel: whether an explicit "unknown" is credited decides which comparison favours the soft
handoff. Under the gold-only scoring every mixed 80% cutoff falls inside a tie of abstentions, so AURC and AUROC, not
80% counts, are compared there (Figure 1 data, Appendix B.10).

### 1.6 The methods rule

**The methods rule we take from this.** Report every soft or latent channel against confidence-gated text, not plain
text. Fix in advance how T is selected, on a held-out calibration split and by the criterion that will be reported;
at tier 2 the registered accuracy-selected T and the exploratory AURC-selected T gave different readings. Show the
four fixed-gate cells of the 2x2.

We measure the selective risk of a frozen generating reader under CIPHER's handoff against confidence-gated text,
with accuracy and discrimination beside it. Confidence Laundering (Shi et al., 2026) argues that uncertainty needs a
latent carrier and measures how well an uncertainty predictor recovers it from different handoffs; it does not
measure a generating reader's selective risk (Related work). Propagating uncertainty between models is not new:
CIPHER motivates its method that way and DebUnc does it in debate. What the comparisons here support is a way to
evaluate a channel, not evidence that a soft handoff transmits semantic uncertainty: lower AURC with lower AUROC at
N = 8 (Section 1.2) is compatible with the soft handoff mainly changing when the reader refuses.

## 2. Capacity controls for a latent channel: Cache-to-Cache

The project began by reproducing one published latent-channel result before building its own. The full account is a
separate note (Keener 2026, "Most of Cache-to-Cache's gain is fine-tuning"); the text of this section as it stood
before the 2026-12-05 restructure, with the resolution and non-inferiority analysis, is in Appendix B.1. The population
is not the specialist-handoff series: four public multiple-choice benchmarks and one cross-family pair, the released
fuser for Qwen3-0.6B (receiver) and Qwen2.5-0.5B-Instruct (sharer).

**What reproduced (G0).** The released fuser scored within 0.32 points of the published scores on all four benchmarks.
Our text baseline did not meet its target: the fuser's margin over the two-stage text channel was 7.47 points
against an acceptance range of 3.3 to 7.4, the miss was recorded as baseline drift, and every delta below is within
our own runs. Feeding the released fuser another item's cache at test time changed accuracy by +0.18 points (one
paired SE 0.12; post hoc pooled re-analysis over 19,624 items) of a +10.55-point pooled gain.

**Controls.** At a 10% training budget, our retrained projector (three training seeds) gained +3.74 / +8.35 points
over the receiver on the two decision benchmarks, MMLU-Redux and ARC-Challenge. Self-fusion, a projector trained on
mismatched sharer caches, and rank-768 and rank-32 LoRAs on the receiver alone each met the registered criterion, a
point rule that a control's three-seed mean lands within 2 points of the projector's on both, recovering 65-129% of
its gain (Table 3). The interval analysis at the same margin is post hoc and mixed: across seeds the rank-32 LoRA is
non-inferior on MMLU-Redux, the rank-768 LoRA is not shown non-inferior there, and on ARC 2 points is about one run's
seed standard deviation (Appendix B.1). At full data one rank-32 LoRA seed recovered 95% / 82% of the released
fuser's gain.

**Why it matters here.** A latent channel that looks like communication can be capacity, and a channel judged against
a weak baseline can look better than it is. That is why Section 1 compares the soft handoff with text under the same
confidence policy rather than with ungated text. The training-free handoffs of tiers 2 and 4 train nothing in the
channel, so their controls are a shuffled writer and confidence-gated text rather than a LoRA (Section 1.1). An
independent audit of the released 7B / 8B projector (Cheng, Das and Ramnath) detected no transfer of sender-private
content on its synthetic registry task; it tests a different population from our benchmark shuffle. Fu et al.
already report a full fine-tune of the receiver and an identical-model control; we make no priority claim for the
controls added here.

**Table 3.** Where C2C's gain over the receiver comes from (MMLU-Redux / ARC-C). Rows (a)-(b) and (i): released fuser at full data; (c)-(g): the 10% recipe, reference gain = own fuser C.

| component | how it is isolated | MMLU-Redux | ARC-C | share of the reference gain (MMLU / ARC) |
|---|---|---|---|---|
| (a) C2C gain over the receiver, released fuser, our harness | A − receiver | +7.83 | +14.61 | 100% (reference for (b)) |
| (b) item-level sharer content at test time | A − E (one greedy run each) | −0.07 | +0.87 | −1% / 6% |
| (b′) same, pooled over 19,624 items of all four sets, paired SE | A − E, E split | +0.18 (0.12) pooled | | 2% of +10.55 (derived) |
| (c) C2C gain at 10% data, own fuser C (3 seeds) | C − receiver | +3.74 | +8.35 | 100% (reference for (d)-(g)) |
| (d) second model replaced by a copy of the receiver | S − receiver (3 seeds) | +4.84 | +9.25 | 129% / 111% (derived) |
| (e) item-matched sharer caches removed from training | N − receiver (3 seeds) | +4.42 | +8.61 | 118% / 103% (derived) |
| (f) sharer and projector removed, parameter-matched LoRA r768 on the receiver | L768 − receiver (3 seeds) | +2.42 | +9.30 | 65% / 111% (derived) |
| (g) sharer and projector removed, LoRA r32 (4% of the projector) | L32 − receiver (3 seeds) | +4.81 | +9.68 | 129% / 116% (derived) |
| (h) sharer removed from the text channel | T − A two-stage (receiver writes its own text) | +0.92 | +0.09 | — |
| (i) sharer and projector removed at full data, LoRA r32 (1 seed) | L32-full − receiver vs (a) | +7.48 | +12.00 | 95% / 82% (derived) |

Source: every number is computed from `experiments/c2c/results.jsonl` (receiver, released fuser A, eval-shuffled fuser E `tag shuf`, two-stage text T `delta_vs_A_two_stage`, full-data LoRA `tag r32full-s42`), `experiments/c2c/equivalence.json` (`arms.<set>.per_seed_acc`, three seeds per arm) and `experiments/c2c/e_split.json` (`pooled.all`, row (b')). Accuracies are converted back to counts of correct items (MMLU-Redux 5,632, ARC-C 1,150); gains and shares are exact ratios of those counts, rounded once. The generator stops unless the result equals the table in `writeup/01-c2c-note.md` Section 4.1 character for character. Row (h) is the stored two-decimal difference.

## 3. Composition against the generalist, and the cost of an update

### 3.1 Accuracy: no reproducible joint advantage at matched training cost

The hypothesis was superior quality at equal total training compute. The comparisons below do not establish it.
The three tiers use different tasks, budgets and selection rules, and no common equivalence test was run, so each
comparison is reported with its own cost and uncertainty and no uniform ranking is drawn.

**Tier 1.** Brackets in this paragraph are the lowest and highest of three training seeds (42-44), not confidence
intervals. At the bridge's own training budget (0.43 GPU-h) the bridge scores 0.731 [0.6975, 0.784] on held-out
keys against the generalist's 0.082 [0.0775, 0.0865]. A LoRA on the reader scores 0.070 [0.067, 0.0725] at ten
times the bridge's parameters and 0.067 [0.0625, 0.070] at matched parameters. That is the pre-registered criterion,
and gate G1 passed on it. At matched total compute (1.60 GPU-h, charging both
specialists) the generalist scores 0.752 [0.665, 0.7965]. It was still improving at the cut. The seed ranges overlap
and the bridge's mean is the lower one: three seeds a side do not resolve a difference, and the bridge did not beat
the generalist at this budget. The text channel, with nothing trained, scores 0.952 (one run), above every seed of
both.

**Tier 2.** A generalist trained to answer in one step learns both halves (0.991 on A's facts, 0.862 on B's) and
composes 0.004 at the full budget of 1.86 GPU-h. This is what Balesni et al. (2024) first called the two-hop curse,
related to the no-CoT
knowledge-manipulation failures of Allen-Zhu and Li (2023), and not a finding of ours. Trained to write the intermediate
entity before the answer (C1-CoT), the same model scores
0.926 over three training seeds (range 0.905-0.938, 1.86 GPU-h each). The training-free soft handoff between the two
trained specialists scores 0.944 (person-clustered bootstrap 95% CI [0.931, 0.957], one specialist pair). The two
uncertainties are of different kinds, and no paired test compares the arms, so we report the two scores and claim
neither an advantage nor an equivalence. In this task the generalist composed when it wrote the intermediate entity
(0.926) and did not when it answered in one step (0.004). The composed pair reaches its score without training a
generalist.

**Tier 4, the composed system.** Each specialist set (original and retrained) is one training seed per specialist.
Trained routers have three seeds at N = 8 and one at N = 2 and at N = 4. The 2-hop test has 1,656 chains at N = 2
and 2,000 at N = 4 and 8. Under oracle routing the text handoff scores 0.965-0.979 on 2-hop chains across N and both
specialist sets. Under trained routers it scores 0.947-0.978 across both sets and all N. At N = 8 it scores 0.951 /
0.957 / 0.964 on the original set and 0.954 / 0.947 / 0.960 on the retrained set (router seeds 42 / 43 / 44), a
range of 0.947-0.964; at N = 2 and 4 the single router seed gives 0.978 and 0.976 (original) and 0.965 and 0.977
(retrained). The soft handoff under trained routers scores 0.916-0.973 over the same cells. Landmarks hold at every
N: the specialists with no channel score at most 0.002, the shuffled writer at most 0.009, and true intermediates
as text 0.983-0.993. In the routed system the router and the next specialist read the intermediate entity as text
at each later hop; the routed text system does not communicate through a latent channel.

**Tier 4, how generalist checkpoints were selected.** The recall bar (Section 3.2) is read on each domain's
held-out-phrasing and inline one-hop files. Those phrasings are held out from fitting, but the files are monitored:
they are evaluated at scheduled checks during training (every 1,000 steps; all 1,000 rows per file in the
constant-epoch series, 500 rows in the recall-first matched reruns), they rank checkpoints in the recall-first and
constant-epoch runs, and the specialists were early-stopped on the same files. The bar itself is set from the
specialists' scores on them. So "passes the bar" below means an observed pass on the monitored recall files at a
scheduled evaluation, and "first crossing" means the first such scheduled evaluation. There is no independent
confirmation set for recall, and a crossing is not independent evidence that recall generalises. The joint chain
test on which accuracy is reported is a distinct file that took no part in selection.

**Tier 4, generalists at N = 8.** Four generalist points bear on the comparison (Figure 3), each at a different
cost and under a different selection rule.

- *4B at the matched training budget.* One training seed. At S(8) = 2.11 GPU-h (step 2,866, 1.1 epochs) the 4B
  scores 0.681 on the 2-hop test. Its held-out recall there is 0.58-0.65 and it fails the monitored recall bar.
- *4B at its selected checkpoint.* The same run, continued to its 9.0 GPU-h cap and selected on validation chain
  accuracy (its configuration predates the recall-first rule), scores 0.9885 on the 2-hop test, the highest of any
  generalist checkpoint. Its held-out recall is 0.553-0.584 and it fails the monitored recall bar in all eight
  domains. This score cost 4.3 times the matched budget.
- *1.7B at the first observed crossing.* Of the 1.7B runs at N = 8 (three matched-budget, three recall-first
  matched, three constant-epoch training seeds), one passes the monitored bar: constant epoch, seed 44. Its first
  observed crossing is the scheduled evaluation at step 7,000 (1.72 GPU-h prorated from the full run; 1.725 GPU-h
  measured on the reconstruction). That checkpoint was not kept, so we reran the seed to step 7,000 on the unchanged
  schedule (losses and the step-1,000 evaluation identical to the original run; the monitored bar is passed). At that
  step it scores 0.888 on the 2-hop test and 0.704 on the 3-hop test; validation chain accuracy was 0.839 there
  against 0.926 at the end.
- *1.7B at its selected endpoint.* The same run's selected checkpoint is its final step, 11,500, at 2.82 GPU-h, a
  stated overmatch of the 2.11 GPU-h budget. It scores 0.954 on the 2-hop test.

The other 1.7B runs at N = 8 fail the monitored bar. On the 2-hop test the constant-epoch seeds 42 and 43 score
0.962 and 0.766, the three matched-budget runs 0.890-0.898, and the three recall-first matched reruns 0.815-0.890.
So of the nine reported 1.7B runs at N = 8 (three schedules, three training seeds each), one passes; for the one
recipe with a passing run, the constant-epoch recipe at N = 8, that is one of three training seeds. Across N and
schedules, seventeen 1.7B runs have a chain-test file: five matched-budget runs (one seed at N = 2, one at N = 4,
three at N = 8), five recall-first reruns of the same cells and seven constant-epoch runs (one at N = 2, three at
N = 4, three at N = 8); one of the seventeen passes the bar. These are counts of runs over different cells and
schedules, not seventeen replications of one comparison. A further N = 2 run in the recall table, the first
constant-epoch run that trained to the bar on a 24-epoch schedule (`c1cot17e-n2`, 3.0 GPU-h, and the run that set
the epoch count), also fails and has no chain-test file; the N = 2 constant-epoch chain test is of its rerun at
that epoch count (`c1cot17ee-n2`).

**Reading.** We found no reproducible joint advantage on chain accuracy and one-hop recall at matched training
cost. At the matched budget no generalist passes the monitored recall bar, and the generalists' 2-hop scores there
(0.681 for the 4B, 0.890-0.898 for the 1.7B) are below the trained-router text handoff's 0.947-0.964. That budget
is set by specialists that stop early and leaves the generalist short of training (Section 3.2), so we read the
matched-budget result as a statement about the budget rule and not as a ranking of the systems. The only generalist
checkpoint at N = 8 above every composed text score is the 4B's at 9.0 GPU-h, which fails the recall bar. Among
checkpoints that pass the bar there is one training seed: at its first observed crossing the text handoff
exceeds it on both tests (0.947-0.964 against 0.888 on 2-hop, 0.920-0.937 against 0.704 on 3-hop chains), and at its
selected endpoint its 2-hop score of 0.954 lies within the range of the three router seeds. One qualifying training
seed and three router seeds support neither a ranking nor an equivalence at the endpoint, and the qualifying seed
was selected on the monitored recall files. The 0.954 was reached in the last 4,500 steps of a run that cost more
than the composed system's build (2.82 against 2.11 GPU-h on the original specialists and 2.56 on the retrained).

### 3.2 Capacity: the finding is seed variance

**The recall bar.** A generalist counts as holding the facts if, in every domain, its one-hop accuracy under a
held-out phrasing and in an inline context is within 0.02 of the specialist's. Both are read on the monitored
recall files at scheduled evaluations, and those files also enter checkpoint selection (Section 3.1); every recall
figure in this section is of that kind, with no independent confirmation set.

**At matched compute no generalist passes it.** The matched budget S(N) is the specialists plus the router: 0.55 /
1.08 / 2.11 GPU-h at N = 2 / 4 / 8. All five 1.7B runs at those budgets fail the bar, and so does the 4B at its
S(8) checkpoint (held-out recall 0.58-0.65; one training seed). The first selection rule was asymmetric: generalist checkpoints were chosen on chain accuracy while
specialists were stopped on recall. We reran all five with recall-first selection (8.1 GPU-h), under a reading rule
fixed before the rows landed. None passes. Held-out recall changes by -0.01 to +0.20 (domain means), and N = 4 becomes a narrow miss of
0.01-0.03 per domain. Both rules are reported.

**The matched budget starves the generalist.** The specialists stop early at 0.12-0.26 GPU-h each, so S(2) is 0.555
GPU-h, where tier 2's generalist had 1.86. "Fails at every N" is a statement about the budget rule. We therefore
added a constant-epoch series as a stated compute overmatch: 5.9 epochs over the fact rows at every N, with the joint
chains capped.

**At constant epochs the result is variance.** Held-out recall is 0.71-0.88 over three seeds at N = 4 and 0.71-0.95
at N = 8. The ranges overlap, and the one seed that passes the bar is at N = 8. Three training seeds per N do not
resolve a change of recall with N, in either direction; this is not evidence that recall is the same at N = 4 and
8. What the three seeds show is the spread: the same recipe, budget and epoch count lands between 0.71 and
0.95 on held-out phrasing depending on the training seed. In this series a single-seed generalist recall number
was uninformative, and the one passing seed should be read as one draw from that spread, selected on the monitored
files.

**The observed failure pattern is consistent with phrasing overfit.** Recall on the held-out
phrasing peaks and then falls while training-form recall and chain accuracy keep rising. The 4B (one training seed) peaks at 0.75-0.83 after 1.5 epochs and settles at 0.52-0.65 (0.553-0.584 at the selected checkpoint), with
inline recall at 0.99. The specialists' own held-out recall on the same files is 0.85-0.91; the bar is set from it.

### 3.3 Cost

**The measured update.** One modular update was run, at N = 8: 10% of one domain's facts were changed and that
specialist and the router were retrained. It cost b = 0.485 GPU-h (0.4646 for the specialist, 0.0204 for the router
refit; one domain change, one specialist run, one router seed). The update took. On 500 2-hop chains through the
changed facts the text handoff under oracle routing goes from 0.006 to 0.982, and on 500 unchanged chains it stays
at 0.984-0.986. With the refitted router the figures are 0.956 on changed and 0.962 on unchanged chains. Seven
specialists are untouched. The written prediction for this cost was "about 0.4 GPU-h, range 0.25-0.45"; the measured
0.485 lies outside that range. The prediction belonged to the cost-scaling branch of the registration, which was
not the recorded branch, and the historical record scored it as holding on "about 0.4". We report that reading as
the historical one and the miss of the written range beside it.

**The generalist side was not measured in this record.** Within this paper's experimental record no generalist was
updated, adapted to the changed facts or rebuilt on the changed data; later work outside this record is noted under
Limitations ("Subsequent work"). A conditional break-even model, which assumes a full generalist rebuild at each change and takes its
cost from the qualifying seed's original unchanged-domain run (about 1.7 GPU-h to the first observed crossing of the
recall bar, 2.82 to the endpoint), is in Appendix B.8 with its cost table (Table B2; inputs `freeze/tier4/s_of_n.json`
and `freeze/tier4/b_of_n8.json`). It rests on one generalist training seed, one measured update and the rebuild
assumption; we make no claim about which system is cheaper to build or to update.

**Withdrawn: tier 1 and tier 2 break-even and update costs.** Earlier versions gave K = 1 at tiers 1 and 2 and
single-specialist update costs there (0.56 and 1.47 against 1.60 GPU-h at tier 1; 0.340 and 1.516 against 1.86 at
tier 2), and concluded "cheaper on every update measured". We withdraw these as update break-even claims. No facts
were changed and no updated system was scored at tier 1 or 2; the figures were assembled from the training times of
existing components. The K = 1 there followed from the matched-compute design (G was set to S + b) and counted only
bridge retraining as b, a different cost definition from the tier 4 update, which charges the changed specialist
and the router. Tier 4 at N = 8 is the only update that was run and checked.

**Per query.** Composition is not cheaper per query. These are amortised batch times: batch 128 on the RTX 6000,
2-hop test chains, wall-clock seconds for one pass divided by the number of queries, with the timer started after
the models are loaded. They measure throughput, not interactive latency, which was not measured. The text handoff
under oracle routing takes 0.0105 / 0.0142 / 0.0246 s per query at N = 2 / 4 / 8; under a trained router 0.0147 /
0.0186 s at N = 2 / 4 and 0.0288-0.0294 s at N = 8 (three router seeds). The 1.7B generalist takes 0.0122-0.0141 s
across N (17 calibration files) and the 4B at N = 8 takes 0.0177 s. Composition is faster than the 1.7B only at
N = 2 under oracle routing. With a trained router it is slower at every N. At N = 8, over oracle and trained routing,
it is 1.7-2.4 times slower than the 1.7B and 1.4-1.7 times slower than the 4B; the prediction of a 1.5-2.5 times slowdown against the 1.7B
holds at N = 8. Each figure is a single pass. Correction (2026-11-30): earlier drafts gave the generalist
0.02-0.03 s and called the composed system faster; that generalist figure is not in the committed timings.

**Caveats.** The update is one event: one domain, 10% of its facts, one specialist retrain and one router refit at
N = 8. The generalist figures are one training seed read at two points of an unchanged-domain run, with recall
selected on the monitored files. Whether a generalist can be adapted to changed facts for less than a rebuild, and
at what recall, is open. The break-even numbers use no step-path arm, so the cached and uncached timings do not
affect them. GPU-hours on one card do not transfer across hardware. The result is a measured cost for the tested
update protocol and a modelled comparison, not a general economic claim for modular systems.

### 3.4 Routing

The routing share is the accuracy lost to the trained router, oracle-routed accuracy minus trained-router accuracy
on the 2-hop test, divided by the trained-router system's error rate. It is a net difference between two runs, not
a count of errors traced to a routing mistake, and it is not a per-error causal diagnosis. For the text handoff at
N = 8 the share is 0.12-0.35 across the three router seeds: 0.264 / 0.347 / 0.123 on the original specialists and
0.239 / 0.340 / 0.125 on the retrained set (router seeds 42 / 43 / 44; means 0.24 and 0.23). For the soft
handoff at N = 8 it is 0.06-0.26 (0.200 / 0.259 / 0.099 and 0.117 / 0.195 / 0.056). At N = 2 and 4, with one router
seed each, the share is about 0.02-0.05 for the text handoff and 0.02-0.07 for the soft. The router's top-1 on known
subjects at the first hop is 0.989-1.000. In the routed system the router reads each hop's question as text, and at
later hops that question contains the intermediate entity as text.

The router adds little abstention of its own. It does sometimes emit "none": at N = 2 it identified 11.6% of the
1,500 unknown-subject rows of the router test (recall 0.116; the N = 4 and 8 figures were not recorded). The other
unknown subjects are routed to some domain, which leaves most abstention decisions to the specialist's confidence,
as under the oracle.

![Figure 3](figures/fig3_tier4_accuracy.png)

**Figure 3.** Tier 4 2-hop test accuracy across N, with each point's training cost, selection rule and recall
status. Composed system: the text handoff under oracle and trained routers on both specialist sets (one training
seed per specialist; three router seeds at N = 8, one at N = 2 and 4). Generalists at N = 8, four kinds of point:
the 4B at the matched training budget (0.681 at 2.11 GPU-h; fails the monitored recall bar), the 4B at the selected
checkpoint of its longer run (0.9885, 9.0 GPU-h run, selected on validation chain accuracy; fails the bar), the
1.7B at its first observed crossing of the bar (0.888 at step 7,000, about 1.7 GPU-h; constant-epoch seed 44, the
one run that passes) and the same run at its selected endpoint (0.954 at 2.82 GPU-h). The remaining 1.7B runs are
shown one point per training seed at the checkpoint selected by each run's rule; all fail the bar. The recall bar
is read on monitored one-hop files that also enter checkpoint selection, with no independent confirmation set; the
2-hop test is a distinct file. The generalist points differ in cost and selection rule and are not a matched-budget
comparison. Data: `figures/fig3_tier4_accuracy.md`.

## 4. Further studies (Appendix B)

These studies were part of the main text before the 2026-12-05 restructure. They are reported in full in Appendix B
of `writeup/05-methods-appendix.md`, with their registrations, failures and voids; their text, numbers and status
labels are unchanged there. Each line gives the key outcome.

- *Probes on a writer's prompt pass and writer steps (Appendix B.2; Figure B1).* On a two-digit task, ridge probes on
  the frozen writer's prompt-pass states read the first digit at up to 0.90 and the second at 0.10-0.14, against a
  chance reference of 0.10; after one writer step a probe read the second digit at 0.917 (registered go rule passed).
  A low readout by these probes is not evidence that the digit is absent. A bridge on the step states scored 0.526
  [0.49, 0.564] over five training seeds, the single-pass bridge 0.003 (one seed); the teacher-forcing prediction
  failed.
- *One vector per entity (E2; Appendix B.2 and A.9).* Void at its registered precondition: whole-name identity read
  at 0.045-0.052 from one writer pass against a bar of 0.90, so no handoff was tested. A follow-up readout failed its
  registered gate; under a gate amended post hoc it identified 0.415-0.430 of held-out rows with eligible identities,
  and the registered reading was "inconclusive". No practically sufficient single-pass readout was found under the
  tested probes.
- *Trained mid-layer bridge and the patch ladder (Appendix B.3; Table B1).* The trained bridge reached 0.112 at tier
  2, against a pre-registered prediction missed on all five seeds. B's own exact states written at block 3 score
  0.999, an oracle, against 0.328 for class means at the same depth and masking (`freeze/tier2/diag/ladder_ood.json`).
- *Gates and inhibition (Appendix B.4).* Two learned gates failed: a clamped gate that closed and a saturated write
  gate (H3, the plan's test of inhibition, failed). A training-free gate on the reader's confidence raised
  matched-distractor accuracy from 0.621 to 0.993 (registered); the registered superiority tests of a graded gate
  and of a second signal did not resolve a difference (+0.002 [-0.001, +0.005] against selection); peer weighting was
  not supported. Gating on both signals lowered confabulation AURC by 0.077 [0.063, 0.090] against always writing
  (registered); the writer's increment, 0.078 [0.065, 0.092], is post hoc.
- *A sequential round trip, A to B to A (Appendix B.5).* Soft handoffs both ways solved alternating three-hop chains
  (0.978 on the primary pair; pooled result known at registration) where one-way handoffs scored 0.000-0.003; the
  registered 0.05 point criterion passed on the primary pair only, and soft was not shown to outperform tokens.
- *Vision tier (Appendix B.6).* Cut at its step-0 input-slot precondition after about 4.5 GPU-h; no gated-projector
  arm ran, and gate G3 was not taken.
- *Cache reuse for shared context (E3; Appendix B.7).* Void on accuracy at its precondition: the tier 4 specialists
  collapse when neutral text precedes the question (one-hop 0.864 to 0.122 at 800 tokens). The timing hypothesis
  failed (lower-half reuse saves about 0.096 of the reader's prefill against a registered 0.30).
- *Conditional break-even model (Appendix B.8; Table B2).* Modelled, not measured: K = 1.71 (original set) and 2.08
  (retrained) changes to the first observed crossing, if a generalist were rebuilt at each change.
- *Other negatives (Appendix B.9).* A generic Perceiver bus (0.351), a BTX-style mixture (0.041) and a training-free
  KV-cache handoff between our two fine-tunes (0.005) at tier 1; cross-vocabulary pairs were designed, not run.

## Limitations

- **Scale and generality.** Specialists are 0.6B and generalists 1.7B and 4B. The specialist-handoff series (tiers
  1, 2 and 4) is synthetic. Section 2 is evaluated on four public benchmarks (MMLU-Redux, OpenBookQA, ARC-Challenge,
  C-Eval) with one cross-family pair (a Qwen3-0.6B receiver and a Qwen2.5-0.5B-Instruct sharer), and its controls
  are not specialist handoffs. The synthetic construction (disjoint fictional facts, constrained name vocabularies,
  known answer slots and an explicit unknown target) makes causal deletion and shuffling interpretable, and also makes
  success by lexical substitution and unknown detection unusually plausible. In the handoff series the
  one check at 7B on real data (Section 1.5) is one working real-data model pair: on the primary scoring it did not
  resolve an AURC advantage for the soft channel over the registered unknown-aware text comparator, and its
  same-model replication was void. Independent training seeds are few (noted per experiment), and several
  uncertainty statements vary only router, data, passage, fit or shuffle seeds. Every mechanism statement in this
  paper is about the tested tasks, model pairs, probes and interventions; none is a bound on other architectures.
- **The generalist comparison is thin where it matters.** Exactly one generalist run reached the recall bar, so the
  generalist's composition and AURC numbers are descriptive except for that run. Of the nine reported 1.7B runs at
  N = 8 (three schedules, three training seeds each) one passes; on its own recipe, constant epoch at N = 8, that is
  one of three seeds. The seventeen 1.7B runs with chain-test files span N and schedules and are not replications of
  one comparison. The constant-epoch series has three seeds at N = 4 and 8 and one at N = 2; the 4B has one. On the
  composed side each specialist set has one training seed per domain, and the routers have one seed at N = 2 and 4
  and three at N = 8.
- **Recall selection is monitored.** The recall files that define the generalist's bar were also evaluated at
  scheduled checks during training and used in checkpoint selection. The qualifying crossing is a first observed
  crossing on those monitored files; there is no independent confirmation set, and no independent replication of
  one-hop recall. The joint chain test is a separate file.
- **Post-registration additions at tier 4.** The retrained specialists, the constant-epoch series, the
  writer-unknown and combined-gate arms and the recall-first rerun were added after the pre-registration. The primary
  AURC numbers come from the retrained set.
- **Selective risk, not discrimination or probability reliability.** AURC is selective risk integrated over
  coverage. It depends on accuracy and on how a confidence score orders correct and wrong answers, and it weights
  confident failures heavily (Traub et al., 2024). Between channels, whose answers differ, a lower AURC is not a
  difference in discrimination: at tier 4, N = 8, the soft handoff had the lower AURC and the lower AUROC of the same
  score (Section 1.2). Nothing here measures the transmission of semantic uncertainty. The reliability of a predicted
  probability was not measured anywhere in this paper, so no AURC result is a calibration result in that sense.
- **Registered and later analyses have different standing.** Registered tests carry the verdicts. A registered
  superiority test whose interval includes zero is an unresolved difference, not an equivalence (the tier 2
  inhibition tests HI-2 and HI-4, the peer-weighting test). Point-estimate criteria (the round trip's H-R1, H-R4 and
  H-R5) are not interval tests, and those three were registered with the pooled outcome already known. Post hoc or
  exploratory in this section: the writer-increment AURC contrasts (`aurc_pairs_posthoc.json`), the reading of the
  original pair's round-trip loss, the cache-reuse base-cache recovery (the contrast of a void hypothesis), and the
  entity-vector readout after its amended gate. Section 1's cross-fitted temperature result, fixed-reader-margin
  channel contrasts and central comparison (descriptive), Section 2's pooled re-analysis and interval tests, and the tier 4 additions listed above are
  also post hoc or exploratory and are labelled where they appear.
- **Direction.** The embedding handoff studied in the main experiments is one-way, A to B. The one test with a
  message each way (Appendix B.5) is a sequential round trip between two same-base specialists under oracle routing, at
  N = 2, with no gating; on it soft's superiority over tokens was not demonstrated, and the original pair did not
  demonstrate noninferiority to gold. Simultaneous mutual conditioning, and a gated or routed round trip, are not
  tested. The peer experiment combines next-token distributions at decode time and is not an exchange of messages.
- **Same vocabulary.** The channel in Sections 1 and 3 relies on the writer and reader sharing a tokenizer.
- **The reader.** What a reader does with a soft token depends on its training (Introduction, "The reader's weakness").
- **Neutral long context.** The tier 4 retrained specialists collapse when neutral text precedes the question
  (one-hop accuracy 0.864 without context, 0.122 at 800 tokens). That is a property of these fine-tunes. It voided the
  accuracy hypotheses of a follow-up on KV-cache reuse; its exploratory base-cache recovery and its failed timing
  hypothesis are in Appendix B.7. No claim of this paper rests on either. The follow-up investigation of this result
  (contextual interference and representation repair) is treated separately and is not part of this paper or its
  repository.
- **Subsequent work, outside this record.** Two follow-ups were registered after this paper's experimental record
  closed. They are separate, dated experiments and are not merged into it; their results are outside the paper's
  experimental cutoff and change no historical verdict. *T*, a prospective test at tier 2 of how the communication
  temperature acts on the soft handoff, failed its registered Stage 1 integrity gate on 2026-12-05: pointwise
  reproduction checks of the soft handoff's reader margins and of stored writer and reader scores missed their
  registered tolerances. A diagnostic rerun at batch 256 removed the reader-side misses (one reader-probability check
  still missed on one row). The writer-score checks still failed. The stored writer scores came from the same greedy
  writer steps run on a differently laid-out fp16 batch; between the two attempts, which ran the same code at
  different batch sizes, batch layout alone moved writer scores by a similar amount, and the greedy path diverged at
  a near-tie on one row per pair. Both failed attempts stand as recorded. An amended integrity check, which compares
  against an independent reference on the same decoding path with criteria frozen before the run, passed on 200
  previously unused rows for both pairs on 2026-12-05. No T1 or T2 result existed when this record closed (2026-12-05).
  *U*, a comparison of incremental generalist adaptation with the modular update of Section 3.3, was registered on
  2026-12-05 and evaluated on its pilot half only. The unchanged generalist (U0) passed its common baseline gates. The
  deployed modular update (U4) failed both registered success tiers, relative adaptation and common quality. With the
  updated specialists held fixed, swapping in the refitted router changed accuracy on unchanged chains by -0.051
  [-0.071, -0.034] on two hops and -0.063 [-0.090, -0.040] on three, one-hop accuracy in the other domains by -0.041
  [-0.056, -0.026], and the abstention rate on unknown one-hop names by -0.166 [-0.215, -0.118]. Three generalist
  incremental-adaptation recipes (full fine-tuning on the changed facts, full fine-tuning with replay, and a continued
  rank-256 adapter with replay; one update seed each) failed the complete registered targets at every observed
  milestone up to their caps. No matched-quality economic comparison is available. Neither follow-up supports the
  historical mechanistic or economic claims of this project; the measured 0.485 GPU-h update of Section 3.3 does not
  establish that deployed performance is retained after an update.
- **One pass per entity.** No practically sufficient single-pass readout of a multi-token name was found under the
  tested probes (Appendix B.2). The best control-passing readout reads 0.430 / 0.415 / 0.429 against a bar of 0.90 among
  held-out rows with eligible identities (684 / 686 / 688 of 908 rows; identities absent from the readout's fit rows
  are not scored, so this is not a full-population decoding accuracy), at about 7.8 fit rows per class; its conditional gain over the relation baseline is +0.070 / +0.054 / +0.048, with every interval
  excluding zero and none clearing +0.05, and over the shuffle control only seed 0 excludes zero. Its first-token
  gate was amended post hoc after the registered 0.95 gate failed. This limits what is demonstrated. It is not a
  claim that complete entity information is absent from the initial state.
- **Seeds.** In Section 2 only the arms trained at the 10% budget (C, S, N, L768, L32) have three training seeds.
  The full-data LoRA has one seed. The released-fuser evaluations and the text baseline (A, E and T in Table 3) are
  single greedy evaluations with no training seed. Elsewhere the count is stated per experiment; where nothing trains, the
  "seeds" are shuffle, derangement, passage, fit or data seeds and do not measure training variance.
- **GPU-hours.** Tier 1 step arms carry a bound; about 17 GPU-h of tier 4 evaluation is uninstrumented. The ledger
  leaves the full-data LoRA's training time and parts of the early evaluation unmetered. The cache-reuse job took
  about 3.17 card-hours (two queue records, 185.9 and 4.4 minutes), above its registered estimate of about 2 hours
  and below its 4-hour hard stop; it ran after 2026-11-30 and is outside the ledger subtotal that ends on that date.
- **Record and exposure.** The earliest training runs predate the host GPU queue, so for them there is no queue
  record of what had been seen when each decision was made; the public snapshot cannot establish that exposure
  history. Some prompt-position probes of Appendix B.2 survive only as tables in the run log, not as per-row data.
- **Not measured in this record.** The cost of adapting a generalist to changed facts (the generalist rebuild
  figures are conditional modelling from an unchanged-domain run; see also "Subsequent work"); an independent replication of one-hop recall; the
  reliability of any predicted probability; end-to-end latency for cache reuse.
- **Literature priority.** The experimental record does not establish priority for any result. The prior-work
  search was not exhaustive, and no claim here depends on being first.

## Conclusion

The hypothesis we set out to test, that frozen specialists joined by a narrow learned bridge beat a generalist on
quality at equal total compute, is not supported. The paper claims no equivalence, no architectural bound, no
economic advantage and no priority. What the experiments support is a way to evaluate a communication channel, and
one trade-off on the tested populations.

With both channels gated on the same reader score, the soft handoff lowered selective risk on unknown-mixed synthetic
chains at tier 4 (at N = 8, 104 against 183 wrong answers among 2,400 accepted at 80% coverage under one threshold;
AURC 0.043 against 0.064, at accuracy 0.8863 against 0.8027) and raised it on known chains, where it was also less
accurate (74 against 22 wrong answers among 1,200 under a known-only cutoff, a diagnostic). Its lower AURC came with a
lower AUROC of the same score (0.8186 against 0.8638), so these are statements about selective risk integrated over
coverage and about accuracy, not about better discrimination or the transmission of uncertainty; they are descriptive
and conditional on one specialist set per tier (Section 1.2). Against text gated on the writer's confidence the soft
handoff had lower AURC at each tested N under oracle routing (contrary to the registered prediction Q8); the
registered growth criterion with N, which concerned gated text against the generalist's own confidence, was not met
(Section 1.4). At the registered tier 2 temperature text had the lower
AURC, +0.125 [0.105, 0.146] (the text comparator was added after the run; an exploratory temperature gave -0.015
[-0.033, +0.001], an unresolved difference rather than a tie). At 7B the two registered scorings disagree, because
whether an explicit "unknown" is credited decides the comparison with a text bar that may abstain; the registered
joint reading of the channel claim is unchanged. With the outputs held fixed, gating text on the reader's margin had
lower AURC than gating it on the writer's confidence at tier 4, N = 8 (0.064 against 0.100; Table 1), and the reader's
margin was also the better gate at 7B (Section 1.5); at tier 2 the reverse held for text (Section 1.3). Probability calibration was not measured.

A latent channel must also be checked against capacity. For the C2C pair, controls without the sharer's content or
without the sharer met the registered 2-point criterion on seed means at a 10% budget (the interval analysis is post
hoc and mixed, and our text baseline missed its reproduction target; Section 2). On a two-digit task the tested probes
on one writer pass read the next-token digit at up to 0.90 and the following one at 0.10-0.14, against a chance
reference of 0.10, and after one writer step at 0.917; no tested single-pass readout of a whole name met its
criterion, which limits what was shown and does not show that the information is absent (Appendix B.2). Between
the tested same-base specialists, a training-free handoff in the reader's input embeddings worked where our trained
mid-layer bridge did not (Section 1.1; Appendix B.3).

On accuracy and cost we found no reproducible joint advantage at matched training cost. One of nine reported 1.7B
generalist runs at N = 8 passed a recall bar read on monitored files, and the 4B failed it at both of its budgets. The
one measured modular update cost 0.485 GPU-h; whether it is cheaper than adapting a generalist depends on a comparison
we did not run (Section 3). The learned gates failed; with nothing trained, the reader's own confidence removed most of
the distractor interference the learned gate left; whether a graded gate or a second signal adds to it was tested
for superiority and not resolved (Appendix B.4).

## References

All entries checked against the arXiv record or the proceedings page on 2026-12-05.

- Fu et al. *Cache-to-Cache: Direct Semantic Communication Between Large Language Models.* ICLR 2026. arXiv
  2510.03215 (v2: §4.4, Table 6).
- Bansal et al. *LLM Augmented LLMs: Expanding Capabilities through Composition* (CALM). ICLR 2024. arXiv 2401.02412.
- Rossi, Raghunath, Wu. *Latent Cache Flow: Model-to-Model Communication Without Text.* 2026. arXiv 2605.22863.
- Zou et al. *Latent Collaboration in Multi-Agent Systems* (LatentMAS). ICML 2026. arXiv 2511.20639.
- Hao et al. *Training Large Language Models to Reason in a Continuous Latent Space* (Coconut). COLM 2025.
  arXiv 2412.06769.
- Alayrac et al. *Flamingo: a Visual Language Model for Few-Shot Learning.* NeurIPS 2022. arXiv 2204.14198.
- Cheng, Das, Ramnath. *When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches in Multi-Agent LLMs.*
  2026. arXiv 2608.04893.
- Zhang, Emu. *Do Latent Channels Actually Communicate? A Causal Audit of Latent Multi-Agent LLM.* 2026. arXiv
  2607.26773.
- Pham et al. *Let Models Speak Ciphers: Multiagent Debate through Embeddings* (CIPHER). ICLR 2024. arXiv 2310.06272.
- Yoffe, Amayuelas, Wang. *DebUnc: Improving Large Language Model Agent Communication With Uncertainty Metrics.* 2024.
  arXiv 2407.06426.
- Shi, Zhang, Bao, Nelson, Ye. *Confidence Laundering in Agent Systems: Why Uncertainty Needs a Latent Carrier.* 2026.
  arXiv 2606.20662.
- El-Yaniv, Wiener. *On the Foundations of Noise-free Selective Classification.* JMLR 11, 2010.
- Geifman, El-Yaniv. *Selective Classification for Deep Neural Networks.* NeurIPS 2017. arXiv 1705.08500.
- Geifman, Uziel, El-Yaniv. *Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers.* ICLR 2019. arXiv
  1805.08206.
- Jaeger, Lüth, Klein, Bungert. *A Call to Reflect on Evaluation Practices for Failure Detection in Image
  Classification.* ICLR 2023. arXiv 2211.15259.
- Traub, Bungert, Lüth, Baumgartner, Maier-Hein, Maier-Hein, Jäger. *Overcoming Common Flaws in the Evaluation of
  Selective Classification Systems.* NeurIPS 2024. arXiv 2407.01032.
- Balesni, Korbak, Evans. *Lessons from Studying Two-Hop Latent Reasoning.* arXiv 2411.16353 (v1, 2024: *The Two-Hop
  Curse: LLMs trained on A->B, B->C fail to learn A-->C*).
- Allen-Zhu, Li. *Physics of Language Models: Part 3.2, Knowledge Manipulation.* 2023. arXiv 2309.14402.
- Sukhbaatar et al. *Branch-Train-MiX: Mixing Expert LLMs into a Mixture-of-Experts LLM* (BTX). 2024. arXiv 2403.07816.
- Keener. *Most of Cache-to-Cache's gain is fine-tuning.* 2026. Companion note (`writeup/01-c2c-note.md`).

## Corrections (maintenance release, 2026-12-04)

*Label added 2026-12-05 (revision after independent audit 3).* Each entry below is a dated record of a correction made on 2026-12-04 and names, in brackets, the dated source version it corrects: the 2026-12-03 public-freeze text or the 2026-12-04 maintenance draft. Section names and numbers in the entries are those of that version (the paper was restructured on 2026-12-05), and the quoted new wording is the 2026-12-04 wording, not necessarily the current text. The entries themselves are unchanged.

Source for every item: crosswalk 2026-12-04 (chunk named per item); each value was re-checked against the committed
JSON, the per-item rows or the raw result files before the change. No registered verdict, threshold or label changed.

Applied earlier the same day (audit report 1, items 1-2):

- *[Corrects the 2026-12-03 public-freeze text.]* Abstract and Conclusion, writer signal: "the writer's signal does lower confabulation AURC, by 0.078 [0.065, 0.092]" -> named as the post hoc paired comparison (adding the writer's signal to the reader's), with the registered both-against-always-write comparison, 0.077 [0.063, 0.090], beside it; the 0.078 pair was not the registered one (audit report 1, item 1).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 2, Section 6 and Limitations, E2 readout: "0.416" -> "0.415" and "+0.053" -> "+0.054" for seed 1, rounded once from counts (285 / 686, 32 / 598); the overall and conditional identity populations are named (audit report 1, item 2).

Crosswalk corrections:

- *[Corrects the 2026-12-03 public-freeze text.]* Abstract, compute after the freeze: "about 77 after it" -> "about 77 more through 2026-11-30"; the ledger ends with jobs submitted before 2026-11-30, and later jobs are in no ledger (chunk A).
- *[Corrects the 2026-12-03 public-freeze text.]* Abstract, Table 1 row (i) and Conclusion, full-data LoRA share on MMLU-Redux: "96%" -> "95%" ("82-96%" -> "82-95%"); from item counts 421 / 441 = 95.5% (chunk A).
- *[Corrects the 2026-12-03 public-freeze text.]* Abstract, units-digit probe: "0.11-0.14" -> "0.10-0.14"; the token after the key reads 0.10-0.11 (chunk A).
- *[Corrects the 2026-12-03 public-freeze text.]* Abstract, calibration gap to the generalist: "on the registered specialist set" added; on the retrained set against the matched-budget generalists the gap is 0.076 / 0.131 / 0.120 (chunk A).
- *[Corrects the 2026-12-03 public-freeze text.]* Contribution 2: "0.944 untrained against 0.112" -> "0.944 untrained on a fresh split, and 0.933 against 0.112 for the trained mid-layer bridge on the bridge's own split"; the two figures came from different splits (chunk A).
- *[Corrects the 2026-12-03 public-freeze text.]* Contribution 3, tier 4 calibration edge: "under oracle routing on the retrained specialists (0.03-0.06 with the trained routers)" added; 0.05-0.06 holds only under that condition (chunk A).
- *[Corrects the 2026-12-03 public-freeze text.]* Models and compute, post-freeze ledger: "69.2 GPU-h" -> "69.3 GPU-h" and "reciprocal handoff 0.15" added to the list; the ledger total is 69.32 (chunks A, E).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 1, decomposition: "+0.18 points (paired SE 0.12) pooled over 19,624 items" labelled "post hoc pooled re-analysis"; "0-6% of the gain" -> "-1% to 6% of the gain"; the pooled figure is the 2026-10-25 re-analysis, and the MMLU-Redux share is -0.9% (chunk A).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 1, train-time shuffle minus C on MMLU-Redux: "+0.68" -> "+0.67"; exact 114 / 16,896 = 0.6747 (chunk A).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 1, full-data LoRA minus the released fuser on MMLU-Redux: "-0.35" -> "-0.36"; from counts -20 / 5,632 (chunk A).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 1, non-inferiority test: "In a post hoc test (2026-11-28)" added; only the 2-point margin was pre-registered (chunk A).
- *[Corrects the 2026-12-03 public-freeze text.]* Table 1 rows (f) and (g), ARC: "+9.31" -> "+9.30" and "+9.69" -> "+9.68"; exact 9.304 and 9.681 from item counts, shares unchanged (chunk A).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 2, units digit: "0.11-0.14 in every layer and at every position" -> "0.10-0.14 in every probed layer (blocks 23-27) and at both probed positions" (chunk B).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 2, continuous variant: "1.47 times the GPU-hours" -> "1.48 times"; mean over the five reported seeds, 1.2109 / 0.8208 (chunk B).
- *[Corrects the 2026-12-03 public-freeze text. The 2026-12-04 wording quoted here was revised again on 2026-12-05 and is not current.]* Section 2, text channel on the same rows: "0.958" -> "0.976 on the same 2,000 rows (0.958 on the first 1,000)"; 0.958 covers only the first 1,000 rows, the step bridge's 0.526 all 2,000 (chunk B).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 2, cached-path bound: "at least 0.36" -> "at least 0.35"; the bound is 0.358-0.359 and a lower bound is not rounded up (chunk B).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 2, per-step accuracy: labelled as the design split, and A2's fresh-split figures added (0.961 / 0.958 / 0.957 / 0.967, whole name 0.953); the 0.944 belongs to A2 / B2 on the fresh split (chunk B).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 2, E2 first-token gate: "validation rows" -> "fit-validation rows" (training people held out of the readout fit), to keep them apart from the validation people of Section 3 (chunk B).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 3, argmax against text: "differ by 0.0005" -> "differ by one row of 1,804 (0.0006)"; 0.0005 was a difference of two rounded values (chunk B).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 3, hide gate: "0.939 against 0.832 on validation people" -> C3-soft at T = 1, 0.939 against 0.831 (argmax 0.970 against 0.880); 755 / 908 = 0.8315 rounds to 0.831, and the pair is at T = 1 (chunk B).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 3, predictions: "All four" -> "All five pre-registered predictions ... held; the calibration prediction (F3) is in Section 4"; the arm registered F1-F5 (chunk B).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 4, the C6-tau paragraph: heading labelled "post hoc at tier 2; pre-registered at tier 4 as Q8"; the tier 2 comparison was a follow-up to the registered confirmation (chunk C).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 4, weaker-of-two-signals gate: named as the text handoff's gate and labelled post hoc (chunk C).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 4 table and Figure 2, original set at N = 8: "0.070 [0.059, 0.080]" -> "0.069 [0.059, 0.079]"; rounded once from the per-item rows (0.069478 [0.058898, 0.079488]); `make_figures.py` now does this for Table 3 and Figure 2 (chunk C).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 4, accuracy cost at N = 8: labelled as the retrained set, with the original set's 0.950 / 0.881 against 0.968 / 0.934 (chunk C).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 4, temperature extension: the T = 3 and 4 extension ran on the original set only; on the retrained set at N = 8, T = 2 is the top of the grid and was not extended (chunk C).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 4, generalist's confidence: "0.196 [0.116, 0.340]" and "0.201 [0.155, 0.268]" -> "0.195 (seed range 0.116-0.340)" and "0.201 (seed range 0.155-0.267)"; rounded once, and the brackets are seed ranges, not intervals (chunk C).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 4, where the gap is: the known-only intervals are labelled as the retrained set (on the original set both include zero), and the 0.786 / 0.416 "unknown" rates as N = 2 (0.660 / 0.304 at N = 8) (chunk C).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 4, 7B check: "-0.016 / -0.010 / +0.005" -> "-0.015 / -0.010 / +0.005"; seed 0 is -0.015474 (chunk C).
- *[Corrects the 2026-12-03 public-freeze text. The 2026-12-04 wording quoted here was revised again on 2026-12-05 and is not current.]* Section 4, 7B check: "The two channels are level under either gate" -> level under the writer's gate on every seed, and under the reader's gate on two seeds of three (soft ahead by 0.010 [-0.020, -0.000] on the third); a post hoc contrast (chunk C).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 4, reader-size ladder: "by 0.09-0.26 AURC" -> "by 0.09-0.26 AURC in the text channel and 0.10-0.29 in the soft channel"; "soft worse by 0.02" -> "0.02-0.03" (r17 seeds +0.026, +0.018) (chunk C).
- *[Corrects the 2026-12-03 public-freeze text.]* Table 3, joint_fresh_key at T*, soft/reader: "0.032" -> "0.031"; rounded once from 0.031457 (chunk C).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 5.1, tier 4 landmarks: "at most 0.003" and "at most 0.010" -> "at most 0.002" and "at most 0.009"; the old bounds came from the 3-hop split in a 2-hop sentence (chunk D).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 5.1, crossing checkpoint: the composed system's 3-hop range under trained routers, 0.920-0.937, added beside the 2-hop 0.947-0.964 (chunk D).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 5.2, recall-first rerun: "rises by 0.00 to 0.17" -> "changes by -0.01 to +0.20 (domain means)"; N = 2 falls by 0.01 and N = 8 seed 42 rises by 0.20 (chunk D).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 5.2, 4B: "settles at 0.54-0.60" -> "settles at 0.52-0.65 (0.553-0.584 at the selected checkpoint)"; the per-step domain range after step 5,000 is 0.522-0.648 (chunk D).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 5.4, routing share at N = 2 and 4: "0.02-0.05" -> "0.02-0.05 for the text handoff and 0.02-0.07 for the soft"; the soft handoff reaches 0.067 (chunk D).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 6 table, both signals, confabulation AURC: "0.227" -> "0.226"; raw 0.226496 (crosswalk 2026-12-04, SUMMARY).
- *[Corrects the 2026-12-03 public-freeze text.]* Section 6, tier 3: "from 0.81 to 0.02" -> "from 0.82 / 0.81 to 0.02"; the plain hub scores 0.817 / 0.814 (chunk D).
- *[Corrects the 2026-12-03 public-freeze text.]* Limitations, neutral long context: "+0.356 [+0.331, +0.383]" -> "+0.356 [+0.330, +0.383]"; the bootstrap rerun gives a lower end of 0.330456 (chunk G).
- *[Corrects the 2026-12-03 public-freeze text.]* Limitations, seeds: "every other C2C arm has three" -> "every other trained C2C arm has three; the released-fuser and text-baseline evaluations are single greedy runs" (chunk E).
- *[Corrects the 2026-12-03 public-freeze text.]* Conclusion, tier 4 calibration edge: "under oracle routing on the retrained specialists" and "(worse on known-only chains at N = 4 and 8)" added, as the abstract states (chunk E).
- *[Corrects the 2026-12-03 public-freeze text. The 2026-12-04 wording quoted here was revised again on 2026-12-05 and is not current.]* Conclusion, tier 2: "the two tie" -> "they tie once T is chosen for calibration (exploratory; at the registered T text is ahead by 0.125)" (chunk E).

Added after the bundle (PI, 2026-12-04):

- *[Corrects the 2026-12-04 maintenance draft.]* Abstract and Section 2, compute after the freeze: "about 77 more" -> "about 78 more", and the unqueued first attempt at the seed-44 step-7,000 rerun added to the list of later work. That attempt trained steps 0-4,320 outside the GPU queue on 2026-11-28 (its log runs from 04:08:49 to 05:10:26 UTC, 1.03 h; training time from the logged seconds per step, 0.82 h to step 4,000); the queued job resumed from its step-4,000 checkpoint. 8.1 + 69.32 + 1.03 = 78.45 GPU-h. Jobs submitted after 2026-11-30 belong to later work and are outside this total.
