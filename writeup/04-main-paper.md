# What Frozen Language Models Actually Communicate: Mechanistic Limits and Practical Trade-offs in Specialist Composition

*Working title (draft). Alternatives under consideration:*

- *Beyond Latent Communication: Information Transfer, Uncertainty, and the Economics of Frozen Specialists*
- *The Limits of Frozen Specialist Composition: Mechanisms, Calibration, and Cost*

**[Author block and affiliation: PI]**

First draft, 2026-11-09. Drafted from the *Paper outline* tab of the findings doc (rev 23),
`writeup/02-writer-brief.md`,
`writeup/03-methods-reference.md` and the tier READMEs on branch `docs/c2c-note`. Every number carries an HTML comment
naming its source (`t1` / `t2` / `t3` / `t4` = `experiments/tierN/README.md`; `t4r` = `experiments/tier4/results.md`;
`c2c` = `experiments/c2c/README.md`; `note` = `writeup/01-c2c-note.md`; `gpu` = `experiments/gpu_hours.md`;
`outline` = the *Paper outline* tab). "derived" marks arithmetic done here on cited values. Tables and figures are
placeholders that name their generating script; none is hand-typed. Items for the PI are collected in "Flags for
the owner" at the end.

## Abstract

We ask whether frozen specialist language models joined by a narrow channel can replace one larger generalist trained
on the union of their data. Four synthetic and benchmark tiers, about 318 GPU-hours to the 2026-11-03 freeze and about 77 after it on one
RTX 6000, give five results. (1) A capacity-controlled reproduction of Cache-to-Cache finds that at our scale controls without the sharer's content
or without the sharer recover 65-129% of the gain of a projector retrained on 10% of the data (two decision
benchmarks, three seeds per arm; the 65% arm is the one not shown non-inferior), and at full data a rank-32 LoRA on
the receiver recovers 96% and 82% of the released gain on one seed; item-level transfer at test time is +0.18 points (SE 0.12) of a
+10.55 point gain. (2) A frozen writer's prompt pass linearly exposes only its next-token decision: ridge probes read
the first digit of a two-digit value at 0.90 and the second near chance (0.11-0.14 against 0.10) at the four late layers and two positions probed, and after one writer
step the second digit is readable at 0.917.
(3) Between same-vocabulary models the working channel is the reader's input-embedding space: the writer's own
output distribution, written as a mixture of the reader's token embeddings, composes two specialists (fine-tunes of one base model) at 0.944
[0.931, 0.957] on a fresh split with nothing trained; on the split where a trained mid-layer bridge reaches 0.112 the
mixture scores 0.933 (0.958 sending the argmax token). (4) With N = 2, 4 and 8 domain
specialists and a trained router, composition does not beat the generalists on 2-hop accuracy: the text handoff scores 0.947-0.978
(the soft handoff 0.916-0.973) against 0.989 for a 4B model that fails our one-hop recall bar, and 0.947-0.964 at N = 8 against the one 1.7B
seed that passes it, which scores 0.888 when it first reaches the bar (1.7 GPU-h) and 0.954 at the end of its run (2.8 GPU-h). On chains that may contain an unknown entity the soft mixture handoff is better calibrated than text gated on the
writer's confidence at every N, by 0.05-0.06 AURC under oracle routing on the retrained specialists (about 0.03-0.06
with the trained routers); on known-only chains it is worse calibrated at N = 4 and 8. About half of that gap is the
channel (0.02-0.04 with both arms gated on the reader's margin) and half is gating on the reader. It does not grow with N, and neither does the
composed system's calibration gap to the generalist, which we pre-registered would grow. Between off-the-shelf 7B and 8B models on real 2-hop questions that edge is not seen (soft and
gated text are level), while gating on the reader's margin beats gating on writer confidence by 0.10-0.12 AURC. (5) The modular system is cheaper to update (0.49 GPU-h against a rebuild of 1.7 to the recall bar, or 2.8 to match the composed accuracy)
but not cheaper per query; cheaper to build holds on two generalist seeds of three. We also report what failed: two
learned gates, including the one-way write gate that was the plan's test of inhibition, and a vision tier cut at
its precondition. A training-free follow-up shows that the reader's own confidence removes the interference the
learned gate left (0.621 to 0.993 on distractor questions) and that this is selection: a graded gate, and a second
confidence signal from the writer, add nothing measurable on the interference score (the writer's signal does lower
confabulation AURC, by 0.078 [0.065, 0.092]). In that follow-up the message is one-way. Separately, on 624
alternating three-hop chains a sequential A to B to A embedding-space handoff lets two frozen specialists solve a task
that neither specialist nor either one-way handoff solves (0.978 against 0.000-0.003; 0.992 with gold names), and
shuffling either message drops accuracy to 0.04-0.05, so both directions carry task information. The soft handoff
does not beat argmax or text (0.986), and the near-oracle result does not replicate on the original specialist pair
(0.910 against 0.973). Scope: same-base fine-tunes with one tokenizer, two specialists, oracle routing, a synthetic
task, no confidence gating, and a sequential exchange, not simultaneous mutual conditioning. The hypothesis that composition
beats a generalist on quality at equal total compute is not supported.

## Scope and framing

**Question.** The project plan posed one hypothesis: two frozen specialists joined by a narrow, learned,
inhibition-capable bridge beat an equal-parameter generalist. As run, the generalist is larger, not equal: Qwen3-1.7B,
and one 4B, against 0.6B specialists. We report total parameters, trainable parameters and GPU-hours separately (Models
and compute). The plan fixed the controls before any run: a generalist
one model size up trained on the union of the data (C1), the specialists with no channel (C2), a text channel (C6), a
LoRA on the reader at the bridge's parameter count (C7), a shuffled-writer control before any positive claim, matched
compute in GPU-hours, and three seeds as the minimum.

**What the evidence supports.** The quality form of the hypothesis is unsupported at equal total compute. What
survives is a cost and upgradeability case, a calibration result for one training-free channel, and three mechanism
findings about what a latent channel between frozen language models can carry. The paper is organised around those
findings (Sections 1-4), then the comparison with the generalist and its cost (Section 5), then the negative results
(Section 6).

**Contributions.** What is new here, as distinct from what we reproduce (Section 1, Related work):

1. *Controls for latent channels.* Self-fusion, a train-time shuffle of the sharer and receiver-only LoRAs (one at
   matched parameters, one at 4% of them), which recover 65-129% of the gain of our projector retrained on 10% of the
   data, and a self-two-stage text baseline for C2C (Section 1); and, for soft channels, confidence-gated text (C6-tau) and the channel-by-gate 2x2 as the baseline a
   calibration claim must beat (Section 4).
2. *Mechanism bounds.* A frozen writer's prompt pass linearly exposes its next-token decision only: the tens digit at
   0.90, the
   units digit at chance, and 0.917 after one writer step (Section 2). A patch ladder locates the mid-layer bridge's
   loss in averaging, not depth (0.999 for B's exact states against 0.33 for a codebook), which is why the reader's
   input-embedding space is the working channel between same-vocabulary models: 0.944 untrained against 0.112 for the
   trained mid-layer bridge (Section 3).
3. *Calibration and modularity, measured.* The soft mixture handoff beats confidence-gated text by 0.05-0.06 AURC at
   every N at tier 4 and ties it at tier 2 once T is chosen for calibration (exploratory; at the registered T text is
   ahead by 0.125) (Section 4); an update costs 0.49 GPU-h against a rebuild of at least 1.7,
   with break-even K of 1.7-2.1 on the one generalist seed that reached the bar (where it scores 0.888 on 2-hop chains),
   or 0.9-1.1 if that run is charged in full (2.8 GPU-h, where it scores 0.954) (Section 5); and two learned gates fail,
   one of them the one-way write gate that was the plan's test of inhibition, with the reasons; a training-free
   gate on the reader's confidence does remove the interference, and it is no better than selecting between two
   finished answers (Section 6).

**Tiers.** Tier 0 is the Cache-to-Cache (C2C) harness. Tier 1 and 1b are synthetic key arithmetic in the style of
CALM. Tier 2 is two disjoint fictional knowledge bases with 2-hop questions that cross them. Tier 4 is N = 2, 4 and 8
domain specialists against a generalist. Tier 3, a vision encoder writing into a text hub, was cut when its step-0
precondition failed; it appears only as a short note in Section 6.

**Models and compute.** Specialists are full fine-tunes of Qwen3-0.6B. Generalists are Qwen3-1.7B with a rank-256
LoRA (279M trainable parameters, 23.4% of the pair's parameters, written "% of 2N" below), plus one Qwen3-4B LoRA at N =
8. In total parameters a 1.7B generalist is larger than a pair of specialists (1.2B) and smaller than eight (4.8B); in
trainable parameters it is smaller than one specialist (279M against 0.6B). Everything ran on one RTX 6000 (Turing, 24
GB, no bf16) in fp16 with a GradScaler and fp32 bridge or master
weights. Matched compute means GPU-hours on that card, a hardware-specific measure and not FLOPs or energy. Budget (i)
is the bridge's own training time; budget (ii) adds
both specialists and is the honest total. The frozen total through 2026-11-03 is about 318 GPU-h against a planned
195. That total excludes later work: the tier 4 selection-rule rerun (8.1 GPU-h); 69.2 GPU-h of queued jobs from
2026-11-28 (third C2C seeds 46.1, the 7B check and its ladder 18.5, n-best 2.8, tier 4 follow-ups 1.4, inhibition
0.4; `experiments/gpu_hours.md`); the free-form C2C split (3.5 h wall); and the full-data LoRA and the third seeds
of self-fusion and the rank-32 LoRA, whose spend is not recorded. About 106 of the 318 GPU-h are measured; the rest
are README figures, derived values and one residual.

**Reporting rules.** Seeded arms are reported as mean [min, max]. Training-free arms have no seed variance and carry
a 95% bootstrap interval clustered on the key, person or subject. Deltas are taken within our own runs. Results are
labelled pre-registered or exploratory; pre-registrations were committed before the numbers they predict.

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
| AURC | Area under the risk-coverage curve when the system abstains in order of a confidence score; lower is better. |
| recall bar | A generalist holds the facts if its one-hop accuracy in every domain, on held-out phrasing and inline, is within 0.02 of the specialist's. |
| S, G, b, K | Specialist build cost, generalist cost to the recall bar, cost of one update, and break-even number of builds K = S / (G - b). |

**The reader's weakness, stated once.** Several ceilings in this paper belong to the reader specialist B, not to the
channel.

- Tier 1, held-out templates: B alone scores 0.036 on its own held-out-template split. The text channel reaches
  0.467 with the true value pasted in and 0.462 with A's recalled value; bridge arms reach 0.31-0.41. Text is above
  the bridge there too, and the split is capped by B's arithmetic.
- Tier 2: B recalls its own facts under a held-out phrasing at 0.6825 (B2: 0.692) with training accuracy 1.0. A
  retrained reader (B3r) reaches 0.813 and the generalists 0.862 / 0.897 on the same split.
- The soft channel's tier 2 calibration depended in part on B2 being undertrained: the margin AUC under a soft
  handoff is 0.62 with B3r against 0.80 with B2.

The rule for every table below: a ceiling is attributed to the channel only if the text channel on the same rows is
clearly above it.

## Related work

**Composition of frozen models.** CALM (Bansal et al., ICLR 2024) joins two frozen models with full-width
cross-attention and introduced the key-arithmetic task. C2C (Fu et al., ICLR 2026) fuses KV caches through a learned
projector; Section 1 and our note examine it. Latent Cache Flow (Rossi et al., arXiv 2605.22863) reports a much
smaller adapter than C2C's on the same model pair. None includes a generalist of the combined size trained on the
joint data.

**Latent steps and training-free handoffs.** Coconut (Hao et al.) feeds a model's last-layer state back as its next
input and fine-tunes the model to use it; our continuous-step arm keeps the writer frozen and trains an adapter.
LatentMAS (Zou et al., ICML 2026) passes hidden states and caches between agents sharing one set of weights.

**Audits of latent channels.** Cheng, Das and Ramnath (arXiv 2608.04893) and Zhang and Emu (arXiv 2607.26773)
replace relayed latent messages with mismatched ones at evaluation time. Neither has a receiver-training baseline.
Causal auditing of latent channels is their contribution, not ours. What we add is the training-side controls (Section
1), what a frozen writer's prompt pass exposes (Section 2), why the reader's embedding space is the working interface
(Section 3), and whether the handoff carries usable uncertainty (Section 4).

**Soft tokens and uncertainty.** CIPHER (Pham et al., ICLR 2024) introduced the embedding-mixture handoff and
evaluates debate accuracy. DebUnc (Yoffe et al., arXiv 2407.06426) passes agents' uncertainty in debate. Confidence
Laundering (Shi et al., arXiv 2606.20662) frames uncertainty preservation as an interface problem. Its experiment is
tool-mediated HotpotQA with Qwen-1.5B: semantic entropy over 20 sampled trajectories per question gives the
uncertainty labels, and logistic-regression and MLP probes recover those labels from hidden-state carriers better
than from answer-only, scalar or textual handoffs (AUROC 0.874 against 0.618, 0.667 and 0.785). Its downstream
measurement is the recoverability of uncertainty, not a full reader's use of the carrier to generate answers or
choose a recovery action, which it names as future work. We study a complementary setting: probability-weighted
embedding handoffs between frozen specialists, measured by the reader's composition accuracy, confabulation and
abstention. Our results do not show that a scalar is sufficient in general: the tail diagnostic and the n-best test
(Section 4) keep the top token's identity as well as its mass, and are limited to one tier 4 setting and one
calibration outcome.

**Two-hop composition.** Balesni et al. (2024; titled "The Two-Hop Curse" in v1) find that a model trained on two
synthetic facts separately rarely composes them in one step; our one-step generalist reproduces this. Allen-Zhu and
Li (2023) report the related failure to manipulate stored facts without chain of thought.

**Gated injection.** The zero-initialised tanh gate is Flamingo's (Alayrac et al., NeurIPS 2022).

## 1. A capacity-controlled reproduction of Cache-to-Cache

The project began by reproducing one published latent-channel result before building its own. The full account is a
separate note (Keener 2026, "Most of Cache-to-Cache's gain is fine-tuning"); this section gives the result the rest
of the paper depends on.

**Reproduction (G0).** With the released fuser for Qwen3-0.6B (receiver) and Qwen2.5-0.5B-Instruct (sharer) we
measure 42.86 / 52.60 / 54.52 / 41.45 on MMLU-Redux / OpenBookQA / ARC-Challenge / C-Eval, within 0.32 points of the
paper's Table 4 on all four. The gain over our own receiver is +7.83 / +13.20 / +14.61 / +11.31.

**Decomposition.** Feeding the released fuser the cache of a different item at test time (arm E) removes item-level
sharer content. The matched-minus-mismatched difference is -0.07 on MMLU-Redux and +0.87 on ARC, and +0.18 points
(paired SE 0.12) pooled over 19,624 items: 0-6% of the gain. On free-form questions, where the answer is not one of
four letters, the difference is +0.02 (SE 0.06) over 21,554 items and +0.24 (0.22) on single-token answers. The
free-form split was pre-registered with a null prediction (commit `f1aabab`).

**Controls at a 10% training budget.** Our retrained projector (arm C, 478M parameters, 44% of 2N, three seeds) gains
+3.74 / +8.35 over the receiver on the two decision benchmarks, MMLU-Redux and ARC. Each control was pre-registered to
"match" if its seed mean lands within 2 points of C on both. All do:

- self-fusion, where the sharer is a second copy of the receiver: +1.10 / +0.90 against C;
- a projector trained on mismatched sharer caches: +0.68 / +0.26;
- a rank-768 LoRA on the receiver alone, same data and updates: -1.32 / +0.96;
- a rank-32 LoRA on the receiver alone, 20.19M parameters, 1.9% of 2N: +1.07 / +1.33.

Each arm has three seeds.

So 65-129% of C's gain is recovered without the sharer's content or without the sharer. At the paper's full data the
rank-32 LoRA (one seed) scores 42.51 / 47.40 / 51.91 against the released fuser's 42.86 / 52.60 / 54.52: it passes the
pre-registered 2-point test on MMLU-Redux (-0.35) and misses it on ARC by 0.61, a gap one run cannot resolve.

**Resolution and seeds.** Single-run binomial SEs are 0.64-0.66 points on MMLU-Redux, 1.44-1.47 on ARC and 2.19-2.24
on OpenBookQA, so MMLU-Redux resolves the 2-point margin and ARC does so only weakly. Every arm at the 10% budget has three
seeds. The full-data LoRA has one, below our minimum of three. Seed spread is large on the small sets: C's own seeds
span 3.9 points on ARC and 6.2 on OpenBookQA, and the rank-768 LoRA's span 3.8 on MMLU-Redux.

**Non-inferiority test.** We test each control against C for non-inferiority at the pre-registered 2-point margin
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

**Reading.** At this scale and budget the C2C gain can be reproduced without the sharer: a rank-32 LoRA on the receiver
alone is non-inferior to the projector at our pre-registered 2-point margin on MMLU-Redux, across seeds. On ARC the
controls are consistent with matching, but that is not established across seeds, and we do not claim the recipes are
equivalent. The parameter-matched rank-768 LoRA is the exception on MMLU-Redux: it is unstable across seeds and
recovers 65% of C's gain there on average. A matched sharer may add on
the order of 1 point on ARC (+0.87, paired SE 0.44). The eval-time shuffle detects no item-level sharer transfer (+0.18
points, paired SE 0.12), which does not exclude a small one; the
self-fusion and train-time shuffle rows widen that, but only for these two small models at this budget. An independent
audit of the released 7B / 8B projector (Cheng, Das and Ramnath, arXiv 2608.04893) reached the same eval-time null. To
our knowledge the train-time shuffle, the LoRA baselines on the receiver and the self-two-stage text channel have not
been published for C2C or its follow-ups (last checked 2026-11-04).

**Why it matters here.** A latent channel that looks like communication can be capacity. Every bridge result below
therefore carries a shuffled-writer control and a parameter-matched LoRA on the reader, and Sections 2 and 3 ask what
a frozen writer's states contain before asking a bridge to move it.

**Table 1.** Where C2C's gain over the receiver comes from (MMLU-Redux / ARC-C). Rows (a)-(b) and (i): released fuser at
full data; (c)-(g): the 10% recipe, reference gain = own fuser C.

| component | how it is isolated | MMLU-Redux | ARC-C | share of the reference gain (MMLU / ARC) |
|---|---|---|---|---|
| (a) C2C gain over the receiver, released fuser, our harness | A − receiver | +7.83 | +14.61 | 100% (reference for (b)) |
| (b) item-level sharer content at test time | A − E (one greedy run each) | −0.07 | +0.87 | −1% / 6% |
| (b′) same, pooled over 19,624 items of all four sets, paired SE | A − E, E split | +0.18 (0.12) pooled | | 2% of +10.55 (derived) |
| (c) C2C gain at 10% data, own fuser C (3 seeds) | C − receiver | +3.74 | +8.35 | 100% (reference for (d)-(g)) |
| (d) second model replaced by a copy of the receiver | S − receiver (3 seeds) | +4.84 | +9.25 | 129% / 111% (derived) |
| (e) item-matched sharer caches removed from training | N − receiver (3 seeds) | +4.42 | +8.61 | 118% / 103% (derived) |
| (f) sharer and projector removed, parameter-matched LoRA r768 on the receiver | L768 − receiver (3 seeds) | +2.42 | +9.31 | 65% / 111% (derived) |
| (g) sharer and projector removed, LoRA r32 (4% of the projector) | L32 − receiver (3 seeds) | +4.81 | +9.69 | 129% / 116% (derived) |
| (h) sharer removed from the text channel | T − A two-stage (receiver writes its own text) | +0.92 | +0.09 | — |
| (i) sharer and projector removed at full data, LoRA r32 (1 seed) | L32-full − receiver vs (a) | +7.48 | +12.00 | 96% / 82% (derived) |

Source: `writeup/01-c2c-note.md` Section 4.1 (each cell cites `experiments/c2c/results.jsonl`).

## 2. One decision per pass, and writer steps as the fix

**Task.** Tier 1 follows CALM's key arithmetic. Specialist A memorises 2,000 key-value pairs. Specialist B evaluates
arithmetic over literals. A joint question puts keys where B expects numbers. The decisive split holds out 20% of the
keys from every joint row, so only A knows their values and a model that memorises the joint table scores at the
floor.

**The bound.** With two-digit values (data v4), which A emits as two digit tokens, tens then units, so that one writer
step is one digit, ridge probes on A's states from its pass over the prompt read the
tens digit, which is A's next token, at 0.90 at block 27. They read the units digit at 0.11-0.14 in every layer and
at every position; chance is 0.10. The second digit is not linearly recoverable from the prompt pass. A ridge probe
cannot rule out a nonlinear encoding, but a trained bridge finds nothing either: the single-pass bridge scores 0.003 on
held-out keys, on a reader, bus and loss that reach 0.731 [0.6975, 0.784] when values are one digit.

**The fix.** Let the frozen writer take one greedy token step after the key and read its states at that step as
well. The step tokens never reach the reader. The units digit becomes readable at 0.917, which passed the
pre-registered go threshold of 0.5. The trained step bridge scores 0.526 [0.49, 0.564] over five seeds on held-out
keys. Its shuffled-writer control scores 0.007, and a LoRA on B at the earlier codebook bus's parameter count scores
0.0075, so the content comes from A's step states. A continuous variant, which feeds A's last-layer state back
through a trained adapter in place of a token, scores 0.4994 [0.449, 0.527] at 1.47 times the GPU-hours. The text
channel on the same rows scores 0.958, and it stays the bar.

One pre-registered prediction failed here: teacher forcing was predicted to give 0.60-0.66 per seed and gave
0.49-0.564. The step arms ran on an uncached path and cost 0.82 GPU-h per seed; on the cached path used from tier 2
onward the figure is at least 0.36, a bound and not a re-timed number. The two paths agree to within 0.0011 accuracy
on every checked arm.

**It generalises to names.** At tier 2 the handed-off value is an entity name of one to four tokens, so the writer
takes four steps. A's per-step token accuracy on held-out people is 0.983 / 0.976 / 0.974 / 0.983, and it recalls the
whole name at 0.973. The channel built on those steps composes at 0.944 [0.931, 0.957] on a fresh split (Section 3).

**One pass for a whole name: no practically sufficient readout was found (E2; closed 2026-12-03).** *Registered:*
whole-name identity reads at 0.045 / 0.052 / 0.049 (fit seeds 0 / 1 / 2) from A2's final-layer state at the last
prompt position, against a pre-registered bar of 0.90. The precondition failed, so the test of one writer pass in
place of the four name steps was not opened and no handoff number exists. *Descriptive:* from the same state A2's own
output head reads the name's first token at 0.981. *Registered failure:* a follow-up protocol for readouts anchored on
that head required each readout's implied first token to be right on at least 0.95 of the validation rows on every
seed. No candidate passed (the head itself reads 0.9495 on seed 1's validation rows), and the registered verdict, "not
recoverable by a control-passing readout at this sample size", stands. *Post hoc:* the gate was then amended
(2026-12-03) to the native head's accuracy on the same validation rows minus 0.01, per seed; the amendment was made
after validation identity results had been observed and before any held-out result of the follow-up had been computed
or inspected. *Descriptive, under the amended gate:* the best control-passing readout identifies the entity on 0.430 /
0.416 / 0.429 of held-out rows. The prompt's relation predicts part of that. Over a baseline that knows the first
token and the relation, the readout gains +0.070 / +0.053 / +0.048 inside the first-token group: every 95% interval
excludes zero, and none clears the registered +0.05. Over a control whose states are shuffled inside (first token,
relation) groups, only seed 0's interval excludes zero. The registered reading is "inconclusive", which closed the
experiment. *Limitations:* the readouts have about 7.8 training rows per class over about 1,400 classes, and the probe
protocol fails its own positive control (a linear first-token readout trained on the native logits reads 0.600 where
the head reads 0.98), so they are limited by sample size and by protocol. No practically sufficient single-pass
readout of the whole name was found under the tested probes. This is not a claim that complete entity information is
absent from the initial state. The intervals, the probe limits, the relation confound, the per-step trajectory
(descriptive) and the mid-layer reads (exploratory) are in Appendix A.9. This qualifies "one decision per pass": what
one pass has been shown to expose at a usable accuracy is the name's next token. The bound above and the step-based
channel do not change.

**A training-free cache handoff does not transfer.** Passing A's KV cache to B, the LatentMAS mechanism, scores
0.005 across our two fine-tunes: the floor, as pre-registered. That mechanism assumes one set of weights reading its
own cache. A later test of cache reuse as a way to skip re-reading shared context, not as a way to pass knowledge,
was void on accuracy at its precondition, because the tier 4 specialists collapse when neutral text precedes the
question (Limitations; Appendix A.9). The follow-up investigation of that result (contextual interference and
representation repair) is treated separately and is not part of this paper or its repository.

**Link to Section 1.** C2C fuses one prefill pass, so this bound applies to it. The bound does not explain the C2C
null, however. One pass still carries the next-token decision, and on multiple choice that token is the whole answer.
The free-form split detects no use of even that channel by the fuser.

To our knowledge this is the first controlled measurement that a frozen writer's prompt-pass states linearly expose only
its next-token decision in this setting, and that writer steps recover later decisions one per step.

![Figure 1](figures/fig1_single_pass_probe.png)

**Figure 1.** Ridge probes on writer A's states for held-out keys (data v4, two-digit values). Left: A's pass over
the prompt carries the tens digit, its next token, and the units digit at chance (0.10). Right: after one writer step
the units digit is readable. Data: `figures/fig1_single_pass_probe.md`.

## 3. The channel is the reader's vocabulary

**Task.** Tier 2 has two corpora of fictional facts. Corpus A holds 6,000 facts about 2,000 people, and every object
is an entity of corpus B. Corpus B holds 5,400 facts about 2,000 entities. A joint question nests A's hop inside B's
question: "Who founded Varo Keltin's employer?". Only A knows the employer and only B knows its founder. Alone, B
scores 0.002.

**The trained mid-layer bridge missed.** The tier 1 step bridge, generalised to four name steps with a learned head
and a codebook of B's mid-layer states, reached 0.112 [0.109, 0.117] over five seeds on held-out people. Its
shuffled control sat at 0.002-0.006, so it communicates. We had pre-registered that it would land within 0.1 of a
training-free pipeline at 0.27; all five seeds missed. Two diagnostics located the loss.

**The patch ladder.** We wrote B's own states, taken from the same question with the entity named literally, into
the span at a chosen depth (n = 1,000). B's exact states at block 3 give 0.999. Class means of those states over the
training set, which is what a codebook can deliver, give 0.33. At the input embeddings a class mean is the token
embedding, and it gives 0.766 when it overwrites the phrase and 0.890 when the tokens before the name are dropped
from B's attention. Depth is not the loss; averaging is. A codebook is exact only where the reader's states are a
lookup table, and that is the embedding layer.

**The learned head overfit.** The bridge's head named the entity correctly for 0.86 of training people and 0.14 of
held-out people. A's own untrained output head is right on 0.973 of held-out people.

**The fix arm trains nothing.** Take A's output distribution at each step and write it into B's input embeddings,
as the top token's embedding (C3-argmax) or as a probability-weighted mixture of B's token embeddings at temperature
T (C3-soft). The phrase tokens before the name are removed by an attention bias, the hide gate. This arm was
pre-registered and then confirmed on a fresh split with new people and new specialists (A2, B2):

- C3-argmax scores 0.953 [0.941, 0.965]. A's step tokens pasted as text score 0.953; the two differ by 0.0005.
  Argmax is text.
- C3-soft at T = 0.5 scores 0.944 [0.931, 0.957], a cost of -0.009 [-0.014, -0.005] against argmax.
- The shuffled-writer control scores 0.003.
- Hiding the pre-name tokens matters: 0.939 against 0.832 on validation people.

All four pre-registered predictions for this arm held.

**Tier 1 says the same from the write side.** Writing the true digit through the mid-layer codebook scores 0.773;
the same digit as text scores 0.956. A wider bridge with a learned correction (6.33M parameters, 0.53% of 2N) scores
0.347 [0.2995, 0.3745] against the narrow arm's 0.731. This was the plan's width hypothesis, and it held at tier 1 in
the narrow arm's favour. At tier 2 it was superseded: once the channel is the vocabulary, width is not a meaningful
axis.

Between same-vocabulary models, the effective channel is the reader's input-embedding space, not its middle layers.
A learned map has a job where vocabularies differ; we did not run that case.

**Novelty, scoped.** The soft-token handoff is CIPHER's method (Pham et al., ICLR 2024). To our knowledge only the
ladder-based decomposition is new: exact states against class means against depth, which separates averaging loss
from depth loss.

**Table 2.** Tier 2 patch ladder: B's 2-hop accuracy when a name is written into its prompt as hidden states at layer L
(joint_ood_key, n = 1000; codebook fit on 12792 rows). Baselines on the same rows: no write 0.002, literal name as text
1.000.

| layer | exact/pad | exact/names | exact/drop | mean/pad | mean/names | mean/drop | mix/pad |
|---|---|---|---|---|---|---|---|
| 0 (emb) | 0.913 | 0.084 | 1.000 | 0.766 | 0.074 | 0.890 | 0.809 |
| 1 (block 0) | 0.978 | 0.116 | 1.000 | 0.506 | 0.036 | 0.604 | 0.542 |
| 2 (block 1) | 0.987 | 0.182 | 1.000 | 0.296 | 0.042 | 0.413 | 0.392 |
| 3 (block 2) | 1.000 | 0.241 | 1.000 | 0.293 | 0.052 | 0.371 | 0.378 |
| 4 (block 3) | 0.999 | 0.246 | 1.000 | 0.328 | 0.064 | 0.390 | 0.374 |
| 8 (block 7) | 0.997 | 0.369 | 0.994 | 0.238 | 0.087 | 0.316 | 0.317 |

exact = B's own states from the literal run; mean = class-mean codebook (the bridge's ceiling); pad / names / drop =
leading span tokens padded, kept, or masked.
Source: `freeze/tier2/diag/ladder_ood.json` key `rows`.

## 4. Confidence-gated text is the bar for a soft channel

If argmax is text, a soft token can add one thing over text: the writer's distribution. This section asks whether a
frozen reader uses it, and against which baseline that should be judged.

**Metrics.** The margin is the gap between the reader's top two logits on its first answer token. The confabulation
rate is the share of items answered wrongly with a margin at or above the reader's median margin on its own correct
answers. AURC is the area under the risk-coverage curve when the system abstains in order of a confidence score;
lower is better. The tier 2 confirmation set has 2,000 chains, half through people nobody was trained on, whose
correct answer is "unknown".

**Soft against argmax (pre-registered, holds).** On that set the soft handoff confabulates at 0.193 [0.172, 0.215]
against argmax's 0.497 [0.460, 0.534]. B2's margin separates right from wrong answers with AUC 0.80 under soft and
0.52 under argmax. Argmax hands the reader a confident name whether or not the writer knew the person.

**The baseline that matters.** Plain text is the wrong comparison, because text can be gated too. C6-tau is the text
channel that abstains when the writer's own log-probability of the name it hands off is low. It needs no fitting.
On the same set:

- C6-tau has AURC 0.178 [0.152, 0.209].
- Soft, gated by the reader's margin, has 0.303 [0.267, 0.341]: worse by +0.125 [+0.105, +0.146]. The gap is
  [+0.108, +0.150] with a second writer seed and [+0.200, +0.251] with the better-trained reader B3r.
- Soft gated by the writer's confidence equals C6-tau within 0.004. Once the writer's confidence is used, the mixture
  adds nothing.
- Gating on the weaker of the two signals does not help: worse than C6-tau by [+0.084, +0.106].

**The temperature was the confound.** T = 0.5 had been chosen on validation accuracy, as pre-registered. An
exploratory sweep, labelled post hoc, shows that temperature trades accuracy for calibration: from T = 0.1 to 1.5 the
confabulation rate falls from 0.43 to 0.01 and joint accuracy from 0.953 to 0.861. Choosing T on accuracy picked
close to the worst calibration on the curve. Re-scored with T chosen for calibration by two-fold cross-fitting over
people (both folds chose 1.5), soft gated by the reader's margin has AURC 0.162 [0.140, 0.186] against C6-tau's
0.178, a paired difference of [-0.033, +0.001]. At tier 2 the two tie.

**Across N (tier 4).** Tier 4 has eight domains with one schema and 700 entities each; a question chains two or three
hops across domains, and a trained router picks the specialist for each hop. T is chosen per N on a validation set
by AURC, never on accuracy. The confabulation set has 3,000 chains, half with an unknown entity at some hop. The
primary specialist set was retrained with three times the "unknown" rows, a PI-approved addition after the
pre-registration; the original set, which is the pre-registered one, is shown in full beside it. AURC under oracle
routing with person-clustered bootstrap 95% intervals, soft gated by the final reader's margin against C6-tau:

| specialist set | N | soft handoff | C6-tau | paired difference |
|---|---|---|---|---|
| original (pre-registered) | 2 | 0.039 [0.032, 0.047] | 0.151 [0.128, 0.176] | [-0.133, -0.092] |
| original (pre-registered) | 4 | 0.060 [0.050, 0.071] | 0.195 [0.172, 0.220] | [-0.158, -0.114] |
| original (pre-registered) | 8 | 0.070 [0.059, 0.080] | 0.197 [0.177, 0.219] | [-0.146, -0.110] |
| retrained (post-registration, primary) | 2 | 0.028 [0.019, 0.038] | 0.091 [0.075, 0.109] | [-0.080, -0.048] |
| retrained (post-registration, primary) | 4 | 0.032 [0.022, 0.044] | 0.086 [0.071, 0.101] | [-0.069, -0.037] |
| retrained (post-registration, primary) | 8 | 0.043 [0.034, 0.053] | 0.100 [0.087, 0.112] | [-0.071, -0.043] |


The soft handoff is the best-calibrated arm at every N. Its edge over confidence-gated text is a flat 0.05-0.06 AURC
on the retrained set and 0.11-0.14 on the original set. Three statements bound the claim.

- **It does not grow with N.** We pre-registered that confidence-gated text would be at least as well calibrated as
  soft at every N, and that the composed system's edge over a generalist would grow with N. The first fails at every
  N in the opposite direction. The second fails: the gap to the generalist does not grow with N on either
  specialist set. The soft arm's edge over text is flat as well; both arms' AURC worsens with N at about the same
  rate.
- **It costs accuracy at N = 8.** On known 2-hop and 3-hop chains the soft arm at T = 2 scores 0.932 / 0.889 against
  text's 0.965 / 0.946. At N = 2 and 4 the cost is under 0.01 on 2-hop chains. An eval-only extension to T = 3 and 4
  shows T = 2 is the optimum and not the grid's edge.
- **The edge is the channel's, not the specialists'.** The generalist's own confidence, over three seeds of the
  constant-epoch series (Section 5), ties C6-tau on the original set: 0.196 [0.116, 0.340] at N = 4 and 0.201
  [0.155, 0.268] at N = 8 against 0.195 and 0.197. Against specialists that can say "unknown", C6-tau is ahead at
  every N on the one generalist seed scored. Every generalist seed loses to the soft arm at every N. So what a frozen
  specialist offers is not better confidence than a generalist. It is a handoff that carries doubt as a flat mixture
  the next reader was trained to read.

**Where the gap is.** On known chains inside the confabulation set the two arms' accuracies are close. On the
known-only test chains the soft arm is worse calibrated at N = 4 and 8 (AURC against C6-tau [+0.009, +0.065] and
[+0.031, +0.073] on 2-hop chains) and less accurate at N = 8 (0.932 against 0.965). The gap in soft's favour is on chains with an unknown entity: on the original
set, at an unknown first hop, the final reader answers "unknown" for 0.786 of rows under the soft handoff and 0.416
under text. A post hoc arm that lets the writer emit "unknown" closes about a quarter of the original-set gap.

**The 2x2.** Channel (text, soft) crossed with gating signal (writer confidence, reader margin) separates the two
effects. On the retrained set the reader's margin beats the writer's confidence in both channels, and soft beats
text under either gate; the pre-registered cell, text gated by the writer's confidence, is the worst of the four at
every N. A combined gate brings text to 0.041-0.050, most of the way to soft's 0.028-0.043. The tiers differ in one
cell: at tier 2 the reader's margin carried nothing in the text channel (AURC 0.505, chance), a property of a reader
that answered "unknown" on only 0.19 of unknown people.

**What the reader takes from the distribution (eval-only diagnostic).** A soft handoff carries two things beyond the
top token: how much mass the top token has, and which tokens hold the rest. We separate them at tier 4 without
retraining, at the selected T per N, by rewriting the writer's distribution before it is mixed into embeddings. One
variant permutes the tail over random tokens (the top token, its mass and the entropy are kept; the identity of the
alternatives is destroyed). The other spreads the tail evenly (only the top token and its mass are kept). On the
confabulation set the soft handoff's AURC under the reader's margin is 0.028 / 0.032 / 0.043 at N = 2 / 4 / 8
unmodified, 0.027 / 0.029 / 0.050 permuted and 0.025 / 0.033 / 0.048 flattened; no paired difference from the
unmodified mixture is resolved (95% intervals from [-0.012, 0.003] to [-0.001, 0.015]), and all three variants keep
the edge over C6-tau (0.091 / 0.086 / 0.100; every paired interval is below zero). In this setting the calibration gain does not
depend on which alternatives the writer considered. Beyond the top token itself it needs only that token's mass, a scalar that the mixture
delivers as a diluted embedding. The identity of the tail matters a little at N = 8 only: accuracy on the
confabulation set falls from 0.886 to 0.859 (permuted) and 0.854 (flattened), and on known two-hop chains the
permuted variant's AURC is worse by [0.001, 0.035]. Scope: the diagnostic was added after the tier 4
pre-registration, with no registered prediction, and is exploratory. It is evaluation only, on one specialist set
(retrained, seed 0) with oracle routing; it was not repeated with the trained routers, on other seeds or at tier 2.

**Whole candidates in place of the blend (pre-registered, training-free).** The diagnostic leaves one way out: the
per-position mixture blends pieces of different names, so the reader may ignore the tail because the tail is not a
usable alternative. We tested that at tier 4 by sending the writer's top k complete names with their probabilities
(beam search over the name's tokens; k = 3 primary, k = 2 gives the same verdicts), in three forms: one reader pass
per candidate with the answer decoded from the weighted mixture of the passes (marginal), one span whose embeddings
are the weighted sum of the candidates' embeddings (embed), and the candidates and weights written as text. The
precondition held: on validation rows where the top candidate is wrong, the true bridge is candidate 2 or 3 on
45 of 105 (0.43). Under oracle routing the marginal arm's AURC on the confabulation set is 0.038 / 0.035 / 0.040 at
N = 2 / 4 / 8, against 0.063 / 0.057 / 0.065 for the argmax handoff, 0.091 / 0.086 / 0.100 for C6-tau and
0.028 / 0.032 / 0.043 for the soft mixture. It beats argmax (-0.025 [-0.034, -0.016] at N = 8) and C6-tau at
every N, but not the soft mixture (-0.004 [-0.014, 0.006] at N = 8; the pre-registered calibration hypothesis
fails), and it trails it on accuracy (0.838 against 0.886 at N = 8; argmax 0.802). The control decides the reading:
with candidates 2..k taken from another row and the weights kept, the marginal arm's AURC is unchanged (real minus
shuffled -0.001 [-0.005, 0.002] at N = 8; no N resolved), so the hypothesis that the gain comes from the
alternatives fails. The gain over argmax comes from the weights, that is, from how sure the writer is of its first
candidate. Identity matters only on the rows the precondition counts: where the top candidate is wrong and the true
bridge is among the k, the marginal arm answers 71 of 157 correctly (0.45 [0.37, 0.56]; the accuracy hypothesis
holds), but those are under 3% of rows. The one-pass embed arm is within 0.01 AURC of the marginal arm at every N
(holds; we had predicted it would not). Candidates written as text are far worse than every other arm (AURC
0.26-0.31, accuracy 0.56-0.59). One of four predictions was right. With the trained routers (descriptive; three
router seeds at N = 8) the marginal arm is 0.053 AURC behind the soft mixture at N = 8 [range 0.044, 0.062] and
level with C6-tau. So intact alternatives do not give the reader more than the top candidate and its weight: the
finding of the diagnostic carries over. Scope: evaluation only, one specialist set, shuffled controls under oracle routing only;
tier 2 was not run.

**The methods rule that survives.** Report every soft or latent channel against confidence-gated text, not plain
text. Choose T on a calibration criterion. Show the full 2x2.

To our knowledge this is the first measurement of a frozen reader's calibration and confident confabulation under a
soft-token handoff between two LLMs. The closest prior work is Confidence Laundering (arXiv 2606.20662), which argues
the same thesis and compares answer-only, scalar, textual and latent uncertainty handoffs; its consumer is a probe
that predicts uncertainty labels, not a generating reader (Related work).
Propagating uncertainty between models is not new: CIPHER motivates its
method that way and DebUnc does it in debate.

**At 7B on real data the channel's edge is not seen; the reader's gate is (pre-registered).** We ran the same handoff
between off-the-shelf models with nothing trained: Qwen2.5-7B-Instruct writes the bridge entity of a MuSiQue 2-hop
question from its passages, and Qwen3-8B answers from its own passages plus the handoff. Half the rows withhold the
writer's supporting passage; such a row is correct if the answer is "unknown" or matches gold. The decision rule, the preconditions, the
scoring and the text bar were fixed before any run; T and K for the soft handoff were chosen on 1,000 calibration
rows (T = 8, top 8 tokens) and scored on 3,000 test rows under three data seeds (the seed moves which half is
withheld, the distractor passages and the passage order).

| AURC, range over three data seeds | gated on writer confidence | gated on reader margin |
|---|---|---|
| text | 0.353-0.381 | 0.248-0.260 |
| soft | 0.349-0.379 | 0.238-0.259 |
| text, writer may say "unknown" (the text bar) | 0.241-0.269 | |

Soft gated on the reader's margin minus the text bar is -0.016 / -0.010 / +0.005, and every interval includes zero:
under our rule the channel claim is *unchanged*, not strengthened. The two channels are level under either gate. The
gating-signal claim is *strengthened*: the reader's margin beats the writer's confidence by 0.10-0.12 AURC in both
channels on every seed, intervals clear of zero. Soft costs about 1 point of accuracy on answerable rows. A
same-model replication (Qwen2.5-7B in both roles) was void at its precondition: that reader answered 0.524 of
answerable rows given the correct bridge, below the pre-registered 0.60, so its test was not opened. So the
0.05-0.06 AURC edge of the soft handoff at tier 4 is a result for small fine-tuned specialists on synthetic data. What
carries to 7B is the 2x2's other axis: gate on the reader.

An exploratory follow-up, with its readings fixed in advance, varied the reader's size with the same writer (Qwen3 0.6B, 1.7B and 4B readers, and a
0.6B reader with a 0.5B writer) to ask whether the reader's size explains the difference from tier 2. Every rung failed the main
check's accuracy precondition (0.18 / 0.41 / 0.59 / 0.18 against 0.60), so under the main check's rule each rung is
void; the ladder is read under its own, looser rule, and is a feasibility result: it does not show that reader size
fails to explain the difference. Neither explanation fixed in advance met its criterion. The reader's margin is the better gate at every rung and seed (by
0.09-0.26 AURC), so the tier 2 pattern does not return with a small reader. Soft and text are level at 4B, and at
1.7B on one seed of three (soft worse by 0.02 on the other two). The two 0.6B readers answer only 0.18 of answerable
rows given the correct bridge, below the 0.30 set in advance for reading a rung, so their soft edge (0.05-0.08) is
not interpreted.

**Table 3.** Tier 2 2x2, channel x gating signal: AURC (lower is better) with person-clustered bootstrap 95% CI.
text/writer is C6-tau. T* is chosen on a calibration criterion without the scored rows (2-fold cross-fit by person on
confab_fresh); T = 0.5 is the pre-registered value.

*confab_fresh* (n = 2000; T* = 1.5, 1.5)

| T | text/writer | text/reader | soft/writer | soft/reader | soft/reader - text/writer |
|---|---|---|---|---|---|
| T* | 0.178 [0.152, 0.209] | 0.505 [0.462, 0.547] | 0.176 [0.153, 0.201] | 0.162 [0.140, 0.186] | [-0.033, 0.001] |
| 0.5 | 0.178 [0.152, 0.209] | 0.505 [0.462, 0.547] | 0.174 [0.148, 0.205] | 0.303 [0.267, 0.341] | [0.105, 0.146] |

*joint_fresh_key* (n = 1804; T* = 1.5)

| T | text/writer | text/reader | soft/writer | soft/reader | soft/reader - text/writer |
|---|---|---|---|---|---|
| T* | 0.005 [0.003, 0.008] | 0.043 [0.030, 0.056] | 0.016 [0.012, 0.020] | 0.032 [0.021, 0.043] | [0.017, 0.037] |
| 0.5 | 0.005 [0.003, 0.008] | 0.043 [0.030, 0.056] | 0.005 [0.003, 0.008] | 0.019 [0.011, 0.030] | [0.007, 0.024] |

Source: `freeze/tier2/rescore_2x2.json` keys `<file>.arms.<T>.curves` and `.aurc_ci`.

![Figure 2](figures/fig2_tier4_aurc.png)

**Figure 2.** Tier 4 AURC on the confabulation set across N, oracle routing, both specialist sets, with
person-clustered bootstrap 95% CIs. The soft handoff's edge over C6-tau is flat in N. Data:
`figures/fig2_tier4_aurc.md`.

## 5. Composition against the generalist, and the cost case

### 5.1 Accuracy: no advantage, and parity under the recall constraint

**Tier 1.** At the bridge's own training budget (0.43 GPU-h) the bridge scores 0.731 [0.6975, 0.784] on held-out
keys against the generalist's 0.082 [0.0775, 0.0865]. A LoRA on the reader scores 0.070 [0.067, 0.0725] at ten
times the bridge's parameters and 0.067 [0.0625, 0.070] at matched parameters. That is the pre-registered criterion,
and gate G1 passed on it. At matched total compute (1.60 GPU-h, charging both
specialists) the generalist scores 0.752 [0.665, 0.7965]. It was still improving at the cut. Matched, not beaten. The
text channel, with nothing trained, scores 0.952 and beats both.

**Tier 2.** A generalist trained to answer in one step learns both halves (0.991 on A's facts, 0.862 on B's) and
composes 0.004 at the full budget of 1.86 GPU-h. This is what Balesni et al. (2024) first called the two-hop curse,
related to the no-CoT
knowledge-manipulation failures of Allen-Zhu and Li (2023), and not a finding of ours. Trained to write the intermediate
entity before the answer (C1-CoT), the same model scores
0.926 [0.905, 0.938] over three seeds against the training-free soft handoff's 0.944 [0.931, 0.957]. Making the
intermediate explicit is what matters. The composed pair gets it without training a generalist.

**Tier 4.** Under oracle routing the text handoff holds 0.965-0.979 on 2-hop chains at every N across both
specialist sets. Under trained routers it holds 0.947-0.978, and 0.947-0.964 at N = 8 over three router seeds.
Landmarks hold at every N: the specialists with no channel score at most 0.003, the shuffled writer at most 0.010,
and true intermediates as text 0.983-0.993. The 4B generalist's selected checkpoint scores 0.989 on the same 2-hop
test, the best of any generalist, with held-out recall of one-hop facts at 0.553-0.584.

Composition shows no accuracy advantage. The 4B is ahead on chains but does not hold the one-hop facts to the recall bar
(Section 5.2). Under the constraint that a generalist holds specialist-level one-hop recall, the comparison is with one
seed. On the same
2-hop test at N = 8 the constant-epoch 1.7B scores 0.962 / 0.766 / 0.954 (seeds 42 / 43 / 44) and the matched-budget
1.7B 0.890-0.898 over three seeds. The one generalist run that passed the recall bar (constant epoch, seed 44)
scores 0.954, inside the composed system's 0.947-0.964 under trained routers at N = 8 (Figure 3). That 0.954 is the
run's final checkpoint, at 2.82 GPU-h. The run first crossed the recall bar at about step 7,000 (1.72 GPU-h), where its
validation chain accuracy was 0.839 against 0.926 at the end. That checkpoint was not kept, so we reran the seed to
step 7,000 on the unchanged schedule (losses and the step-1,000 evaluation identical to the original run; it passes
the recall bar; 1.73 GPU-h measured). At that step the generalist scores 0.888 on the 2-hop test and 0.704 on the
3-hop test, below the composed system's 0.947-0.964. So parity with the composed system is bought by the last 4,500
steps, not by the cost to the bar.

### 5.2 Capacity: the finding is seed variance

**The recall bar.** A generalist counts as holding the facts if, in every domain, its one-hop accuracy under a
held-out phrasing and in an inline context is within 0.02 of the specialist's.

**At matched compute no generalist reaches it.** The matched budget S(N) is the specialists plus the router: 0.55 /
1.08 / 2.11 GPU-h at N = 2 / 4 / 8. All five 1.7B runs at those budgets fail the bar, and so does the 4B at its
S(8) checkpoint. The first selection rule was asymmetric: generalist checkpoints were chosen on chain accuracy while
specialists were stopped on recall. We reran all five with recall-first selection (8.1 GPU-h), under a reading rule
fixed before the rows landed. None passes. Held-out recall rises by 0.00 to 0.17, and N = 4 becomes a narrow miss of
0.01-0.03 per domain. Both rules are reported.

**The matched budget starves the generalist.** The specialists stop early at 0.12-0.26 GPU-h each, so S(2) is 0.555
GPU-h, where tier 2's generalist had 1.86. "Fails at every N" is a statement about the budget rule. We therefore
added a constant-epoch series as a stated compute overmatch: 5.9 epochs over the fact rows at every N, with the joint
chains capped.

**At constant epochs the result is variance.** Held-out recall is 0.71-0.88 over three seeds at N = 4 and 0.71-0.95
at N = 8. The ranges overlap, and the one seed that passes the bar is at N = 8. No drop of recall with N is
resolvable. What is robust is the spread: the same recipe, budget and epoch count lands anywhere between 0.71 and
0.95 on held-out phrasing depending on the seed. A single-seed generalist recall number is uninformative at any N,
and reports of what a generalist of a given size "holds" need seeds.

**The failure mode is phrasing overfit.** Recall on the held-out phrasing peaks and then falls while training-form
recall and chain accuracy keep rising. The 4B peaks at 0.75-0.83 after 1.5 epochs and settles at 0.54-0.60, with
inline recall at 0.99. The specialists' own held-out recall, 0.85-0.91, bounds every composed number.

### 5.3 Cost

**Break-even.** The modular route pays for the specialists once (S) and a small cost per change (b). The generalist
retrains at G per change. Modular costs S + K b and the generalist K G over K builds, so break-even is at
K = S / (G - b).

- Tier 4, N = 8: b = 0.49 and G = 1.72 GPU-h on the one seed that reached the bar. With the original specialists
  S = 2.11 and K = 1.7; with the retrained specialists, the primary set for calibration, S = 2.56 and K = 2.1 (Table 4).
  G here is the cost to the step where the run first crossed the recall bar, when its chain accuracy was still rising:
  0.888 on the 2-hop test at that step, against 0.954 at the end (Section 5.1). Charging the whole run, 2.82 GPU-h, which is what the 0.954 chain score cost, gives K = 0.9 and 1.1. On
  the two seeds that did not reach the bar (G above 2.94 and 2.85), K is below 0.9 (original set). "Cheaper to build"
  holds on two seeds of
  three. We do not claim it.
- Tiers 1 and 2: K = 1, but G was set to S + b by the matched-compute design, so this is an identity and not a
  measurement. Tier 4's 1.7 (2.1 on the retrained set) is the only measured K.

**Update.** Changing 10% of one domain's facts and retraining that specialist and the router costs b = 0.485 GPU-h,
against a generalist rebuild of at least 1.7 (2.8 to the composed system's accuracy, Section 5.1). The update takes: 2-hop chains through changed facts go from 0.006 to
0.982 under the text handoff and unchanged chains stay at 0.984-0.986; with the refitted router the figures are 0.956
and 0.962. Seven specialists are untouched. At tier 1 an update of A costs 0.56 GPU-h and of B 1.47, against 1.60;
at tier 2, 0.340 and 1.516 against 1.86. Cheaper on every update measured.

**Per query.** The composed system is not cheaper per query. At batch 128 on 2-hop chains the text handoff takes
0.011-0.015 s per query at N = 2 (oracle and trained router), 0.014-0.019 s at N = 4 and 0.025-0.029 s at N = 8,
against 0.012-0.014 s for the 1.7B generalist at every N (17 calibration runs). The two are level at N = 2 and the
composed system is about twice as slow at N = 8; our prediction of a 1.5-2.5 times slowdown holds there. The
composed figures are single wall-clock passes and may include loading specialists. Correction (2026-11-30): earlier
drafts gave the generalist 0.02-0.03 s and called the composed system faster; that generalist figure is not in the
committed timings.

**Caveats.** G assumes the generalist retrains from scratch; an incremental fine-tune on the changed facts was not
measured. Tier 1's generalist was compute-limited at the cut, so its G is a lower bound. Tier 1's b could be near
zero: a training-free ridge-and-codebook pipeline scores 0.745 against the trained bridge's 0.731. The break-even
numbers use no step-path arm, so the cached and uncached timings do not affect them. GPU-hours on one card do not
transfer across hardware. The result is an advantage for the tested update protocol, not a general economic claim for
modular systems.

### 5.4 Routing

Routing causes 0.12-0.35 of the text handoff's errors at N = 8, by router seed (mean about 0.24), and 0.06-0.26 of
the soft handoff's. At N = 2 and 4 the share is 0.02-0.05. The router's top-1 on known subjects at the first hop is
0.989-1.000. It adds no abstention: the "none" class is not learned (recall 0.116 at N = 2), so an unknown subject is
routed to some domain and abstention falls to the specialist's confidence, as under the oracle.

![Figure 3](figures/fig3_tier4_accuracy.png)

**Figure 3.** Tier 4 2-hop test accuracy across N: the composed text handoff (oracle and trained routers, both
specialist sets) against every generalist checkpoint, one point per seed. Data: `figures/fig3_tier4_accuracy.md`.

**Table 4.** Break-even K = S / (G - b): builds after which the modular route is cheaper. S = specialists + router, G = generalist GPU-h to the recall bar, b = one specialist retrain + router refit. GPU-h on one RTX 6000. K (whole run) charges that generalist run in full, the cost of its reported chain accuracy.

| N | specialist set | S | G | b | K | K (whole run) |
|---|---|---|---|---|---|---|
| 2 | original | 0.555 | not reached (lower bound) | 0.485 | upper bound only | - |
| 2 | retrained | 0.608 | not reached (lower bound) | 0.485 | upper bound only | - |
| 4 | original | 1.080 | not reached (lower bound) | 0.485 | upper bound only | - |
| 4 | retrained | 1.247 | not reached (lower bound) | 0.485 | upper bound only | - |
| 8 | original | 2.107 | 1.716 to the bar; 2.819 whole run (constant epoch s44) | 0.485 | 1.71 | 0.90 |
| 8 | retrained | 2.562 | 1.716 to the bar; 2.819 whole run (constant epoch s44) | 0.485 | 2.08 | 1.10 |

Retrained specialists: 0.203, 0.347, 0.232, 0.263, 0.437, 0.144, 0.116, 0.117 GPU-h (sum 1.859); the router is shared by both sets. G at N = 8 is the one generalist run that reached the bar (`c1cot17e-n8-tier4-s44`, 2.819 GPU-h total, 11500 steps); the other seeds and N give G as a lower bound (`experiments/tier4/results.md` break-even table).
Sources: `freeze/tier4/s_of_n.json`, `freeze/tier4/b_of_n8.json`, `freeze/tier4/runs/spec-d{0..7}u-tier4-s0/summary.json`, `experiments/tier4/results.md` (G).

## 6. Negative results: the gates, inhibition, and tier 3

**The dead gate (tier 1b).** The first step bridge used a gate m = clamp(tanh(s), 0, 1), zero-initialised so that
step 0 reproduces the reader exactly. Early in training the digit head is random, so opening the gate hurts; s goes
negative, and below zero the clamp passes no gradient. One seed's gate fell to 0.03 by step 100 and stayed closed.
Zero initialisation opened four seeds of five. Teacher forcing the write for two epochs opened five of five, at a
lower median (0.5225 against 0.5915). Tier 2 replaced the clamp with a signed tanh.

**The saturated gate and H3 (tier 2).** The plan's inhibition hypothesis (H3) was that a learned write gate would
suppress the bridge where its content is irrelevant. We tested it on B's own questions asked past an irrelevant
A-hop phrase. Writing the irrelevant name does hurt: forced interference is -0.233 on type-matched distractors,
larger than the predicted range. The learned gate did not remove it: -0.230 [-0.232, -0.228] with the gate learned
against -0.233 [-0.233, -0.232] with it held open. A probe finds the signal the gate needed, but only partially and
only in the writer's state (AUC 0.69; 0.49 from the reader's side). The gate's pre-activation sat at 9.83 on joint
rows and 9.92 on distractor rows; the tanh slope there is about 1e-8, so no gradient was left to close it. A
half-open restart re-saturated (10.37 / 10.48). A balanced arm at one joint row per distractor row re-saturated too,
which rules out the 3:1 imbalance. H3 fails with the signal present.

**What this does and does not test.** H3 as run is one direction (A's write into B) and one mechanism (a gate
learned end to end from the writer's state, with no confidence input). The failure is that this gate did not learn to
close. It is not a test of inhibition in both directions, driven by each part's confidence. We ran that test
afterwards, with nothing trained.

**Dual-signal gating of a one-way handoff (pre-registered as "two-way inhibition"; training-free).** The message
still travels one way, A to B; what is two-way is the control: two confidence signals, one from each model, decide
how much of A's write B uses. This is not an exchange of messages. *Inhibition* here is a continuous scaling
toward zero of one part's contribution, set by a confidence signal, before the answer is computed. Per row the
reader B runs twice, once with A's soft handoff written and once with the span hidden, and a write weight w blends
the two passes' first-answer-token logits. A's direction sets w from A's top-token mass; B's direction sets it from
B's margin when answering alone; the dual-signal arm is their product. Each gate is a sigmoid on a clipped, standardised signal
with its start at the base rate (the gate rule below); the gates and T were chosen on a selection split and committed
before the test split was opened. J is the mean accuracy on fresh 2-hop chains and on type-matched distractors.

| arm | J | chains | distractors, matched | confabulation AURC |
|---|---|---|---|---|
| always write (C3-soft) | 0.783 | 0.944 | 0.621 | 0.303 |
| A's confidence scales its write | 0.827 | 0.941 | 0.712 | 0.226 |
| B's confidence suppresses the write | 0.969 | 0.944 | 0.993 | 0.305 |
| both signals | 0.968 | 0.941 | 0.996 | 0.227 |
| select the finished answer with the larger margin | 0.967 | 0.943 | 0.990 | 0.304 |
| oracle | 0.971 | 0.944 | 0.997 | 0.303 |
| both signals, confidences shuffled across rows (3 seeds) | 0.703-0.707 | 0.572-0.577 | 0.834-0.837 | 0.429-0.458 |

The reader's direction removes the interference: +0.372 [0.340, 0.403] on matched distractors at zero cost on chains.
It is the confidence that does it (both signals minus shuffled, +0.262 to +0.265 on three derangements). On the registered score J two signals do
not beat one (-0.0002 [-0.002, 0.002]), and the graded gate does not beat selecting between the two finished answers
(+0.002 [-0.001, 0.005]). Under the pre-registered readings this is *one direction suffices*, with the qualifier
*inhibition equals selection*. Outside the decision rule the two signals do different jobs: A's signal lowers the confabulation AURC, and B's
signal does not. Both signals against B's alone: -0.078 [-0.092, -0.065]; A's alone against always write: -0.077
[-0.091, -0.063]; both against A's alone: +0.001 [-0.001, 0.002] (paired on the same rows, person-clustered; these
comparisons were computed after the test and are post hoc; only both against always write, -0.077 [-0.090, -0.063],
was registered). So "one signal suffices" holds for interference, not for confabulation.

A second setting is a different experiment: two peers decode one answer from a weighted mixture of
their next-token distributions, each emitted token fed to both. This is an output-level ensemble (a per-token opinion
pool whose weights are fixed per row for the whole answer, not updated by the likelihood of the emitted prefix); neither
model receives the other's distribution in its input space. The registered hypothesis was *not supported*: mutual
inhibition of the weights equals each part attenuating itself (+0.000
[-0.003, 0.003] on tier 2; -0.002 and -0.001 on two tier 4 specialist pairs) and sits 0.10-0.41 below the oracle.
That is evidence against one weighting rule for peer decoding, not against reciprocal latent communication, which
it does not test (the round trip below does). So
H3's failure was the learned gate's, not the signal's: the reader's confidence is enough to decide when a write
should be used, in line with Section 4, but removing the interference needed neither a graded nor a mutual mechanism. One tier 2 specialist
pair; the three "seeds" are derangement seeds and bootstrap draws, since nothing trains.

**A sequential round trip (A to B to A; pre-registered with the pooled accuracies already known; training-free).** The three-hop chains of tier 4 at N = 2
alternate owners: A knows the first and third facts, B the second (372 chains), or the reverse (252). A writes a soft
handoff to B, B writes one back, A answers; each message enters its reader's input-embedding space. The pooled
soft and text accuracies on this split were known before the registration (they are the N = 2 three-hop numbers of
Section 5); the split by order, the one-way arms and the per-handoff controls were new. Oracle routing, since the
task fixes who speaks; primary set the retrained specialists (T = 1.5).

| arm (624 chains) | retrained (primary) | original (replication) |
|---|---|---|
| gold names both ways (oracle) | 0.992 | 0.973 |
| text both ways | 0.986 | 0.913 |
| argmax both ways | 0.986 | 0.913 |
| soft both ways | 0.978 | 0.910 |
| soft then text / text then soft | 0.979 / 0.986 | 0.915 / 0.913 |
| forward message only / return message only | 0.000 / 0.003 | 0.000 / 0.000 |
| no handoff; either specialist alone | 0.000 | 0.000 |
| first / second / both messages shuffled across rows (3 seeds, mean) | 0.048 / 0.036 / 0.011 | 0.044 / 0.035 / 0.009 |

The claim is narrow. On these 624 chains a sequential A to B to A embedding-space handoff lets two frozen
specialists solve a task that neither specialist, nor either one-way handoff, solves; shuffling either message
destroys performance, so both directions carry task-relevant information; the soft handoff does not outperform
argmax or text; and the near-oracle result does not replicate on the original specialist pair. Its scope: same-base
fine-tunes, a shared tokenizer, two specialists, oracle routing, a synthetic task, no confidence gating, and a
sequential exchange (each model speaks in turn), not simultaneous mutual conditioning.

On the primary set all five registered hypotheses hold. The soft round trip is within the 0.05 margin of gold names
(-0.014 [-0.038, 0.000]), in both orders (0.976 and 0.980). Each message is used: +0.930 [0.899, 0.955] and +0.941
[0.908, 0.963] over the shuffled first and second message; what accuracy the shuffled arms keep (0.04-0.05) is the
3-6% of rows where the foreign message happens to name the right entity (0.000-0.002 without them). The return message costs no more than the outbound one
(difference in loss -0.006 [-0.020, 0.000]); we had predicted it would. Soft is within 0.02 of argmax (-0.008). On
the original specialists the margin fails (-0.063 [-0.118, -0.019]; -0.091 on A-B-A chains), but text and argmax
lose as much there (0.913), so we read that loss as those specialists' handoff names, not the soft form; that reading
was not registered. The soft form adds nothing over tokens on this task: the result is that a round trip through the
readers' embedding space works and needs both messages, not that the distribution helps.

**What held around H3.** Hiding the irrelevant phrase from the reader helps by +0.408 / +0.399 on the two distractor
splits (pre-registered, holds). The hide gate learned to hide. Gating cost nothing on the main task (0.934 against
0.944). A fixed hide gate is sufficient on this data; selective suppression needs rows the data does not have.

**The gate rule.** Both failures have one cause. It suggests a design recommendation for gates of this kind, which we
adopted and have tested only in these two settings: make each new gate a sigmoid on a bounded pre-activation, with its
start set from the base rate of the rows it should open on. The dead gate had a
pre-activation unbounded below, a zero start and a clamp with no gradient below zero. The saturated gate had an
unbounded pre-activation that ran to about 10 and a start unrelated to how often it should be open.

**Tier 3, what broke.** The vision tier required that the text hub, with 196 image slots in its input, still answer
its own questions at step 0. It did not. Untrained slots take the hub from 0.81 to 0.02; one learned blank embedding
recovers 0.380 / 0.374 against a bar of 0.817 / 0.814; hiding the slots at 99% reaches 0.708 / 0.699. The
LLaVA-style projector baseline did read images (+21.1 points [+17.6, +24.8] over a blind control on attribute
questions), so the encoder and data were sound. The tier was cut under its pre-stated rule after about 4.5 GPU-h.

**Other negatives, one line each.**

- Trained mid-layer bridge at tier 2: 0.112 (Section 3).
- Generic Perceiver bus at tier 1: 0.351; trained end to end it collapsed to erasing the span.
- A BTX-style mixture of A and B at tier 1 (MLP experts, averaged shared weights, only the token routers trained):
  0.041.
- Training-free KV-cache handoff: 0.005 (Section 2).
- N-best whole candidates (Section 4): recovers 45% of the rows where the right name is the writer's second or third
  candidate, without improving calibration over the soft mixture; the writer sometimes knows the right alternative,
  but sending alternatives does not by itself make the reader use them.
- One vector per entity (Section 2; closed): void at its precondition; whole-name identity reads at 0.045-0.052 from
  one writer pass against a bar of 0.90. The best control-passing readout found afterwards reads 0.416-0.430 (its
  gate amended post hoc), so no practically sufficient single-pass readout was found under the tested probes.
- Cache reuse for shared context (Appendix A.9): accuracy hypotheses void, since the specialists collapse behind
  neutral text (Limitations); lower-half reuse saves 0.10 of the reader's prefill at 800 tokens against a
  registered 0.30.
- Cross-vocabulary pairs: designed, not run. (The A to B to A round trip was run: above; it works on the primary specialist set.)

## Limitations

- **Scale.** Specialists are 0.6B and generalists 1.7B and 4B. Tiers 1, 2 and 4 are synthetic. The one check
  at 7B on real data (Section 4) did not reproduce the soft channel's calibration edge; its same-model replication was
  void.
- **The generalist comparison is thin where it matters.** Exactly one generalist run reached the recall bar, so the
  generalist's composition and calibration numbers are descriptive except for that run. The constant-epoch series
  has three seeds at N = 4 and 8 and one at N = 2; the 4B has one.
- **Post-registration additions at tier 4.** The retrained specialists, the constant-epoch series, the
  writer-unknown and combined-gate arms and the recall-first rerun were added after the pre-registration. The primary
  calibration numbers come from the retrained set.
- **Direction.** The embedding handoff studied in the main experiments is one-way, A to B. The one test with a
  message each way (Section 6) is a sequential round trip between two same-base specialists under oracle routing, at
  N = 2, with no gating; on it the soft form does not beat tokens. Simultaneous mutual conditioning, and a gated or
  routed round trip, are not tested. The peer experiment combines next-token distributions at decode time and is not
  an exchange of messages.
- **Same vocabulary.** The channel in Sections 3-5 relies on the writer and reader sharing a tokenizer.
- **The reader.** What a reader does with a soft token depends on its training (Section "Scope and framing").
- **Neutral long context.** One-hop accuracy of the tier 4 retrained specialists falls from 0.864 to 0.175 [0.165,
  0.183] / 0.122 [0.100, 0.139] / 0.095 [0.083, 0.108] when 200 / 800 / 2,000 tokens of neutral WikiText precede the
  question, and joint accuracy from 0.969 to 0.140 / 0.065 / 0.046 (three passage seeds; Appendix A.9). That is a
  property of these fine-tunes. It voided the accuracy hypotheses of a follow-up on KV-cache reuse, which leaves an
  exploratory finding: with the reader's weights unchanged, reusing the un-fine-tuned base's cache of the passage
  recovers one-hop accuracy to 0.478 [0.464, 0.493] at 800 tokens (+0.356 [+0.331, +0.383] over the reader's own
  prefill). Two mechanisms fit it and the controls cannot separate them: the base represents irrelevant context
  without the fine-tunes' interference, or a foreign cache makes the reader attend less to the prefix. The seeds vary
  the passage and the shuffle, not model weights. Timing is the reader's prefill only, without the source's prefill,
  cache transfer or end-to-end latency: full reuse saves 42-93% at 800-2,000 tokens, and lower-half reuse fails its
  registered bar (0.10 at 800 tokens against 0.30). No claim of this paper rests on either. The follow-up investigation of
  this result (contextual interference and representation repair) is treated separately and is not part of this
  paper or its repository.
- **One pass per entity.** No practically sufficient single-pass readout of a multi-token name was found under the
  tested probes (Section 2). The best control-passing readout reads 0.430 / 0.416 / 0.429 against a bar of 0.90, at
  about 7.8 fit rows per class; its gain over the relation baseline is +0.070 / +0.053 / +0.048, with every interval
  excluding zero and none clearing +0.05, and over the shuffle control only seed 0 excludes zero. Its first-token
  gate was amended post hoc after the registered 0.95 gate failed. This limits what is demonstrated. It is not a
  claim that complete entity information is absent from the initial state.
- **Seeds.** The full-data LoRA in Section 1 has one seed; every other C2C arm has three.
- **GPU-hours.** Tier 1 step arms carry a bound; about 17 GPU-h of tier 4 evaluation is uninstrumented.

## Conclusion

The hypothesis we set out to test, that frozen specialists joined by a narrow learned bridge beat a generalist on
quality at equal total compute, is not supported. What the experiments support is narrower. A latent channel must be
checked against capacity: for our 0.6B / 0.5B pair most of the gain of a
projector retrained at a 10% budget survives removing the sharer, and on one full-data seed 82-96% of the released
gain does (Section 1). One
writer pass linearly exposes one decision, so a handoff of several decisions needs writer steps; a later attempt to
read a whole multi-token name from one pass failed its precondition (0.045-0.052 against 0.90), and the best readout
found afterwards reads 0.42-0.43, so no practically sufficient single-pass readout was found under the tested probes;
that limits what is demonstrated and is not a claim that the information is absent (Section 2). Between
same-vocabulary models the handoff that works is the writer's output distribution written in the reader's embedding
space, with nothing trained (Section 3), and in the one setting where we tested it the reader takes the top token and one scalar from that
distribution, the top token's mass, and sending whole candidate names with their weights does not improve calibration, though it
recovers answers on the few rows where the right name is second or third (Section 4). A soft channel should be compared with confidence-gated text: at tier 4
the soft handoff is better calibrated than text gated on the writer's confidence by 0.05-0.06 AURC on chains that may
contain an unknown entity, at tier 2 the two tie, and between 7B and 8B models on real questions
the two are level, while gating on the reader's margin beats gating on writer confidence there (Section 4).
Composition's measured advantage is the cost of an update, not accuracy and not cost per query (Section 5). The learned gates failed. With nothing trained, the reader's own confidence removes the interference the learned
gate left, and that is selection: neither a graded gate nor a second confidence signal added anything
measurable on the interference score, though the writer's signal lowers confabulation AURC (Section 6).

## References

All entries checked against the arXiv record on 2026-11-27.

- Fu et al. *Cache-to-Cache: Direct Semantic Communication Between Large Language Models.* ICLR 2026. arXiv
  2510.03215.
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
- Balesni, Korbak, Evans. *Lessons from Studying Two-Hop Latent Reasoning.* arXiv 2411.16353 (v1, 2024: *The Two-Hop
  Curse: LLMs trained on A->B, B->C fail to learn A-->C*).
- Allen-Zhu, Li. *Physics of Language Models: Part 3.2, Knowledge Manipulation.* 2023. arXiv 2309.14402.
- Sukhbaatar et al. *Branch-Train-MiX: Mixing Expert LLMs into a Mixture-of-Experts LLM* (BTX). 2024. arXiv 2403.07816.
- Keener. *Most of Cache-to-Cache's gain is fine-tuning.* 2026. (`writeup/01-c2c-note.md`; arXiv id pending)
