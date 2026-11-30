<!-- Snapshot of writeup/04-main-paper.md as audited by writeup/06-claim-evidence.md (private commit 2ebfc67, 2026-11-30); line numbers in the matrix refer to this file, offset by this one comment line. Superseded: see the current 04-main-paper.md. -->
# What Frozen Language Models Actually Communicate: Mechanistic Limits and Practical Trade-offs in Specialist Composition

*Working title (draft). Alternatives under consideration:*

- *Beyond Latent Communication: Information Transfer, Uncertainty, and the Economics of Frozen Specialists*
- *The Limits of Frozen Specialist Composition: Mechanisms, Calibration, and Cost*

**[Author block and affiliation: owner]**

First draft, 2026-11-09. Drafted from the *Paper outline* tab of the findings doc (rev 23),
`writeup/02-writer-brief.md`,
`writeup/03-methods-reference.md` and the tier READMEs on branch `docs/c2c-note`. Every number carries an HTML comment
naming its source (`t1` / `t2` / `t3` / `t4` = `experiments/tierN/README.md`; `t4r` = `experiments/tier4/results.md`;
`c2c` = `experiments/c2c/README.md`; `note` = `writeup/01-c2c-note.md`; `gpu` = `experiments/gpu_hours.md`;
`outline` = the *Paper outline* tab). "derived" marks arithmetic done here on cited values. Tables and figures are
placeholders that name their generating script; none is hand-typed. Items for the owner are collected in "Flags for
the owner" at the end.

## Abstract

We ask whether frozen specialist language models joined by a narrow channel can replace one larger generalist trained
on the union of their data. Four synthetic and benchmark tiers, about 318 GPU-hours on one RTX 6000, give five
results. (1) A capacity-controlled reproduction of Cache-to-Cache finds that at our scale 65-129% of its gain is
recovered without the sharer's content or the sharer; item-level transfer at test time is +0.18 points (SE 0.12) of a
+10.55 point gain. (2) A frozen writer's prompt pass linearly exposes only its next-token decision: ridge probes read
the first digit of a two-digit value at 0.90 and the second at chance at every tested layer and position, and one writer
step per later decision recovers it.
(3) Between same-vocabulary models the working channel is the reader's input-embedding space: the writer's own
output distribution, written as a mixture of the reader's token embeddings, composes two specialists at 0.944
[0.931, 0.957] with nothing trained, where a trained mid-layer bridge reaches 0.112. (4) With N = 2, 4 and 8 domain
specialists and a trained router, composition does not beat the generalists on 2-hop accuracy: it scores 0.947-0.978
against 0.989 for a 4B model that fails our one-hop recall bar, and 0.947-0.964 at N = 8 against the one 1.7B
seed that passes it, which scores 0.888 when it first reaches the bar (1.7 GPU-h) and 0.954 at the end of its run (2.8 GPU-h). The soft mixture handoff is the best-calibrated arm at every N, ahead
of confidence-gated text by 0.05-0.06 AURC; the edge belongs to the channel. It does not grow with N, and neither does the
composed system's calibration gap to the generalist, which we pre-registered would grow. Between off-the-shelf 7B and 8B models on real 2-hop questions that edge is not seen (soft and
gated text are level), while gating on the reader's margin beats gating on writer confidence by 0.10-0.12 AURC. (5) The modular system is cheaper to update (0.49 GPU-h against a rebuild of 1.7 to the recall bar, or 2.8 to match the composed accuracy)
and cheaper per query; cheaper to build holds on two generalist seeds of three. We also report what failed: two
learned gates, including the one-way write gate that was the plan's test of inhibition, and a vision tier cut at
its precondition. A training-free follow-up shows that the reader's own confidence removes the interference the
learned gate left (0.621 to 0.993 on distractor questions) and that this is selection: a graded gate, and a second
direction of inhibition, add nothing measurable. The hypothesis that composition
beats a generalist on quality at equal total compute is not supported.
<!-- abstract numbers: c2c / note abstract; t1 probes; t2 Confirmation; t4 G4 reading and erratum; brief claims 1-5 -->

## Scope and framing

**Question.** The project plan posed one hypothesis: two frozen specialists joined by a narrow, learned,
inhibition-capable bridge beat an equal-parameter generalist. As run, the generalist is larger, not equal: Qwen3-1.7B,
and one 4B, against 0.6B specialists. We report total parameters, trainable parameters and GPU-hours separately (Models
and compute). The plan fixed the controls before any run: a generalist
one model size up trained on the union of the data (C1), the specialists with no channel (C2), a text channel (C6), a
LoRA on the reader at the bridge's parameter count (C7), a shuffled-writer control before any positive claim, matched
compute in GPU-hours, and three seeds as the minimum.
<!-- plan "Experimental design", "Controls"; methods reference sections 2 and 6 -->

**What the evidence supports.** The quality form of the hypothesis is unsupported at equal total compute. What
survives is a cost and upgradeability case, a calibration result for one training-free channel, and three mechanism
findings about what a latent channel between frozen language models can carry. The paper is organised around those
findings (Sections 1-4), then the comparison with the generalist and its cost (Section 5), then the negative results
(Section 6).

**Contributions.** What is new here, as distinct from what we reproduce (Section 1, Related work):

1. *Controls for latent channels.* A train-time shuffle of the sharer, receiver-only LoRAs at matched parameters and
   a self-two-stage text baseline for C2C, which together recover 65-129% of its gain without the sharer's content
   (Section 1); and, for soft channels, confidence-gated text (C6-tau) and the channel-by-gate 2x2 as the baseline a
   calibration claim must beat (Section 4).
2. *Mechanism bounds.* A frozen writer's prompt pass linearly exposes its next-token decision only: the tens digit at
   0.90, the
   units digit at chance, and 0.917 after one writer step (Section 2). A patch ladder locates the mid-layer bridge's
   loss in averaging, not depth (0.999 for B's exact states against 0.33 for a codebook), which is why the reader's
   input-embedding space is the working channel between same-vocabulary models: 0.944 untrained against 0.112 for the
   trained mid-layer bridge (Section 3).
3. *Calibration and modularity, measured.* The soft mixture handoff beats confidence-gated text by 0.05-0.06 AURC at
   every N at tier 4 and ties it at tier 2 (Section 4); an update costs 0.49 GPU-h against a rebuild of at least 1.7,
   with break-even K of 1.7-2.1 on the one generalist seed that reached the bar (where it scores 0.888 on 2-hop chains),
   or 0.9-1.1 if that run is charged in full (2.8 GPU-h, where it scores 0.954) (Section 5); and two learned gates fail,
   one of them the one-way write gate that was the plan's test of inhibition, with the reasons; a training-free
   gate on the reader's confidence does remove the interference, and it is no better than selecting between two
   finished answers (Section 6).
<!-- abstract claims 1-5; sections 1-6 as cited; "to our knowledge" scope per Related work and the C2C note -->

**Tiers.** Tier 0 is the Cache-to-Cache (C2C) harness. Tier 1 and 1b are synthetic key arithmetic in the style of
CALM. Tier 2 is two disjoint fictional knowledge bases with 2-hop questions that cross them. Tier 4 is N = 2, 4 and 8
domain specialists against a generalist. Tier 3, a vision encoder writing into a text hub, was cut when its step-0
precondition failed; it appears only as a short note in Section 6.
<!-- outline "Scope and framing"; methods reference section 4 -->

**Models and compute.** Specialists are full fine-tunes of Qwen3-0.6B. Generalists are Qwen3-1.7B with a rank-256
LoRA (279M trainable parameters, 23.4% of the pair's parameters, written "% of 2N" below), plus one Qwen3-4B LoRA at N =
8. In total parameters a 1.7B generalist is larger than a pair of specialists (1.2B) and smaller than eight (4.8B); in
trainable parameters it is smaller than one specialist (279M against 0.6B). Everything ran on one RTX 6000 (Turing, 24
GB, no bf16) in fp16 with a GradScaler and fp32 bridge or master
weights. Matched compute means GPU-hours on that card, a hardware-specific measure and not FLOPs or energy. Budget (i)
is the bridge's own training time; budget (ii) adds
both specialists and is the honest total. The frozen total through 2026-11-03 is about 318 GPU-h against a planned
195. That total excludes later work: the tier 4 selection-rule rerun (8.1 GPU-h), the free-form C2C split (3.5 h
wall), and the full-data LoRA and third-seed C2C runs, whose spend is not recorded.
<!-- methods reference sections 1, 5, 6; gpu header and section 3; brief "Reporting rules" -->

**Reporting rules.** Seeded arms are reported as mean [min, max]. Training-free arms have no seed variance and carry
a 95% bootstrap interval clustered on the key, person or subject. Deltas are taken within our own runs. Results are
labelled pre-registered or exploratory; pre-registrations were committed before the numbers they predict.
<!-- methods reference section 6 -->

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
<!-- 05-methods-appendix.md "Glossary (short)"; methods reference sections 1, 2, 4, 6 -->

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
<!-- outline "B's weakness"; t1 "Review flags" flag 1; t2 "Specialists", "B3 retrain", regression check -->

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
<!-- note section 8; research/2026-10-29-soft-token-calibration-novelty.md; plan "Prior work and the gap" -->

## 1. A capacity-controlled reproduction of Cache-to-Cache

The project began by reproducing one published latent-channel result before building its own. The full account is a
separate note (Keener 2026, "Most of Cache-to-Cache's gain is fine-tuning"); this section gives the result the rest
of the paper depends on.

**Reproduction (G0).** With the released fuser for Qwen3-0.6B (receiver) and Qwen2.5-0.5B-Instruct (sharer) we
measure 42.86 / 52.60 / 54.52 / 41.45 on MMLU-Redux / OpenBookQA / ARC-Challenge / C-Eval, within 0.32 points of the
paper's Table 4 on all four. The gain over our own receiver is +7.83 / +13.20 / +14.61 / +11.31.
<!-- c2c "Approach A result"; outline section 1 bullet 1 -->

**Decomposition.** Feeding the released fuser the cache of a different item at test time (arm E) removes item-level
sharer content. The matched-minus-mismatched difference is -0.07 on MMLU-Redux and +0.87 on ARC, and +0.18 points
(paired SE 0.12) pooled over 19,624 items: 0-6% of the gain. On free-form questions, where the answer is not one of
four letters, the difference is +0.02 (SE 0.06) over 21,554 items and +0.24 (0.22) on single-token answers. The
free-form split was pre-registered with a null prediction (commit `f1aabab`).
<!-- c2c "E split by answer length", "Free-form E split"; outline section 1 bullet 2; methods reference section 7 -->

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
<!-- c2c "Phase 0 capacity controls", "Third seeds", "L32-full result"; outline section 1 bullets 3 and 5; outline status table -->

**Resolution and seeds.** Single-run binomial SEs are 0.64-0.66 points on MMLU-Redux, 1.44-1.47 on ARC and 2.19-2.24
on OpenBookQA, so MMLU-Redux resolves the 2-point margin and ARC does so only weakly. Every arm at the 10% budget has three
seeds. The full-data LoRA has one, below our minimum of three. Seed spread is large on the small sets: C's own seeds
span 3.9 points on ARC and 6.2 on OpenBookQA, and the rank-768 LoRA's span 3.8 on MMLU-Redux.
<!-- c2c Errata; outline section 1 bullet 5 -->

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
<!-- research/2026-11-28-c2c-equivalence.md; experiments/c2c/equivalence.json; scripts/analysis/c2c_equivalence.py -->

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
<!-- outline section 1 bullet 4; note sections 4 and 8; Prior-work check tab -->

**Why it matters here.** A latent channel that looks like communication can be capacity. Every bridge result below
therefore carries a shuffled-writer control and a parameter-matched LoRA on the reader, and Sections 2 and 3 ask what
a frozen writer's states contain before asking a bridge to move it.

<!-- generated by writeup/make_figures.py: figures/table1_c2c_decomposition.md; do not hand-edit -->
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
<!-- methods reference section 4 tier 1; t1 "The held-out split works as intended" -->

**The bound.** With two-digit values (data v4), which A emits as two digit tokens, tens then units, so that one writer
step is one digit, ridge probes on A's states from its pass over the prompt read the
tens digit, which is A's next token, at 0.90 at block 27. They read the units digit at 0.11-0.14 in every layer and
at every position; chance is 0.10. The second digit is not linearly recoverable from the prompt pass. A ridge probe
cannot rule out a nonlinear encoding, but a trained bridge finds nothing either: the single-pass bridge scores 0.003 on
held-out keys, on a reader, bus and loss that reach 0.731 [0.6975, 0.784] when values are one digit.
<!-- t1 "Training-free pipeline and what A actually exposes", "Phase 1b results, seed 42" (c3alv4 0.003); t1 "The table" (c3al 0.731) -->

**The fix.** Let the frozen writer take one greedy token step after the key and read its states at that step as
well. The step tokens never reach the reader. The units digit becomes readable at 0.917, which passed the
pre-registered go threshold of 0.5. The trained step bridge scores 0.526 [0.49, 0.564] over five seeds on held-out
keys. Its shuffled-writer control scores 0.007, and a LoRA on B at the earlier codebook bus's parameter count scores
0.0075, so the content comes from A's step states. A continuous variant, which feeds A's last-layer state back
through a trained adapter in place of a token, scores 0.4994 [0.449, 0.527] at 1.47 times the GPU-hours. The text
channel on the same rows scores 0.958, and it stays the bar.
<!-- t1 "Phase 1b: writer steps, training-free" (0.917, go rule); t1 "Answers landed" (c3steptf 0.526, 5 seeds); t1 "Phase 1b results, seed 42" (c3shufstep 0.0055 / 0.007, c7v4 0.0075, C6-step 0.958); t1 "(b) result" (c3ctf); outline section 2 bullet 2 -->

One pre-registered prediction failed here: teacher forcing was predicted to give 0.60-0.66 per seed and gave
0.49-0.564. The step arms ran on an uncached path and cost 0.82 GPU-h per seed; on the cached path used from tier 2
onward the figure is at least 0.36, a bound and not a re-timed number. The two paths agree to within 0.0011 accuracy
on every checked arm.
<!-- methods reference section 7 row "Phase 1b teacher-forcing fix"; outline section 5 last bullet; t2 "Channel" cache check -->

**It generalises to names.** At tier 2 the handed-off value is an entity name of one to four tokens, so the writer
takes four steps. A's per-step token accuracy on held-out people is 0.983 / 0.976 / 0.974 / 0.983, and it recalls the
whole name at 0.973. The channel built on those steps composes at 0.944 [0.931, 0.957] on a fresh split (Section 3).
<!-- t2 "Pre-registration" landmarks; t2 "Confirmation" -->

**A training-free cache handoff does not transfer.** Passing A's KV cache to B, the LatentMAS mechanism, scores
0.005 across our two fine-tunes: the floor, as pre-registered. That mechanism assumes one set of weights reading its
own cache.
<!-- t1 "(c) KV-cache handoff result"; methods reference section 7 -->

**Link to Section 1.** C2C fuses one prefill pass, so this bound applies to it. The bound does not explain the C2C
null, however. One pass still carries the next-token decision, and on multiple choice that token is the whole answer.
The free-form split detects no use of even that channel by the fuser.
<!-- outline section 2 bullet 5; note section 6 -->

To our knowledge this is the first controlled measurement that a frozen writer's prompt-pass states linearly expose only
its next-token decision in this setting, and that writer steps recover later decisions one per step.
<!-- outline section 2 novelty wording, verbatim -->

![Figure 1](figures/fig1_single_pass_probe.png)

**Figure 1.** Ridge probes on writer A's states for held-out keys (data v4, two-digit values). Left: A's pass over
the prompt carries the tens digit, its next token, and the units digit at chance (0.10). Right: after one writer step
the units digit is readable. Data: `figures/fig1_single_pass_probe.md`.

## 3. The channel is the reader's vocabulary

**Task.** Tier 2 has two corpora of fictional facts. Corpus A holds 6,000 facts about 2,000 people, and every object
is an entity of corpus B. Corpus B holds 5,400 facts about 2,000 entities. A joint question nests A's hop inside B's
question: "Who founded Varo Keltin's employer?". Only A knows the employer and only B knows its founder. Alone, B
scores 0.002.
<!-- t2 "Data", "Specialists", "Pre-registration" landmarks -->

**The trained mid-layer bridge missed.** The tier 1 step bridge, generalised to four name steps with a learned head
and a codebook of B's mid-layer states, reached 0.112 [0.109, 0.117] over five seeds on held-out people. Its
shuffled control sat at 0.002-0.006, so it communicates. We had pre-registered that it would land within 0.1 of a
training-free pipeline at 0.27; all five seeds missed. Two diagnostics located the loss.
<!-- t2 "C3 seeds and the diagnosis" -->

**The patch ladder.** We wrote B's own states, taken from the same question with the entity named literally, into
the span at a chosen depth (n = 1,000). B's exact states at block 3 give 0.999. Class means of those states over the
training set, which is what a codebook can deliver, give 0.33. At the input embeddings a class mean is the token
embedding, and it gives 0.766 when it overwrites the phrase and 0.890 when the tokens before the name are dropped
from B's attention. Depth is not the loss; averaging is. A codebook is exact only where the reader's states are a
lookup table, and that is the embedding layer.
<!-- t2 "Patch ladder" table: exact/pad block 3 0.999, mean/pad block 3 0.328, mean/pad embeddings 0.766, mean/drop embeddings 0.890 -->

**The learned head overfit.** The bridge's head named the entity correctly for 0.86 of training people and 0.14 of
held-out people. A's own untrained output head is right on 0.973 of held-out people.
<!-- t2 "Reader head" -->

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
<!-- t2 "C3 fix arm: pre-registration", "Design run 2" (F5 0.939 vs 0.832), "Confirmation" (F1-F4) -->

**Tier 1 says the same from the write side.** Writing the true digit through the mid-layer codebook scores 0.773;
the same digit as text scores 0.956. A wider bridge with a learned correction (6.33M parameters, 0.53% of 2N) scores
0.347 [0.2995, 0.3745] against the narrow arm's 0.731. This was the plan's width hypothesis, and it held at tier 1 in
the narrow arm's favour. At tier 2 it was superseded: once the channel is the vocabulary, width is not a meaningful
axis.
<!-- t1 "The table" landmarks (0.773, c6o 0.956); t1 "H2 wide arm result"; t2 "G2 record" criterion 3 -->

Between same-vocabulary models, the effective channel is the reader's input-embedding space, not its middle layers.
A learned map has a job where vocabularies differ; we did not run that case.

**Novelty, scoped.** The soft-token handoff is CIPHER's method (Pham et al., ICLR 2024). To our knowledge only the
ladder-based decomposition is new: exact states against class means against depth, which separates averaging loss
from depth loss.
<!-- outline section 3 last two bullets -->

<!-- generated by writeup/make_figures.py: figures/table2_patch_ladder.md; do not hand-edit -->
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
<!-- methods reference section 4 tier 2 metrics -->

**Soft against argmax (pre-registered, holds).** On that set the soft handoff confabulates at 0.193 [0.172, 0.215]
against argmax's 0.497 [0.460, 0.534]. B2's margin separates right from wrong answers with AUC 0.80 under soft and
0.52 under argmax. Argmax hands the reader a confident name whether or not the writer knew the person.
<!-- t2 "Confirmation" table and F3 -->

**The baseline that matters.** Plain text is the wrong comparison, because text can be gated too. C6-tau is the text
channel that abstains when the writer's own log-probability of the name it hands off is low. It needs no fitting.
On the same set:

- C6-tau has AURC 0.178 [0.152, 0.209].
- Soft, gated by the reader's margin, has 0.303 [0.267, 0.341]: worse by +0.125 [+0.105, +0.146]. The gap is
  [+0.108, +0.150] with a second writer seed and [+0.200, +0.251] with the better-trained reader B3r.
- Soft gated by the writer's confidence equals C6-tau within 0.004. Once the writer's confidence is used, the mixture
  adds nothing.
- Gating on the weaker of the two signals does not help: worse than C6-tau by [+0.084, +0.106].
<!-- t2 "C6-tau and risk-coverage", "Combined gating", "Second A2", B3r regression check -->

**The temperature was the confound.** T = 0.5 had been chosen on validation accuracy, as pre-registered. An
exploratory sweep, labelled post hoc, shows that temperature trades accuracy for calibration: from T = 0.1 to 1.5 the
confabulation rate falls from 0.43 to 0.01 and joint accuracy from 0.953 to 0.861. Choosing T on accuracy picked
close to the worst calibration on the curve. Re-scored with T chosen for calibration by two-fold cross-fitting over
people (both folds chose 1.5), soft gated by the reader's margin has AURC 0.162 [0.140, 0.186] against C6-tau's
0.178, a paired difference of [-0.033, +0.001]. At tier 2 the two tie.
<!-- t2 "Temperature sweep, EXPLORATORY"; t4 "Tier 2 re-scored at a calibration-chosen T" -->

**Across N (tier 4).** Tier 4 has eight domains with one schema and 700 entities each; a question chains two or three
hops across domains, and a trained router picks the specialist for each hop. T is chosen per N on a validation set
by AURC, never on accuracy. The confabulation set has 3,000 chains, half with an unknown entity at some hop. The
primary specialist set was retrained with three times the "unknown" rows, an owner-approved addition after the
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

<!-- t4r "Retrained specialists" AURC tables; t4 "AURC on confab" table; checked 2026-11-27 against figures/fig2_tier4_aurc.md (all cells match) -->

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
<!-- t4 "(Q8)", "How T was chosen", "Constant-epoch generalist calibration", "The quality claim, reworded", G4 reading; methods reference section 7 tier 4 row; t4r retrained composition tables (0.932 / 0.889 vs 0.965 / 0.946) -->

**Where the gap is.** On known chains the two arms tie. The gap is on chains with an unknown entity: on the original
set, at an unknown first hop, the final reader answers "unknown" for 0.786 of rows under the soft handoff and 0.416
under text. A post hoc arm that lets the writer emit "unknown" closes about a quarter of the original-set gap.
<!-- t4 "(Q8)", "Post-hoc writer-unknown arm" -->

**The 2x2.** Channel (text, soft) crossed with gating signal (writer confidence, reader margin) separates the two
effects. On the retrained set the reader's margin beats the writer's confidence in both channels, and soft beats
text under either gate; the pre-registered cell, text gated by the writer's confidence, is the worst of the four at
every N. A combined gate brings text to 0.041-0.050, most of the way to soft's 0.028-0.043. The tiers differ in one
cell: at tier 2 the reader's margin carried nothing in the text channel (AURC 0.505, chance), a property of a reader
that answered "unknown" on only 0.19 of unknown people.
<!-- t4r "The 2x2" retrained tables; t4 "The 2x2", "Tier 2 re-scored" -->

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
<!-- experiments/tier4/entropy_diag.json; scripts/analysis/tier4_entropy_diag.py; experiments/gpuq/entropy_diag.sh -->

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
<!-- experiments/tier4/README.md "N-best whole candidates: pre-registration", "run log"; experiments/tier4/nbest.json, nbest_pre.json -->

**The methods rule that survives.** Report every soft or latent channel against confidence-gated text, not plain
text. Choose T on a calibration criterion. Show the full 2x2.

To our knowledge this is the first measurement of a frozen reader's calibration and confident confabulation under a
soft-token handoff between two LLMs. The closest prior work is Confidence Laundering (arXiv 2606.20662), which argues
the same thesis and compares answer-only, scalar, textual and latent uncertainty handoffs; its consumer is a probe
that predicts uncertainty labels, not a generating reader (Related work).
Propagating uncertainty between models is not new: CIPHER motivates its
method that way and DebUnc does it in debate.
<!-- outline section 4 novelty bullet -->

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

A pre-registered follow-up varied the reader's size with the same writer (Qwen3 0.6B, 1.7B and 4B readers, and a
0.6B reader with a 0.5B writer) to ask whether the reader's size explains the difference from tier 2. Neither
pre-registered explanation met its criterion. The reader's margin is the better gate at every rung and seed (by
0.09-0.26 AURC), so the tier 2 pattern does not return with a small reader. Soft and text are level at 4B, and at
1.7B on one seed of three (soft worse by 0.02 on the other two). The two 0.6B readers answer only 0.18 of answerable
rows given the correct bridge, below the 0.30 set in advance for reading a rung, so their soft edge (0.05-0.07) is
not interpreted.
<!-- experiments/scale7b/README.md "Pre-registration" and "Run log"; experiments/scale7b/results/p1/reading-p1.json, curves-test-s{0,1,2}.json; results/p2/gates.json; experiments/scale7b/README.md "Ladder result"; results/{r06,r17,r4,s06}/ -->

<!-- generated by writeup/make_figures.py: figures/table3_tier2_2x2.md; do not hand-edit -->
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
<!-- t1 "The table", "G1 verdict", "c1_rerun landed"; methods reference section 7 G1 row; brief gate record -->

**Tier 2.** A generalist trained to answer in one step learns both halves (0.991 on A's facts, 0.862 on B's) and
composes 0.004 at the full budget of 1.86 GPU-h. This is what Balesni et al. (2024) first called the two-hop curse,
related to the no-CoT
knowledge-manipulation failures of Allen-Zhu and Li (2023), and not a finding of ours. Trained to write the intermediate
entity before the answer (C1-CoT), the same model scores
0.926 [0.905, 0.938] over three seeds against the training-free soft handoff's 0.944 [0.931, 0.957]. Making the
intermediate explicit is what matters. The composed pair gets it without training a generalist.
<!-- t2 "G2 record" C1 at budget (ii), C1-CoT s42-44 -->

**Tier 4.** Under oracle routing the text handoff holds 0.965-0.979 on 2-hop chains at every N across both
specialist sets. Under trained routers it holds 0.947-0.978, and 0.947-0.964 at N = 8 over three router seeds.
Landmarks hold at every N: the specialists with no channel score at most 0.003, the shuffled writer at most 0.010,
and true intermediates as text 0.983-0.993. The 4B generalist's selected checkpoint scores 0.989 on the same 2-hop
test, the best of any generalist, with held-out recall of one-hop facts at 0.553-0.584.
<!-- t4 "Landmarks", "Composition", erratum; t4r composition tables both sets; t4 "4B" -->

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
<!-- experiments/tier4/cross7000/c1calib_e_n8_s44_step7000.json files.n8_joint_test{2,3}.generalist_accuracy; run c1cot17e-n8-tier4-s44-cross7000 summary.json gpu_hours 1.7251, selected_gate_ok true; experiments/gpuq/cross7000.sh -->
<!-- freeze tier4/compose/c1calib_e_n8_s4{2,3,4}.json, c1calib_n8_s4{2,3,4}.json files.n8_joint_test2.generalist_accuracy (selected checkpoints; s44 final/selected.json gate_ok true); figures/fig3_tier4_accuracy.md -->

### 5.2 Capacity: the finding is seed variance

**The recall bar.** A generalist counts as holding the facts if, in every domain, its one-hop accuracy under a
held-out phrasing and in an inline context is within 0.02 of the specialist's.

**At matched compute no generalist reaches it.** The matched budget S(N) is the specialists plus the router: 0.55 /
1.08 / 2.11 GPU-h at N = 2 / 4 / 8. All five 1.7B runs at those budgets fail the bar, and so does the 4B at its
S(8) checkpoint. The first selection rule was asymmetric: generalist checkpoints were chosen on chain accuracy while
specialists were stopped on recall. We reran all five with recall-first selection (8.1 GPU-h), under a reading rule
fixed before the rows landed. None passes. Held-out recall rises by 0.00 to 0.17, and N = 4 becomes a narrow miss of
0.01-0.03 per domain. Both rules are reported.
<!-- t4 "Generalist recall check", "Pre-G4 check" verdict; t4 "4B" -->

**The matched budget starves the generalist.** The specialists stop early at 0.12-0.26 GPU-h each, so S(2) is 0.555
GPU-h, where tier 2's generalist had 1.86. "Fails at every N" is a statement about the budget rule. We therefore
added a constant-epoch series as a stated compute overmatch: 5.9 epochs over the fact rows at every N, with the joint
chains capped.
<!-- t4 "Owner revision" -->

**At constant epochs the result is variance.** Held-out recall is 0.71-0.88 over three seeds at N = 4 and 0.71-0.95
at N = 8. The ranges overlap, and the one seed that passes the bar is at N = 8. No drop of recall with N is
resolvable. What is robust is the spread: the same recipe, budget and epoch count lands anywhere between 0.71 and
0.95 on held-out phrasing depending on the seed. A single-seed generalist recall number is uninformative at any N,
and reports of what a generalist of a given size "holds" need seeds.
<!-- t4 "Constant-epoch 1.7B series", G4 reading item 4 -->

**The failure mode is phrasing overfit.** Recall on the held-out phrasing peaks and then falls while training-form
recall and chain accuracy keep rising. The 4B peaks at 0.75-0.83 after 1.5 epochs and settles at 0.54-0.60, with
inline recall at 0.99. The specialists' own held-out recall, 0.85-0.91, bounds every composed number.
<!-- t4 "4B", "Limitations stated" -->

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
<!-- t4 "Break-even"; t4r break-even table; outline section 5 "Break-even" -->

**Update.** Changing 10% of one domain's facts and retraining that specialist and the router costs b = 0.485 GPU-h,
against a generalist rebuild of at least 1.7 (2.8 to the composed system's accuracy, Section 5.1). The update takes: 2-hop chains through changed facts go from 0.006 to
0.982 under the text handoff and unchanged chains stay at 0.984-0.986; with the refitted router the figures are 0.956
and 0.962. Seven specialists are untouched. At tier 1 an update of A costs 0.56 GPU-h and of B 1.47, against 1.60;
at tier 2, 0.340 and 1.516 against 1.86. Cheaper on every update measured.
<!-- t4 "Domain update event"; outline section 5 "Single-specialist update" -->

**Per query.** At N = 2 on 2-hop chains the composed system takes 0.012 s per query at batch 128 and the 1.7B
generalist 0.02-0.03 s, because the specialists decode one to four name tokens per hop against 15-25 reasoning
tokens. We had predicted the composed system would be 1.5-2.5 times slower; it is faster.
<!-- t4 "Break-even" (C7) and Predictions (C7) -->

**Caveats.** G assumes the generalist retrains from scratch; an incremental fine-tune on the changed facts was not
measured. Tier 1's generalist was compute-limited at the cut, so its G is a lower bound. Tier 1's b could be near
zero: a training-free ridge-and-codebook pipeline scores 0.745 against the trained bridge's 0.731. The break-even
numbers use no step-path arm, so the cached and uncached timings do not affect them. GPU-hours on one card do not
transfer across hardware. The result is an advantage for the tested update protocol, not a general economic claim for
modular systems.
<!-- outline section 5 "Caveats", "GPU-hours" -->

### 5.4 Routing

Routing causes 0.12-0.35 of the text handoff's errors at N = 8, by router seed (mean about 0.24), and 0.06-0.26 of
the soft handoff's. At N = 2 and 4 the share is 0.02-0.05. The router's top-1 on known subjects at the first hop is
0.989-1.000. It adds no abstention: the "none" class is not learned (recall 0.116 at N = 2), so an unknown subject is
routed to some domain and abstention falls to the specialist's confidence, as under the oracle.
<!-- t4 erratum (0.264 / 0.347 / 0.123; 0.239 / 0.340 / 0.125; soft 0.200 / 0.259 / 0.099 and 0.117 / 0.195 / 0.056); t4r router rows (hop 1 0.989-1.000); t4 "Routers" -->

![Figure 3](figures/fig3_tier4_accuracy.png)

**Figure 3.** Tier 4 2-hop test accuracy across N: the composed text handoff (oracle and trained routers, both
specialist sets) against every generalist checkpoint, one point per seed. Data: `figures/fig3_tier4_accuracy.md`.

<!-- generated by writeup/make_figures.py: figures/table4_cost.md; do not hand-edit -->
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
<!-- t1 "gate-opening bimodality"; outline section 6 bullet 1 -->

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

**Two-way, confidence-driven inhibition (pre-registered, training-free).** *Inhibition* here is a continuous scaling
toward zero of one part's contribution, set by a confidence signal, before the answer is computed. Per row the
reader B runs twice, once with A's soft handoff written and once with the span hidden, and a write weight w blends
the two passes' first-answer-token logits. A's direction sets w from A's top-token mass; B's direction sets it from
B's margin when answering alone; two-way is their product. Each gate is a sigmoid on a clipped, standardised signal
with its start at the base rate (the gate rule below); the gates and T were chosen on a selection split and committed
before the test split was opened. J is the mean accuracy on fresh 2-hop chains and on type-matched distractors.

| arm | J | chains | distractors, matched | confabulation AURC |
|---|---|---|---|---|
| always write (C3-soft) | 0.783 | 0.944 | 0.621 | 0.303 |
| A's confidence scales its write | 0.827 | 0.941 | 0.712 | 0.226 |
| B's confidence suppresses the write | 0.969 | 0.944 | 0.993 | 0.305 |
| both (two-way) | 0.968 | 0.941 | 0.996 | 0.227 |
| select the finished answer with the larger margin | 0.967 | 0.943 | 0.990 | 0.304 |
| oracle | 0.971 | 0.944 | 0.997 | 0.303 |
| two-way, confidences shuffled across rows (3 seeds) | 0.703-0.707 | 0.572-0.577 | 0.834-0.837 | 0.429-0.458 |

The reader's direction removes the interference: +0.372 [0.340, 0.403] on matched distractors at zero cost on chains.
It is the confidence that does it (two-way minus shuffled, +0.262 to +0.265 on three derangements). Two directions do
not beat one (-0.0002 [-0.002, 0.002]), and the graded gate does not beat selecting between the two finished answers
(+0.002 [-0.001, 0.005]). Under the pre-registered readings this is *one direction suffices*, with the qualifier
*inhibition equals selection*. Outside the decision rule, A's direction lowers the confabulation AURC from 0.303 to
0.227, which B's direction alone does not. A second setting, two peers decoding one answer from a weighted mixture of
their next-token distributions, was *not supported*: mutual inhibition equals each part attenuating itself (+0.000
[-0.003, 0.003] on tier 2; -0.002 and -0.001 on two tier 4 specialist pairs) and sits 0.10-0.41 below the oracle. So
H3's failure was the learned gate's, not the signal's: the reader's confidence is enough to decide when a write
should be used, in line with Section 4, but nothing here needed a graded or mutual mechanism. One tier 2 specialist
pair; the three "seeds" are derangement seeds and bootstrap draws, since nothing trains.
<!-- t2 "Two-gate H3 and B3 gate: results", "H3: can the write gate see the distractor?", "Gate rule and H3 balanced arm"; t2 "Two-way inhibition: pre-registration" and "run log"; experiments/tier2/inhibition/summary.json, tier4_p_{orig,u}.json -->

**What held around H3.** Hiding the irrelevant phrase from the reader helps by +0.408 / +0.399 on the two distractor
splits (pre-registered, holds). The hide gate learned to hide. Gating cost nothing on the main task (0.934 against
0.944). A fixed hide gate is sufficient on this data; selective suppression needs rows the data does not have.
<!-- t2 two-gate results: H1, H4, H5 -->

**The gate rule.** Both failures have one cause. It suggests a design recommendation for gates of this kind, which we
adopted and have tested only in these two settings: make each new gate a sigmoid on a bounded pre-activation, with its
start set from the base rate of the rows it should open on. The dead gate had a
pre-activation unbounded below, a zero start and a clamp with no gradient below zero. The saturated gate had an
unbounded pre-activation that ran to about 10 and a start unrelated to how often it should be open.
<!-- t2 "Gate rule and H3 balanced arm"; outline section 6 bullet 4 -->

**Tier 3, what broke.** The vision tier required that the text hub, with 196 image slots in its input, still answer
its own questions at step 0. It did not. Untrained slots take the hub from 0.81 to 0.02; one learned blank embedding
recovers 0.380 / 0.374 against a bar of 0.817 / 0.814; hiding the slots at 99% reaches 0.708 / 0.699. The
LLaVA-style projector baseline did read images (+21.1 points [+17.6, +24.8] over a blind control on attribute
questions), so the encoder and data were sound. The tier was cut under its pre-stated rule after about 4.5 GPU-h.
<!-- t3 "Learned blank placeholder", "Precondition (b) result"; methods reference section 7 tier 3 row -->

**Other negatives, one line each.**

- Trained mid-layer bridge at tier 2: 0.112 (Section 3).
- Generic Perceiver bus at tier 1: 0.351; trained end to end it collapsed to erasing the span.
- A BTX-style mixture of A and B at tier 1 (MLP experts, averaged shared weights, only the token routers trained):
  0.041.
- Training-free KV-cache handoff: 0.005 (Section 2).
- Bidirectional round trip, cross-vocabulary pairs: designed, not run.
<!-- outline section 6 last bullet; t1 "The table" (C8 0.041), "v7 results" (c3v4 0.351); methods reference section 8 item 14 -->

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
- **One direction.** Every run is A to B. Nothing here tests a bidirectional channel.
- **Same vocabulary.** The channel in Sections 3-5 relies on the writer and reader sharing a tokenizer.
- **The reader.** What a reader does with a soft token depends on its training (Section "Scope and framing").
- **Seeds.** The full-data LoRA in Section 1 has one seed; every other C2C arm has three.
- **GPU-hours.** Tier 1 step arms carry a bound; about 17 GPU-h of tier 4 evaluation is uninstrumented.
<!-- t4 "Limitations stated"; methods reference section 3 last bullet, section 8; gpu -->

## Conclusion

The hypothesis we set out to test, that frozen specialists joined by a narrow learned bridge beat a generalist on
quality at equal total compute, is not supported. What the experiments support is narrower. A latent channel must be
checked against capacity: at our scale most of Cache-to-Cache's gain survives removing the sharer (Section 1). One
writer pass carries one decision, so a handoff of several decisions needs writer steps (Section 2). Between
same-vocabulary models the handoff that works is the writer's output distribution written in the reader's embedding
space, with nothing trained (Section 3), and in the one setting where we tested it the reader takes the top token and one scalar from that
distribution, the top token's mass, and sending whole candidate names with their weights does not give it more
(Section 4). A soft channel should be compared with confidence-gated text: on our
synthetic tiers the soft handoff is better calibrated by 0.05-0.06 AURC, and between 7B and 8B models on real questions
the two are level, while gating on the reader's margin beats gating on writer confidence there (Section 4).
Composition's measured advantage is cost, to update and per query, not accuracy (Section 5). The learned gates failed. With nothing trained, the reader's own confidence removes the interference the learned
gate left, and that is selection: neither a graded gate nor a second direction of inhibition added anything
measurable (Section 6).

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

