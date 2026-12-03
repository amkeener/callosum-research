# Callosum Project Plan

Oct 3, 2026 · @Andrew · revised 2026-10-29 and 2026-11-03 (the sections below supersede the original text where they
disagree; the original is kept as the record of what was planned)

## Plan as of 2026-11-03 (Ender's review of tier 4; supersedes the 10-29 section where they disagree)

The experiments are complete. Tier 4 closed on 2026-11-03 (`experiments/tier4/README.md`, G4 reading final; the
findings doc has the same story); one check runs before G4 is signed (the matched-budget generalists' checkpoint
selection was chain accuracy alone while the specialists were early-stopped on recall, so the five matched runs are
rerun with recall-first selection at the same budgets, about 8 GPU-h). Nothing left on the open list changes a
conclusion, so the project moves from experiments to writing. **No more tiers:** cross-tokenizer, vision and
co-adaptation are new projects.

### What the evidence says (in order of how well each part is supported)

1. **Composition ties the generalist on accuracy at every N** (0.947-0.978 under trained routers at N = 2 / 4 / 8, corrected 2026-11-09; the 4B at 0.989). Both tiers agree.
2. **The soft mixture handoff is the best-calibrated arm at every N, by a wide margin, and the edge belongs to the
   channel, not to the specialists' confidence.** Holds on both specialist sets, three generalist seeds, the 2x2
   filled, T = 2 confirmed as the grid optimum. It does not grow with N; the pre-registered bet was that it would.
   Tier 2's small edge for confidence-gated text re-scores as a tie at a calibration-chosen temperature.
3. **Cost.** Cheaper to update (b = 0.49 GPU-h against a rebuild of >= 1.7) is a safe claim;
   cheaper to build holds on two seeds of three (K = 1.7 on the seed that reached the bar). (Corrected 2026-11-30:
   this item also called "cheaper per query" safe. That is withdrawn: per query the composed system is level with
   the 1.7B generalist at N = 2 and about twice as slow at N = 8; erratum in `experiments/tier4/README.md`.)
4. **Capacity.** No recall drop with N is resolvable; the robust finding is the seed variance of 0.71-0.95 on
   held-out phrasing at a fixed budget, which makes any single generalist recall number uninformative. A methods
   finding worth its own paragraph.
5. **Routing.** 0.12-0.35 of composed errors at N = 8 by router seed (corrected 2026-11-09; was "about a third" before s44), none from abstention (the router never learns "none").

In the paper the retrained specialists (3x unknown rows) are the primary set; the originals are a robustness row.

### What happens next, in order

1. The selection-rule check, then sign G4 and record about 60 against 45 GPU-h with its causes (the tier 4 README has
   them).
2. **Freeze the research state:** tag the repo; archive the data and checkpoints the results depend on
   (`/path/to/host-disk/backups/callosum/freeze-2026-11-03/` on dl385); the single GPU-hours table adjusted for cached and
   uncached paths (`experiments/gpu_hours.md`); this section as the one source the paper is drafted from.
3. **Write.** The order from the 10-31 decision holds, with tier 4 extending item 5 (calibration across N, routing
   cost, seed variance). The C2C note first (self-contained), then the main paper; agents produce figures and tables
   from `collect.py` while the prose is written.
4. **Publishing admin in parallel:** ORCID, the OpenReview profile, the arXiv endorser once the C2C draft exists.
5. **Hardware and the prototype:** the pre-work checklist in the applications doc, the two-lane scheduler and smoke
   test, the error ledger and the Qwen stack, on a separate branch from the research tree.
6. **The 7B real-data scale check only after the draft exists:** the one experiment that could change the strength of
   claim 2, to be known before submission.

## Plan as of 2026-10-29

The findings doc (Claude Docs artifact 8RzY2WapYna8CJpcofLvHL) and the tier READMEs log every decision since Oct 3.
This section is the single current statement; a write-up is drafted from it, not from the original sections.

### What the evidence says so far

- **Phase 0 (C2C):** the reproduction works, but a rank-32 LoRA on the receiver (1.9 % of 2N) recovers the whole C2C
  gain. The capacity controls show most of C2C's reported gain is projector capacity, not communication, and the KV
  handoff lands at the floor.
- **Tier 1 (key arithmetic), G1:** passed on the pre-registered criterion, unsupported at matched total compute (C3
  0.731 vs C1 at budget (ii) 0.752; text C6 0.952). A 1.6 M bridge recovers 0.73 for 0.43 GPU-h.
- **Single-pass limit (tier 1):** a latent pass from an autoregressive writer carries only its next-token decision.
- **Phase 1b (writer steps):** the writer takes T steps before the read, and multi-token values cross (token step
  0.526 [0.49, 0.564] vs single-pass 0.003).
- **Tier 2 (disjoint knowledge bases), design split:** C3 as pre-registered reaches 0.112 [0.109, 0.117] on held-out
  people (5 seeds) and misses its landmark.
  - The patch ladder shows B integrates a name written at block 3 only as B's own exact states (0.999). Class-mean
    states score 0.33. At the embeddings the codebook is exact.
  - **Between same-vocabulary models, the effective channel is the reader's input-embedding space, not its middle
    layers.**
  - The learned name classifier overfits (0.14 on held-out people vs A's own head 0.973).

### Hypotheses, restated

- **H1, quality:** restated. At equal total compute a generalist ties the bridge on accuracy (tier 1), so the bridge's
  accuracy claim is cost and upgradeability (the null-result clause).
  - The quality claim moves to calibration. A channel that carries the writer's *distribution* (a soft mixture over
    the reader's vocabulary) lowers confident fabrication against one that carries its *choice* (argmax tokens, which
    is text).
  - Tested on tier 2 as C3-soft vs C3-argmax on confabulation. Between models that share a vocabulary this is the only
    thing a channel can add over text.
- **H2, narrow vs wide:** the narrow channel is the writer's per-step decision distribution, one decision per step.
  Wide arms (dense targets, full cross-attention) are tested against it at tier 2; tier 1's wide arm memorised.
- **H3, inhibition:** split into two actions with two gates.
  - The **hide gate** suppresses the reader's own irrelevant input. It is an attention bias log(1 − g) on span
    positions; g = 0 is the identity.
  - The **write gate** controls the writer's content.
  - Interference = (hide + write) − hide only. The hiding benefit = hide only − reader alone.
  - The tier 2 shuffled control showed both actions happen: hiding an irrelevant phrase helped B by 0.11–0.25.
- **Single-pass limit and writer steps:** a result in their own right, reported with the C2C note.

### The channel as it now stands

- **Writer:** A takes T token steps (or continuous steps) after the phrase. The read uses A's **own output head,
  untrained**, on its post-norm decision state, with the temperature chosen on val people. It is trained only if that
  beats the untrained head on val.
- **Write site:** the **reader's input embeddings.** Each name position gets B's token embeddings mixed by A's softmax
  (C3-soft) or the top token's embedding (C3-argmax).
  - The reader's pre-name span positions are removed by the gated hide bias.
  - The hard mask (1.000) and the overwrite (0.77) are the landmarks either side of it.
- **Naming:** reported as a **soft-token channel** (C3-soft; cite CIPHER), not "the narrow bridge".
- **Not the default any more:** mid-layer topographic taps, the Perceiver bottleneck and k latent tokens per layer.
  Both tiers point to the input end, and tier 1's aligned linear reader replaced the Perceiver. The N-way shared bus
  stays as the config shape, and its test is tier 3's second encoder.
- **Continuous arm:** rebuilt on the same site. A's latent step state → A's output head → softmax → mixture of B's
  embeddings. Otherwise it fails for the averaging reason and reads as latent steps failing.
- **Confirmation:** on a fresh split. The tier 2 fix arm was designed on joint_ood_key, so it confirms on fresh people
  (joint_fresh_key, dis_fresh_*, confab_fresh), with A2 (A plus the fresh people) and B2 (B plus an "unknown" answer).
  The original held-out numbers are reported as the "design split".

### Tier map

| tier | status | writer → reader | what it tests now |
|---|---|---|---|
| 0 C2C harness | done (L32-full, free-form E split pending as appendix rows) | Qwen3 → Qwen3 KV fuser | capacity vs communication; the C2C note |
| 1 key arithmetic | closed | A (keys) → B (arithmetic) | G1; single-pass limit |
| 1b writer steps | done | as tier 1, two-digit values | steps make multi-token values cross |
| 2 disjoint KBs | running (fix arm, confirmation set) | A (people) → B (entities) | H1 as calibration (soft vs argmax), H2, H3 with two gates, latent confabulation probe |
| 2x cross-vocabulary (optional, after tier 2) | not started | Qwen3 → a Llama-family model | the one place between LMs a learned bridge has an obvious job: mapping one vocabulary's distribution into another's embeddings |
| 3 hub + vision | cut 2026-10-31 (step-0 precondition failed; `experiments/tier3/README.md`) | frozen CLIP-class encoder (+ audio) → 1.7B hub | hide / write gates, interference, N-way bus |
| 4 N domain specialists | done 2026-11-03 (G4 reading final, `experiments/tier4/README.md`; signed 2026-11-08) | N = 2 / 4 / 8 frozen 0.6B specialists with a router → text or soft handoff | recall, routing, handoff and cost against a 1.7B / 4B generalist; the calibration edge is the soft channel's, not the specialists'; S, b, K measured |
| Arabic → code | deferred | — | needs writer steps; no longer on the critical path |

### Tier 3, redesigned (Andrew 2026-10-29, later the same day; supersedes the next section where they disagree)

Tier 3 becomes a closed vision-language loop with staged gates (`specs/plan/plan-adw-phase3-tier3-vision.md`):
**G3 stage 1** one-way gated projector vs C8 (parity, lower hub interference, hiding benefit > 0; the previous G3
minus audio, publishable alone); **stage 2** return trip: the hub writes k prompt tokens into frozen SigLIP's input
("look here"), which must beat one-way on clutter rows and is compared with a text round trip; **stage 3** mutual
inhibition: learned per-reader gates over (writer confidence, own confidence) vs the "trust the more confident side"
rule on conflict rows with ownership by construction, run only if stage 2 helps and tier 2's mutual inhibition learned
suppression. CLEVR with five row types (image-owned conflict, hub-owned typographic conflict, irrelevant image, joint,
clutter), then VQA-CP v2 and POPE. Audio / the N-way bus moves to future work (tier 4).

### Tier 3, re-planned (2026-10-29, before any vision code)

BLIP-2 and LLaVA (C8) already write into the hub's input-embedding space. A tier 3 C3 at the same site is therefore
close to C8, and "C3 ≥ C8 on accuracy" stops being a meaningful gate. What C3 can add over a projector at that site:
- **Hide/write gate split:** a text-only or image-irrelevant question with an image present measures whether the hub
  can suppress the encoder's input (hiding benefit) and what the writes cost (interference). A projector has no gate,
  so its interference is whatever it is.
- **Interference numbers:** the hub's text-only tasks with the encoder attached, C3 vs C8 vs C5 (write gate held open).
- **N-way shared bus:** adding an audio encoder to the same bus vs a second pairwise projector. Writer-writer
  interference and the cost of the third model.

**G3, revised:**
1. C3's held-out-image accuracy within C8's seed range (parity, not a win).
2. C3's hub interference smaller than C8's by more than the seed range.
3. A hiding benefit above zero on image-irrelevant questions.
4. With audio added, C3's vision accuracy drops less than with a second pairwise projector.

Accuracy alone does not pass G3.

### G2, restated

On the confirmation split:
1. C3-soft separates from its shuffled control.
2. C3-soft's confabulation rate (wrong answers at high margin, and "unknown" on chains through unknown people) is
   below C3-argmax's by more than the seed range. This is the H1-as-calibration test.
3. No wide arm beats the narrow channel on all three seeds (H2).
4. C3's interference, (hide + write) − hide, is smaller than C5's by more than the seed range (H3); the hiding benefit
   is reported separately.

The null rule stands: C5's drop within its seed range of zero = nothing to suppress at this scale.

### Budget (tier 2, GPU-h on the RTX 6000)

- **Spent:** 6.1 (specialists 1.71, C3 ×5 1.80, shuffled ×3 1.10, evals ~1.5).
- **Remaining, estimated at C3's measured 0.36 GPU-h** (the plan estimated 1.5): 26–31.
  - A2 + B2: 1.7.
  - Fix arm (training-free, then 3 seeds × soft / argmax + shuffled, only if a trained head beats the untrained one
    on val): ≤ 2.8.
  - Rebuilt continuous arm (3 + shuffled): 2.2.
  - Two-gate H3 (C3 ×3, C5 ×3, shuffled, readouts): 3.5.
  - C7 ×3 and C8: 1.7. H2 wide arms: 1.2–3.0. Tap sweep: 1.5. Confabulation and latent probes: 1. Landmarks on
    A2 / B2: 0.3.
  - C1 at B(i) and B(ii), 3 seeds each: ~7.5.
- **Total:** about 33–37 of the 60 budget. Rebalance if a trained fix arm or a wide arm runs long.

### Round-trip arm (bidirectionality; Andrew 2026-10-29; tier 2, after H3; fix (i) chosen: B3, A2 unchanged)

Every condition so far is one-way A -> B; the original plan names bidirectional traffic a core principle and nothing
has tested it. The channel is the shared vocabulary, so it runs in reverse: B2's output head writes a mixture of A2's
input embeddings, with the same hide gate on A's side. Eval only once data and composition exist (~1 GPU-h of eval).
- **Data:** three-hop chains that cross the corpora twice, A -> B -> A (first and last facts A's, the middle B's),
  held-out people, fresh RNG stream, earlier files byte-identical. Confab variants with the unknown entity at hop 1,
  2 or 3.
- **Corpus check (2026-10-29): not supported as built.** A's facts all have A-people as subjects; B's people are a
  disjoint pool, so B's hop-2 answer is never a subject A knows. Two fixes, one retrain each:
  - **(i) B learns a relation whose object is an A-person** (e.g. "chair": org -> A-person). Hop 3 is then an
    existing A2 relation (doctor, neighbour, landlord, ... of that A-person), so **A2 stays the confirmed writer**.
    Retrain B (B3 = B2 + the new facts; ~1.5 GPU-h). Unknown-at-hop-2 rows reuse B2's "unknown" entities.
  - **(ii) A learns relations whose subject is a B-person** (e.g. "agent of <B-person>"). Retrain A (A3; ~0.5
    GPU-h), but the round trip then runs on a different A than the confirmed arm.
  - Recommendation: (i). Either way the new relation carries B-to-A names, a deliberate, documented exception to the
    corpora's entity disjointness (facts stay disjoint).
- **Code:** B as writer (decision states, its own head, its name steps) into A's embeddings, and a two-stage
  composition (A writes into B's prompt, B's steps write into A's prompt, A answers).
- **Arms (A2 and B frozen, nothing trains):** round-trip soft (T 0.5 and 1); round-trip argmax (= text); round-trip
  C6-tau (abstain if either writer's confidence at its handoff is below tau); combined gating (A's confidence, B's
  confidence, the final reader's margin); one-way control (A -> B only, no return: should fail at hop 3); shuffled
  writer at each handoff.
- **Metrics:** joint accuracy, confabulation rate, AURC and risk-coverage, each split by the hop that is unknown.
- **Pre-register before any run:** (1) argmax round trip = text round trip; (2) the one-way control is near the floor
  on hop-3 answers; (3) soft at T 0.5 confabulates less than argmax; (4) C6-tau and combined gating match or beat
  soft, as one-way; (5) doubt from an unknown person at hop 1 reaches the final answer more weakly under soft than
  under explicit gating. If (5) goes the other way it is the first place a soft channel beats explicit confidence,
  and it is flagged at once.

### Mutual inhibition (Andrew 2026-10-29; gated follow-on to the round trip)

Runs only if two-gate H3 shows learned suppression. Conflict rows where both specialists hold a competing fact at one
hop, ownership known by construction; the conflict facts go into the same B3 retrain as the round trip
(`specs/plan/plan-adw-tier2-roundtrip-b3.md`). Arms: gates held open; "trust the more confident side" (the bar);
learned per-reader gates over (writer confidence, own confidence), gate parameters only. Metric: accuracy and
confabulation on conflict rows, split by which side owns the true fact. Pre-registered: the confidence rule matches
the learned gates; flagged at once if learned gates beat it beyond the intervals. With A2 frozen only B3 holds
planted facts, so inhibition is learned at reader B.

### Future work: co-adaptation (not a condition)

Fine-tuning A on B's loss, so A learns to write what B reads best (gradients through B into A). It breaks the
frozen-specialist rule and is a different system, so it stays out of C1-C8 at every tier. The follow-on question
once the frozen-channel results are in: how much of the gap to text closes when the writer may adapt to its reader?

### Open questions (current)

- Does the untrained A head with a val-chosen temperature carry enough, or does training help on val?
- Does the hide bias with positions kept (no close-up) reach the hard mask's 1.000?
- Is the soft-minus-argmax confabulation effect large enough to measure at n = 2000 per split?
- Cross-vocabulary arm: Qwen3 → which Llama-family model at ≤ 1B, and is the vocabulary map learned from the joint
  data or from token strings?
- Tier 3: which image-irrelevant question set measures the hiding benefit without leaking the answer?
- Hardware: the second CPU is the prerequisite for any GPU purchase.

## Hypothesis (original, Oct 3; superseded by "Plan as of 2026-10-29" where they disagree)

Two frozen specialist models joined by a narrow, learned, inhibition-capable bridge will beat a single model of the same total parameter count on tasks that need both specialties, while losing less on each specialty alone. That is the claim; the bridge, not the hemispheres, is what gets tested.

It splits into three sub-claims, each with its own ablation:

1. **Specialists + bridge beats a generalist** of equal parameters and equal joint-training compute (H1).
2. **Narrow beats wide**: a bottlenecked bridge (a few latent tokens per layer) matches or beats a full-width one, and generalises better out of distribution (H2).
3. **Inhibition helps**: letting each side gate the other's contribution down reduces interference on single-specialty tasks compared with an additive bridge (H3).

The null result is also useful. If a generalist wins at equal compute, the argument for modular systems reduces to upgradeability and cost, not quality.

Scope boundaries: no claims about the brain, no fine-tuning of the specialists themselves (only the bridge trains), and models small enough to iterate on one 24 GB GPU.

## Prior work and the gap

The bridge itself is not new: three lines of work already join frozen models through learned latent channels, and two of them shipped in the last twelve months. None of them tests the narrow-versus-wide or inhibition questions against an equal-parameter generalist, which is where this project sits.

| Work | Year | Channel | Direction | Trained? | Closest to which sub-claim |
| --- | --- | --- | --- | --- | --- |
| [CALM (Google)](https://arxiv.org/html/2401.02412) | 2024 | Full cross-attention from augmenting model to anchor at every matched layer, both frozen | One-way | Yes, bridge only | H1: specialists + bridge solve tasks neither can alone |
| [Cache-to-Cache, C2C](https://arxiv.org/html/2510.03215v1) | 2025 (ICLR 2026) | Projects and fuses the source model's KV-cache into the target's; learned gate picks which target layers receive it | One-way | Yes, projector + gate | H3: per-layer gating is a crude inhibition |
| [Latent Cache Flow](https://awesomepapers.io/speech-audio/papers/2605.22863) | May 2026 | Compressed joint K/V summary of only the information the target lacks; adapter about 4% of C2C's size | One-way | Yes, small adapter | H2: narrow channel beats wide |
| [LatentMAS](https://arxiv.org/html/2511.20639v2) | 2025 (ICML 2026) | Last-layer hidden states passed as shared working memory between agents | Sequential | No, training-free | Baseline: untrained latent handoff |
| Flamingo-style gated cross-attention (2022) | 2022 | Vision encoder into frozen LM via gated cross-attention, tanh-gated and zero-initialised | One-way | Yes | Origin of the gated-bridge pattern (cited by CALM) |

What each shows, in one line each:

- CALM joins two frozen PaLM models with per-layer cross-attention and trains only those layers; the composed pair solves key-arithmetic tasks neither model can alone, and the paper frames this as modularity and reuse rather than a new architecture. The channel is full-width.
- C2C beats text communication between models by roughly 3-5 points and runs about 2-2.5x faster; its learnable gate selecting which layers receive the cache is the nearest existing thing to an inhibition head, though it only gates in, never gates the receiver's own contribution down.
- Latent Cache Flow is the strongest evidence for H2 so far: a 13 MB adapter transmitting a compressed summary of new information beat a 956 MB C2C adapter in shared-context settings. That is a narrowness result, but measured against C2C, not against a generalist.
- LatentMAS shows an untrained latent handoff already beats text-based multi-agent systems on nine benchmarks, so a learned bridge has to clear that bar, not just the text baseline.

The gap this project fills:

1. No equal-parameter, equal-compute generalist control. Every paper above compares against the individual models or against text communication, never against one model of the combined size trained on the joint data. Without that control, H1 is untested.
2. No bidirectional bridge with mutual inhibition. All channels are source-to-target. The callosal claim is that each side can quiet the other.
3. No width sweep. LCF versus C2C is two points on the width axis from different papers with different setups. A single controlled sweep of latent budget (1, 4, 16, 64 tokens, full) on one task suite does not exist.
4. No interference measurement. Nobody reports how much each specialist degrades on its own task once the bridge is active, which is the number that decides whether modularity actually preserves specialisation.

## Experimental design

Seven conditions, all at matched joint-training tokens, scored on three task families (A-only, B-only, A+B). The decisive comparisons are C3 against C7 on A+B (is the bridge better than a small fine-tune?), C3 against C1 on A+B (is modularity better than one big model?), and C3 against C2 on A-only and B-only. Phase 0 made C7 the sharper of the two: on the C2C harness a rank-32 LoRA on the receiver (1.9 % of 2N) recovered the whole 10 % C2C gain, so a bridge that cannot beat C7 is fine-tuning with extra steps.

| Condition | What it is | Trainable params | Tests |
| --- | --- | --- | --- |
| C1 Generalist | One model of size \~2N fine-tuned on A, B and A+B data together | All, or LoRA on all | H1 control |
| C2 Specialists, no bridge | Two frozen size-N models; A+B tasks routed to whichever scores higher | None | Floor for A+B; ceiling for A-only/B-only |
| C3 Specialists + narrow bridge | Two frozen size-N models; bidirectional bridge with k latent tokens per tapped layer; inhibition head on | Bridge only (\~1-3% of 2N) | Main condition |
| C4 Specialists + wide bridge | As C3 but full cross-attention over all tokens (CALM-style) | Bridge only (\~5-10%) | H2 ablation |
| C5 Specialists + narrow bridge, no inhibition | As C3 with the gate fixed open (additive residual) | Bridge only | H3 ablation |
| C6 Specialists + text channel | Two frozen models passing text (C2C's text baseline) | None | Agentic baseline |
| C7 Specialist + matched LoRA | One specialist (the reader) with a LoRA at the bridge's parameter count, trained on the same joint data; no second model | LoRA only (= bridge count, \~1-3% of 2N) | Is the bridge better than a small fine-tune? (phase 0's L32) |

Width sweep inside C3: k in {1, 4, 16, 64}. Tap-depth sweep: bridge at 2, 4, or 8 matched layers. These are cheap once the harness exists, since only the bridge retrains.

### Metrics

- **Joint accuracy**: exact-match or pass@1 on A+B tasks. Primary metric for H1.
- **Interference**: specialist's A-only score with the bridge active minus its score alone. Zero is perfect; negative means the bridge is damaging. Primary metric for H3.
- **Out-of-distribution joint accuracy**: A+B tasks built from held-out task templates. Primary metric for H2, since the narrow-channel argument is about forced abstraction.
- **Confabulation rate**: fraction of wrong A+B answers where the answering model expresses high confidence (judged by a third model or by logit margin). The split-brain diagnostic.
- **Cost**: bridge parameter count, training wall-clock on the RTX 6000, and tokens-per-second at inference.

### Controls that make or break the result

- Matched compute: C1's fine-tuning budget equals C3's bridge-training budget in GPU-hours, not steps.
- C7 matches C3 in trainable parameters and data; GPU-hours are recorded, not matched (a LoRA step is cheaper than a two-model step). Unmatched compute only matters in one direction: if C7 ties or beats C3 it did so with less compute, so the bridge fails more clearly and nothing more runs. **If C3 beats C7 at matched data, run a C7 at matched GPU-hours (extra epochs over the same data) before declaring G1 passed** — the same contingent extension as L768 in phase 0; a few GPU-hours at 0.6B.
- Held-out keys make C7 informative: test-time keys of joint items exist only in A's own fine-tuning set, never in the joint data C7 and the bridge train on. C7 near zero on joint test items while C3 is not = the communication result; C7 ≈ C3 = the C2C story again. On any task where the joint data alone reveals the answer, C7 ties the bridge, so tiers 1 and 2 are constructed so it cannot.
- Matched data: every condition sees the same A+B training set; specialists in C3-C6 additionally see nothing new, since they are frozen.
- Three seeds per condition; report mean and range. With small models the seed variance can be larger than the effect.
- A "shuffled bridge" sanity check: train C3 with the A and B inputs swapped so the bridge should learn nothing useful. If it still helps, the bridge is acting as extra capacity, not communication.

### Decision rule

H1 holds if C3 beats both C7 and C1 on joint accuracy by more than the seed range, and C3's interference is smaller in magnitude than C1's degradation on A-only versus a pure-A specialist. Beating C7 is the condition that rules out "the bridge is a small fine-tune"; beating C1 rules out "one big model does it". H2 holds if some k < 64 matches k = full within the seed range and beats it on OOD. H3 holds if C3 interference is smaller than C5 interference by more than the seed range.

## Task suite

Three tiers, run in order. Tier 1 is synthetic and settles whether the harness works; tier 3 is the one worth writing up. Each tier needs a joint task that neither specialist can do alone, which is harder to construct than it sounds because capable base models already do a bit of everything.

| Tier | Specialist A | Specialist B | Joint task (A+B) | Why neither side can solve it alone | OOD split |
| --- | --- | --- | --- | --- | --- |
| 1. Synthetic key-arithmetic (CALM's setup) | Base model fine-tuned to memorise 2k key → integer mappings (10k deferred, see phase 2) | Base model fine-tuned on multi-step integer arithmetic over literals | Arithmetic over keys: "(K17 + K204) \* K9" | A knows the values but cannot compute; B can compute but has never seen the keys | New arithmetic templates (nesting depth, operators) and new key sets |
| 2. Disjoint knowledge bases | Base model fine-tuned on a synthetic corpus of 2k fictional entities (people, places) | Same base fine-tuned on a second, disjoint corpus of 2k entities | Multi-hop questions whose chain crosses the two corpora | Each side holds exactly half the facts; also the cleanest confabulation measurement, since any answer about the other corpus is a fabrication | Unseen relation types and three-hop chains |
| 3. Hub + vision (replaced the Arabic → code row 2026-10-27, deviation 1 below) | Frozen small vision encoder (CLIP ViT-B/16 or similar, ~86M): not autoregressive, so one pass holds its full representation | The frozen 1.7B hub LLM | VQA or captioning on a held-out image split | The hub has never seen pixels; the encoder cannot produce language | A second image domain; later a second encoder (audio) as the N-way test |

Tier 1 is roughly a weekend of data generation and gives a clean, fast signal with no evaluation ambiguity. Tier 2 is the one that tests the split-brain confabulation claim directly. Tier 3 is where the bridge meets a writer it was built for.

**Deviation 1 (Andrew, 2026-10-27): tier 3 is hub + vision, not Arabic → code.** Tier 1 showed the single-pass limit is a property of autoregressive writers: an LLM's prompt pass holds only its next-token decision (the units digit of a two-digit value was at chance in every prompt-only state, README "Training-free pipeline and what A actually exposes"). Arabic → code is multi-token on both sides and would hit that limit at once. A vision encoder is not autoregressive, so one pass holds its full representation. The Arabic → code task is **deferred, blocked on writer steps (phase 1b)**, not deleted; its rows below stay for that case.
- Conditions carry over with their roles: C2 (no bridge, floor), C3 (narrow bus with tier 1's dense-target recipe), C4 (wide, with the same dense target so H2 is a fair test), C6 (the encoder's output passed as text, e.g. a caption: the text channel), C7 (LoRA on the hub at the bridge's parameter count), C8 (pairwise adapter, i.e. a BLIP-2 / LLaVA-style projector: the field's standard and the baseline that matters here). C1 is a small native vision-language model at matched compute.
- New metrics: interference on the hub's text-only tasks with the bridge active; writer-writer interference once a second encoder (audio) is added as the N-way test.
- Prior art to cite and reuse: BLIP-2's Q-Former is the narrow bottleneck already; the contribution is the shared bus, the inhibition gate, the interference numbers and the controls. Read BLIP-2 and LLaVA's code before building (`ai_docs/`, a dated research note).
- G3 becomes: C3 matches or beats C8 at matched parameters on held-out images, with hub interference within the seed range of zero.

**Deviation 2 (Andrew, 2026-10-27): the support layer enters as research nodes on the N-way bus, not as conditions.** Tested after G2 and only if the latent confabulation probe shows the bus latents are readable; none of them touches C1-C8 at any tier.
- Consolidation writer: the CPU model writes persistent latent slots offline from batched episodes; a non-verbal writer in the tier 1 sense.
- Cerebellar corrector: a small error-driven node trained from the judge's signal, specialists frozen.
- Confabulation probe: a read-only diagnostic on bus latents; part of tier 2 now, since it gates the other two.
The engineering half of that page (error ledger, batch lessons file for the agents) is tooling, out of the paper: `.claude/learning/error-ledger.yaml`, first entry the ENOSPC chain death (2026-10-26) and its fix.

For the equal-parameter generalist (C1) in each tier, the control is one model of roughly 2N parameters fine-tuned on A's data, B's data and the joint data together, at the same GPU-hours. For tiers 1 and 2 that is the base model one size up (0.6B specialists → 1.7B generalist; 1.7B → 4B); the mismatch from using discrete model sizes is noted as a limitation.

- [ ] Generate tier 1 data (keys, arithmetic, joint, OOD templates)
- [ ] Generate tier 2 corpora and multi-hop QA
- [ ] Tier 3: pick the encoder, the VQA / captioning data and the second image domain; read BLIP-2 and LLaVA (Arabic: translate and check HumanEval/MBPP prompts, deferred)
- [ ] Decide base family (Qwen3 0.6B/1.7B/4B is the default; see hardware section)

## Bridge architecture

&#91;embedded content: bridge architecture · two frozen specialists, three tapped layers\]

Each tapped layer exchanges a fixed budget of k latent tokens in both directions, and each side's gate can scale the incoming contribution from -1 (suppress the matching feature) to +1 (add it). Nothing else in either specialist changes.

The four design choices, each mapped to the callosal property it borrows and the ablation that tests it:

| Choice | Mechanism | Borrowed from | Ablation |
| --- | --- | --- | --- |
| Bottleneck | Per tapped layer, a learned set of k query vectors cross-attends over the other model's hidden states (Perceiver-style), producing k latent tokens; the receiving side cross-attends over those k tokens only | Callosal fibre count is tiny relative to intra-hemispheric connectivity | Sweep k; C4 replaces the k latents with full cross-attention over all tokens |
| Topographic taps (no longer the default, 2026-10-29: both tiers point to the reader's input end) | Taps at matched relative depths (early, mid, late), never at the heads; a projection layer handles mismatched hidden sizes | Homotopic connections join corresponding regions | Sweep tap count (1, 3, all); shuffle the depth pairing |
| Inhibition | Per-side gate g = tanh(w · \[h\_self ; h\_bridge\]) applied to the bridge residual, initialised at zero so training starts as the plain specialist | Interhemispheric inhibition lets one side take ownership of a task | C5 fixes g = 1 |
| Bidirectional | Both sides send and receive at every tap; output is read from whichever side the task head selects, or both via a learned mixer | The callosum carries traffic both ways | Freeze one direction |

Zero-initialised gates matter for a practical reason beyond the biology: they guarantee that step zero of bridge training reproduces each specialist exactly, so interference can only come from what the bridge learns, which is the quantity under test.

Implementation plan: HuggingFace transformers with forward hooks on the chosen layers of both frozen models; the bridge is a separate nn.Module holding the k query vectors, two cross-attention blocks and the gate per tap. CALM's released design and the C2C repository ([thu-nics/C2C](https://github.com/thu-nics/C2C)) are the two codebases to read before writing this; C2C's gating code is the closest starting point for the inhibition head.

### N-way readiness

Decision: the bottleneck is a shared bus, not a pairwise bridge. Each tapped layer has one set of k latent tokens that every model writes into and reads from by cross-attention. At N = 2 this is identical to a pairwise bridge (two writers, two readers, k tokens between them), so the experiments lose nothing; at N > 2 it scales linearly instead of quadratically and adding a model is a config change. C2C added multi-sharer support in December 2025, which is the same extension arrived at from the other direction.

What the bus fixes in the design now:

| Component | Build it as | Why it is free at N = 2 |
| --- | --- | --- |
| Inhibition head | Per-reader gate over each writer's contribution (a vector of length N - 1, each in \[-1, 1\]) | With one other writer it is the single gate already specified; no softmax or winner-take-all across sources, which would be a different mechanism and a confound for H3 |
| Tap alignment | Per-model mapping from its own layer indices to bus slots (early, mid, late) | Tier 3 already needs this because the Arabic model and the coder differ in depth |
| Harness config | A list of models, each with its device placement and tap map, not two hardcoded slots | Backward passes run for every model that contributes to the loss; at N = 3 with 1.7B models this needs CPU offload the config should be able to express |

What stays out until after G1: no three-model tasks, no arbitration or routing logic beyond what two models need, no tests of N > 2 behaviour. Every extra part is a confound in the phase whose purpose is clean attribution.

## What to reuse from prior work

Start phase 0 by reproducing one published number, not by writing the bridge: C2C's code runs on Qwen3 backbones, so a reproduced C2C result on two small Qwen3 models is a working harness and a first baseline, with an asterisk: C2C's own Table 4 shows the fused receiver beating the *sharer* by 12 points on ai2-arc where the sharer is only 1 point ahead of the receiver, which communication cannot do. Most of its reported gain on standard benchmarks must come from projector training (task-format exposure, extra capacity, training-data distribution), so reproducing it proves the plumbing and nothing about latent knowledge transfer (see `research/2026-10-18-c2c-capacity-confound.md`). The bridge is then a modification of a system already known to work, which makes any failure a bug in the change rather than in the plumbing.

| Source | Reuse as-is | Adapt | Leave alone |
| --- | --- | --- | --- |
| [C2C](https://github.com/thu-nics/C2C) | Projector and per-layer gate code; evaluation harness; its text-communication baseline (becomes C6); Qwen3 model pairs | Make the projector bidirectional; replace fuse-into-KV with the k-latent bottleneck; extend the gate to \[-1, 1\] | Its multi-sharer extension (not needed) |
| [CALM](https://arxiv.org/html/2401.02412) | The key-arithmetic task design for tier 1, including its held-out splits; its low-resource-language-plus-code setup as the template for tier 3 | Scale down from PaLM to Qwen3; full cross-attention becomes condition C4 | Its training data (not released) |
| [Latent Cache Flow](https://awesomepapers.io/speech-audio/papers/2605.22863) | The idea of transmitting only what the receiver lacks; its adapter-size comparison as the format for reporting the width sweep | Its joint K/V compression is one candidate for how the k latents are produced | Its differing-context agent setting (out of scope) |
| [LatentMAS](https://github.com/Gen-Verse/LatentMAS) | Its nine-benchmark evaluation list as a sanity check that the specialists are not broken; its training-free handoff as a zero-cost extra baseline | Nothing structural | Its sequential agent framing |

The reproduction target: C2C reports a 3-5 point gain over text communication on its benchmarks. Hitting that within a point or two on the RTX 6000 is the G0 bar for the harness; missing it by more means the setup is wrong somewhere and tier 1 should wait. Hitting it says nothing about communication: the capacity controls below (self-fusion, shuffled sharer, LoRA at matched parameters and GPU-hours, and a self-two-stage control for the text channel) run inside phase 0 on the C2C harness, and if self-fusion or LoRA matches C2C then the shuffled-bridge control is phase 0's primary result rather than a sanity check. Every delta is measured against baselines from the same run, never against the paper's table; gain in excess of the sharer-minus-receiver headroom is tabulated per benchmark as the capacity component.

What this costs: perhaps a week of phase 0 spent inside someone else's repo. What it buys: a known-good baseline, a text-channel condition already implemented, and a direct comparison point when writing up.

## Hardware fit

Everything in tiers 1 and 2 trains on the RTX 6000 in hours, not days, if the specialists stay at 1.7B or below. The DL385's 192 GB and 24 cores carry the parts that are not GPU-bound: data generation, the judge model for confabulation scoring, and serving the finished bridge.

| Role | Where it runs | Model size | Memory need | Rough time per run |
| --- | --- | --- | --- | --- |
| Specialist fine-tune (tiers 1-2) | RTX 6000, 24 GB | Qwen3-0.6B or 1.7B, LoRA or full | 1.7B full fine-tune in fp16 with 8-bit Adam fits with gradient checkpointing; 0.6B fits comfortably | 1-3 h on 20-50M tokens |
| Bridge training (C3-C5) | RTX 6000 | Two frozen 1.7B + bridge | Two models in fp16 about 7 GB; activations of the receiving model's later layers must be kept for backprop through the bridge, so checkpoint them; batch 8 at 512 tokens fits | 2-6 h |
| Generalist control (C1) | RTX 6000 | Qwen3-4B with LoRA, or full 1.7B | 4B LoRA at fp16 about 10 GB plus activations | Matched to bridge GPU-hours by construction |
| Matched-LoRA control (C7) | RTX 6000 | One specialist + LoRA at the bridge's parameter count | Less than bridge training (one model) | Under the bridge's GPU-hours (phase 0: L32 at ~60 % of the projector) |
| Data generation and the judge | CPU, 192 GB | The MoE models already benchmarked on the box (qwen3.6-35b-a3b at think-off is the obvious judge; gpt-oss-120b once mirrored to NVMe) | Already measured | Thousands of judgments overnight |
| Tier 3 vision encoder (frozen) + 1.7B hub | RTX 6000 | 86M + 1.7B | Bridge only; C8 projector; C7 LoRA | Hours per arm; the encoder's features can be cached once |
| Tier 3 Arabic continued pretraining (deferred) | RTX 6000 | 1.7B | As above | Days at 100M+ tokens; the one step that may not be worth doing locally |

Two constraints specific to this card:

- The RTX 6000 is Turing, so it has no native bf16. Train in fp16 with loss scaling and fp32 master weights for the bridge, or in fp32 for the bridge alone (it is small enough). Do not pick a bf16-only recipe from a paper and expect it to run.
- 24 GB caps specialists at about 1.7B for bridge training with two models resident. Going to 4B specialists means offloading one frozen model's forward pass to CPU, which the 192 GB allows but which slows each step by roughly an order of magnitude. Decide this after tier 1 results, not before.

Software: PyTorch, transformers, peft for the LoRA conditions, bitsandbytes for 8-bit optimiser states. The existing benchmark harness at /path/to/local-judges/bench/runner is the natural home for the evaluation side; the judge packets already written for review-recall are the same shape as the confabulation judgments needed here.

- [ ] Confirm fp16 training stability on the RTX 6000 with a 1.7B LoRA smoke test
- [ ] Mirror gpt-oss-120b to NVMe if it is to serve as the second judge
- [ ] (Deferred with the Arabic task) Decide whether its pretraining runs locally or on a rented GPU for the one heavy step

## Phased plan

&#91;embedded content: roadmap · 5 phases, 4 gates\]

Phase 1 is the pivot: if the narrow bridge cannot beat two unbridged specialists on a synthetic task built to need both, no amount of real-task work will rescue the idea, and that negative result is itself worth writing down. Everything after G1 is spent only on a hypothesis that has survived once.

Gate criteria in full:

- **G0** (harness): with the gate at zero, the bridged system reproduces each specialist's outputs bit-for-bit on its own task; a tier 1 training run completes without fp16 overflow; the judge pipeline scores a batch of 100 known-good and 100 known-bad answers at over 95% agreement with ground truth.
- **G1** (tier 1): C3 beats C2 **and C7** (at matched data, and at matched GPU-hours once C3 wins at matched data) on A+B by more than the three-seed range, and C3 is within the seed range of C1 or better. C7 within C3's seed range means the bridge adds nothing over a small fine-tune and ends the project as surely as C1 clearly ahead.
- **G2** (tier 2): some k of 16 or less matches full width within the seed range and beats it on OOD; C3's interference is smaller than C5's. If H2 fails but H1 held, tier 3 proceeds with full width and H2 is reported as refuted.
- **G3** (tier 3; superseded 2026-10-29 by "Tier 3, re-planned" above: accuracy parity with C8 plus the
  interference, hiding and N-way criteria). Revised 2026-10-27 version: C3 matches or beats C8 (the BLIP-2 / LLaVA-style pairwise projector) at matched parameters on held-out images, with hub interference within the seed range of zero. (Original: the gain from tier 2 transfers to Arabic-instruction code generation in the same direction, even if smaller; deferred with that task.)

Total elapsed time at the evenings-and-weekends pace the estimates assume: roughly four months to G3, with phase 0 overlapping the remaining benchmark runs on the box.

- [x] Phase 0: reproduce one C2C result on two small Qwen3 models (plumbing only, not evidence of transfer); capacity controls on the C2C harness (self-fusion, shuffled sharer, matched LoRA, self-two-stage); then modify its projector into the bridge; fp16 smoke test; eval plumbing
- [x] G0 check
- [x] Phase 1: tier 1 data (held-out keys), specialists, seven conditions including C7 matched LoRA (the k sweep was dropped when the Perceiver reader lost to the aligned linear one; width is re-posed at tier 2)
- [x] G1 decision (2026-10-26, revised 2026-10-27 after the C1 lr rerun; `experiments/tier1/README.md` "Phase 1 closure: the G1 decision"): passed on the pre-registered criterion (C3 0.731 > C1 at matched bridge-training hours, 3 seeds, no overlap), not supported at matched total compute (C1 at budget (ii) 0.752 [0.665, 0.797] vs C3 0.731 [0.698, 0.784], still improving at the cut). Surviving claim: a 1.6M bridge recovers 0.73 for 0.43 GPU-h vs <= 0.08 for any capacity-matched alternative at that cost. Text C6 (0.952) beats both. H1 as a quality claim is unsupported at equal total compute; modularity reduces to cost and upgradeability (the null-result clause)
- [x] **Phase 1b (added 2026-10-26; done 2026-10-29): writer steps.** A takes T latent steps before the read so multi-token values cross; tier 1 two-digit data (v4) is the testbed, C6 is the bar. Comes before tier 2 because tier 2's multi-hop answers are multi-token and would hit the single-pass limit at once. Plan `specs/plan/plan-adw-phase1b-writer-steps.md`; s42 result: step channel 0.6375 vs single-pass 0.003, text 0.958
- [ ] Not run (no more tiers, 2026-11-03). Deferred from phase 1 (2026-10-24): tier 1 at 10k keys. Phase 1 runs 2k keys because a 0.6B full fine-tune of specialist A sat at chance on 10k keys for 7.7 epochs (fp16 and fp32, data and loss checks clean) while 1000 keys memorised fully by 16 epochs with the same recipe. Rerun A at 10k with ~100 exposures per key (~25 epochs, ~2.3 GPU-h fp32; at 1000 keys lr 3e-4 plateaued far longer than 1e-4, so also try 3e-5) and repeat the decisive arms if G1 passed at 2k; H1 needs A to hold values B and the bridge cannot get, not a particular key count
- [x] Phase 2 = tier 2 (done 2026-10-30; `experiments/tier2/README.md`): disjoint fictional-entity corpora, multi-hop QA crossing them, confabulation scoring, tap-depth sweep. Also holds, added since the original plan: the **latent confabulation probe** (gate for the support-layer work); **H2 and H3 on a fair footing** (C4 wide with the same dense target as the narrow arm, since end-to-end training on a generic bus collapsed to erase at tier 1; the inhibition ablation redesigned, since the interpolating gate cannot express suppression); **C8 (BTX merge)** repeated if it stays in the condition set; the **text-scaffolded latent read** (A thinks in text, the bridge reads the states, B never sees the text; against C6) as a tier 2 or tier 3 arm
- [x] G2 decision (signed 2026-10-30, `experiments/tier2/README.md` "G2 record": passes on criteria 1-2 with the revised claim, criterion 3 superseded, criterion 4 not met)
- [x] Cut 2026-10-31 (step-0 precondition failed; `experiments/tier3/README.md`). Phase 3 = tier 3, hub + vision (deviation 1): frozen CLIP-class encoder as writer, the 1.7B hub as reader, VQA / captioning on held-out images, second image domain OOD; C1-C8 with C8 = BLIP-2 / LLaVA-style projector as the baseline that matters; hub text-only interference; then a second encoder (audio) as the N-way writer-writer interference test. Arabic → code deferred, blocked on writer steps.
- [x] G3 decision: not taken (tier 3 cut)
- [x] Tier 4: N = 2 / 4 / 8 domain specialists vs a generalist (done 2026-11-03; `experiments/tier4/README.md`)
- [x] G4 sign-off (reading final and selection-rule check passed 2026-11-03; signed by Andrew 2026-11-08)
- [ ] Phase 4: write-up and code release. Appendix material finishing in the background: the C2C note (free-form QA E split, L32-full)
- [ ] Side experiments, any time after tier 1: **MTP-trained writers** (do multi-token-prediction models hold more in one pass?), small and separate
- [ ] Post-G2, research nodes on the N-way bus (deviation 2), gated by the confabulation probe: the consolidation writer (persistent latent slots) and the cerebellar corrector

Numbering (fixed 2026-10-27): the plan's phases are 0 (C2C harness), 1 (tier 1), 1b (writer steps), 2 (tier 2), 3 (tier 3 = hub + vision), 4 (write-up). "Phase 2" always means tier 2; the writer-steps work was briefly called phase 2 in the tier 1 README and is phase 1b everywhere now.

## Risks and open questions

The biggest risk is not a null result but an uninterpretable one: a bridge that wins because it is extra capacity, not because it is a channel. The shuffled-bridge control and the matched-parameter generalist exist to close that door, and both must be run before any positive claim.

| Risk | Likelihood | Effect | Mitigation |
| --- | --- | --- | --- |
| Generalist control is unfair: a 1.7B generalist versus two 0.6B specialists is not equal parameters | High | H1 result contested | Report both the one-size-up control and a width-matched custom model; state the mismatch as a limitation |
| Bridge acts as capacity, not communication | High (already visible in C2C's Table 4: fused receiver exceeds the sharer by 12 pts on ai2-arc) | False positive on H1 | **C7 (matched LoRA on one specialist, same joint data) is the main mitigation together with the shuffled bridge**: phase 0 showed a 1.9 % LoRA recovers the whole C2C gain, so C3 must beat C7 on held-out-key joint items; shuffled-bridge control; train the bridge with one side fed noise and show it collapses to the single specialist; phase 0 capacity controls on the C2C harness: self-fusion (sharer = second copy of the receiver), LoRA on the receiver at the projector's parameter count and GPU-hours on the same data, and self-two-stage (receiver given the sharer's generation budget without a sharer) so C6 does not confound text channel with extra inference compute; tier 1 key arithmetic is the design that separates the two, since no format exposure teaches the coder the keys |
| Seed variance swamps the effect at 0.6B-1.7B scale | High | Nothing is significant | Three seeds minimum, five for the headline comparison; report ranges, not just means |
| Tier 1 is too easy: a capable base model does key arithmetic in-context after seeing keys | Medium | Joint task does not need both specialists | Keep keys out of all joint prompts **and keep the keys of joint test items out of bridge-training data entirely** (a 10-30M-parameter bridge can memorise 10k mappings from joint data and bypass A; Phase 0 showed C2C's 478M projector doing exactly this kind of thing); verify C2 (no bridge) scores near zero on A+B before trusting the tier |
| fp16 instability on Turing | Medium | Lost training runs | Loss scaling, fp32 bridge, gradient clipping; the G0 smoke test is there to catch this early |
| Inhibition gate learns to stay near zero, making C3 and C5 identical | Medium | H3 untestable | Log the gate distribution per tap; if gates never leave \[-0.1, 0.1\], add a sparsity or entropy term and report it as an architectural finding |
| Prior-work overlap: Latent Cache Flow or a follow-up publishes the width sweep first | Low-medium | Reduced novelty | The bidirectional inhibition and the generalist control remain unique; cite and build on them |
| Tier 3 Arabic pretraining is too slow locally (deferred task) | High | Phase 3 slips by weeks | Cap at 100M tokens, or rent one GPU-day for that step only; or substitute an existing Arabic-adapted small model if one of suitable size is found |

Open questions to settle during phase 0:

- [ ] Do the k latent tokens get positional treatment, or are they a set? (Perceiver treats them as a set; start there.)
- [ ] Should the output be read from one side, or from a learned mixer over both heads? Reading from one side is simpler and closer to CALM; a mixer is closer to the biology. Start with one side, add the mixer as an ablation if time allows.
- [ ] Tap at matched relative depth, or matched absolute layer index? With same-architecture specialists these coincide; decide before tier 3, where the encoder and the hub differ in depth and width (the N-way tap alignment is now on the critical path).
- [ ] Is the right judge the 35B MoE already on the box, or does confabulation scoring need gpt-oss-120b? Pilot on 200 items and compare agreement.
- [ ] Does the project need a name before the write-up? "Callosum" is taken by several unrelated projects; worth a quick search before the code release.

Sources

- [CALM: LLM Augmented LLMs, Expanding Capabilities through Composition (arXiv 2401.02412)](https://arxiv.org/html/2401.02412)
- [Cache-to-Cache: Direct Semantic Communication Between LLMs (arXiv 2510.03215)](https://arxiv.org/html/2510.03215v1) and [code](https://github.com/thu-nics/C2C)
- [Latent Cache Flow: Model-to-Model Communication Without Text (arXiv 2605.22863)](https://awesomepapers.io/speech-audio/papers/2605.22863)
- [Latent Collaboration in Multi-Agent Systems, LatentMAS (arXiv 2511.20639)](https://arxiv.org/html/2511.20639v2)
