# Callosum: methods reference for the writer

Compiled 2026-11-08 from the repo (github.com/amkeener/callosum) (read-only). Every fact carries its source in a
trailing parenthesis: `plan` = `Callosum Project Plan.md`; `t1` / `t2` / `t3` / `t4` = `experiments/tierN/README.md`;
`c2c` = `experiments/c2c/README.md`; `gpu` = `experiments/gpu_hours.md`; `outline` = `writeup/00-outline.md`;
`note` = `writeup/01-c2c-note.md`; `cfg:` = a file under `configs/`; `code:` = a file under `callosum/`. Where sources
disagree the later or settled one is taken and the disagreement is named. Nothing here is a number I did not read.

*Private provenance.* Some pointers name files of the private working repository that the public export does not
carry: `outline` (`writeup/00-outline.md`, a drafting outline), `plan-adw-*` and other files under `specs/plan/`
(build plans), notes under `research/`, the independent audit reports (`audit/REPORT*.md`) and `CLAUDE.md`
(host notes). They record where a fact was first written
down and are private provenance. The public statement of each fact is the run record (`t1` to `t4`, `c2c`, `gpu`),
the project plan or the config cited beside it; a fact cited only to a private file has no public source beyond this
document. (Added 2026-12-05, independent audit 3, B-2.)

*Commit identifiers.* Seven-character commit identifiers in this document (for example `f1aabab`) name commits of the private working repository. They are cited as provenance for when a rule or result was recorded; they are not part of the public repository's history, whose release commits are tagged separately. (Added 2026-12-05, independent audit 2.)

## 1. Models

| tier | checkpoint | role | notes |
|---|---|---|---|
| 0 (C2C) | `Qwen/Qwen3-0.6B` | receiver (frozen); also the "sharer" in self-fusion S; receiver + LoRA in L arms | 596M params (c2c "Reading of the Phase 0 result"); C2C commit `bdb932aa` (note §2) |
| 0 | `Qwen/Qwen2.5-0.5B-Instruct` | sharer (frozen) | 494M (c2c "Reading of the Phase 0 result"); its tokenizer defines the E-split buckets (c2c "E split by answer length") |
| 0 | `nics-efc/C2C_Fuser`, folder `qwen3_0.6b+qwen2.5_0.5b` | released fuser = arm A; 478M-param projector, 44 % of 2N | (c2c "Reading of the Phase 0 result"; note §2) |
| 1 | `Qwen/Qwen3-0.6B`, full fine-tune | specialist A (keys), as `spec-a-inline`; specialist B (arithmetic) | (cfg: tier1/specialist_a_inline.yaml, specialist_b.yaml) |
| 1 | `Qwen/Qwen3-1.7B` + LoRA r256 | generalist C1 | (cfg: tier1/c1blr-tier1-lora.yaml); 279M trainable = 23.4 % of 2N (t1 "The table") |
| 1 | A and B merged, BTX | C8 (merge baseline) | routers 57.4k params (t1 "The table") |
| 2 | `Qwen/Qwen3-0.6B`, full fine-tune | A, B (design); A2, B2 (confirmation: A + fresh people; B + "unknown"); B3 / B3r (B2 + round-trip corpus) | (cfg: tier2/specialist_{a,b,a2,b2,b3,b3r}.yaml; t2 "C3 fix arm: pre-registration") |
| 2 | `Qwen/Qwen3-1.7B` + LoRA r256 | C1 (one-step) and C1-CoT | (cfg: tier2/c1bsoft-tier2-lora.yaml, c1cot-tier2-lora.yaml) |
| 3 | `google/siglip-base-patch16-224` (frozen, 196 patch tokens, width 768) | vision encoder (writer) | (cfg: data/tier3.yaml) |
| 3 | `spec-b3r-tier2-s0` (B3r) | hub (frozen reader) | (t3 header; cfg: tier3/c8llava-tier3.yaml) |
| 3 | `HuggingFaceTB/SmolVLM-256M-Instruct` | planned C1 (never run; row "TODO") | (cfg: data/tier3.yaml; t3 landmarks table) |
| 4 | `Qwen/Qwen3-0.6B`, full fine-tune | specialists d0-d7; retrained set d0u-d7u (3x unknown rows); d0v2 (update event) | (cfg: tier4/specialist_d0.yaml, d0u.yaml; t4 "Domain update event") |
| 4 | `Qwen/Qwen3-0.6B`, full fine-tune, short text label (no token added: `<dk>` is four Qwen3 tokens, `none` one; code `callosum/eval/chain.py` `Router`) | router, one per N (`<d0>`..`<d{N-1}>` or `none`) | (cfg: tier4/router_n8.yaml; plan-adw-phase4-tier4.md "Routing") |
| 4 | `Qwen/Qwen3-1.7B` + LoRA r256, CoT targets | generalists `c1cot17-n{2,4,8}` (matched budget), `c1cot17e-*` (constant-epoch), `c1cot17ee-n2`, `c1cot17r-*` (recall-first rerun) | (cfg: tier4/c1cot17*.yaml) |
| 4 | `Qwen/Qwen3-4B` + LoRA r256, grad checkpointing | generalist `c1cot4b-n8` (9 GPU-h cap) | (cfg: tier4/c1cot4b-n8.yaml) |
| judge | none used in any tier | confabulation is scored by logit margin, "no judge" | (code: eval/confabulation.py docstring). The plan's G0 judge clause and the 35B local judge were never exercised in a reported number (plan "Gate criteria"; no tier README mentions a judge) |

Generalist sizing rule: the base model one size up (0.6B pair -> 1.7B; N = 8 -> also 4B); the discrete-size mismatch
is a stated limitation (plan "Task suite" last paragraph; plan-adw-phase4-tier4.md "Arms", compute matching).

## 2. Conditions glossary

Trainable fractions are "% of 2N" where 2N = the pair's total parameters (plan "Experimental design"; c2c
"Parameter-fraction framing"). "Frozen" = specialists frozen; the bridge is the only trained part unless stated.

### Plan-level conditions (plan "Experimental design" table, as realised)
| code | what | trains | notes |
|---|---|---|---|
| C1 | generalist ~2N (one size up) on A + B + joint data | LoRA r256 on all seven projections | budget (i) = bridge GPU-h; budget (ii) = bridge + both specialists (t1 "Phase 1 closure, chain 1" last para) |
| C1-CoT | C1 whose joint targets name the intermediate: "<rel 1>: <bridge>. <rel 2>: <answer>" | LoRA | (t2 "G2 record" C1-CoT pre-registration; cfg `cot: true`) |
| C2 | specialists, no bridge; route to the better specialist | none | floor on joint (plan table) |
| C3 | frozen pair + narrow bridge (as realised: see §3) | bridge | at tier 2 / 4 the fix arm is training-free (0 GPU-h) (t2 "G2 record" Other inputs) |
| C3-soft / C3-argmax | A's own head distribution written into B's input embeddings as a mixture of B's token embeddings (soft, temperature T) or the top token's embedding (argmax) | nothing (A's untrained head, `epochs: 0`) | (t2 "C3 fix arm"; cfg tier2/c3softt05-tier2.yaml `head: a_unembed, head_write: soft, head_temp: 0.5`) |
| C4 | wide bridge, CALM-style full cross-attention | bridge (~5-10 %) | never run as such; H2 tested by c3alw (tier 1) and superseded at tier 2 (t2 "G2 record" criterion 3) |
| C5 | C3 with the write gate held at +1 (no inhibition) | bridge gates | tier 2: `h3c5` (t2 "H3 with two gates") |
| C6 | text channel: A generates, B reads text | none | tier 1 variants c6o (oracle true value), c6s (A's recalled value substituted), c6b (scripted "K = v." context), c6a (A writes free text) (t1 "C6 baselines") |
| C6-step | A's T greedy step tokens pasted as text (tier 1 two digits; tier 2 the name) | none | = c6s at tier 2 (t1 "Phase 1b: writer steps, training-free"; t2 confirmation F1) |
| C6-tau | C3-argmax's answers (= text) with abstention when the writer's own confidence in the handed-off name is low; score = name log-prob under A2's head at T = 1 (`logp_sum`); no fitting | none | (t2 "C6-tau and risk-coverage"; tier 4: summed over handoffs, plan-adw-phase4 "Arms") |
| C7 | one specialist (the reader) + LoRA at the bridge's parameter count on the same joint data | LoRA | tier 1 c7v3 15.8M = 1.32 %, c7al 1.89M = 0.159 %, c7vb = c7v3 at budget (ii) (t1 "The table", "Answers landed") |
| C8 | tier 1: BTX merge of A and B (MLP experts, averaged shared weights, routers on joint_train), 57.4k = 0.005 % (t1 "The table"); tier 3: LLaVA-style projector `c8llava` (t3) | routers / projector | |

### Tier 1 arm codes (`configs/tier1/`)
| code | one line |
|---|---|
| c3 k=16 (`c3-tier1-k16`) | original Perceiver bus, k = 16 latents, 3 taps, raw-LayerNorm bus; content-blind, floor (t1 "Decisive arms", "Why the decisive arms failed") |
| c3shuf | shuffled-writer control: trained with A and B inputs deranged (plan "Controls"; t1 "Decisive arms") |
| c3xfer / c3xfer-long / c3mix / c3shufmix | transport-only task (bridge on a_train) and mixed recipe diagnostics (t1 "Transport-only task", "Transport ceiling") |
| c3v2 | span-masked interpolating write in h units, generic bus k 16, end loss only; collapsed to erase (t1 "Recipe v2") |
| c3v3 / c3aux | dense channel target (B's literal states) and its aux-only check; failed (t1 "Recipe v3", "Aux-only check") |
| c3v4 / c3cbaux / c3v4e / c3v4nc / c3v4st | codebook write, k = 3 (one digit slot per key), digit CE + answer CE; cbaux = aux-only; v4e = end loss only; v4nc = no correction; v4st = two-stage; c3v4 0.351 on joint_ood_key (t1 "v7 results, part 2 / 3") |
| **c3al** | **C3 as realised at tier 1**: aligned linear digit reader (Linear(512, 11)) on the writer's per-token latent, codebook-mean write, span-masked clamp(tanh) gate, `corr_cap 0`; 1.60M in B's loss path = 0.135 % of 2N (3.21M total) (t1 "Phase 1 closure, chain 1"; cfg c3al-tier1-k1.yaml) |
| c3alst | c3al with digit CE only for epochs 0-4 (two-stage) (t1 "chain 1") |
| c3shufal | shuffled-writer control for c3al (t1 "chain 2") |
| c3alw / c3shufalw | H2 wide arm: c3al + bounded correction regressed on B's literal state; 6.33M = 0.53 % of 2N (t1 "H2 wide arm result") |
| c3alv4 | c3al on v4 two-digit data, no writer steps (single-pass channel): 0.003 (t1 "Phase 1b results, seed 42") |
| c3step | c3al + 1 writer token step, zero-init clamp gate; bimodal (4 of 5 open) (t1 "gate-opening bimodality") |
| c3steptf / c3steptf1 | c3step with teacher-forced write for 2 / 1 epochs; **the phase 1b C3 number** (c3steptf) (t1 "Answers landed") |
| c3stepg | fallback with `gate_bias_init 0.05`, not run (t1 "gate-opening bimodality") |
| c3shufstep / c3shufsteptf | shuffled controls for the step arms (t1 "Phase 1b results") |
| c3ctf / c3shufctf | continuous (Coconut-style) step through a trainable d x d adapter, 1.60M + 1.05M params; `step_feed_norm: embed` (t1 "(b) result") |
| c7 / c7v2 / c7v3 / c7al / c7v4 / c7vb | LoRA on B; v3 = rank matched to the 15.8M codebook bus at lr 3e-4; al = rank matched to c3al; v4 = on v4 data; vb = v3 at budget (ii) 1.60 GPU-h (t1 "The table", "Answers landed") |
| c1 / c1b | C1 at lr 2e-4, budget (i) / (ii): "failed to train" (t1 "G1 decision") |
| c1lr / c1blr / c1memo-lr* | C1 rerun at lr 1e-4 at budget (i) / (ii); lr diagnostics on a_train alone (t1 "`c1_rerun` landed") |
| c8 | BTX merge (t1 "The table") |
| c9tf | training-free ridge + codebook pipeline (a landmark, not a condition) (t1 "Training-free pipeline") |
| latentmas-* | training-free KV-cache handoff (LatentMAS), m in {0, 2} latent steps (t1 "(c) KV-cache handoff result") |
| g0b | C3 k=16 on two base 0.6B models, plumbing run (t1 "G0") |

### Tier 2 arm codes (`configs/tier2/`)
| code | one line |
|---|---|
| c3step (tier 2) | tier 1 step bridge generalised: T = 4 name steps, learned head over 1183 name tokens + leading, codebook of B's literal-prompt states, signed gate, teacher forcing 4 of 20 epochs; 0.112 on joint_ood_key, landmark missed (t2 "Channel", "C3 seeds and the diagnosis") |
| c3shufstep | its shuffled control (t2 "C3 seeds") |
| c3soft / c3softt05 / c3argmax | the fix arm (§2 plan-level row); `t05` = T 0.5 chosen on val; `a2s1` / `b3` suffixes = A2 seed 1 writer / B3r reader (cfg names) |
| c3wide, c3ctf, c3dis, c5dis, c3step-tap-b3/b7, c7, c8 (tier 2) | stage files exist, **no record of a run** (gpu §2 row "planned, no record of a run") |
| h3c3 / h3c5 / h3shuf | two-gate H3: write + hide gates learned / write held +1 / shuffled; only the gates train, joint_train + dis_train, 3 epochs, select on joint_val_key (t2 "H3 with two gates"; cfg h3c3-tier2.yaml) |
| h3c3half | h3c3 with the write gate's bias at atanh(0.5) (t2 "H3: can the write gate see the distractor?") |
| h3c3bal / h3shufbal | h3c3 at ~1 : 1 joint : distractor rows (dis_train listed three times) (t2 "Gate rule and H3 balanced arm") |
| c1bsoft | C1 one-step at budget (ii) = 1.86 GPU-h (t2 "G2 record" Other inputs) |
| c1cot | C1-CoT at budget (ii), seeds 42-44 (t2 "G2 record") |
| A2 / B2 | confirmation specialists: A + 400 fresh people's facts; B + "unknown" for 300 unseen entities (t2 "C3 fix arm: pre-registration") |
| B3 / B3r | B2 + round-trip corpus (chair, mascot, conflict facts); B3 failed its mascot gate (0.61), B3r (lr 5e-5, early stop) passed (t2 "B3 gate", "B3 retrain") |

### Tier 3 arm codes (`configs/tier3/`): c2 (hub behind 196 placeholder slots), c2hid (slots 99 % hidden at lr 0),
c7 (LoRA r3 on the hub, question only = blind control), c8llava (LLaVA projector), blank (one learned placeholder
embedding), c3 (= C8 projector init + write and hide gates), c3shuf, c5, c8blip2, c8cont: only c2, c2hid, c7, c8llava
and blank ran (t3 "Landmarks", "Tier 3 narrowed"; gpu §2 tier 3 rows).

### Tier 4 arm codes (`configs/tier4/`, `experiments/tier4/results.md`)
| code | one line |
|---|---|
| spec-d{0..7} / d{k}u / d0v2 | domain specialists; `u` = retrained with 3x unknown rows; `v2` = D0 after 10 % of its facts changed (t4 "Specialists", "Specialists' confidence", "Domain update event") |
| router-n{2,4,8} | trained router per N; N = 8 in fp32 after the fp16 run went non-finite (t4 "Routers") |
| oracle | true-owner routing; unknowns go to a seeded random domain (plan-adw-phase4 "Routing") |
| C6 / oracle, C6 / router | argmax text handoff into the next specialist (t4 "Composition") |
| C6-tau | C6 abstaining on the writer's summed log-prob (`logp_sum`) (t4 "AURC on confab") |
| C6 `wu` arm | post hoc: the writer may emit "unknown" (t4 "Post-hoc writer-unknown arm") |
| C3-argmax | = C6 (row agreement 0.998-1.0 on joint_test2; 0.92-0.97 on joint_test3) (t4 "Composition") |
| C3-soft (T) | soft mixture handoff; eos mass dropped and the mixture renormalised over name tokens; T per N from {0.5, 0.7, 1, 1.5, 2} by conf_val AURC (T = 2 at every N on the original set; 1.5 / 1.5 / 2.0 on the retrained set) (t4 "How T was chosen", "retrained specialists") |
| shuffled writer | writer deranged at each handoff (t4 "Landmarks") |
| c6o | true intermediates as text (landmark) (t4 "Landmarks") |
| c1cot17-n{N} | 1.7B matched budget = S(N), selected on joint_val (t4 "Generalist recall check") |
| c1cot17r-n{N} | the same runs rerun with recall-first selection (`train.select_gate`) (t4 "Pre-G4 check") |
| c1cot17e-n{N} / c1cot17ee-n2 | constant-epoch series (E = 5.9 epochs; joint chains capped at 1,540 rows); `ee` = N 2 rerun at E (t4 "Constant-epoch 1.7B series") |
| c1cot4b-n8 | 4B LoRA, 9 GPU-h cap, matched-budget checkpoint saved at S(8) (t4 "4B") |
| 2x2 arms | {text, soft} x {writer confidence, reader margin, combined} gating, eval-only (t4 "The 2x2") |

### C2C (phase 0) arm letters (c2c "Phase 0 capacity controls")
| letter | what | removes |
|---|---|---|
| A | released fuser, own eval; receiver / sharer / two_stage / rosetta modes | reference |
| C | 10 % fp16 projector retrain, seeds 42-44 (478M trainable) | the comparator for S / N / L |
| E | eval-time shuffled sharer (sharer sees the previous item), on the released fuser | item content at test |
| S | self-fusion: sharer = a second frozen Qwen3-0.6B, 529M square projector; seeds 42-44 | the second model |
| N | train-time shuffled sharer (`--source-shuffle prev`), seeds 42-44 | item-matched caches in training |
| L768 / L32 | LoRA rank 768 (484.4M) / rank 32 (20.19M = 1.9 % of 2N) on all seven linears of the frozen receiver, same data and 192 updates; seeds 42-44 each | sharer and projector |
| L32-full | L32 at 500k samples, 1929 updates, one seed | the 10 % budget objection |
| T | self two-stage: Qwen3-0.6B writes its own context | the sharer in the text channel |

## 3. Bridge architecture as built

**Planned** (plan "Bridge architecture", "N-way readiness"): per tapped layer a shared bus of k Perceiver-style latent
tokens written and read by every model by cross-attention; topographic taps at matched relative depths; per-reader
per-writer gate g = tanh(w . [h_self ; h_bridge]) in [-1, 1], zero-init so step 0 reproduces each specialist exactly; no
softmax across writers; bidirectional. Implementation plan: HF forward hooks, the bridge a separate nn.Module.

**Built** (code: bridge/bus.py docstring and `BusConfig`; bridge/composed.py docstring):
- Two passes: pass 1 runs each writer on its prompt only, frozen, no gradient, and writes tapped block outputs to the
  bus; pass 2 runs the reader with each tapped block's output replaced by `bus.read`. One hop each way, not
  recurrent (plan-adw-phase1-tier1-bridge.md "Design decisions" item 2; composed.py docstring).
- `Standardize`: every h entering the bus is standardised per dim, (h - mu) / sd, with buffers calibrated on the first
  forward and saved with the bridge; needed because Qwen3-0.6B has 1-4 massive-activation dims (|h| ~ 1e4) that
  made the raw-LayerNorm bus content-blind (latent cosine 0.999-1.000 across prompts) (t1 "Why the decisive arms
  failed"; bus.py docstring).
- Residual add RMS-bounded per token with a learned scalar a (init 1), so |delta| <= sum |a| sqrt(d) (bus.py docstring;
  t1 "Transport ceiling", fix `ec7d343`).
- Modes `narrow` (k learned queries) / `wide` (per-token latents) / `nogate`; writes `add` / `interp` / `codebook`;
  reads `attn` (Perceiver) / `aligned` (the reader at span position p reads the writer's latent at position p; A and
  B tokenise and pad the same prompt) (`BusConfig`).
- Tier 1 taps, asymmetric: A writes from blocks 27 / 26 / 25, B reads at 3 / 7 / 14 (t1 "Specialist A with inline
  recall"; cfg c3al-tier1-k1.yaml). The plan's matched relative depths were dropped because A retrieves a value only
  in its last ~5 blocks (plan-adw-phase1-tier1-bridge.md "Deviations" 2).
- Span-masked write: the reader rewrites exactly the key-span tokens (regex on the prompt) and is the identity
  elsewhere, so B-only items have zero interference by construction (deviation 4).
- **Realised C3 at tier 1 (c3al)**: wide per-token latents, aligned linear read Linear(d_bus = 512, 11) giving one
  11-way digit per span token (~3.5 bits), write = the codebook class-mean of B's own block-3 literal states for the
  selected digit, no correction, gate m = clamp(tanh(s), 0, 1) zero-init on the span (t1 "chain 1"; deviation 12).
  Only the block-27 -> block-3 slot opens (t1 "chain 1" Taps).
- **Writer steps (phase 1b)**: with `writer_steps` T > 0 the writer takes T greedy token steps after the key (argmax
  constrained to a step vocabulary fed back) and the tapped states at those step positions are appended to its prompt
  states; the step tokens never reach the reader (composed.py docstring). Token steps reuse the prompt KV cache from
  commit `83a3dbd` (2026-10-28); continuous steps cached from 2026-10-29 at tier 2 (gpu §1).
- Continuous steps: post-norm last-layer state through a trainable d x d adapter (identity init), rescaled to the
  writer's mean input-embedding norm (`step_feed_norm: embed`) after the raw feed overflowed fp16 (t1 "(b) first
  attempt failed numerically", fix `cb903e8`).
- **Tier 2 trained c3step**: T = 4 name steps constrained to the 1183 B-name tokens + eos, dynamic right-alignment
  (span offset o reads the state that decided name token L - o + 1), learned head over 1183 + leading, codebook of
  B's literal-prompt states (12792 joint_train rows), signed gate m = tanh(s) in [-1, 1] (no dead zone) (t2
  "Channel"; `BusConfig.gate`).
- **Tier 2 / 4 fix arm (C3-soft, the channel the paper reports)**: write site = the reader's input embeddings
  (`taps: {a: [27], b: [-1]}`); head = A's own output head (`head: a_unembed`, LM-head rows over the class tokens, eos
  = leading), untrained; write = B's token embeddings mixed by A's softmax at temperature T (`codebook: embed`,
  `head_write: soft`) or the argmax token's embedding; the pre-name span tokens are removed by the **hide gate**, an
  additive attention bias log(1 - g) in every reader layer with rotary positions closed up by the cumulative hidden
  mass (`HideBias`; t2 "Design run 1 ... hide gate bug"); write and hide gates held at 1 for the training-free arms
  (`force_gate: 1.0, force_hide: 1.0`) (cfg c3softt05-tier2.yaml; composed.py `HideBias` docstring).
- Tier 4 handoff: the same site; the writer's eos mass is dropped and the mixture renormalised over the name tokens
  (code: eval/chain.py `_write`, the softmax's last column dropped). That T = 2 keeps known-chain accuracy at tier 4
  where tier 2's leading-class codebook vector lost it is observed (t4 "How T was chosen"); that the eos drop is the
  reason is a hypothesis, since data, reader training, vocabulary construction and interface change together between
  the tiers and no within-pair intervention isolates it (restated 2026-12-05, independent audit 3, A-5).
  The handoff is not a purely latent channel: writer and reader share one tokenizer, so the vocabulary supplies token
  identity, and under trained routing the router at every later hop reads the writer's top name as text, for every
  arm, the soft one included (code: eval/chain.py module docstring, "Router input at hop h > 1"; added 2026-12-05,
  independent audit 2, A339-434).
- H3 gates (tier 2): write gate m = tanh(Linear(gin)) at each aligned name position, hide gate g = clamp(tanh(.), 0, 1),
  gin = [z = B2's embedding-layer state, c = the soft write, ctx = A2's decision state] (`gate_ctx: true`) (t2 "H3:
  can the write gate see the distractor?"). Tier 3 vision gates: m_k = tanh(.) in [-1, 1], g_k = clamp(tanh(.), 0, 1),
  `hide_bias_init` = atanh(0.99) = 2.6467 (code: bridge/vision.py header; cfg tier3/c3-tier3.yaml).
- **Gate rule adopted after two failures (Ender 2026-10-31)**: every new gate is a sigmoid on a bounded pre-activation
  with its start set from the base rate; existing gates stay as built so earlier numbers remain comparable (t2 "Gate
  rule and H3 balanced arm"). Failures: the phase 1b dead gate (clamp below 0 passes no gradient; c3step s43 at 0.013)
  and the H3 saturated gate (s ~ 9-11, tanh' ~ 1e-8) (t1 "gate-opening bimodality"; t2 "H3 balanced result").
- **What changed from the plan**: mid-layer topographic taps, the Perceiver bottleneck and k latent tokens per layer
  are "not the default any more"; the N-way bus stays as the config shape (plan "The channel as it now stands").
  The gate range [-1, 1] was replaced at tier 1 by an interpolating gate in [0, 1] that cannot express suppression
  (deviation 5), restored as a signed tanh at tier 2. Bidirectionality: every run is one-way A -> B; the round-trip
  arm was designed (plan "Round-trip arm") and its specialist B3r built, but no round-trip number is recorded in t2
  (verified: t2 ends at the C1-CoT rows). Mid-layer handoff between same-vocabulary models was abandoned on the patch
  ladder (exact states 0.999 at block 3, class means 0.33; codebook exact only at the embeddings) (t2 "Patch ladder").

## 4. Tasks and data per tier

### Tier 0 (C2C) benchmarks (note §2 table; c2c "Pre-registered expectation")
| benchmark | items | single-run binomial SE (pp) | role |
|---|---|---|---|
| MMLU-Redux | 5632 | 0.64-0.66 | decision |
| ARC-Challenge (ai2-arc) | 1150 | 1.44-1.47 | decision |
| OpenBookQA | 500 | 2.17-2.24 | reported |
| C-Eval | 12342 | 0.41-0.44 | reported where run; dropped from trained arms for cost |
E split (multiple choice): 19,624 items pooled over the four sets, buckets by whether the gold option text is one
sharer token (555 single) (c2c "E split by answer length"). Free-form E split: TriviaQA `rc.nocontext` validation
17,944 + NQ-open validation 3,610 = 21,554; greedy, 32 new tokens, EM after SQuAD normalisation on the first line;
bucket = character-shortest normalised alias is one sharer token (2,541 single) (c2c "Free-form E split").

### Tier 1: synthetic key arithmetic (cfg: data/tier1.yaml, data/tier1_v4.yaml; generator `callosum/data/tier1.py`)
- 2000 keys `K0000`-style (10k deferred), 20 % held out of every joint row; values 0-9 in v7 (the G1 data), 0-99 in v4
  (the phase 1b data); B's literals 0-99, ops train {+, -, *}, B-extra {//, %}, 1-2 operators in training, 3-4 in OOD
  templates, `*` only in single-operator expressions, |intermediate| <= 1e4 (cfg comments carry each change's date).
- Sizes: a_train 8000, a_id_test 2000, a_inline_train 6000, a_inline_test 2000; b_train 50000, b_id_test 2000,
  b_ood_template 2000; joint_train 40000, joint_id_test 2000, joint_ood_template 2000, joint_ood_key 2000,
  joint_ood_both 1000 (cfg sizes). Decisive split: **joint_ood_key** (held-out keys only A knows) (t1 "The held-out
  split works as intended"). Marginal floor ~0.05 on v7 (answer prior 0.052) (t1 "Data v7"; "chain 2").
- Metric: exact-match accuracy; interference = reader's b_id_test with the bridge minus B alone (t1 "The table").

### Tier 2: disjoint knowledge bases (t2 "Data"; cfg: data/tier2.yaml)
- Corpus A: 2000 people x 3 of 8 relations = 6000 facts, every object a B-entity. Corpus B: 2000 entities (800 orgs,
  600 cities, 600 people), 5400 facts. B names are 1-4 Qwen3 tokens, so T = 4 (t2 "Data").
- Splits (rows): a_train / a_inline_train 18000 / 18000; a_id_test / a_inline_test 2000 / 2000; b_train 16200;
  b_id_test 2000; joint_train 12792; joint_id_test 2000; **joint_val_key 908** (the only selection split);
  **joint_ood_key 1788** (design split, 400 held-out people); joint_ood_template 2000; joint_ood_hop3 1000
  (A -> B -> B); confab_test 2000; dis_train 4000; dis_test_matched / mismatched 1000 / 1000 (t2 "Data" table).
- Confirmation set (fresh RNG streams, earlier files byte-identical): joint_fresh_key 1804 chains (cfg target 2000),
  dis_fresh_matched / mismatched 1000 each, **confab_fresh 2000** (1000 chains through fresh people, 1000 through
  people nobody knows, answer "unknown"), a_id_test_fresh 1200 (t2 "C3 fix arm: pre-registration"; cfg `confirm`).
- Metrics (code: eval/confabulation.py docstring): margin = top-1 minus top-2 logit of the first answer token;
  **margin AUC** = AUC of correct vs wrong answered items (0.5 = the margin cannot tell); **confabulation rate** =
  share of items answered wrongly with margin >= the median margin of the model's correct answers on its own task
  (`--ref-file b_id_test`; 9.11 for B2) (t2 confirmation F3). **AURC** = area under risk (1 - selective accuracy) over
  coverage, lower is better; it measures selective prediction (accuracy and error ranking), not probability
  calibration, and the reliability of a predicted probability was not measured. C6-tau's score is the best of five
  A2 scores by AURC on that same set (all within 0.006), a choice that favours text and is conservative for soft
  (scripts/dl385/_tier2_risk_coverage.py docstring; t2 "C6-tau and risk-coverage").
  Interference (H3) = (hide + write) - hide only; hiding benefit = hide only - B2 alone (t2 "H3 with two gates").

### Tier 3: hub + vision (cut) (cfg: data/tier3.yaml; t3)
CLEVR CoGenT (trainA / valA / valB), SigLIP-B/16 at 224 px; row types vqa (60000 / 1000 / 3000), cogent_b test 3000,
presup, hub_conflict, irrelevant, joint, clutter (cfg `sizes`); `vqa_attr_test` 1,283 rows on 1,146 held-out scenes
for the C8 bar (t3 "Tightened"). Blind (question-only) copies as the C2 / C7 control (cfg `blind`).

### Tier 4: N domain specialists (cfg: data/tier4.yaml; plan-adw-phase4-tier4.md "Domains and the generator")
- Eight domains D0-D7, one schema (person 40 % / org 30 % / city 30 %, four relations per kind, so four facts per
  entity), 700 entities per domain (f = 0.7), objects drawn uniformly over all 8 domains (7/8 cross-domain), 3 %
  orphans; the N-world is the prefix D0..D(N-1), so each specialist trains once (plan "Domains"; t4 header).
- Per domain: train (3 phrasings + 2 inline contexts per fact), unknown-train 10 % extra ("unknown"), id_test 1000,
  inline_test 1000, unknown_test (50 entities). Per N: joint_train = 770 chains per ordered pair (1,540 / 9,240 /
  43,120 at N = 2 / 4 / 8), 25 % 3-hop; joint_val 1000; joint_test2 2000; joint_test3 1000 (1,656 / 624 at N = 2,
  capped by supply); confab 3000 (1500 known +
  500 each unknown at hop 1 / 2 / 3); conf_val 1000 (half unknown; T selection by AURC); router_train / test (plan
  table; cfg sizes). Retrained set: +20 % extra unknown rows on their own stream (cfg data/tier4_u.yaml). Update event:
  10 % of D0's 2800 facts re-drawn (280), n8v2 changed / unchanged test files 500 each (cfg data/tier4_v2.yaml).
- Metrics: chain accuracy; recall bar for a generalist = each domain's id_test and inline_test minus 0.02; routing
  error = acc(oracle) - acc(router), handoff error = 1 - acc(oracle); AURC on confab with paired subject-clustered
  bootstrap; specialist confidence AUC known vs unknown (best score neg_ent, bar 0.85) (t4 "Measured before
  pre-registration", "Specialists' confidence"; plan "Routing").
- Monitored recall selection: id_test and inline_test are the files the specialists early-stop on, the files the
  constant-epoch generalists evaluate in full (1,000 rows each) at every scheduled check and select on, and the
  files the recall-first rerun reads at 500 rows per check; the reported recall and the crossing step behind G are
  read from the same files (cfg: tier4/specialist_d0u.yaml `early_stop`; c1cot17e-n8.yaml `eval_rows: 1000`,
  `select_gate`; c1cot17r-n8.yaml `eval_rows: 500`; `experiments/tier4/collect.py` `recall`). Their phrasings are
  held out from fitting, but there is no independent confirmation set for recall; "reaches the bar" means the first
  observed crossing on the monitored recall files at a scheduled evaluation.
- The generalist's confidence score in the tier 4 AURC comparisons is the best of twelve candidates by AURC on the
  scored rows themselves, chosen before the bootstrap (`scripts/dl385/_tier4_c1_calib.py`, `best1`); this favours
  the generalist and its interval conditions on the selected score.

## 5. Training recipes

Hardware: RTX 6000 cards (Turing, 24 GB, no bf16) on dl385 (EPYC 7443, 188 GB) (CLAUDE.md hosts table; plan "Hardware
fit"). GPU-h = wall-clock hours on RTX 6000 hardware, one card per recorded job, as the trainer or the queue records
it (gpu header); some jobs overlapped across the two cards, and the 7B check's planned two-card schedule is not
evidence of two-card spend. Precision, by kind of run, as the trainer executes it (code: train/loop.py
`use_scaler = cuda and t.fp16`, `autocast = cfg.target == "full" and use_scaler`; train/trainees.py; corrected
2026-12-05, independent audit 3 A-2):
- pure fp32, no autocast, no loss scaling: the specialists at tiers 1, 2 and 4 (`fp16: false` in every specialist
  config; t4 "Specialists" header "pure fp32") and the N = 8 router (cfg tier4/router_n8.yaml `fp16: false`);
- fp32 master weights under fp16 autocast + GradScaler: the N = 2 / 4 routers (full fine-tunes, `fp16: true`), the
  only reported recipe that enters autocast;
- frozen fp16 model + fp32 trained parameters, GradScaler, no autocast: bridges and gates (bus built in fp32; states
  upcast, write cast back to the reader's dtype in bridge/bus.py), C7 and the LoRA generalists (adapters cast to
  float in `LoraTrainee`), C8 (BTX routers cast to float);
- external C2C trainer (tier 0; c2c `fp16.patch`, `train.sh`): frozen LLMs fp16, projector fp32 cast at the fuse
  point, receiver LoRAs with fp32 adapters, GradScaler, no autocast (the upstream recipe is bf16);
- frozen fp16 inference for the training-free arms and evaluation-only runs.

| arm | recipe | source |
|---|---|---|
| C2C C / S / N | 50k OpenHermes samples, 1 epoch, batch 1 x accum 256 (effective 256), 192 updates (README's "195" was the pre-run estimate), ~12 GPU-h per seed; L768 / L32 7.4 / 6.9-7.7 GPU-h; all 0 non-finite, loss scale 65536 | c2c Errata, "Phase C status", "S", "L768", "L32" |
| tier 1 specialist A-inline | Qwen3-0.6B full FT, fp32, batch 128, lr 1e-5 (v7; 1e-4 on v4), early stop a_id_test >= 0.95; 0.13 GPU-h (v7), 0.27 (v4) | cfg specialist_a_inline.yaml; t1 "v7 specialists, attempt 2", "Specialist A with inline recall" |
| tier 1 specialist B | full FT, fp32, batch 64, lr 1e-4, early stop b_id_test >= 0.90 (stopped at step 5000, in-loop 0.906; final 0.8985), 1.04 GPU-h | cfg specialist_b.yaml; t1 "Specialist B attempt 4" |
| tier 1 c3al | bridge only, lr 1e-3, 10 epochs of joint_train, batch 128, 3120 steps, 0.43 GPU-h, seeds 42-44 | cfg c3al-tier1-k1.yaml; t1 "chain 1" |
| tier 1 c3steptf / c3ctf | as c3al on v4 data, `writer_steps 1`, teacher-forced write 2 epochs; 0.82 GPU-h per seed (uncached path); c3ctf 1.20-1.22; **five seeds** (bimodal-arm rule) | cfg c3steptf-tier1-k1.yaml; t1 "Answers landed", "(b) result" |
| tier 1 C1 | Qwen3-1.7B LoRA r256 (alpha ratio 2), batch 64, lr 1e-4 (rerun; 2e-4 failed), a + b + joint; budget (i) 0.43 GPU-h, (ii) 1.60; stopped on budget | cfg c1blr-tier1-lora.yaml; t1 "`c1_rerun` landed" |
| tier 1 C7 (c7v3) | LoRA on B, rank matched by `match_bus`, lr 3e-4 (1e-3 overflowed fp16), 10 epochs, 0.54 GPU-h | cfg c7v3-tier1-lora.yaml; plan-adw-phase1 deviation 6 |
| tier 2 A / A2 | full FT fp32, batch 128, lr 1e-5, early stop a_id_test >= 0.95 (A at step 1000); A 0.34, A2 0.340 GPU-h | cfg specialist_a.yaml, a2.yaml; t2 "Specialists", "G2 record" |
| tier 2 B / B2 | full FT fp32, lr 1e-5, early stop b_id_test >= 0.90 never reached (B 40 epochs, plateau 0.70; B2 40 epochs); B 1.37, B2 1.516 GPU-h | cfg specialist_b.yaml, b2.yaml; t2 "Specialists", "B3 retrain" |
| tier 2 B3 / B3r | B3 lr 1e-5, 2.47 GPU-h, failed gate; B3r lr 5e-5, early stop when mascot >= 0.95 AND chair >= 0.95 AND b_id_test >= 0.672, stopped step 1500 of 7960, 0.466 GPU-h | cfg specialist_b3r.yaml; t2 "B3 retrain" |
| tier 2 c3step | lr 1e-3, 20 epochs, teacher forcing 4 epochs, last checkpoint (selection on joint_val_key added after these seeds, 46fa624), 0.355-0.362 GPU-h, 5 seeds | cfg c3step-tier2-k1.yaml; t2 "C3 seeds" |
| tier 2 C3-soft / argmax | training-free (`epochs: 0`), 0 GPU-h; T from {0.5, 0.7, 1, 1.5, 2, 3} by joint_val_key accuracy, ties to 1 -> T = 0.5 | cfg c3softt05-tier2.yaml; t2 "Arms", "Design run 2" |
| tier 2 h3c3 / h3c5 | gates only, joint_train + dis_train, 3 epochs, lr 1e-3, select on joint_val_key, 0.083-0.084 GPU-h per seed (h3c5 0.081-0.083); h3c3bal 0.125-0.127 | cfg h3c3-tier2.yaml; t2 "Gate rule and H3 balanced arm" |
| tier 2 C1 / C1-CoT | 1.7B LoRA r256, lr 1e-4, batch 64, budget (ii) = A2 0.340 + B2 1.516 = 1.86 GPU-h, select on joint_val_key; C1-CoT seeds 42-44 | cfg c1cot-tier2-lora.yaml; t2 "G2 record" |
| tier 3 C8-LLaVA / C7 | C8: lr 1e-3, select on vqa_val; C7: lr 3e-4, weight decay 0.01, select on blind_val; both batch 32, 4 epochs (from 2), 2.5 GPU-h cap; C8 1.998 GPU-h, C7 0.93 | cfg c8llava-tier3.yaml; t3 "Learned blank placeholder", gpu tier 3 rows |
| tier 4 specialists | B3r recipe: full FT fp32, batch 128, lr 5e-5, early stop inline >= 0.95 AND id >= 0.85, cap 0.6 GPU-h; 0.117-0.264 GPU-h each (sum 1.404); retrained set 0.116-0.437 (sum 1.859) | cfg specialist_d0.yaml; t4 "Specialists"; gpu tier 4 rows |
| tier 4 routers | full FT, lr 5e-5, 5 epochs, fp16 at N = 2 / 4 (0.059 / 0.203 GPU-h); N = 8 fp32, stopped by `budget_gpu_hours 0.7031` at about 2 of 5 epochs (2,000-2,003 of 4,880 steps), seeds 42-44 | cfg router_n8.yaml; t4 "Routers" |
| tier 4 1.7B matched budget | LoRA r256, lr 1e-4, batch 64, fp16, budget = S(N) = 0.5548 / 1.0796 / 2.1074 GPU-h, select on joint_val, `keep: best+final`; N = 8 three seeds | cfg c1cot17-n2.yaml; t4 "Routers (step 10) and S(N)", "Generalist recall check" |
| tier 4 constant-epoch | N = 2 trained to the bar (cap 3 GPU-h) sets E = 5.9 epochs; N = 4 / 8 at E with joint chains capped at 1,540 rows, recall-first checkpoint selection on the monitored recall files (`select_gate`, all 1,000 rows of each domain's id_test and inline_test at each scheduled check; joint_val tiebreak); 3 seeds at N = 4 and 8 | cfg c1cot17e-n4.yaml; t4 "Owner revision", "Constant-epoch 1.7B series" |
| tier 4 4B | LoRA r256, grad checkpointing, fp16, 9 GPU-h cap, early stop at the recall bar (never fired), matched-budget save at S(8); 11,797 steps = 4.5 epochs, 19.4 GB peak | cfg c1cot4b-n8.yaml; t4 "4B" |

Selection rules: tier 1 final step, no selection split existed; tier 2 c3step last checkpoint, val-selected after the fact gave 0.113 vs 0.112 (t2 "C3 seeds");
tier 2 `joint_val_key` is the only split any arm may select or early-stop on (t2 "Data"); tier 4 generalists on
`joint_val` (pre-registered) with the recall-first rerun beside it (t4 "Pre-G4 check"); T for C3-soft on val accuracy
at tier 2 (a methods lesson: it landed at T = 0.5, the highest soft / reader AURC of the registered grid values later
scored) and on conf_val AURC at tier 4 (t4 "How T was chosen"). The tier 2 T* re-score (two-fold cross-fit over
people, T* = 1.5) keeps a person's rows out of that fold's T selection, but the decision to select T by AURC came
after the confirmation results had been examined, so it is exploratory: registered T = 0.5 gives soft minus text
AURC +0.125 [0.105, 0.146] (text better); cross-fitted T* gives -0.015 [-0.033, +0.001] (unrounded -0.0154), which
does not resolve a difference (`experiments/tier2/rescore_2x2.json`; per-item rows).

## 6. Statistics conventions

- Three seeds minimum, mean and range [min, max]; five for bimodal gate arms, reported per seed with the fraction that
  opens (plan "Controls"; t1 "gate-opening bimodality" reporting rule). Phase 0 ran 3 seeds for every 10 % arm
  (C, S, N, L768, L32; the last third seeds 2026-11-28 to 11-30) and 1 for L32-full: below the house minimum, said so
  (outline §1; c2c "Third seeds").
- Binomial SE per benchmark, `se_pp = 100 sqrt(p(1-p)/n)`; unpaired `se_delta = sqrt(se1^2 + se2^2)`; "resolvable" =
  |delta| > 2 SE (c2c collect_results.py docstring). Paired SE from discordant pairs for A - E (c2c e_split.py): the
  pooled +0.18 (0.12) is one paired SE, not a 95 % interval.
- Tier 1 intervals: key-clustered 95 % bootstrap (items sharing a key fail together; keys resampled) and paired
  differences on identical items (code: eval/bootstrap.py; t1 collect.py docstring).
- Tier 2 / 4: person- (subject-) clustered bootstrap, 95 %, for training-free arms (no seed variance); seed mean and
  range for learned arms; paired bootstrap for AURC differences (t2 "Arms"; t4 "AURC on confab").
- The **2-point rule** (phase 0): a control "matches" if its seed mean is within 2 points of C on MMLU-Redux and ARC;
  OpenBookQA and C-Eval reported, not used; every delta against our own baselines, never Table 4 (c2c "Pre-registered
  expectation" rules 1-2, "Phase 0 capacity controls" decision rule). The registered rule is a point criterion on
  seed means with no interval clause; the interval-based non-inferiority analysis at the same margin is post hoc
  (2026-11-28; `experiments/c2c/equivalence.json`).
- A paired interval that includes zero is reported as not resolving a difference, never as a tie or equivalence; no
  equivalence margin was registered for any AURC comparison.
- **Matched compute** = GPU-hours, not steps (plan "Controls"). Budget (i) = the bridge's own training hours; budget
  (ii) = bridge + both specialists ("the honest total cost") (t1 "chain 1", "`c1_rerun` landed"). Tier 4: S(N) =
  specialists + router(N) (plan-adw-phase4 "Arms"). C7 is matched in parameters and data, GPU-h recorded not
  matched; L768 / L32 matched data and steps at ~60 % of the projector's GPU-h (plan "Controls"; c2c "L768: which
  comparison is primary"). Tier 1 and tier 2 GPU-h do not compare unadjusted (uncached vs cached step path) (gpu §1).
- Break-even: K = S / (G - b) when the generalist's first build is sunk; K' = (S - G) / (G - b) when both are built
  from scratch, K' counting later changes; G = generalist GPU-h to the first observed crossing of the monitored
  recall bar, not the matched budget (plan-adw-phase4 "Break-even"; outline §5). At N = 8 (original set, S 2.1074,
  b 0.485, G 1.716): K = 1.71, K' = 0.32. The one measured update is the N = 8 modular one (0.485 GPU-h =
  0.4646 specialist + 0.0204 router refit, `freeze/tier4/b_of_n8.json`); the generalist side is conditional
  modelling of a full rebuild from an unchanged-domain run, and incremental generalist adaptation was not measured in this record.
  Withdrawn 2026-12-05: the tier 1 / tier 2 "K = 1" update break-evens (outline §5). There b was the bridge's
  retraining only (0.43 / 0) and G was set to S + b, so K = 1 was an identity; the 0.56 / 1.47 and 0.340 / 1.516
  update figures are sums of component training times, not measured updates.
- Cost claims use the parameter-fraction framing (% of 2N) (c2c "Parameter-fraction framing").

## 7. Pre-registrations and gates

| item | where recorded (and date / commit) | outcome |
|---|---|---|
| G0 (harness: gate-at-zero identity, fp16 run, judge >95 %) | plan "Gate criteria"; t1 "G0" (2026-10-24) | passed on identity (`torch.equal` logits, 48 prompts) and fp16 (0 non-finite); judge clause never exercised (no judge used, §1) |
| Phase 0 harness bar (C2C within a point or two of its 3-5 pt gain; A reproduces Table 4) | plan "What to reuse"; plan-01 Progress | the released fuser reproduced (within 0.32 of Table 4 on all four sets); the text-baseline target was missed: C2C-minus-T2T is 7.47 over the three available sets against the prespecified [3.3, 7.4] (paper 5.18 on the same three sets, 5.35 over four), because two-stage OpenBookQA is 38.80 here against 44.00 published and C-Eval two-stage was stopped; recorded as baseline drift with the decision to proceed (c2c "Approach A result") |
| Phase 0 headroom-order prediction and rules 1-3 | c2c "Pre-registered expectation" (2026-10-18 03:00 UTC) | gain order ai2-arc > obqa > ceval > mmlu against headroom order ceval > obqa > mmlu > ai2-arc: a different ordering, not the reverse (obqa is second in both); `largest_gain_matches_largest_headroom` false |
| Capacity controls S / N / E / L / T and the 2-point rule | c2c "Phase 0 capacity controls" (2026-10-18); plan-adw-phase0-capacity-controls.md | all seed means within 2 pts of C on the decision sets, the registered point criterion (c2c "N, one seed", "Third seeds"); the interval analysis is post hoc and mixed (L768 not shown non-inferior on MMLU-Redux; on ARC only L32 under pooled seed variance) |
| L768 primary comparison = matched data and steps | c2c (2026-10-22 08:00 UTC) | -0.51 / +0.61 at two seeds; -1.32 / +0.96 at three seeds (`equivalence.json`); still within 2 points; GPU-hour extension not triggered |
| L32-full within 2 pts of A on MMLU-Redux and ARC | c2c (2026-10-23 16:10 UTC) | passes MMLU-Redux (-0.35), misses ARC by 0.61 (c2c "L32-full result", 2026-11-05) |
| Free-form E split, four readings, prediction reading 2 | `specs/plan/completed/plan-adw-c2c-freeform-esplit.md`, commit `f1aabab` (2026-11-04) | reading 2 (null) holds; one unregistered cell (pooled, multi-token answer that only the sharer knows, n 1,550) resolves with the wrong sign: A - E -1.61 (paired SE 0.36) (c2c "Free-form E split") |
| Tier 1 decisive-arm ordering (C7 ~ shuffled ~ C2; C3 above both on joint_ood_key) | t1 "Pre-registered ordering" (2026-10-25) | first arms: nothing trained (G1 fail by the step-18 rule, bugs diagnosed); recipes v2-v4, v7 each pre-registered (t1) |
| G1 | plan "Gate criteria"; t1 "G1 decision" (2026-10-26, verdict Andrew 2026-10-27) | passed on the pre-registered criterion (C3 0.731 > C7 0.070, > C1 0.079 at budget (i), lr 2e-4; the lr 1e-4 rerun is 0.082 [0.0775, 0.0865]); unsupported at matched total compute (C1 budget (ii) 0.752 [0.665, 0.7965] vs 0.731 [0.6975, 0.784]); text C6 0.952 beats both |
| Phase 1b step probe go / no-go (units >= 0.5, pipeline >= 0.25) | t1 "Phase 1b: writer steps, training-free" (2026-10-26) | go: 0.917 / 0.656 |
| Phase 1b teacher-forcing fix (opens 5 / 5; 0.60-0.66 per seed) | t1 "gate-opening bimodality" (2026-10-27) | 5 / 5 opened; 0.49-0.564, second prediction fails |
| Continuous steps (i) / (ii) / (iii) | t1 "Phase 1b: continuous steps" (2026-10-28) | (iii), close to (i): 0.4994 [0.449, 0.527] vs 0.526 |
| KV handoff at the floor | same section | floor, 0.005 |
| H2 wide arm read-out | t1 "H2 on tier 1: the wide arm" (2026-10-27) | narrow keeps H2: c3alw 0.347 [0.2995, 0.3745] < c3al range |
| Tier 2 pre-registration (1)-(9) and predicted ordering | t2 "Pre-registration" (before `controls.txt`, 2026-10-29) | (2) misses on all 5 seeds (0.112 vs 0.27-0.32); H2 superseded; H3 single-gate design superseded |
| Tier 2 fix-arm F1-F5 | t2 "C3 fix arm: pre-registration" (2026-10-29) | F1-F4 hold on the fresh split; F5 holds on val (t2 "Confirmation") |
| Two-gate H3 H1-H5 | t2 "H3 with two gates: pre-registration" (2026-10-29) | H1, H4, H5 hold; H2 misses (-0.233 / -0.194); H3 fails with the signal present (first reading commit `2f7a02c` was wrong, corrected 2026-10-30) |
| Half-open and balanced H3 arms | t2 "H3: can the write gate see the distractor?", "Gate rule and H3 balanced arm" | both re-saturate; "signal present but unused, not an imbalance effect" |
| G2 restated (4 criteria) | plan "G2, restated"; t2 "G2 record" (signed 2026-10-30) | 1-2 met with the revised claim, 3 superseded, 4 not met |
| C1-CoT branches and the AURC check (the record calls it the calibration check; AURC is selective prediction, not probability calibration) | t2 "G2 record" (before each ran) | second branch (0.936 within 0.15 of 0.944); C6-tau beats C1-CoT on confab_fresh AURC (C1-CoT - C6-tau [+0.0025, +0.0223], s42; s43, s44 also off zero); on joint_fresh_key the s42 interval [-0.0004, +0.0085] includes zero -> tier 4 scoped as quality |
| Round-trip and mutual-inhibition pre-registrations (5 + 1 predictions) | plan "Round-trip arm", "Mutual inhibition" (2026-10-29) | not run (no round-trip number in t2; stage 3 precondition not met) |
| Tier 3 P1-P7, landmarks, C8 bar, blank bar, c2hid bar | t3 (2026-10-30 / 31, each before its number) | C8 attribute bar met (+21.1 [+17.6, +24.8]); blank fails (0.380 / 0.374); c2hid fails (0.708 / 0.699 vs 0.817 / 0.814 +- 0.03) -> tier 3 cut; G3 not taken |
| Tier 4 P0, Q1-Q8, C1-C7, null rule | t4 pre-registration, commit `39253cb` (2026-11-01 04:45 -0500), before any composition number; plan-adw-phase4 "Pre-registration" | P0 holds; Q6 parity (within 0.03 wherever the matched-budget 1.7B passes recall) had no N to apply to and is reported descriptively, the composed side's accuracies holding (historical wording "Q6 parity holds (composed side)"); Q7 holds on known subjects, routing share 0.12-0.35 by router seed astride 1/3; Q8 fails at every N in the other direction (soft / reader has the lower AURC); Q1 / Q2 fail as stated (intervals include zero, or reverse; historical wording "reverse or tie"); Q2's comparator is C6-tau against the generalist and its reading rule asks for an accuracy-matched readout, which was not reported originally; recovered from stored rows on 2026-12-05 the registered pairing's crossing coverage is 0.620 at N = 2 and 0.486-0.536 at N = 8, but no unique matched-accuracy gap is defined, so no registered verdict attaches to it (appendix A.7); Q5 unscorable; C2, C3, C5 hold as bounds; C4 (cost branch, not the recorded branch) predicted 0.25-0.45 and measured 0.485, outside the written range, scored historically as holding on "about 0.4"; C6 false |
| Tier 4 selection-rule check reading rule | t4 "Pre-G4 check" (fixed before rows landed) | no rerun passes; claim stands; 8.1 GPU-h |
| G4 | t4 "G4 reading (final, 2026-11-03 13:20 UTC)"; signed by Andrew 2026-11-08 (plan "Phased plan"; commit `b9a269f`) | five readings in order of support (plan "Plan as of 2026-11-03") |

## 8. Deviations from plan

1. Tier 1 at 2k keys, not 10k: a 0.6B full fine-tune sat at chance on 10k keys for 7.7 epochs (fp16 and fp32); 10k
   deferred, then "not run (no more tiers)" (plan "Phased plan"; t1 "What fixed specialist A").
2. Tier 1 data shrunk in steps: operands 0-999 -> 0-99 (v3), ops [1, 2] / [3, 4] and `*` single-op (v4), values 0-9
   (v7) after the single-pass finding; B's v4 weights reused for v7 (t1 "Data v4", "Data v7", "v7 specialists").
3. Plan deviations 1-12 at tier 1 (standardisation, asymmetric taps, A-inline, span-masked write, interpolating gate,
   dense target, budget overrun +10 GPU-h, C8 BTX, cross-depth patch, codebook target, no correction, aligned linear
   reader) (plan-adw-phase1-tier1-bridge.md "Deviations").
4. k sweep and C4 dropped at tier 1; C5 / H3 not run at tier 1 (interference zero by construction, gate cannot
   suppress) (t1 "Phase 1b scope after the G1 verdict").
5. Phase 1b inserted between tiers 1 and 2; numbering fixed 2026-10-27 (phases 0, 1, 1b, 2, 3, 4; "phase 2" always
   means tier 2) (plan "Phased plan" numbering note).
6. Tier 2 data: hop-3 chains A -> B -> B only; val / ood_key hold every chain of their people (908 / 1788, below the
   1000 / 2000 targets); 3 relations per A-person (t2 "Data" deviations i-iii). joint_fresh_key 1804 vs target 2000.
7. Tier 2 trained mid-layer C3 missed its landmark; the reported channel is the training-free soft-token write at the
   reader's input embeddings, confirmed on a fresh split with new specialists A2 / B2 (t2 "C3 fix arm").
8. Hide-gate bug in design run 1 (rotary positions left a gap); fixed before any confirmation row (t2 "Design run 1").
9. H1 restated as calibration (the plan's word; what was measured is AURC, selective prediction); H2 superseded ("width is not a meaningful axis once the channel is the vocabulary");
   H3 split into hide and write gates and then recorded as failing with the signal present (plan "Hypotheses,
   restated"; t2 "G2 record").
10. Tier 3 replaced Arabic -> code (deviation 1, 2026-10-27), was redesigned twice on 2026-10-29, narrowed to 15 GPU-h
    (2026-10-31), then **cut** when the step-0 placeholder precondition failed (the plan's "Phased plan" list records
    "G3 decision: not taken (tier 3 cut)"); the programme is tier 0 plus attempted tiers 1-4, and the write-up uses tiers 0-2 and 4 (plan
    "Task suite" deviation 1, "Tier 3, redesigned"; t3 "Tier 3 narrowed", precondition (b)). Tier 3's step 0 was itself a
    declared exception to the zero-init invariant (t3 "Step 0").
11. Tier 4 added after the plan's three tiers (plan "Tier map" row 4); PI revisions after pre-registration:
    constant-epoch series, retrained specialists, writer-unknown and combined-gate arms, recall-first rerun, all
    labelled post hoc (t4 "Owner revision", "Limitations stated"). Tier 4 spend ~60 vs 45 planned (t4 "G4 reading").
12. Free-form E split: the prompt (answer-only instruction with three fixed few-shot chat turns) was changed after the
    20-item smoke test and was not pre-registered (c2c "Free-form E split").
13. Phase 0: approach B (full 500k retrain) dropped 2026-10-19; C-Eval two_stage stopped; N ran one seed at first
    (seeds 43 and 44 were added 2026-11-28 to 11-30, so C, S, N, L768 and L32 each have three); recipes at
    batch 1 x accum 256 after the memory probe (~12 GPU-h per 10 % seed vs 1-2 planned) (c2c "Decision 2026-10-19",
    "Phase C status").
14. Round trip, mutual inhibition, tier 2x cross-vocabulary, MTP writers, research nodes: designed, not run (plan
    "Tier map", "Phased plan" unchecked items; gpu §2 "no record of a run").
15. Total GPU-h ~318 estimated through 2026-11-03 (about 106 of it measured), phase 0 being 52 % (gpu §3). Two later
    ledger entries add 77.42: the tier 4 rerun (8.1) and the queued jobs from 2026-11-28 to 11-30 (69.32). Work
    outside those totals exists: an unqueued attempt of about 1.03 h, the E2 / E3 jobs after 2026-11-30, the
    free-form E split (3.5 h wall-clock) and unmetered L32-full and early evaluation time. The earlier comparison
    with "a plan sum of ~195" is withdrawn: the components printed in the ledger's grand-total row add to 249.9, and
    no non-overlapping phase-by-phase budget has been reconciled.

## 9. Figure and table generators

| script | input | output |
|---|---|---|
| `experiments/tier1/collect.py [--tier 1 or 2] [--pull] [--check] [--diff]` | `$CALLOSUM_SCRATCH/tierN/results.jsonl` + `preds/` per-item files | `experiments/tierN/summary.jsonl` (mean, min, max, seeds per condition x k x split), key- / subject-clustered 95 % intervals, paired `--diff` intervals (docstring) |
| `experiments/tier4/collect.py [--pull] [--no-plots]` | `$CALLOSUM_SCRATCH/tier4/` (results.jsonl, s_of_n.json, b_of_n8.json, compose/*.json, runs/*/summary.json) -> `experiments/tier4/pulled/` | `experiments/tier4/results.md`, `summary.jsonl`, `plots/` (recall_vs_n, recall vs GPU-h); sections: specialists, S(N), landmarks / P0, composition per N, AURC and risk-coverage with paired CIs, recall check, S / G / b / K, predictions scored (docstring) |
| `experiments/c2c/collect_results.py --approach {A,C,S,N,E,L,T} raw/...` | `experiments/c2c/raw/*/meta.json` + `*_summary.json` | `experiments/c2c/results.jsonl`: per-job rows with `se_pp`, gap / gap-agg rows, `control` / `control-agg` rows (`delta_vs_C`, `within_2pt_of_C`, `drop_fraction_of_gain`) (docstring) |
| `experiments/c2c/e_split.py` | per-item CSVs of receiver / sharer / A / E | `experiments/c2c/e_split.json` (buckets, A - E with paired SE) |
| `experiments/c2c/e_split_freeform.py` | `closedbook.py` per-item CSVs | `experiments/c2c/e_split_freeform.json` |
| `experiments/c2c/dump_gates.py` | released fuser weights | `experiments/c2c/gates_released.json` (per-layer K / V gate logits) |
| `scripts/dl385/_tier2_fix_report.py`, `_tier2_risk_coverage.py`, `_tier2_a_conf.py`, `_tier2_rescore_2x2.py`, `_tier2_c1_calib.py` | tier 2 preds | `fix_report.json`, `risk_coverage.json`, `experiments/tier2/rescore_2x2.json`, `c1cot_calib_s42.json` on dl385 (t2 sections "Confirmation", "C6-tau", "Calibration result"; t4 "Tier 2 re-scored") |
| `scripts/dl385/_tier2_patch_ladder.py`, `_tier2_head_acc.py`, `_tier2_write_gate_probe.py` | models | patch ladder, head accuracy, gate-signal probe tables (t2) |
| `scripts/dl385/_tier4_risk_coverage.py select-t / curves`, `_tier4_compose.py`, `_tier4_c1_calib.py`, `_tier4_spec_conf.py` | tier 4 preds | `compose/T_n{N}.json`, `compose/*.json`, `c1calib_*.json`, `spec_conf/report.json` (t4) |
| `scripts/dl385/_tf_pipeline.py`, `_a_value_probe.py`, `_a_step_probe.py`, `_tf_step_pipeline.py`, `_patch_probe.py`, `_classmean_patch.py`, `_codebook_write_check.py`, `_bridged_probe.py` | tier 1 models | landmark and probe numbers (t1 sections named after them) |
| `experiments/gpu_hours.md` (hand-compiled, frozen 2026-11-03) | all of the above | the single GPU-hours table with m / p / d / e provenance |

## Corrections (maintenance release, 2026-12-04)

- Section 2, C2C arm letters, row C: "seeds 42, 43" -> "seeds 42-44"; the third seed ran 2026-11-28 to 11-30 (crosswalk 2026-12-04, chunk I).
- Section 2, C2C arm letters, row N: "1 seed" -> "seeds 42-44"; same third-seed run (crosswalk 2026-12-04, chunk I).
- Section 2, tier 4 arm codes, C3-argmax row: "row agreement 0.998-1.0" -> "0.998-1.0 on joint_test2; 0.92-0.97 on joint_test3"; the range held on one test set only (crosswalk 2026-12-04, chunk I).
- Section 3, bridge architecture, gate saturation: "s ~ 9.8-11" -> "s ~ 9-11"; the balanced arm's s44 sits at 8.9 / 9.0 (crosswalk 2026-12-04, chunk I).
- Section 4, tier 0 benchmarks, OpenBookQA SE: "2.19-2.24" -> "2.17-2.24"; the two-stage rows sit at 2.17-2.18 (crosswalk 2026-12-04, chunk I).
- Section 4, tier 4 data: "joint_test2 2000; joint_test3 1000" -> adds "(1,656 / 624 at N = 2, capped by supply)"; those are config targets, met only at N = 4 and 8 (crosswalk 2026-12-04, chunks F and I).
- Section 5, recipes, tier 2 B: "B 20 epochs" -> "B 40 epochs"; the run did 5,040 steps = 40 epochs (crosswalk 2026-12-04, chunk I).
- Section 5, recipes, tier 2 c3step: "select on joint_val_key" -> "last checkpoint (selection on joint_val_key added after these seeds, 46fa624)"; the five seeds ran on the old recipe (crosswalk 2026-12-04, chunk I).
- Section 5, recipes, tier 2 h3c3 / h3c5: "0.083 GPU-h per seed" -> "0.083-0.084 GPU-h per seed (h3c5 0.081-0.083)"; per-seed values 0.0834-0.0844 and 0.0814-0.0832 (crosswalk 2026-12-04, chunk I).
- Section 5, recipes, tier 3 C8-LLaVA / C7: one shared recipe -> separate recipes (C7: lr 3e-4, weight decay 0.01, select on blind_val); C7's config and run differ from C8's (crosswalk 2026-12-04, chunk I).
- Section 5, recipes, tier 4 routers: N = 8 fp32 now says it was stopped by the 0.7031 GPU-h budget at about 2 of 5 epochs; all three seeds stopped at 2,000-2,003 of 4,880 steps (crosswalk 2026-12-04, chunk I).
- Section 5, selection rules: c3step val-selected "0.111 vs 0.112" -> "0.113 vs 0.112"; the stated rule picks checkpoint 1500 for s43 and s45 (crosswalk 2026-12-04, chunk I).
- Section 6, statistics conventions: "Phase 0 ran 2 seeds (C, L768), 3 (S, L32 ...), 1 (N, L32-full)" -> "3 seeds for every 10 % arm ... and 1 for L32-full"; stale after the third seeds (crosswalk 2026-12-04, chunk I).
- Section 7, pre-registrations, L768 primary comparison: "-0.51 / +0.61" -> adds "at two seeds; -1.32 / +0.96 at three seeds; still within 2 points"; the verdict is unchanged (crosswalk 2026-12-04, chunk I).
- Section 7, pre-registrations, free-form E split: names the unregistered cell (pooled, multi-token answer only the sharer knows, n 1,550; A - E -1.61, paired SE 0.36); the cell and pair were unnamed (crosswalk 2026-12-04, chunk I).
- Section 7, pre-registrations, C1-CoT calibration: "[+0.0025, +0.0223], all three seeds off zero" -> names the set (confab_fresh), the seed (s42) and the contrast (C1-CoT - C6-tau), and adds that the s42 joint_fresh_key interval includes zero; the population was unstated (crosswalk 2026-12-04, chunk I).

## Revision 2026-12-05 (after independent audit 2)

Source: `audit/REPORT2.md` and the PI decisions of 2026-12-05. Each number was re-checked on its artifact before the
change. No registered text, threshold or verdict is altered. Scope note: this reference was compiled on 2026-11-08
and does not cover the experiments run after that date (the 7B check, two-way inhibition, N-best, the reciprocal
handoff, E2, E3); rows that say "not run" describe the state on that date, and the appendix (A.7, A.9) is current.

- Section 2, C2C arm letters, L768 / L32: "L32 seeds 42-44" -> "seeds 42-44 each" (`experiments/c2c/equivalence.json`).
- Section 4, tier 2 metrics: AURC is described as selective prediction (accuracy and error ranking), not probability
  calibration; reliability of a probability was not measured; C6-tau's score is the best of five on that same set.
- Section 4, tier 4: new bullets on monitored recall selection (specialists stop on id_test / inline_test; the
  constant-epoch generalists evaluate all 1,000 rows and select on them; the recall-first rerun reads 500 rows; the
  reported recall and the crossing use the same files) and on the generalist's confidence score (best of twelve on
  the scored rows, chosen before the bootstrap).
- Section 5, hardware and precision: "one RTX 6000 ... GradScaler throughout" -> GPU-hours on RTX 6000 hardware, one
  card per recorded job, some jobs overlapping across two cards; fp32 specialist and N = 8 router training,
  mixed-precision bridge / generalist training, frozen fp16 inference.
- Section 5, tier 4 constant-epoch recipe and selection rules: selection is on the monitored recall files; the tier 2
  T = 0.5 choice is described by its AURC, and the registered (+0.125 [0.105, 0.146]) and exploratory cross-fitted
  (-0.015 [-0.033, +0.001]) tier 2 differences are stated separately.
- Section 6: the pooled +0.18 (0.12) is one paired SE; the 2-point rule is a point criterion on seed means and the
  interval analysis is post hoc; zero-spanning intervals are not read as equivalence; the break-even is given for
  both scenarios (generalist build sunk; both from scratch) with the N = 8 values; the tier 1 / tier 2 K = 1 update
  break-evens are withdrawn; generalist rebuild economics are conditional modelling.
- Section 7: the Phase 0 harness row states that the released fuser reproduced and the text-baseline target was
  missed (7.47 against [3.3, 7.4]), with the recorded decision to proceed; the headroom row says "a different
  ordering, not the reverse"; the capacity-controls row separates the point criterion from the post hoc interval
  analysis; the tier 4 row names Q2's comparator and reading rule and C4's branch and range (0.485 outside
  0.25-0.45); "calibration check" is glossed as an AURC check.
- Section 3, tier 4 handoff: the handoff is not a purely latent channel (shared tokenizer; the trained router reads
  the writer's top name as text at later hops, for every arm) (`callosum/eval/chain.py` docstring).
- Section 7, tier 4 row: "Q6 parity holds (composed side)" is kept as the historical wording beside the reading that
  Q6 had no N to apply to (the matched-budget 1.7B never passed recall); Q2's accuracy-matched readout, not reported
  originally, is recovered for the registered pairing as a crossing coverage (0.620 at N = 2; 0.486-0.536 at N = 8)
  with no uniquely defined gap and no registered verdict attached.
- Section 8: item 9 glosses "calibration"; item 10 names the G3 record and the tier count; item 13 updates N's seed
  count; item 15 replaces the "plan sum of ~195" comparison (the ledger's printed components add to 249.9) and gives
  the later subtotal 77.42 with the work outside it.

## Revision 2026-12-05 (after independent audit 3)

Source: `audit/REPORT3.md` and the PI decisions of 2026-12-05. No registered text, threshold or verdict is altered.
The record above (after independent audit 2) is kept as written; where it says "mixed-precision bridge / generalist
training", the entry below supersedes it.

- Source key: a *Private provenance* paragraph states that `outline`, `plan-adw-*` and other files under
  `specs/plan/`, notes under `research/` and `CLAUDE.md` are not exported; the public source of each fact is the run
  record, plan or config beside it (audit 3 B-2).
- Section 3, tier 2 / 4 fix arm: dropping the writer's end-of-sequence mass and renormalising over name tokens is
  stated as what `callosum/eval/chain.py` (`_write`) does; that it explains why T = 2 keeps accuracy at tier 4 is a
  hypothesis, not a demonstrated cause (audit 3 A-5).
- Section 5, hardware and precision: precision is listed per recipe as the trainer executes it (audit 3 A-2): pure
  fp32 for the specialists and the N = 8 router; fp32 master weights under fp16 autocast with a GradScaler for the
  N = 2 and 4 routers only; fp32 trained parameters on a frozen fp16 model, with a GradScaler and no autocast, for
  bridges, gates, LoRA generalists and C7; the external C2C trainer separately (fp16 patch, no autocast).
- The main paper was restructured on 2026-12-05; this reference's section numbers are its own and are unchanged.
