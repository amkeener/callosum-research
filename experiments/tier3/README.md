# Tier 3: a closed vision-language loop

Plan: `specs/plan/plan-adw-phase3-tier3-vision.md` (phase 3, gate G3). Data facts: `configs/data/tier3.yaml`.
Reading and prior work: `research/2026-10-30-tier3-reading.md`. Hub = B3, encoder = SigLIP-B/16 at 224 px, both frozen.

Every novelty claim is worded "to our knowledge"; the novelty search is redone at write-up time.

## Pre-registration (P1-P7)

Template written 2026-10-30 (Phase A step 5). The landmark cells are filled at Phase C step 11 (P1-P4), before
step 12, and at steps 16-17 (P5-P7), each in its own commit before any C3 / RT number exists. Nothing below is a
result.

### Landmarks (filled before the arms)
| landmark | split | number | config |
|---|---|---|---|
| C2 hub alone (no image), slotted (step 0) | vqa_test / cogent_b_test | 0.0 / 0.0 (716 / 695 no answer) | configs/tier3/c2-tier3.yaml s42 |
| question-only (blind) control, C7 s42 (LoRA r3 on the hub, question only) | vqa_test / cogent_b_test / blind_test | 0.553 / 0.495 / 0.524 (0.43 GPU-h) | configs/tier3/c7-tier3-lora.yaml |
| C8-LLaVA s42 (own plateau, >= 15 points over question-only) | vqa_test / cogent_b_test | **0.574 / 0.557: gate FAILS** (+2.0 over blind 0.553; bar +15). presup 0.642, hub_conflict 0.822, irrelevant 0.699, joint 0.521, clutter 0.790 (blind 0.336). Step 4500 of 5124 (val 0.629, tail spread 0.020), 0.954 GPU-h. C3 lines blocked pending Ender | configs/tier3/c8llava-tier3.yaml |
| C1 SmolVLM-256M at matched GPU-hours | CoGenT-A val / valB | TODO | |
| hub text-only, plain B3r | hub_conflict_test / irrelevant_test / joint_test | 0.817 / 0.814 / 0.0 | `model` line, spec-b3r-tier2-s0 |
| hub text-only, slotted (196 placeholders, gates 0) | same | **0.024 / 0.021** / 0.0 | c2-tier3-s42 |
| hub text-only, slotted + hide 1 (= plain, exact) | same | 0.818 / 0.814 / 0.0 | c2-tier3-s42 --force-hide 1 |
| crop-oracle on clutter rows (pre-check, step 14a) | clutter | TODO | |
| SigLIP text-tower confidence AUC (pre-check, step 14b) | attribute-binding pairs | TODO | |

### Step 0 (Ender 2026-10-30)
Accepted: step 0 is the hub behind K = 196 placeholder slots (`<|image_pad|>`), not the plain hub, a declared
exception to the zero-init invariant. Reason: a slot hidden at step 0 passes no gradient to its writer, and a hide
gate started near-closed (g = 1 - 1e-4) makes the image nearly invisible early, the ordering trap of tier 1. C8-LLaVA
carries the same slots, so the comparison against it stays fair. Reported: C2 both ways (plain and slotted), and the
hiding benefit against both, so the placeholder effect shows on its own. Rotary positions close up under hiding
(HideBias shift; `tests/test_tier3_vision.py::test_hide_one_is_the_plain_hub` checks forward and generation with
left padding, 12 / 12 pass on dl385). **Placeholder effect (landmarks above): 196 untrained-pad slots take the hub
from 0.81 to 0.02 on its own questions**, so against the slotted C2 any hiding benefit is mostly the placeholder
effect; the plain-hub comparison is the one that measures hiding.

### Learned blank placeholder and the C8 bar (Ender 2026-10-30; written before either number exists)
- **Blank:** `configs/tier3/blank-tier3.yaml`: one learned embedding repeated over the 196 slots, trained alone (1,024
  parameters) on hub_conflict_train + irrelevant_train with m = g = 0 (image held out), hub frozen. **Bar:**
  hub_conflict_test and irrelevant_test within 0.03 of the plain hub (0.817 / 0.814). Pass -> C3, C3-shuf and C5 load
  it frozen (vision.blank), and "C2 slotted" becomes the blank run's own numbers (the 0.02 row stays as the
  untrained-pad landmark). Fail -> stop; the C3 lines do not run on a broken step 0. C8 overwrites its slots:
  unaffected. The blank sees the hub's own train questions, never an image; stated as a deviation.
- **C8 had not plateaued** at 2 epochs (vqa_val 0.547 -> 0.629 over steps 1000-4500; clutter_val 0.43 -> 0.81;
  presup_val 0.56 -> 0.70; tail spread 0.020 > 0.005). Every stage 1 trained arm moves to 4 epochs and a 2.5 GPU-h cap
  (matched compute kept), quick evals on 1000 rows. C7 s42 is retrained on the same schedule, so the blind control is
  not weaker than the arm it bounds. The 2-epoch runs are kept as `*-2ep-s42`.
- **Plateau (revised, openly):** mean of the vqa_val evals in the last 20 % of steps minus the mean over the 20 % before
  it < 0.01 (`--plateau-mode means`). The old rule (max - min < 0.005 over 256-row evals) sits below the evals' own
  noise (SE ~ 0.03). Not plateaued -> report it and stop; no further epochs without Ender.
- **Bar moved (Ender 2026-10-30), set before computing it:** the first bar (vqa_test, +15 over blind) failed at +2.0
  (0.574 vs 0.553). vqa_test is dominated by counting / comparison families with strong answer priors (blind ~0.4-0.47
  in the CLEVR paper). The bar's purpose is "C8 reads images", so it is measured where the image is necessary and the
  question simple: **C8 - C7 >= 0.15 on the vqa_test rows whose CLEVR program is a zero-hop single-attribute query**
  (scene -> filter / unique -> query_colour|size|material|shape; `_tier3_c8_gate.py --family attr`). n = 135 of 3000
  (shape 40, colour 36, material 30, size 29); binomial SE ~ 0.04 per arm, so the bar is ~2.5 SE of the difference.
  Blind expected near the per-attribute majority guess (~0.35); blind > 0.50 would mean the family is not
  image-necessary here, reported as such. **Fail even on attribute queries -> the projector is broken: fix it before
  any C3 line.** No bigger projector, no higher-resolution encoder (that would change the design to pass a check).
- **Tightened (Ender 2026-10-30, before any number on either set):** 135 rows give a difference SE of ~5-6 points,
  so "+15" could pass or fail on noise. The test set is now `vqa_attr_test` (`scripts/dl385/_tier3_attr_rows.py`):
  every CLEVR valA attribute query on the held-out test scenes (no image used by any train or val file), **1,283 rows
  on 1,146 scenes**. Pass = C8 - C7 >= 0.15 **and** the 95 % paired bootstrap interval (resampling scenes, 2,000
  draws) excludes 0 (`_tier3_c8_gate.py --family file --test-file vqa_attr_test`). `stages/stage1c.txt`.
- **Blank result (`stages/stage1b.txt`, blank-tier3-s42, 0.03 GPU-h): FAILS.** hub_conflict_test 0.380, irrelevant_test
  0.374 (bar 0.817 / 0.814 +- 0.03; untrained pad 0.024 / 0.021). irrelevant_val 0.28 -> 0.39 over 374 steps, flat over
  the last 150. One shared vector recovers ~45 % of the gap; the chain stopped there as pre-registered, and no C3 line
  runs. Leakage check (Ender): the blank's rows (b_train sources) and the check's rows (b_id_test sources) share no
  question or source row; they share subjects (922 of 955), as B's own id_test does by design. Options for Ender:
  per-slot learned blanks (196 x 1,024), a longer / higher-lr run of the one vector, or step 0 with the slots hidden.
- **Decision (Ender 2026-10-31): slots hidden at step 0, C3 initialised from C8.** A trained blank only reaches 0.38,
  so the damage is the 196 extra positions, not their content. Revised recipe for C3, C3-shuf and C5: the projector
  starts from the trained C8-LLaVA projector of the same seed (`vision.init_projector`; C8 s43-44 now train before
  C3 s43-44), so opening the write gate is rewarded from the first step (what defuses tier 1's ordering trap); the
  hide gate starts 99 % closed (`hide_bias_init` = atanh(0.99): key bias -4.6, ~1 % weight, positions closed up by
  0.99 per slot), so it keeps gradient. **C3 = C8 + gates**, and G3's comparison measures the gates. C8 keeps its slots
  visible, as LLaVA does. The blank config stays as the record of the failed fix; no arm loads it.
- **Two additions (mine, 2026-10-31):** (i) step-0 landmark `c2hid-tier3` (the revised recipe at lr 0) must be within
  0.03 of the plain hub (0.817 / 0.814) or the chain stops: g = 0.99 is not g = 1, and 196 pads at 1 % weight could
  still move the hub. (ii) C3 now trains a second 2.5 GPU-h budget on top of C8's, so "C3 - C8" mixes the gates with
  extra training; **C8-cont** (`c8cont-tier3`: C8 continued from its own projector on C3's schedule, no gates) x3 is
  the comparison that isolates the gates. Stage 1 runs over several days (15 GPU-h / day).

### Tier 3 narrowed (Ender 2026-10-31): conditional, 15 GPU-h, one question
- The 59 GPU-h budget is retired. **Preconditions:** (a) C8 passes the attribute bar (+15 points, scene-bootstrap 95 %
  interval excluding 0); (b) the placeholder fix (c2hid: slots hidden at step 0) within 0.03 of the plain hub. **Both
  pass -> one question:** does the gated projector cut hub interference relative to C8 at accuracy parity, with the
  hiding benefit above 0? Two arms (C3, C8-LLaVA) plus controls (C3-shuf, C7), capped at 15 GPU-h, run while tier 4's
  data and specialists are built (`stages/stage1.txt`). **Either fails -> tier 3 is cut and recorded; the write-up uses
  tiers 0-2.** In both cases: no projector rebuild, no stage 3; stage 2 only as one RT-q arm if time is left at the end.
  P1-P4 below stand for the narrowed question; C8-BLIP2, C5, C7 s43-44 are cut.
- **C8-cont dropped (mine, recorded):** the 15 GPU-h cap holds C8 s43-44 (2 x 2.0), C3-shuf (2.5) and C3 x3 (7.5) =
  14.0. C8-cont x3 (7.5) does not fit, so "C3 - C8" mixes the gates with C3's extra 2.5 GPU-h on top of C8. Stated as
  a confound of any positive result; one C8-cont seed (2.5 GPU-h, over the cap) is the check, Ender's call.
- **Precondition (a) result (`stages/stage1c.txt`, 2026-10-31): met.** vqa_attr_test (1,283 rows, 1,146 held-out
  scenes): C8-LLaVA s42 0.671 vs C7 s42 (4-epoch retrain) 0.460, **+21.1 points, 95 % interval [+17.6, +24.8]**.
  C8 s42 1.998 GPU-h (`configs/tier3/c8llava-tier3.yaml`). **Plateau missed narrowly:** means-mode tail difference
  0.013 vs the pre-registered < 0.01, so the gate script (which also required the plateau) exited 1 and the chain
  stopped there. Ender's 2026-10-31 precondition is the margin and the interval only, so the gate line now runs with
  `--plateau-report-only` (plateau printed, not part of pass). Flagged: C8 is still rising slightly; C3 starts from
  this projector, and C3 - C8 compares at the same C8 starting point.
- Precondition (b): c2hid runs first in `stages/stage1.txt`; the chain stops on a miss.
- **Precondition (b) result (2026-10-31, c2hid-tier3-s42 at lr 0): FAILS. Tier 3 is cut (Ender's rule).**
  hub_conflict_test 0.708, irrelevant_test 0.699 against the plain hub's 0.817 / 0.814 (bar +- 0.03; slotted with
  untrained pads 0.024 / 0.021; slots fully hidden, g = 1, 0.818 / 0.814; learned blank 0.380 / 0.374). Hiding the 196
  slots at g = 0.99 (about 1 % attention each, positions closed up by 0.99) still costs the hub about 11 points on its
  own questions: the residual 1 % over 196 positions is enough. No C3 line ran. Per Ender's 2026-10-31 decision: no
  projector rebuild, no stage 3, no stage 2; the write-up uses tiers 0-2. What tier 3 leaves on record: C8-LLaVA reads
  images (attribute bar +21.1 [+17.6, +24.8]); the step-0 placeholder problem (0.81 -> 0.02 with untrained pads, 0.38
  with a learned blank, 0.70 at 99 % hidden); about 4.5 GPU-h spent (C7 0.93, C8 2.0, earlier 2-epoch runs 1.4, blank
  0.03, landmarks).

### Stage 1 (one-way; G3 core)
- **P1:** C3 accuracy on CoGenT-B within C8-LLaVA's seed range (parity).
- **P2:** C3's hub interference on text-only questions below C8-LLaVA's beyond the seed ranges.
- **P3:** hiding benefit > 0 on irrelevant-image rows (<= 0.02 expected if tier 2's hide gate did not learn).
- **P4:** C3-shuf at C2; RT-shuf at C3's one-way level.

### Stage 2 (return trip)
- **Pre-check rule:** oracle crop helps -> resolution is the limit, RT-crop runs. Oracle crop does not help -> run
  RT-q vs one-way first; stop stage 2 (recording why) only if RT-q does not beat one-way either.
- **P5:** RT-open > RT-q > one-way on clutter rows (RT-q separates question-conditioned encoding from the first look).
- **P6:** RT-text (generous: templated sub-question) is strongest on joint rows and weakest on clutter.

### Stage 3 (mutual inhibition; only if stage 2 helps and tier 2's mutual inhibition learned suppression)
- **P7:** RT-rule (val-fitted percentile ranks) roughly matches RT-gated on conflict rows within the bootstrap
  intervals. Learned gates clearly winning is the callosal result and is flagged at once.

### Reporting rules
Three seeds minimum, mean and range; per-seed and fraction-open for bimodal gate arms (five seeds). Every table
carries the question-only row and labels RT-text as generous. Metrics split by row type (image-owned conflict,
hub-owned conflict, irrelevant image, joint, clutter).
