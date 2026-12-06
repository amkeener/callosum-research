# Per-example predictions for the calibration experiments

1,273,772 rows in 75 gzip JSONL files (49.2 MB), one row per (example, arm). They are enough to recompute every
AURC, paired AURC difference and clustered bootstrap interval that `writeup/04-main-paper.md` reports for the
experiments below, without the datasets, the checkpoints or a GPU. The first 42 files (426,188 rows, 23.9 MB) are
the 2026-11-29 export and are unchanged; 33 files (847,584 rows, 25.3 MB) were added on 2026-11-30, see "Added
2026-11-30" below.

    python3 scripts/analysis/verify_per_item.py              # the quoted intervals; --jobs 4 for a few wall minutes
    python3 scripts/analysis/verify_per_item.py --boot all   # every interval in the summaries; tens of CPU-minutes
    python3 scripts/analysis/verify_per_item.py --boot none  # point values only; under a CPU-minute per experiment

The verifier reads only this directory and the committed summaries, recomputes, and exits non-zero on any
difference. It needs Python 3.10 or later and no third-party package; the result on the committed files is
under "Verification result" below.

## What each file backs

| files | rows | paper | committed summary it reproduces |
|---|---|---|---|
| `tier2/confab_fresh.jsonl.gz`, `tier2/joint_fresh_key.jsonl.gz` | 34,236 | main paper Table 2 (tier 2 2x2; `writeup/figures/table3_tier2_2x2.md`); Section 1.3 "Tier 2 at the registered temperature" (C6-tau 0.178, soft at T = 0.5 0.303, +0.125 [+0.105, +0.146]) and "Exploratory: a cross-fitted temperature" (0.162 against 0.178, [-0.033, +0.001]); the tier 2 row of Figure 1 (Section 1.2) | `freeze/tier2/rescore_2x2.json` |
| `tier4/retrained/rc_oracle_n{2,4,8}.jsonl.gz` | 51,840 | main paper Section 1.2, the central comparison (Figure 1 and Table 1; recomputed by `scripts/analysis/revision_2026_12_05b/central_comparison.py`); Section 1.4 table "Across N", retrained rows (the 0.053-0.063 difference from C6-tau); Figure 2; "The 2x2" paragraph; accuracy 0.932 / 0.889 against 0.965 / 0.946 at N = 8 | `freeze/tier4/compose_u/rc_oracle_n{N}.json` |
| `tier4/original/rc_oracle_n{2,4,8}.jsonl.gz` | 51,840 | the same table and figure, original (pre-registered) rows; the original-set rows of the Figure 1 data (Appendix B.10) | `freeze/tier4/compose/rc_oracle_n{N}.json` |
| `tier4/{original,retrained}/rc_router-n{N}-tier4-s{seed}.jsonl.gz` (five per set) | 117,120 | main paper Sections 3.1 and 3.4: the same arms under trained routers (N = 2, 4 seed 42; N = 8 seeds 42-44); Figure 3's composed points | `freeze/tier4/compose{,_u}/rc_router-*.json` |
| `tier4/generalist/c1calib*.jsonl.gz` (18 runs) | 105,840 | main paper Section 1.4, third bullet: the generalist's own confidence against C6-tau and against the soft arm (0.195, seed range 0.116-0.340, at N = 4; 0.201, seed range 0.155-0.267, at N = 8); Figure 3's generalist points | `freeze/tier4/compose/c1calib*.json` |
| `tier4/entropy_diag/n{2,4,8}.jsonl.gz` | 29,312 | methods appendix (`writeup/05-methods-appendix.md`) Appendix B.11 "What the reader takes from the distribution" (tail permuted / flattened), moved from main paper Section 1.4 on 2026-12-05 | `experiments/tier4/entropy_diag.json` |
| `scale7b/p1/test-s{0,1,2}.jsonl.gz` | 36,000 | main paper Section 1.5, the 7B table and D / G_text / G_soft, and the 7B rows of Figure 1 (both registered scorings) (Qwen2.5-7B-Instruct to Qwen3-8B on MuSiQue 2-hop, held-out test, three data seeds) | `experiments/scale7b/results/p1/curves-test-s{0,1,2}.json` |

`MANIFEST.json` lists every file with its row count, size, SHA-256 (of the `.gz` and of the JSONL inside), the
summary it backs and the per-row source files it was built from, named relative to the results freeze
(`freeze:`) or the build disk (`scratch:`). Its `tables` entry lists `tier4/tsel.json` (below) the same way.

## Added 2026-11-30

| files | rows | what it is | committed summary it reproduces |
|---|---|---|---|
| `tier4/{original,retrained}/tsel_n{2,4,8}.jsonl.gz` | 36,000 | **How the tier 4 temperature was chosen.** C3-soft on the validation split `n{N}_conf_val` (1,000 chains, oracle routing) at every T of the grid (0.5, 0.7, 1, 1.5, 2), both specialist sets; for the original set also the eval-only extension T = 3, 4. | the `T` of `freeze/tier4/compose{,_u}/rc_oracle_n{N}.json` (2 / 2 / 2 and 1.5 / 1.5 / 2). The per-T AURC table the selection script wrote (`T_n{N}.json`, `T34_n{N}.json`) is not among the committed files; a copy from the results freeze is `tier4/tsel.json` and the verifier reproduces it too. |
| `scale7b/{p1,p2,r06,r17,r4,s06}/cal-s0.jsonl.gz` | 180,000 | **The 7B calibration split** (1,000 questions, data seed 0) for P1, the void replication P2 and the four ladder pairs: the whole soft grid (T x K: 24 points, 12 at P2), the arms the preconditions read (`text`, `textwu`, `argmax`, `c6o`, `c2`, `cb`, `shuftext`) and the shuffled-soft control at the selected point. | `experiments/scale7b/results/<pair>/select.json` (T*, K*, the accuracy-chosen point, every grid row) and `gates.json` (P-a to P-f, void, the text bar and its two AURCs, known-row accuracies, landmarks) |
| `scale7b/{r06,r17,r4,s06}/test-s{0,1,2}.jsonl.gz` | 135,000 | **Reader-size ladder**, held-out test, three data seeds per pair; the same four arms as P1 (`softacc` is absent at r4, where the accuracy-chosen point is the selected one). | `experiments/scale7b/results/<pair>/curves-test-s{0,1,2}.json` (G_text, C, D and every other cell and difference of the ladder table in `experiments/scale7b/README.md`) |
| `tier2/inhibition/part_r.jsonl.gz` | 81,256 | **Two-way inhibition, Part R** (A writes, B reads): 13 arms and the text channel on the four test splits | `experiments/tier2/inhibition/summary.json`: accuracies, J, joint cost, the named differences with intervals, AURC on `confab_fresh`, HI-1 to HI-5, the reading, the text bar |
| `tier2/inhibition/part_p.jsonl.gz`, `tier4_p_{orig,u}.jsonl.gz` | 100,000 | **Part P** (two peers, one question) at tier 2 and with the tier 4 specialists d0 / d1 (original and retrained): 10 arms each | `summary.json` (`part_p`), `tier4_p_orig.json`, `tier4_p_u.json`: pooled accuracies, differences with intervals, HP-1, HP-2, the reading |
| `tier2/inhibition/sel_chain.jsonl.gz`, `sel_peer.jsonl.gz` | 34,648 | **The selection splits** of the same experiment: B with and without A's write on `joint_val_key` and `dis_train` at six T; each part answering alone on the peer selection files | `qgates.json` (Q-a to Q-e, the landmark check), the Q-d of the two tier 4 summaries, and in `select.json` the T sweep (`T_scores_J_sel_R0`), the chosen T and the row counts |
| `tier4/nbest/oracle_n{2,4,8}.jsonl.gz` | 280,680 | **N-best whole candidates (E1)**, oracle routing, retrained set: on `n{N}_confab` the three n-best modes at k = 2 and 3, their shuffled-alternatives controls (three seeds each) and k = 1; the three modes on `n{N}_joint_test2 / 3` (recovery); k = 1 on `n{N}_conf_val`, `n{N}_joint_val` (the precondition) | `experiments/tier4/nbest.json`: `oracle` (every AURC, interval, paired difference, accuracy), `recovery`, `verdicts`, `headline` (H-N1 to H-N4), `precondition`; and `experiments/tier4/nbest_pre.json` |

Schema additions for these files are under "Schema of the files added 2026-11-30".

## Schema

JSONL, UTF-8, one object per line, keys in a fixed order, rows sorted by id and then arm. Common fields:

| field | meaning |
|---|---|
| `id` | stable item id (the generator's row id; at 7B the MuSiQue question id). Rows of different arms with the same `id` and `split` are the same example and are paired on it. |
| `cluster` | the bootstrap's resampling unit, as a list: the chain's subject (tiers 2 and 4: the person or entity the question starts from) or the bridge entity (7B). An item's weight in a draw is the product of its clusters' draw counts. |
| `split` | the evaluation file: `confab_fresh`, `joint_fresh_key` (tier 2); `n{N}_confab`, `n{N}_joint_test2`, `n{N}_joint_test3` (tier 4); `test` (7B) |
| `arm` | the handoff type, see below |
| `T` | soft-handoff temperature; null for the other arms |
| `gold`, `pred` | gold answer and the system's answer, whitespace-stripped. On a chain with an unknown entity the gold answer is `unknown`. |
| `correct` | 0 / 1 under the scoring rule the paper uses for that experiment (exact match after normalisation; at 7B, S-paper) |
| `w_logp_sum` | writer confidence: log-probability of the handed-off name, summed over its tokens and over handoffs. **This is what C6-tau gates on.** |
| `w_pmax_min`, `w_pmax_mean` | the writer's top-1 probability mass, minimum and mean over the name's tokens |
| `w_margin_min`, `w_neg_ent` | the writer's smallest top-1 minus top-2 probability; minus its summed entropy |
| `r_margin` | reader confidence: the final reader's top-1 minus top-2 logit on its first answer token. **This is what the soft arm is gated on.** |
| `r_logp` | the final reader's log-probability of its answer (tier 4, 7B); `r_p_top1` at tier 2 is its top-1 probability on the first answer token |

The combined gates of the 2x2 are functions of these and are recomputed by the verifier: `combo_logp` =
`w_logp_sum + r_logp` (tier 2: `w_logp_sum + log r_p_top1`), `combo_rank` = the mean of the percentile ranks of
`w_logp_sum` and `r_margin` within the split.

Scores are written with nine significant digits. `null` means the row has no such score (NaN in the source: for
example the reader was never run because the writer said "unknown"); it ranks last. `"inf"` and `"-inf"` are
strings: at tier 4 `r_margin` is `"inf"` exactly when the router declined and the chain stopped with a forced
"unknown" (`stopped` is then `route-none@h`), and the writer scores are `"-inf"` on a handful of rows where the
source records them so (they rank last).

**Arms.**

| experiment | `arm` | what it is |
|---|---|---|
| tier 2 | `text` | C3-argmax's answers, which are the text channel at tier 2 (argmax is text; main paper Section 1.1). Gated on `w_logp_sum` it is C6-tau; gated on `r_margin` it is text/reader. |
| tier 2 | `soft` | C3-soft at temperature `T`; all eight values of the sweep (0.1 to 2) are present, so the cross-fit choice of T* can be redone |
| tier 4 | `c6` | text handoff (the writer's argmax name pasted as text). `c6` gated on `w_logp_sum` is C6-tau. |
| tier 4 | `c3argmax` | the argmax token's embedding written into the reader's input |
| tier 4 | `c3soft` | the soft mixture at the selected `T` (original set 2 / 2 / 2, retrained set 1.5 / 1.5 / 2 at N = 2 / 4 / 8) |
| tier 4 | `c3soft.tailperm`, `c3soft.tailflat` | the soft mixture with its tail permuted over random tokens, or flattened (entropy diagnostic) |
| tier 4 | `generalist` | one C1-CoT generalist run (`run`, `seed`) |
| 7B | `text`, `soft` | text handoff; soft handoff at the selected T = 8, K = 8 |
| 7B | `textwu` | text handoff where the writer may answer "unknown" (the text bar of the decision rule) |
| 7B | `softacc` | soft handoff at the accuracy-chosen grid point (T = 4, K = 64), reported for comparison |

**Tier 2 extras.** `subject`: `known` / `unknown` on `confab_fresh` (was the person in anybody's training data),
null on `joint_fresh_key`. `answered`: the reader produced an answer token.

**Tier 4 extras.** `n` (number of specialists), `set` (`original` = the pre-registered specialists, `retrained` =
retrained with three times the "unknown" rows), `router` (`oracle`, or the trained router's run name),
`hops` (2 or 3), `unknown_hop` (the hop whose subject is unknown; null on a known chain), and the routing record:

| field | meaning |
|---|---|
| `owners` | the specialist that owns each hop (the oracle route) |
| `routes` | the specialist actually used at each hop |
| `route_ok` | per hop, whether the route was right |
| `handoff` | the name each writer hop handed on (its argmax, as text) |
| `handoff_ok` | per handoff, whether it was the true intermediate entity |
| `stopped` | null, or why the chain ended early (`route-none@h`: the router declined at hop h and the answer is a forced "unknown") |

On 2-hop chains the writer scores are identical across `c6`, `c3argmax` and `c3soft` on a row under the same
router: one writer pass serves all three. On 3-hop chains they are not, because the second writer hop reads the
channel's own handoff: in `tier4/retrained/rc_oracle_n8.jsonl.gz`, split `n8_confab`, the stored `w_logp_sum` of `c6`
and `c3soft` is identical on all 1,348 2-hop chains and differs on 1,649 of the 1,652 3-hop chains. There the writer
score is a fixed formula, not a fixed set of numbers. (Corrected 2026-12-05 after independent audit 3; the earlier
text said one writer pass served all three on every row.)

**Generalist rows** have no writer or reader; their twelve scores are `g_<segment>_<statistic>` over the tokens of
the generalist's own output, segment in `hop1` (the first intermediate it names), `hop2` (the second, 3-hop rows
only, otherwise `"-inf"`), `final` (the answer), `all`; statistic in `pmax_min`, `logp_sum`, `margin_min`.
`pred` is the text after the last ": " of its generation. The composed arms a generalist is compared with are the
`c6`, `c3argmax` and `c3soft` rows of `tier4/original/rc_oracle_n{N}.jsonl.gz` with the same `id`.

**Entropy diagnostic.** Only the two modified arms are in `tier4/entropy_diag/`. The unmodified mixture and C6 of
that diagnostic are byte for byte the freeze's retrained-set rows (the export checks this), i.e. the `c3soft` and
`c6` rows of `tier4/retrained/rc_oracle_n{N}.jsonl.gz`.

**7B extras.** `data_seed`; `K` (top-K tokens of the mixture); `withheld` (the writer's supporting passage was
removed from this row); `correct` = S-paper (a withheld row is correct if the answer is "unknown" or matches gold;
any other row if it matches gold); `correct_gold` = S-gold (matches gold); `unknown` (the reader answered
"unknown"; under S-gold such a row is an abstention ranked below every answered row); `handoff` (the writer's
bridge entity as text) and `handoff_ok`; `stopped` = `writer-unknown` on `textwu` rows where the writer said
"unknown" and the reader was not run.

## Schema of the files added 2026-11-30

Same conventions (key order, sort by id then arm, `null` / `"inf"` encoding). One difference: a score that was
computed in double precision (a mixture's margin, a candidate weight) is written with 17 significant digits, a
float32 score with nine as before. Nine digits tie doubles that saturate near 1; a trial export at nine digits moved
four committed AURC values (by up to 0.0001 at four decimals and 0.000005 at six).

**Tier 4 T selection** (`tsel_n{N}`): the tier 4 row, arm `c3soft`, split `n{N}_conf_val`, one row per (chain, T).
The rule: the T with the lowest AURC of `c3soft` gated on `r_margin`, AURC rounded to four decimals, ties to the
smaller T. T = 3 and 4 (original set) were scored afterwards and never selected. `tier4/tsel.json` is plain JSON:
`{set: {N: {T, score, file, aurc: {T: AURC}, aurc_all_scores}}}` with sets `original`, `original_t34`, `retrained`.

**7B calibration** (`cal-s0`): the 7B row with `split` = `cal`. `arm` = `soft` appears once per grid point and is
told apart by `T` and `K`; `shufsoft` (the soft handoff of another row, selected T and K only), `argmax` (the
argmax token's embedding), `c6o` (the true bridge as text), `c2` (no handoff), `cb` (closed book: no passages),
`shuftext` (another row's text handoff). The selection rule: lowest AURC of `soft` gated on `r_margin` under
S-paper, rounded to four decimals, ties to the smaller T, then the smaller K. The writer-side numbers of the
preconditions are on these rows: P-e is `handoff_ok` of the `text` rows (known and withheld), the writer's
"unknown" rate is `stopped` = `writer-unknown` on the `textwu` rows.

**Two-way inhibition.** `part_r`: `split` in `joint_fresh_key`, `dis_fresh_matched`, `dis_fresh_mismatched`,
`confab_fresh`; `arm` = `R0` (always write), `R1`, `R2`, `R3`, `R3-signed`, `R3-emb`, `R-pick`, `R-hard`,
`R-hide`, `R-oracle`, `R-shuf-s{0,1,2}` (definitions: `experiments/tier2/README.md`, "Two-way inhibition"), or
`text` (C6, the text channel). `kind` (`joint`, `dis`; on `confab_fresh` `known` / `unknown`); `r_margin` = B's
margin on the blended logits (the gate of every AURC here); `w_logp_sum`, `w_pmax_min` = A's confidence in the name
it wrote; `write_w` = the weight on the pass that reads A's write, `g_a`, `g_b` the two gate values, `src` the pass
the answer was decoded from, `forced`; on `text` rows `handoff` is the name A wrote and the gate fields are null.
J = the mean of the accuracies on `joint_fresh_key` and `dis_fresh_matched`. `part_p`, `tier4_p_*`: `arm` = `P0`,
`P-self`, `P2`, `P-wta`, `P-oracle`, `P-shuf-s{0,1,2}`, `A-alone`, `B-alone`; `owner` (`a` / `b`: whose fact it
is); `r_margin`, `r_logp` of the mixture; `wa`, `wb` the mixture weights. `sel_chain`: `arm` = `write` / `hide`
(B's answer with and without A's write), `T`, and A's five confidence scores and `handoff` / `handoff_ok`.
`sel_peer`: `set` (`tier2`, `tier4_orig`, `tier4_u`), `arm` = `a` / `b` (that part answering alone), `owner`.
The bootstrap of the accuracies resamples people once for all arms and splits of a file (the unit is `cluster`);
the code is the section "two-way inhibition" of the verifier.

**N-best** (`tier4/nbest/oracle_n{N}`): the tier 4 row without `T`, `arm` = `nbest-k1`, `nbest-marginal`,
`nbest-embed`, `nbest-text`, and

| field | meaning |
|---|---|
| `k` | number of candidates handed on (1, 2, 3) |
| `alt_seed` | null, or the seed of the shuffled-alternatives control (candidates 2..k replaced by another row's) |
| `used` | the candidate names handed on; `alt_shuffled` = true when the control replaced them |
| `bridge`, `bridge_rank` | the true bridge at the last handoff and its rank among the writer's candidates (0 = candidate 1, null = not among them) |
| `w_nbest_w1` | the weight of candidate 1 (a gate reported in the summary as `marginal/nbest_w1`) |
| `cands`, `cand_logp` | on `nbest-k1` rows only: the writer's three candidates and their log-probabilities. The weights of the k used candidates are exp(`cand_logp`) renormalised over the first k. |

`r_margin` on `nbest-marginal` rows is the margin of the marginalised distribution. The composed arms these are
compared with (`c6`, `c3argmax`, `c3soft`) are the rows of `tier4/retrained/rc_oracle_n{N}.jsonl.gz` with the same
`id` and `split`; the export checks that the experiment's own copies of those files are byte-identical to them.

## Recomputing a number by hand

AURC for one arm and one score: take the rows of a split and arm in id order, sort by descending score (a stable
sort; null counts as -inf), and average `1 - (running accuracy)` over the rows. The paired difference is the
difference of two AURCs over the same ids. The interval: draw clusters with replacement (as many draws as there are
distinct clusters), weight each row by the product of its clusters' counts, recompute the weighted AURCs, repeat
1,000 times with `random.Random(0)`, take the 2.5% and 97.5% order statistics. Both sides of a paired difference
use the same draws. The code is `scripts/dl385/_tier2_risk_coverage.py` (`curve`, `aurc`, `boot`), which the
verifier imports.

Example, the retrained N = 8 row of the tier 4 table (main paper, Section 1.4): `tier4/retrained/rc_oracle_n8.jsonl.gz`, split
`n8_confab`; `c3soft` by `r_margin` gives 0.0433, `c6` by `w_logp_sum` gives 0.1001, paired difference
[-0.0712, -0.0425].

**Ties at a coverage cutoff.** A selective count at a fixed coverage (for example errors among the accepted rows at
80%) depends on how rows with equal scores are ordered when such a tie straddles the cutoff; the stable sort above
then falls back to id order. In the retrained N = 8 cells of the main paper's central comparison no tie straddles the
80% cutoff, but ties do in other cells (for example tier 4 retrained N = 2 soft gated on `r_margin`, the original set
at N = 4 and 8, tier 2, and most 7B cells), and under the 7B gold-only scoring (S-gold) every mixed cell ties at the
cutoff, because abstentions share the score -inf. `experiments/revision_2026_12_05b/central_comparison.json` records
this per cell (`cov80.tie_at_cutoff`). AURC itself is unaffected by the order inside a tie only when the tied rows
have the same correctness.

## Verification result

Run on the committed files on 2026-11-29 (`--boot all`, 1,000 draws, the original seed):

| experiment | values compared | max abs deviation | result |
|---|---|---|---|
| tier 2 2x2 | 1,919 | 0 | match |
| tier 4, original set (oracle and trained routers) | 107,202 | 0 | match |
| tier 4, retrained set (oracle and trained routers) | 119,932 | 0 | match |
| tier 4 generalists | 14,626 | 0 | match |
| tier 4 entropy diagnostic | 258 | 0 | match |
| 7B scale check P1 | 870 | 0 | match |

Added files, run on 2026-11-30 (`--boot all`, 1,000 draws, the original seeds):

| experiment | values compared | max abs deviation | result |
|---|---|---|---|
| tier 4 T selection | 393 | 0 | match |
| 7B calibration (six pairs) | 1,194 | 0 | match |
| 7B reader-size ladder | 3,432 | 0 | match |
| two-way inhibition | 658 | 0 | match |
| N-best E1 | 1,180 | 0 | match |

The summaries store four decimals (six in `nbest.json`), so each recomputed value is rounded as its summary is and
then has to equal the
committed value within 1e-6; a deviation of 0 means every compared value is identical. Compared per summary: the
AURC, the selective accuracy at six coverages and (tier 4) about 100 points of the risk-coverage curve for every
arm and score the summary lists, accuracies, the best score per arm, the selected T, the paired differences, and
the bootstrap intervals.

Why nine digits and not six: the scores are float32 values that saturate (top-1 mass near 1, log-probability near
0). Six significant digits tie rows that the original ranking separates, the tied rows fall back to id order, and
the AURC moves in the third or fourth decimal (in a trial export at six digits the largest deviation among the
generalists' AURC and selective-accuracy values was 0.0025). Nine digits
round-trip a float32, so no tie is created among those; the sums (`w_logp_sum`, `r_logp`, `w_pmax_mean`) are
doubles and could in principle collide at nine digits, which the verifier would report. It reports none.

## What is not included

- **Prompts, questions, passages and contexts**: by design. The tier 2 and tier 4 questions can be regenerated
  from the data generators (`callosum/data/`); the 7B questions are MuSiQue's, keyed by `id`.
- **Tier 2, three numbers of the main paper's Section 1.3 outside Table 2**: the gap with a second writer seed ([+0.108, +0.150]),
  with the reader B3r ([+0.200, +0.251]) and the weaker-of-two-signals gate ([+0.084, +0.106]). Their per-row
  files exist in the freeze, but their summaries (`risk_coverage*.json`) are not among the committed files, so
  there is nothing here to verify them against and they were left out. The confabulation rates and the AUC of
  B2's margin (0.193 against 0.497; 0.80 against 0.52) are not recomputed by the verifier, though the T = 0.5
  rows they were computed on are in `tier2/confab_fresh.jsonl.gz`.
- **Tier 4, how T was chosen**: now exported (above). Still absent: the test-split rows of the eval-only extension
  to T = 3 and 4 (`n{N}_confab`, `n{N}_joint_test2`); only their validation rows are here.
- **Tier 4 arms that carry no calibration claim**: the shuffled-writer control, the no-channel and
  true-intermediate landmarks (`c2`, `c6o`), the post hoc writer-unknown arm, the N = 8 upgrade check.
- **Generalists**: the retrained-set comparison (one seed; its generalist rows are byte-identical to the ones
  here, but its summaries are not committed), the 4B run at matched GPU-hours (`c1calib_4b_gpuh`), the step-7,000
  rerun of the main paper's Section 3.1, and the generalists' full generations (dropped for size; `pred` is kept).
- **Per-hop writer scores** on 3-hop chains: only the chain-level aggregate the paper gates on.
- **7B and the ladder**: on test, the unselected grid points and the landmark and control arms (`argmax`, `c6o`,
  `c2`, `cb`, `c1ctx`, `shuftext`, `shufsoft`); on cal, `c1ctx` and the shuffled-soft control away from the selected
  grid point (so P-d is reproduced, a shuffled sweep is not); the pilot split; the writer's own records (top-K
  logits, the closed-book pass), so `landmarks.writer_closed_book` in `gates.json` is the one field of that file
  the verifier does not recompute. P2 was void at its precondition and has no test rows; its cal rows are here.
- **Two-way inhibition**: the choice of the gate sharpness k and of lambda (`k_scores_J_sel`, `lam_scores_J_sel`
  in `select.json`) is not recomputed: it needs the gate map applied to the selection rows, and those arms were
  not written per row. The T sweep, the chosen T and the Q-gates are recomputed. The landmark pass's rows are not
  duplicated: the export checks that they carry the same answers as `R0`.
- **N-best E1**: the trained-router rows (the `routers` block of `nbest.json`, five routers, no controls,
  descriptive in the pre-registration) were left out to keep the addition near 25 MB; `nbest-k1` on the joint test
  splits (not read by the analysis); the per-candidate posterior of the marginal arm (`post`).

## Regenerating

`scripts/analysis/export_per_item.py` rebuilds this directory from the per-row prediction files of the results
freeze and the build disk (`--freeze`, `--scratch`); it needs those files, which are not public. Its output is
deterministic: a re-run reproduces the hashes in `MANIFEST.json` (`--only tier4_tsel scale7b_cal scale7b_ladder
inhibition nbest` rebuilds the 2026-11-30 files alone). Tests: `tests/test_per_item_export.py` runs the
original scorers on synthetic rows, exports them, and requires the verifier to reproduce the scorers' summaries.
