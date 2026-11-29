# Per-example predictions for the calibration experiments

426,188 rows in 42 gzip JSONL files (23.9 MB), one row per (example, arm). They are enough to recompute every
AURC, paired AURC difference and clustered bootstrap interval that `writeup/04-main-paper.md` reports for the
experiments below, without the datasets, the checkpoints or a GPU.

    python3 scripts/analysis/verify_per_item.py              # about 6 CPU-minutes; --jobs 4 for about 2 wall minutes
    python3 scripts/analysis/verify_per_item.py --boot all   # every interval in the summaries; tens of CPU-minutes

The verifier reads only this directory and the committed summaries, recomputes, and exits non-zero on any
difference. It needs Python 3.10 or later and no third-party package; the result on the committed files is
under "Verification result" below.

## What each file backs

| files | rows | paper | committed summary it reproduces |
|---|---|---|---|
| `tier2/confab_fresh.jsonl.gz`, `tier2/joint_fresh_key.jsonl.gz` | 34,236 | Table 3 (tier 2 2x2); Section 4 "The baseline that matters" (C6-tau 0.178, soft at T = 0.5 0.303, +0.125 [+0.105, +0.146]) and "The temperature was the confound" (0.162 against 0.178, [-0.033, +0.001]) | `freeze/tier2/rescore_2x2.json` |
| `tier4/retrained/rc_oracle_n{2,4,8}.jsonl.gz` | 51,840 | Section 4 table "Across N", retrained rows (the headline 0.05-0.06 edge); Figure 2; "The 2x2" paragraph; accuracy 0.932 / 0.889 against 0.965 / 0.946 at N = 8 | `freeze/tier4/compose_u/rc_oracle_n{N}.json` |
| `tier4/original/rc_oracle_n{2,4,8}.jsonl.gz` | 51,840 | the same table and figure, original (pre-registered) rows | `freeze/tier4/compose/rc_oracle_n{N}.json` |
| `tier4/{original,retrained}/rc_router-n{N}-tier4-s{seed}.jsonl.gz` (five per set) | 117,120 | Section 5.1 and 5.4: the same arms under trained routers (N = 2, 4 seed 42; N = 8 seeds 42-44); Figure 3's composed points | `freeze/tier4/compose{,_u}/rc_router-*.json` |
| `tier4/generalist/c1calib*.jsonl.gz` (18 runs) | 105,840 | Section 4, third bullet: the generalist's own confidence against C6-tau and against the soft arm (0.196 [0.116, 0.340] at N = 4, 0.201 [0.155, 0.268] at N = 8); Figure 3's generalist points | `freeze/tier4/compose/c1calib*.json` |
| `tier4/entropy_diag/n{2,4,8}.jsonl.gz` | 29,312 | Section 4 "What the reader takes from the distribution" (tail permuted / flattened) | `experiments/tier4/entropy_diag.json` |
| `scale7b/p1/test-s{0,1,2}.jsonl.gz` | 36,000 | Section 4, the 7B table and D / G_text / G_soft (Qwen2.5-7B-Instruct to Qwen3-8B on MuSiQue 2-hop, held-out test, three data seeds) | `experiments/scale7b/results/p1/curves-test-s{0,1,2}.json` |

`MANIFEST.json` lists every file with its row count, size, SHA-256 (of the `.gz` and of the JSONL inside), the
summary it backs and the per-row source files it was built from, named relative to the results freeze
(`freeze:`) or the build disk (`scratch:`).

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
| tier 2 | `text` | C3-argmax's answers, which are the text channel at tier 2 (argmax is text, Section 3). Gated on `w_logp_sum` it is C6-tau; gated on `r_margin` it is text/reader. |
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

The writer scores are identical across `c6`, `c3argmax` and `c3soft` on a row under the same router: one writer
pass serves all three.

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

## Recomputing a number by hand

AURC for one arm and one score: take the rows of a split and arm in id order, sort by descending score (a stable
sort; null counts as -inf), and average `1 - (running accuracy)` over the rows. The paired difference is the
difference of two AURCs over the same ids. The interval: draw clusters with replacement (as many draws as there are
distinct clusters), weight each row by the product of its clusters' counts, recompute the weighted AURCs, repeat
1,000 times with `random.Random(0)`, take the 2.5% and 97.5% order statistics. Both sides of a paired difference
use the same draws. The code is `scripts/dl385/_tier2_risk_coverage.py` (`curve`, `aurc`, `boot`), which the
verifier imports.

Example, the retrained N = 8 row of the Section 4 table: `tier4/retrained/rc_oracle_n8.jsonl.gz`, split
`n8_confab`; `c3soft` by `r_margin` gives 0.0433, `c6` by `w_logp_sum` gives 0.1001, paired difference
[-0.0712, -0.0425].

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

The summaries store four decimals, so each recomputed value is rounded to four decimals and then has to equal the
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
- **Tier 2, three numbers of Section 4 outside Table 3**: the gap with a second writer seed ([+0.108, +0.150]),
  with the reader B3r ([+0.200, +0.251]) and the weaker-of-two-signals gate ([+0.084, +0.106]). Their per-row
  files exist in the freeze, but their summaries (`risk_coverage*.json`) are not among the committed files, so
  there is nothing here to verify them against and they were left out. The confabulation rates and the AUC of
  B2's margin (0.193 against 0.497; 0.80 against 0.52) are not recomputed by the verifier, though the T = 0.5
  rows they were computed on are in `tier2/confab_fresh.jsonl.gz`.
- **Tier 4, how T was chosen**: the validation rows (`n{N}_conf_val`, five temperatures) and the eval-only
  extension to T = 3 and 4. Only the selected T per N and specialist set is exported, so the selection itself
  cannot be redone from these files.
- **Tier 4 arms that carry no calibration claim**: the shuffled-writer control, the no-channel and
  true-intermediate landmarks (`c2`, `c6o`), the post hoc writer-unknown arm, the N = 8 upgrade check.
- **Generalists**: the retrained-set comparison (one seed; its generalist rows are byte-identical to the ones
  here, but its summaries are not committed), the 4B run at matched GPU-hours (`c1calib_4b_gpuh`), the step-7,000
  rerun of Section 5.1, and the generalists' full generations (dropped for size; `pred` is kept).
- **Per-hop writer scores** on 3-hop chains: only the chain-level aggregate the paper gates on.
- **7B**: the calibration split (T / K selection and the preconditions), the unselected grid points on test, the
  landmark and control arms (`argmax`, `c6o`, `c2`, `cb`, `c1ctx`, `shuftext`, `shufsoft`), the writer's top-K
  logits, and the same-model replication P2, which was void at its precondition and has no test rows.

## Regenerating

`scripts/analysis/export_per_item.py` rebuilds this directory from the per-row prediction files of the results
freeze and the build disk (`--freeze`, `--scratch`); it needs those files, which are not public. Its output is
deterministic: a re-run reproduces the hashes in `MANIFEST.json`. Tests: `tests/test_per_item_export.py` runs the
original scorers on synthetic rows, exports them, and requires the verifier to reproduce the scorers' summaries.
