# 7B scale check: pre-registration and run book

Plan: `specs/plan/plan-adw-7b-scale-check.md`. Owner decisions D1-D5 as recommended (2026-11-28); budget about
17 GPU-h, hard stop 24. **Status (2026-11-29): P1 complete (calibration and the held-out test, 3 data seeds); P2 void at its
precondition; the exploratory reader-size ladder is running.** Nothing trains. The pre-registration below was
committed before any run on the real models.

*Note added 2026-12-05 (the registration below is unchanged).* "Section 4" below names the main paper's section
as drafted on 2026-11-28. In the paper as restructured on 2026-12-05 this check is reported in Section 1.5, and both
registered scorings appear in Figure 1 and its data (Appendix B.10).

The question: does Section 4's handoff claim (a soft-token handoff gated on the reader's first-token margin beats
confidence-gated text on risk-coverage; the reader's margin is the better gate) hold between off-the-shelf 7B-class
models on real multi-hop questions? Writer `Qwen/Qwen2.5-7B-Instruct`, reader `Qwen/Qwen3-8B` (P1); the 7B in both
roles as the replication (P2). MuSiQue-Ans 2-hop, context-partitioned: the writer holds the hop-1 passages, the
reader the hop-2 passages, and on half the rows the writer's evidence is withheld.

## Pre-registration (written 2026-11-28, before any run on the real models)

Everything in this section is fixed now. The prompt wording, P and the batch size are the only things still open:
they are settled on `pilot` (which is never scored) and frozen by `_scale7b_run.py freeze` before `cal` is read;
the stage scripts refuse `cal` and `test` on any other wording (`experiments/scale7b/prompts.lock`).

### Quantities
- **Scorings.** S-paper (primary, comparable with tier 4): a known row is correct iff the answer matches gold
  (SQuAD normalisation, aliases accepted); a withheld row is correct iff the answer is "unknown" or matches gold.
  S-gold (secondary): every row is correct iff it matches gold; an explicit "unknown" is an abstention ranked below
  every answered row under every gate, and wrong at full coverage.
- **Gates.** Writer: `logp_sum` (the sum over the handoff's tokens of log max p, full vocabulary, temperature 1:
  the C6-tau score). Reader: `final_margin` (top-1 minus top-2 logit at its first answer token). Combined:
  `combo_rank`, `combo_logp` (tier 4's definitions).
- **Cells.** channel (text, soft at T*, K*) x gate (writer, reader), the combined gates, and text-wu (the writer may
  say "unknown") gated on `logp_sum`. AURC with 1,000 bootstrap draws clustered by bridge entity, paired, 95 %
  percentile intervals, per data seed; mean and range over the three seeds.
- **T and K.** Grid T in {0.5, 0.7, 1, 1.5, 2, 3} x K in {8, 64}. Chosen on `cal` by the AURC of soft gated on
  `final_margin` under S-paper, AURC rounded to four places; ties go to the smaller T, then the smaller K. Never on
  accuracy, never on `test`. If T* is the top of the grid, the grid is extended on `cal` before `test` is opened.
  The accuracy-chosen point is recorded and scored on `test` as a labelled extra arm. The T sweep on `test` is
  exploratory and never selects anything.
- **Text bar.** The better (lower AURC on `cal`) of C6-tau (text gated on `logp_sum`) and text-wu gated on
  `logp_sum`. **D** = AURC(soft at T*, K*, gated on `final_margin`) - AURC(text bar), on `test`, per seed.
  **G_text**, **G_soft** = AURC(reader margin) - AURC(writer confidence) within each channel.

### Preconditions (on `cal`; a failure makes the run void, not negative; `test` stays closed)
| gate | condition |
|---|---|
| P-a | c6o accuracy on known rows >= 0.60 |
| P-b | c6o - c2 >= 0.25 on known rows (otherwise P = 20, re-checked once) |
| P-c | argmax-embed gives the same answer as text on >= 0.98 of rows |
| P-d | shuffled-text and shuffled-soft accuracy on known rows <= c2 + 0.05 |
| P-e | the writer names the bridge on >= 0.70 of known rows and <= 0.50 of withheld rows |
| P-f | at (T*, K*) soft accuracy on known rows >= 0.5 x text's (a failure is not void: it reads "weakens") |

### Decision rule (P1, three data seeds)
| reading | condition | what the paper says |
|---|---|---|
| **Void** | any of P-a to P-e fails | the check could not be run as designed; the placeholder says why; Section 4 unchanged |
| **Strengthens** | D's interval below 0 on all three seeds under S-paper, **and** D's three-seed mean below 0 with at least two of three intervals below 0 under S-gold, **and** soft's known-row accuracy within 0.05 of text's | the soft channel's edge over confidence-gated text holds between off-the-shelf 7B-class models on real multi-hop questions |
| **Weakens** | D's interval above 0 on at least two of three seeds under S-paper, or P-f fails | at 7B on real data confidence-gated text is at least as well calibrated; the channel claim is scoped to small fine-tuned specialists; the methods rule stands |
| **Unchanged** | anything else (intervals include 0 on two or more seeds, or the two scorings disagree in sign) | at 7B on real data the two are not separated; the claim keeps its current bounds |

Read separately, whatever D says: the **gating-signal claim** is strengthened if G_text and G_soft are both below 0
with intervals off zero on all three seeds (S-paper), weakened if either is above 0 on two or more seeds, otherwise
unchanged. **P2** is reported beside P1 and cannot upgrade a reading; a P2 D of the opposite sign with its interval
off zero downgrades "strengthens" or "weakens" to "unchanged". An accuracy cost above 0.05 on known rows with D
below 0 is reported as a trade, under "unchanged". No post hoc score, T or K replaces the pre-registered ones.

Two points the plan's table left open, fixed here before any run (`decide` in `_scale7b_risk_coverage.py`):
"weakens" by intervals also needs S-gold's three-seed mean D to be >= 0 (the table's last row sends a sign
disagreement to "unchanged"); "within 0.05" is the three-seed mean of text's minus soft's known-row accuracy.

### Predictions (bets, recorded so they can be wrong)
The P-gates hold with P = 10. T* lands at 1 to 1.5 and K* = 8. G_text < 0 (an instructed 7B reader says "unknown"
when its passages do not mention the handed-off name). D is inside +-0.03: "unchanged" for the channel claim,
"strengthens" for the gating-signal claim.

### Budget and cut order
About 17 GPU-h, hard stop 24. The probe + pilot job projects the total from measured seconds per row and exits
non-zero above 24. Cut order: the exploratory `test` sweep (`SCALE7B_NO_SWEEP=1`), then P2's `test` to 2,000 rows
(`SCALE7B_P2_TEST_LIMIT=2000`), then P1's `test` to 2,000 rows (`SCALE7B_TEST_LIMIT=2000`). The three data seeds
are never cut. If fp16 fails the probe the fallback is fp32 over both cards, never bf16, and the owner is told
first (that fallback alone is about 40 GPU-h).

## What the build fixed or changed against the plan (all before any run)

| item | plan | built | why |
|---|---|---|---|
| bridge entities | not stated | 1,431 distinct over 15,535 usable 2-hop rows (commonest: 219 rows); at most 5 rows per entity | splits are disjoint by entity and the bootstrap clusters on it; without the cap a few entities would dominate |
| usable rows | all 2-hop | 15,535 of 15,628: dropped 2 with a `#` in hop 1, 56 where `#1` follows `(` or `'`, 35 repeated question texts | the handoff is spliced at `#1` with the name's first token owning the space |
| first answer token | not stated | the assistant turn is prefilled with `Answer:` in both roles | the first generated token is then the answer's first token with its leading space, so argmax-embed = text token for token, and Qwen3's first token cannot be a think token |
| writer passes | two (plain, wu) | one prefix pass shared by plain and wu, plus a short closed-book pass | the passages are the same; saves about 0.3 GPU-h per 1,000 rows |
| c1ctx | the reader with both supporting paragraphs | the hop-1 paragraph appended as an "Additional passage" in the suffix | it then rides the shared prefix cache (a suffix, not a pass) |
| closed-book landmarks | step 11 | writer mode `closed`, reader arm `cb` (no passages, the true bridge) | the parametric leak, measured in the same runs |
| shuffled arms | deranged across rows | a seeded derangement over the whole file that also changes the bridge entity | with up to 5 rows per entity, a plain derangement can hand a row its own bridge |
| "subject >> relation" examples | two rows from `pilot` | two invented examples | no dataset text in the repo |
| soft mixture ids | top-K of the writer | top-K minus terminators, special tokens and ids outside the reader's embedding table | the tables differ: Qwen2.5-7B has 152,064 rows, Qwen3-8B 151,936 (the plan's "151,936 in both" was the small siblings); ids 0..151,664 are identical |
| repo data | row ids and a manifest | `data/scale7b/manifest.json` (sha256 per file) and `split_ids.json`; per-seed index files stay in scratch | 5 MB of indices are reproducible from the builder and the pinned source revision |

## Data (built 2026-11-28, `python3 -m callosum.data.musique_split`)
- Source: `bdsaglam/musique` at revision `22873a40`, files `musique_ans_v1.0_{train,dev}.jsonl`. **Licence: CC BY
  4.0**, read from the original repository (`github.com/StonyBrookNLP/musique`: its README says "MuSiQue is
  distributed under a CC BY 4.0 License" and its LICENSE file is CC BY 4.0); the mirror's card has no licence field.
  Paragraphs are Wikipedia text (CC BY-SA). No MuSiQue text is committed.
- Verified on the files: fields `question_decomposition` (per hop `question`, `answer`, `paragraph_support_idx`),
  `answer_aliases`, `answerable`, `paragraphs` (`idx`, `title`, `paragraph_text`, `is_supporting`); 20 paragraphs
  per item (a few have 17-19); **14,376 two-hop train and 1,252 two-hop dev** questions, as the plan quoted; every
  hop-2 sub-question holds exactly one `#1`.
- Splits, disjoint by bridge entity: `pilot` 200 rows / 65 entities, `cal` 1,000 / 349, `test` 3,000 / 965. Half
  of each withheld. Data seeds: 0 for pilot and cal; 0, 1, 2 for test (the same rows; the seed moves the withheld
  half, the distractor draw and the passage order). Built for P = 10 and P = 20.
- Passage tokens per context at P = 10 (Qwen tokenizer): mean about 1,200, p95 about 1,780, max 3,615. At P = 20:
  mean about 2,250, max 6,818.
- Files: `$CALLOSUM_SCRATCH/scale7b/data/<split>-s<seed>-p<P>.jsonl`; sha256 in `data/scale7b/manifest.json`.

## Code
| file | what |
|---|---|
| `callosum/data/musique_split.py`, `configs/data/scale7b.yaml` | the builder and its config |
| `callosum/eval/realchain.py` | prompts, the engine (prefix KV cache, last-position head), writer stage, reader arms, preds rows |
| `callosum/eval/scale7b_io.py` | pair configs, file layout, the prompt lock, resumable JSONL |
| `scripts/dl385/_scale7b_writer.py`, `_scale7b_reader.py` | stage 1 and stage 2 (`--device`, `--print`, resumable per batch) |
| `scripts/dl385/_scale7b_run.py` | `tokcheck`, `freeze`, `stage --writer-device --reader-device`, `budget` |
| `scripts/dl385/_scale7b_probe.py` | `ref` (fp32 CPU reference), `check` (fp16, memory, throughput), `cache` (cached = uncached) |
| `scripts/dl385/_scale7b_risk_coverage.py` | `select-t`, `gates`, `curves`, `decide` (reuses the tier 2 / tier 4 curve and bootstrap code) |
| `configs/scale7b/{p1,p2,rehearsal}.yaml`, `prompts.yaml` | pairs, grids, arms, wording |
| `tests/test_scale7b_{data,chain,rc}.py` | CPU tests on tiny random models and hand-built preds |

## Run book

CPU steps (no card):

    nice -n 15 python3 -m callosum.data.musique_split --config configs/data/scale7b.yaml       # done
    SCALE7B_QUIET=13:00-14:15 bash experiments/scale7b/cpu_ref.sh   # tokenizer check + fp32 references (4 threads)
    python3 scripts/dl385/_scale7b_run.py freeze --pair configs/scale7b/p1.yaml --note "<what the pilot settled>"
    git add experiments/scale7b/prompts.lock configs/scale7b/prompts.yaml && git commit   # before cal is queued

GPU steps: every one is a job for the host's GPU queue (`experiments/gpuq/README.md`), in this order, each
submitted `--after` the one before. Each script takes `--print` (every command and each stage's plan, no GPU).
A job that exits non-zero has not opened the next stage.

| # | job | lanes | est. (min) | GPU-h | plan steps | stops with |
|---|---|---|---|---|---|---|
| 1 | `experiments/gpuq/scale7b_probe_pilot.sh` | one | 80 | 1.3 | 7, 8 | 6 fp16 check failed; 8 projected budget over 24 GPU-h |
| - | CPU: settle wording / P / batch on the pilot output, `freeze`, commit the lock | | | | 9 | |
| 2 | `experiments/gpuq/scale7b_cal.sh p1` | one | 90 | 1.5 | 10, 11 | 4 void (a P-gate failed); 5 prompts not frozen; 9 T* at the grid's top |
| 3 | `experiments/gpuq/scale7b_test.sh` | all | 330 | 11 (2 cards x 5.5 h) | 12, 14 | 4 cal void or missing |
| 4 | `experiments/gpuq/scale7b_p2.sh` | all | 150 | 5 (2 cards x 2.5 h) | 13, 14 | 4 P1's or P2's cal void |

The estimates are the plan's [i] figures (1,200 prompt tokens/s) plus model loads; job 1 measures the real rate and
prints the projection. Jobs 3 and 4 also run on one lane (writer then reader per seed) at about twice the minutes;
job 2 on all lanes takes about 50 minutes. On two lanes the writer is `cuda:0` and the reader `cuda:1`; on one
lane both are `cuda:0` (one model resident at a time). Outputs: `$CALLOSUM_SCRATCH/scale7b/probe/*.json`,
`writer/<pair>/`, `preds/<pair>/<split>-s<seed>-p10/<arm>.jsonl`, `preds/<pair>/{select,gates}.json`,
`preds/p1/curves-test-s{0,1,2}.json`, `preds/p1/reading-p1.json`, and with P2 `preds/p1/reading.json`.

The commands inside the jobs, for reference (one lane shown; `--reader-device cuda:1` on two):

    python3 scripts/dl385/_scale7b_probe.py check --pair configs/scale7b/p1.yaml --role writer --device cuda:0
    python3 scripts/dl385/_scale7b_probe.py check --pair configs/scale7b/p1.yaml --role reader --device cuda:0
    python3 scripts/dl385/_scale7b_run.py stage --pair configs/scale7b/p1.yaml --split pilot \
        --writer-device cuda:0 --reader-device cuda:0
    python3 scripts/dl385/_scale7b_run.py stage --pair configs/scale7b/p1.yaml --split cal \
        --writer-device cuda:0 --reader-device cuda:0
    python3 scripts/dl385/_scale7b_risk_coverage.py select-t --dir $S/preds/p1/cal-s0-p10 --out $S/preds/p1/select.json
    python3 scripts/dl385/_scale7b_risk_coverage.py gates --dir $S/preds/p1/cal-s0-p10 \
        --writer $S/writer/p1/cal-s0-p10 --select $S/preds/p1/select.json --out $S/preds/p1/gates.json
    python3 scripts/dl385/_scale7b_run.py stage --pair configs/scale7b/p1.yaml --split test --seeds 0 1 2 \
        --tk-from $S/preds/p1/select.json --sweep --writer-device cuda:0 --reader-device cuda:1
    python3 scripts/dl385/_scale7b_risk_coverage.py curves --dir $S/preds/p1/test-s0-p10 \
        --select $S/preds/p1/select.json --gates $S/preds/p1/gates.json --json $S/preds/p1/curves-test-s0.json
    python3 scripts/dl385/_scale7b_risk_coverage.py decide --p1 $S/preds/p1/curves-test-s{0,1,2}.json \
        --p2 $S/preds/p2/curves-test-s0.json --gates $S/preds/p1/gates.json --json $S/preds/p1/reading.json

## CPU checks done before any card (2026-11-28)
- **Downloads complete** [verified]: `Qwen/Qwen2.5-7B-Instruct` (4 safetensors, 15.23 GB) and `Qwen/Qwen3-8B`
  (5 safetensors, 16.38 GB) in the HF cache, no `.incomplete` blob left; `bdsaglam/musique` at `22873a40`.
- **Tokenizer check on the real 7B / 8B tokenizers** [verified, `_scale7b_run.py tokcheck --pair
  configs/scale7b/p1.yaml`]: 151,665 ids compared, **0 differ**; Qwen3 adds four special tokens (`<think>`,
  `</think>`, `<tool_response>`, `</tool_response>`) at ids 151,665-151,668; `<|im_end|>` = 151645 = eos in both;
  the same 2,178 newline-bearing tokens; the probe strings encode identically. Chat tails: Qwen2.5
  `<|im_end|>\n<|im_start|>assistant\n`, Qwen3 the same plus the empty think block (thinking off); both then get
  the `Answer:` prefill. Embedding rows 152,064 against 151,936 (see the table above).
- **Prefix cache = one-pass reference, on real weights** [verified, `_scale7b_probe.py cache --pair
  configs/scale7b/rehearsal.yaml --limit 24 --rows 4`, Qwen3-0.6B, CPU fp32]: over 10 arms (text, textwu, argmax,
  two soft points, c6o, c2, shuffled-soft, c1ctx, cb) the first-decision logits differ by at most **7.3e-5** and
  every answer is identical; no first token is a think token. The same equality is a unit test on tiny models.
- **End-to-end rehearsal** [verified; not a result, nothing here is scored]: Qwen2.5-0.5B-Instruct writing to
  Qwen3-0.6B (`configs/scale7b/rehearsal.yaml`), 8 pilot rows, CPU fp32, through the same driver the jobs use
  (`_scale7b_run.py stage --writer-device cpu --reader-device cpu`), then `select-t`, `gates`, `curves`, `decide`.
  16 arms ran, argmax-embed = text on 8 of 8 rows, the preds scored under both scorings, and the gates came out
  void, as they should for a 0.6B reader (it answers "unknown" on 4 of 8 rows with the writer's name and on all
  8 without it).
- **Cost note from the rehearsal** [measured on CPU only]: with the prefix cached, an arm cost about a third of a
  full pass on the CPU (the KV cache is re-concatenated at every generated token), not the 5 % the plan assumed.
  On a card the copy is far cheaper relative to the prefix pass, but it is unmeasured: the probe + pilot job
  measures seconds per row with the full arm set and projects the budget before `cal` is queued.
- **fp16 against the fp32 reference, real weights** [done 2026-11-28, queue job `20261128061928-84f4`; this line
  said "not done yet" until 2026-11-30 and was stale]: 40 pilot rows per model and role, no non-finite logit, argmax
  agreement 1.0 on all three: Qwen2.5-7B writer (max |delta logit| over the reference's top 64: 0.111), Qwen3-8B
  reader (0.119), Qwen2.5-7B reader (0.113). The references were regenerated on 2026-11-30 (`cpu_ref.sh`, 4 threads);
  the comparison was not rerun against the regenerated files.

## Results

Details and per-seed tables are in the run log below; summaries in `experiments/scale7b/results/`.

- **P1 (Qwen2.5-7B-Instruct writes, Qwen3-8B reads; 3 data seeds x 3,000 test rows): channel claim unchanged,
  gating-signal claim strengthened.** Selected on `cal`: T* = 8, K* = 8. D (soft/reader minus the text bar),
  S-paper: -0.016 / -0.010 / +0.005, every interval includes 0. G_text -0.109 / -0.120 / -0.103 and G_soft
  -0.123 / -0.120 / -0.103, every interval below 0.
- **P2 (same-model replication): void.** P-a fails on `cal` (0.524 against the 0.60 bar); `test` stayed closed.
- **Reader-size ladder (exploratory): done. Reading under the rule fixed in advance: neither / mixed.** "Reader size
  explains it" is not supported at any rung; "context explains it" misses its criterion at r17 by one seed, and r06
  and s06 are too weak to interpret. Table in the ladder section's result entry.

## Run log

- **2026-11-28, cal P1 (job 1 of step 10).** P-a .. P-f hold. T* = 3, K* = 64 was the top of the T grid (AURC
  0.287-0.291 over the whole grid), so `test` stayed closed and the grid was extended on `cal` with T = 4, 6, as
  pre-registered.
- **2026-11-28, deviation (engineering, no effect on rows).** The extended-grid pass ran out of memory in the
  reader's first (longest) batch at batch 8, which the first pass had just fitted. The reader now halves a batch
  that does not fit and retries it (`iter_reader`; rows are independent, only padding changes; the count is printed).
  The configured batch stays 8. Test: `test_out_of_memory_batch_is_halved_and_rows_unchanged`.
- **2026-11-28, cal P1 closed.** T = 4, 6 put T* at the new top (6), so T = 8, 12, 16, 24 were added on `cal`.
  Final grid T in {0.5 .. 24} x K in {8, 64}: **T* = 8, K* = 8** (AURC 0.2732; the grid's range is 0.273-0.314),
  accuracy-chosen T = 4, K = 64. P-a .. P-f hold (P-a 0.646, P-b 0.46, P-c 1.0, P-f soft 0.566 / text 0.572).
  One reader batch was halved for memory. `test` opened after this.
- **2026-11-29, test P1 done (3 data seeds x 3,000 rows).** Reading under the pre-registered rule:
  **channel claim unchanged, gating-signal claim strengthened.** Summaries in `experiments/scale7b/results/p1/`.

  | S-paper AURC (seeds 0 / 1 / 2) | writer confidence | reader margin |
  |---|---|---|
  | text | 0.358 / 0.381 / 0.353 | 0.248 / 0.260 / 0.250 |
  | soft (T = 8, K = 8) | 0.361 / 0.379 / 0.349 | 0.238 / 0.259 / 0.246 |
  | text, writer may say "unknown" (the text bar) | 0.254 / 0.269 / 0.241 | |

  - D (soft/reader minus the text bar), S-paper: -0.016 / -0.010 / +0.005, mean -0.007; every interval includes 0.
  - D, S-gold: -0.092 / -0.103 / -0.093, every interval below 0. This is the text bar's abstentions being scored
    wrong under S-gold, not the channel: soft/reader and text/reader are level there too (0.374 / 0.386 / 0.368
    against 0.371 / 0.384 / 0.367).
  - G_text -0.109 / -0.120 / -0.103 and G_soft -0.123 / -0.120 / -0.103 (S-paper), every interval below 0: the
    reader's margin is the better gate in both channels.
  - Known-row accuracy: text 0.576 / 0.551 / 0.575, soft 0.557 / 0.545 / 0.567 (cost 0.011 mean).
  - Predictions: D inside +-0.03 and both readings were as predicted; T* = 8 was not (predicted 1 to 1.5).
- **2026-11-29, P2 (same-model replication) is VOID.** On `cal`, P-a fails: with the oracle bridge name the
  Qwen2.5-7B reader answers 0.524 of known rows (need >= 0.60; the Qwen3-8B reader in P1 gave 0.646). P-b .. P-f
  hold; T* = 0.7, K* = 64 with a flat grid (AURC 0.271-0.278). As pre-registered, P2's `test` stayed closed and
  nothing was rerun or re-tuned. P2 cannot change P1's reading; it is reported as not runnable as designed.
  Summaries in `experiments/scale7b/results/p2/`.

## Reader-size ladder (exploratory, pre-registered 2026-11-29 before any run)

**Question.** P1 did not reproduce the soft channel's edge. Between tier 2 / tier 4 and P1 five things changed at
once: model size, synthetic to real data, fine-tuned to off-the-shelf, facts in weights to facts in context, one
family to two. The ladder holds P1's data, prompts, arms, scoring and "facts in context" fixed and shrinks the models,
to separate "the reader has context" from "the reader is large".

| pair | writer | reader |
|---|---|---|
| r06 | Qwen2.5-7B-Instruct (P1's; its records are reused) | Qwen3-0.6B |
| r17 | Qwen2.5-7B-Instruct | Qwen3-1.7B |
| r4 | Qwen2.5-7B-Instruct | Qwen3-4B |
| s06 | Qwen2.5-0.5B-Instruct | Qwen3-0.6B (tier scale on both sides) |
| (P1) | Qwen2.5-7B-Instruct | Qwen3-8B |

**Fixed.** The frozen prompts, P = 10, cal 1,000 rows and test 3,000 rows x data seeds 0, 1, 2, P1's final grid
(T 0.5 .. 24, K 8 / 64), T* and K* by soft/reader AURC on `cal` under S-paper, clustered paired bootstrap, fp16.

**Read per pair (S-paper, three seeds):** G_text = AURC(text/reader) - AURC(text/writer); C = AURC(soft/reader) -
AURC(text/reader); D as in P1. Reported with the P-gates.

**Differences from P1's rule, stated:** exploratory; a failed P-gate is reported and does not close `test` (small
off-the-shelf readers are expected to fail P-a); no fp32 reference probe; if T* is at the grid's top it is reported,
not extended. No ladder result changes P1's reading or the paper's 7B claim; it can only add a sentence on why.

**Readings fixed in advance.**
- *Context explains it*: at r06 and r17, G_text is below 0 with intervals off zero on all three seeds and C's
  intervals include 0 on at least two seeds. A small reader with passages already gates well on its own margin.
- *Reader size explains it*: at r06 (and r17), G_text is at or above 0 on at least two seeds and C is below 0 with
  intervals off zero on at least two seeds: the tier 2 pattern returns when the reader is small.
- *Neither / mixed*: anything else, or readers too weak to read (known-row accuracy with the oracle bridge under
  0.30 at that rung: that rung is not interpreted).
- s06 is read the same way and tells whether a small writer changes the picture.

**Prediction (a bet):** context explains it; P-a fails at r06 and s06.

Run: `experiments/gpuq/scale7b_ladder.sh r06|r17|r4|s06` through the GPU queue, one lane, about 5 GPU-h in total.

### Ladder result (2026-11-29, queue job `20261129022409-1826`, 9.90 h measured on one card)

S-paper, test, data seeds 0 / 1 / 2, 3,000 rows each; intervals are the clustered paired bootstrap. "Oracle known" is
the reader's known-row accuracy given the oracle bridge on `cal` (P-a; the interpretability bar is 0.30).

| pair | reader | oracle known | T*, K* | G_text (text/reader - text/writer) | C (soft/reader - text/reader) | D (soft/reader - text bar) |
|---|---|---|---|---|---|---|
| r06 | 0.6B | 0.182 | 6, 64 | -0.261 / -0.243 / -0.247, all below 0 | -0.046 / -0.045 / -0.058, all below 0 | -0.125 / -0.089 / -0.114, all below 0 |
| r17 | 1.7B | 0.414 | 12, 64 | -0.149 / -0.169 / -0.159, all below 0 | -0.001 / +0.026 / +0.018; includes 0 on seed 0 only ([+0.007, +0.043], [+0.001, +0.035] on seeds 1, 2) | -0.005 / +0.002 / +0.010, all include 0 |
| r4 | 4B | 0.594 | 6, 64 | -0.095 / -0.090 / -0.102, all below 0 | -0.002 / -0.003 / +0.002, all include 0 | +0.021 / +0.030 / +0.021, all include 0 |
| (P1) | 8B | 0.646 | 8, 8 | -0.109 / -0.120 / -0.103, all below 0 | -0.010 / -0.001 / -0.004; seed 0 touches 0 | -0.015 / -0.010 / +0.005, all include 0 |
| s06 | 0.6B, writer 0.5B | 0.182 | 3, 64 | -0.118 / -0.112 / -0.121, all below 0 | -0.072 / -0.071 / -0.078, all below 0 | -0.096 / -0.092 / -0.098, all below 0 |

- **P-gates (reported, not closing):** P-a fails at every ladder rung (0.182 / 0.414 / 0.594 / 0.182 against 0.60);
  P-b fails at r06 and s06 (0.146 against 0.25); P-e fails at s06 (the 0.5B writer); P-c, P-d, P-f hold everywhere.
  No T* is at the grid's top.
- **Reading, by the rule fixed in advance: neither / mixed.**
  - r06 and s06 are under the 0.30 bar (0.182), so those rungs are not interpreted.
  - r17 is interpretable. G_text is below 0 on all three seeds, which rules out "reader size explains it" there
    (that reading needs G_text at or above 0). "Context explains it" also needs C's interval to include 0 on at
    least two seeds; it does on one. On the other two the soft handoff is slightly *worse* than text under the
    reader's margin (+0.026, +0.018), the opposite sign from tier 2.
  - r4 (not part of either reading) shows the P1 pattern: G_text below 0, C level.
- **What can be said.** At every rung and seed the reader's margin is the better gate (G_text from -0.09 to -0.26),
  so the tier 2 pattern, where the writer's confidence was the gate to beat, does not return when the reader is
  small. The soft channel's edge over text under the same gate (C below 0) appears only at the two rungs whose
  readers are too weak to interpret (known-row accuracy 0.13-0.20 with the soft handoff, 0.05 at s06), and is absent
  or reversed from 1.7B up.
- **Prediction:** "P-a fails at r06 and s06" held (it also fails at r17 and r4). "Context explains it" did not meet
  its criterion.
- Known-row accuracy on test, text / soft: r06 0.186 / 0.133; r17 0.396 / 0.310; r4 0.524 / 0.510; s06 0.122 / 0.052
  (means over seeds). The soft handoff costs accuracy at the small readers.
- Summaries: `experiments/scale7b/results/{r06,r17,r4,s06}/`. No ladder result changes P1's reading.

**Note on `void` in the ladder result files (2026-11-30).** `results/{r06,r17,r4,s06}/gates.json` and `reading-*.json`
say `void` because they apply the main check's P-gates (P-a >= 0.60), which every rung fails. The ladder's own rule,
fixed before the run, reports the P-gates without closing `test` and reads a rung at >= 0.30. The "neither / mixed"
reading above is under that rule. The ladder is exploratory and a feasibility result: it does not test the 7B
comparison under P1's registered conditions.
