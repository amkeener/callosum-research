**Figure 1 data (central comparison).** Soft against text handoff under matched score definitions, per evaluation population. Descriptive, post hoc and conditional on the evaluated checkpoints; no new interval or test. *Mixed* uses one 80%-coverage threshold on the whole population (a single deployable policy); *known* and *unknown* rows threshold each stratum on its own (population-specific cutoffs, a diagnostic that needs the stratum label). Rows are sorted by descending score, ties by item id. AURC is selective risk integrated over coverage; a lower AURC across channels does not by itself mean better discrimination of correct answers (compare the AUROC column).

**Tier 4, N = 8, retrained specialists, oracle routing, confabulation set** (1,500 known + 1,500 unknown chains).

| cell | population | accuracy | AUROC | AURC | errors among accepted at 80% coverage |
|---|---|---|---|---|---|
| soft / reader margin | mixed | 0.8863 | 0.8186 | 0.0433 | 104/2400 (4.33%) |
| soft / reader margin | known | 0.9140 | 0.5657 | 0.1104 | 74/1200 (6.17%) |
| soft / reader margin | unknown | 0.8587 | 0.9320 | 0.0214 | 41/1200 (3.42%) |
| text / reader margin | mixed | 0.8027 | 0.8638 | 0.0644 | 183/2400 (7.63%) |
| text / reader margin | known | 0.9593 | 0.7680 | 0.0216 | 22/1200 (1.83%) |
| text / reader margin | unknown | 0.6460 | 0.8490 | 0.1422 | 289/1200 (24.08%) |
| soft / writer score | mixed | 0.8863 | 0.5564 | 0.0877 | 303/2400 (12.63%) |
| soft / writer score | known | 0.9140 | 0.8516 | 0.0284 | 31/1200 (2.58%) |
| soft / writer score | unknown | 0.8587 | 0.2893 | 0.2149 | 204/1200 (17.00%) |
| text / writer score (C6-tau) | mixed | 0.8027 | 0.7330 | 0.1001 | 351/2400 (14.63%) |
| text / writer score (C6-tau) | known | 0.9593 | 0.6886 | 0.0268 | 30/1200 (2.50%) |
| text / writer score (C6-tau) | unknown | 0.6460 | 0.5660 | 0.3036 | 412/1200 (34.33%) |

Under the single mixed cutoff, accepted answers by stratum (accepted of 1,500; errors):

| cell | known accepted | known errors | unknown accepted | unknown errors |
|---|---|---|---|---|
| soft / reader margin | 1281 | 81 | 1119 | 23 |
| text / reader margin | 1438 | 38 | 962 | 145 |
| soft / writer score | 1486 | 116 | 914 | 187 |
| text / writer score (C6-tau) | 1489 | 54 | 911 | 297 |

**Tier 4, other N and the original (pre-registered) specialist set**, reader margin on both channels: accuracy, AUROC, AURC and errors at 80% coverage, soft / text.

| set | N | population | accuracy soft / text | AUROC soft / text | AURC soft / text | errors at 80%, soft / text |
|---|---|---|---|---|---|---|
| retrained | 2 | mixed | 0.8803 / 0.8107 | 0.8856 / 0.8486 | 0.0279 / 0.0631 | 82 / 197 of 2400 |
| retrained | 2 | known | 0.9660 / 0.9727 | 0.6688 / 0.7629 | 0.0312 / 0.0166 | 27 / 18 of 1200 |
| retrained | 2 | unknown | 0.7947 / 0.6487 | 0.9052 / 0.8183 | 0.0442 / 0.1478 | 103 / 300 of 1200 |
| retrained | 4 | mixed | 0.8883 / 0.8263 | 0.8701 / 0.8481 | 0.0323 / 0.0569 | 77 / 160 of 2400 |
| retrained | 4 | known | 0.9700 / 0.9740 | 0.4829 / 0.6546 | 0.0532 / 0.0294 | 26 / 15 of 1200 |
| retrained | 4 | unknown | 0.8067 / 0.6787 | 0.9084 / 0.8344 | 0.0396 / 0.1205 | 91 / 255 of 1200 |
| retrained | 8 | mixed | 0.8863 / 0.8027 | 0.8186 / 0.8638 | 0.0433 / 0.0644 | 104 / 183 of 2400 |
| retrained | 8 | known | 0.9140 / 0.9593 | 0.5657 / 0.7680 | 0.1104 / 0.0216 | 74 / 22 of 1200 |
| retrained | 8 | unknown | 0.8587 / 0.6460 | 0.9320 / 0.8490 | 0.0214 / 0.1422 | 41 / 289 of 1200 |
| original | 2 | mixed | 0.8073 / 0.6957 | 0.9200 / 0.8803 | 0.0392 / 0.1028 | 151 / 422 of 2400 |
| original | 2 | known | 0.9587 / 0.9613 | 0.8023 / 0.8164 | 0.0147 / 0.0120 | 21 / 21 of 1200 |
| original | 2 | unknown | 0.6560 / 0.4300 | 0.8936 / 0.7863 | 0.1066 / 0.3460 | 270 / 592 of 1200 |
| original | 4 | mixed | 0.7633 / 0.6417 | 0.9149 / 0.8827 | 0.0600 / 0.1357 | 255 / 568 of 2400 |
| original | 4 | known | 0.9487 / 0.9660 | 0.7455 / 0.8502 | 0.0365 / 0.0124 | 26 / 11 of 1200 |
| original | 4 | unknown | 0.5780 / 0.3173 | 0.8752 / 0.7377 | 0.1585 / 0.4966 | 386 / 759 of 1200 |
| original | 8 | mixed | 0.7420 / 0.6360 | 0.9146 / 0.8790 | 0.0695 / 0.1407 | 290 / 583 of 2400 |
| original | 8 | known | 0.9427 / 0.9613 | 0.7848 / 0.7861 | 0.0348 / 0.0201 | 25 / 17 of 1200 |
| original | 8 | unknown | 0.5413 / 0.3107 | 0.8777 / 0.7421 | 0.1847 / 0.5101 | 430 / 766 of 1200 |

**Tier 2, confab_fresh** (1,000 known + 1,000 unknown people). T = 0.5 is the registered temperature; T = 1.5 was chosen after outcomes were seen (exploratory).

| T | cell | population | accuracy | AUROC | AURC | errors among accepted at 80% coverage |
|---|---|---|---|---|---|---|
| 0.5 | soft / reader margin | mixed | 0.5105 | 0.8038 | 0.3030 | 613/1600 (38.31%) |
| 0.5 | soft / reader margin | known | 0.9510 | 0.7446 | 0.0259 | 19/800 (2.38%) (tie at cutoff, broken by id) |
| 0.5 | soft / reader margin | unknown | 0.0700 | 0.4446 | 0.9405 | 742/800 (92.75%) |
| 0.5 | text / reader margin | mixed | 0.4795 | 0.5227 | 0.5051 | 825/1600 (51.56%) (tie at cutoff, broken by id) |
| 0.5 | text / reader margin | known | 0.9530 | 0.5474 | 0.0382 | 36/800 (4.50%) (tie at cutoff, broken by id) |
| 0.5 | text / reader margin | unknown | 0.0060 | 0.1876 | 0.9945 | 799/800 (99.88%) |
| 0.5 | text / writer score (C6-tau) | mixed | 0.4795 | 0.9797 | 0.1778 | 647/1600 (40.44%) |
| 0.5 | text / writer score (C6-tau) | known | 0.9530 | 0.9160 | 0.0057 | 9/800 (1.13%) |
| 0.5 | text / writer score (C6-tau) | unknown | 0.0060 | 0.1325 | 0.9990 | 799/800 (99.88%) |
| 1.5 | soft / reader margin | mixed | 0.5480 | 0.9240 | 0.1624 | 543/1600 (33.94%) (tie at cutoff, broken by id) |
| 1.5 | soft / reader margin | known | 0.8680 | 0.9250 | 0.0263 | 18/800 (2.25%) |
| 1.5 | soft / reader margin | unknown | 0.2280 | 0.7965 | 0.5681 | 585/800 (73.13%) (tie at cutoff, broken by id) |
| 1.5 | text / reader margin | mixed | 0.4795 | 0.5227 | 0.5051 | 825/1600 (51.56%) (tie at cutoff, broken by id) |
| 1.5 | text / reader margin | known | 0.9530 | 0.5474 | 0.0382 | 36/800 (4.50%) (tie at cutoff, broken by id) |
| 1.5 | text / reader margin | unknown | 0.0060 | 0.1876 | 0.9945 | 799/800 (99.88%) |
| 1.5 | text / writer score (C6-tau) | mixed | 0.4795 | 0.9797 | 0.1778 | 647/1600 (40.44%) |
| 1.5 | text / writer score (C6-tau) | known | 0.9530 | 0.9160 | 0.0057 | 9/800 (1.13%) |
| 1.5 | text / writer score (C6-tau) | unknown | 0.0060 | 0.1325 | 0.9990 | 799/800 (99.88%) |

**7B real questions (P1, MuSiQue 2-hop test), per data seed** (1,500 with the writer's passage + 1,500 withheld). Both registered scorings: S-paper (primary; a withheld row is correct if answered 'unknown') and S-gold (an 'unknown' is an abstention, ranked last and wrong if accepted). Text-wu is the registered text bar (the writer may answer 'unknown').

| scoring | seed | cell | population | accuracy | AUROC | AURC | errors among accepted at 80% coverage |
|---|---|---|---|---|---|---|---|
| S-paper | s0 | soft / reader margin | mixed | 0.6510 | 0.6811 | 0.2381 | 693/2400 (28.88%) (tie at cutoff, broken by id) |
| S-paper | s0 | soft / reader margin | known | 0.5567 | 0.7201 | 0.2739 | 455/1200 (37.92%) |
| S-paper | s0 | soft / reader margin | unknown | 0.7453 | 0.6898 | 0.1891 | 238/1200 (19.83%) (tie at cutoff, broken by id) |
| S-paper | s0 | text / reader margin | mixed | 0.6377 | 0.6836 | 0.2484 | 715/2400 (29.79%) (tie at cutoff, broken by id) |
| S-paper | s0 | text / reader margin | known | 0.5760 | 0.7110 | 0.2663 | 434/1200 (36.17%) (tie at cutoff, broken by id) |
| S-paper | s0 | text / reader margin | unknown | 0.6993 | 0.6866 | 0.2268 | 278/1200 (23.17%) (tie at cutoff, broken by id) |
| S-paper | s0 | text-wu / writer score (registered text bar) | mixed | 0.7297 | 0.6005 | 0.2536 | 546/2400 (22.75%) |
| S-paper | s0 | text-wu / writer score (registered text bar) | known | 0.5173 | 0.6126 | 0.4138 | 533/1200 (44.42%) |
| S-paper | s0 | text-wu / writer score (registered text bar) | unknown | 0.9420 | 0.7295 | 0.0440 | 37/1200 (3.08%) |
| S-paper | s1 | soft / reader margin | mixed | 0.6353 | 0.6719 | 0.2588 | 751/2400 (31.29%) (tie at cutoff, broken by id) |
| S-paper | s1 | soft / reader margin | known | 0.5447 | 0.7168 | 0.2949 | 477/1200 (39.75%) |
| S-paper | s1 | soft / reader margin | unknown | 0.7260 | 0.6762 | 0.2045 | 268/1200 (22.33%) (tie at cutoff, broken by id) |
| S-paper | s1 | text / reader margin | mixed | 0.6233 | 0.6842 | 0.2603 | 757/2400 (31.54%) (tie at cutoff, broken by id) |
| S-paper | s1 | text / reader margin | known | 0.5507 | 0.7266 | 0.2829 | 459/1200 (38.25%) |
| S-paper | s1 | text / reader margin | unknown | 0.6960 | 0.6747 | 0.2281 | 288/1200 (24.00%) |
| S-paper | s1 | text-wu / writer score (registered text bar) | mixed | 0.7200 | 0.5924 | 0.2688 | 575/2400 (23.96%) |
| S-paper | s1 | text-wu / writer score (registered text bar) | known | 0.4940 | 0.5913 | 0.4496 | 576/1200 (48.00%) |
| S-paper | s1 | text-wu / writer score (registered text bar) | unknown | 0.9460 | 0.6885 | 0.0451 | 39/1200 (3.25%) |
| S-paper | s2 | soft / reader margin | mixed | 0.6590 | 0.6562 | 0.2457 | 689/2400 (28.71%) |
| S-paper | s2 | soft / reader margin | known | 0.5667 | 0.7076 | 0.2778 | 450/1200 (37.50%) (tie at cutoff, broken by id) |
| S-paper | s2 | soft / reader margin | unknown | 0.7513 | 0.6691 | 0.1906 | 228/1200 (19.00%) (tie at cutoff, broken by id) |
| S-paper | s2 | text / reader margin | mixed | 0.6433 | 0.6733 | 0.2498 | 701/2400 (29.21%) (tie at cutoff, broken by id) |
| S-paper | s2 | text / reader margin | known | 0.5753 | 0.7149 | 0.2674 | 433/1200 (36.08%) (tie at cutoff, broken by id) |
| S-paper | s2 | text / reader margin | unknown | 0.7113 | 0.6728 | 0.2232 | 262/1200 (21.83%) |
| S-paper | s2 | text-wu / writer score (registered text bar) | mixed | 0.7373 | 0.5980 | 0.2406 | 534/2400 (22.25%) |
| S-paper | s2 | text-wu / writer score (registered text bar) | known | 0.5253 | 0.6050 | 0.3985 | 529/1200 (44.08%) |
| S-paper | s2 | text-wu / writer score (registered text bar) | unknown | 0.9493 | 0.6948 | 0.0399 | 36/1200 (3.00%) |
| S-gold | s0 | soft / reader margin | mixed | 0.3583 | 0.8856 | 0.3744 | 1325/2400 (55.21%) (tie at cutoff, broken by id) |
| S-gold | s0 | soft / reader margin | known | 0.5567 | 0.8250 | 0.2306 | 382/1200 (31.83%) (tie at cutoff, broken by id) |
| S-gold | s0 | soft / reader margin | unknown | 0.1600 | 0.9022 | 0.6444 | 960/1200 (80.00%) (tie at cutoff, broken by id) |
| S-gold | s0 | text / reader margin | mixed | 0.3713 | 0.8726 | 0.3713 | 1286/2400 (53.58%) (tie at cutoff, broken by id) |
| S-gold | s0 | text / reader margin | known | 0.5760 | 0.8123 | 0.2260 | 366/1200 (30.50%) |
| S-gold | s0 | text / reader margin | unknown | 0.1667 | 0.8882 | 0.6403 | 950/1200 (79.17%) (tie at cutoff, broken by id) |
| S-gold | s0 | text-wu / writer score (registered text bar) | mixed | 0.2847 | 0.9117 | 0.4658 | 1546/2400 (64.42%) (tie at cutoff, broken by id) |
| S-gold | s0 | text-wu / writer score (registered text bar) | known | 0.5173 | 0.7786 | 0.3304 | 424/1200 (35.33%) (tie at cutoff, broken by id) |
| S-gold | s0 | text-wu / writer score (registered text bar) | unknown | 0.0520 | 0.9741 | 0.8272 | 1122/1200 (93.50%) (tie at cutoff, broken by id) |
| S-gold | s1 | soft / reader margin | mixed | 0.3560 | 0.8800 | 0.3856 | 1332/2400 (55.50%) (tie at cutoff, broken by id) |
| S-gold | s1 | soft / reader margin | known | 0.5447 | 0.8261 | 0.2493 | 401/1200 (33.42%) |
| S-gold | s1 | soft / reader margin | unknown | 0.1673 | 0.8913 | 0.6372 | 949/1200 (79.08%) (tie at cutoff, broken by id) |
| S-gold | s1 | text / reader margin | mixed | 0.3580 | 0.8767 | 0.3843 | 1326/2400 (55.25%) (tie at cutoff, broken by id) |
| S-gold | s1 | text / reader margin | known | 0.5507 | 0.8265 | 0.2423 | 386/1200 (32.17%) |
| S-gold | s1 | text / reader margin | unknown | 0.1653 | 0.8883 | 0.6403 | 952/1200 (79.33%) (tie at cutoff, broken by id) |
| S-gold | s1 | text-wu / writer score (registered text bar) | mixed | 0.2710 | 0.9065 | 0.4887 | 1587/2400 (66.13%) (tie at cutoff, broken by id) |
| S-gold | s1 | text-wu / writer score (registered text bar) | known | 0.4940 | 0.7690 | 0.3572 | 459/1200 (38.25%) (tie at cutoff, broken by id) |
| S-gold | s1 | text-wu / writer score (registered text bar) | unknown | 0.0480 | 0.9775 | 0.8358 | 1128/1200 (94.00%) (tie at cutoff, broken by id) |
| S-gold | s2 | soft / reader margin | mixed | 0.3683 | 0.8828 | 0.3678 | 1295/2400 (53.96%) (tie at cutoff, broken by id) |
| S-gold | s2 | soft / reader margin | known | 0.5667 | 0.8199 | 0.2321 | 373/1200 (31.08%) |
| S-gold | s2 | soft / reader margin | unknown | 0.1700 | 0.8951 | 0.6317 | 945/1200 (78.75%) (tie at cutoff, broken by id) |
| S-gold | s2 | text / reader margin | mixed | 0.3733 | 0.8756 | 0.3674 | 1280/2400 (53.33%) (tie at cutoff, broken by id) |
| S-gold | s2 | text / reader margin | known | 0.5753 | 0.8177 | 0.2257 | 359/1200 (29.92%) |
| S-gold | s2 | text / reader margin | unknown | 0.1713 | 0.8859 | 0.6348 | 943/1200 (78.58%) (tie at cutoff, broken by id) |
| S-gold | s2 | text-wu / writer score (registered text bar) | mixed | 0.2883 | 0.9065 | 0.4603 | 1535/2400 (63.96%) (tie at cutoff, broken by id) |
| S-gold | s2 | text-wu / writer score (registered text bar) | known | 0.5253 | 0.7593 | 0.3243 | 412/1200 (34.33%) (tie at cutoff, broken by id) |
| S-gold | s2 | text-wu / writer score (registered text bar) | unknown | 0.0513 | 0.9769 | 0.8274 | 1123/1200 (93.58%) (tie at cutoff, broken by id) |

Existing intervals (not recomputed here): tier 4 registered soft/reader minus C6-tau and the post hoc fixed-score contrasts, `freeze/tier4/compose_u/rc_oracle_n8.json` and `experiments/revision_2026_12_05/fixed_margin_contrasts.json`; tier 2, `freeze/tier2/rescore_2x2.json`; 7B D per seed and scoring, `experiments/scale7b/results/p1/curves-test-s{0,1,2}.json` and `reading-p1.json`.
Source: `experiments/revision_2026_12_05b/central_comparison.json` (written by `scripts/analysis/revision_2026_12_05b/central_comparison.py` from `experiments/per_item/` with the definitions of `scripts/analysis/verify_per_item.py`); the figure generator recomputes it from the per-item rows when they are present and stops on any difference.
