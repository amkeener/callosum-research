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
