**Table 3.** Tier 2 2x2, channel x gating signal: AURC (lower is better) with person-clustered bootstrap 95% CI. text/writer is C6-tau. T* is chosen on a calibration criterion without the scored rows (2-fold cross-fit by person on confab_fresh); T = 0.5 is the pre-registered value.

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
