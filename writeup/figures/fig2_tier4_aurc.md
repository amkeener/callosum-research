**Figure 2 data.** Tier 4 AURC (area under the risk-coverage curve, selective risk; lower is better) on the confabulation set (3,000 chains), oracle routing: soft handoff gated by the final reader's margin against C6-tau (text gated by the writer's log-probability). AURC is selective risk integrated over coverage, combining accuracy with the score's ordering; it is not the reliability of a probability. Cell intervals are marginal; the last column is the paired interval. CI = person-clustered paired bootstrap, 1,000 draws.

| set | N | soft/reader margin, AURC (selective risk) | C6-tau (text/writer), AURC (selective risk) | soft - C6-tau, paired CI |
|---|---|---|---|---|
| original | 2 | 0.039 [0.032, 0.047] | 0.151 [0.128, 0.176] | [-0.133, -0.092] |
| original | 4 | 0.060 [0.050, 0.071] | 0.195 [0.172, 0.220] | [-0.158, -0.114] |
| original | 8 | 0.069 [0.059, 0.079] | 0.197 [0.177, 0.219] | [-0.146, -0.110] |
| retrained | 2 | 0.028 [0.019, 0.038] | 0.091 [0.075, 0.109] | [-0.080, -0.048] |
| retrained | 4 | 0.032 [0.022, 0.044] | 0.086 [0.071, 0.101] | [-0.069, -0.037] |
| retrained | 8 | 0.043 [0.034, 0.053] | 0.100 [0.087, 0.112] | [-0.071, -0.043] |

**Fixed-gate cells (AURC, selective risk).** Channel x gating score on the same rows; four decimals. The two right-hand columns are soft minus text with the gating score held fixed. The fixed-reader-margin contrast is post hoc / exploratory (first computed by independent audit 2); it is not a registered comparison.

| set | N | text/writer | text/reader margin | soft/writer | soft/reader margin | soft - text, reader margin fixed (post hoc) | soft - text, writer score fixed |
|---|---|---|---|---|---|---|---|
| original | 2 | 0.1508 [0.1276, 0.1756] | 0.1028 [0.0846, 0.1232] | 0.1325 [0.1116, 0.1542] | 0.0392 [0.0317, 0.0472] | -0.0635 [-0.0810, -0.0484] | -0.0183 [-0.0258, -0.0115] |
| original | 4 | 0.1954 [0.1721, 0.2202] | 0.1357 [0.1174, 0.1556] | 0.1760 [0.1533, 0.1994] | 0.0600 [0.0501, 0.0713] | -0.0757 [-0.0936, -0.0589] | -0.0194 [-0.0253, -0.0142] |
| original | 8 | 0.1973 [0.1769, 0.2191] | 0.1407 [0.1247, 0.1584] | 0.1801 [0.1600, 0.2007] | 0.0695 [0.0589, 0.0795] | -0.0712 [-0.0855, -0.0573] | -0.0172 [-0.0225, -0.0121] |
| retrained | 2 | 0.0906 [0.0752, 0.1092] | 0.0631 [0.0494, 0.0791] | 0.0801 [0.0651, 0.0975] | 0.0279 [0.0195, 0.0382] | -0.0352 [-0.0484, -0.0224] | -0.0105 [-0.0153, -0.0069] |
| retrained | 4 | 0.0856 [0.0706, 0.1014] | 0.0569 [0.0471, 0.0691] | 0.0762 [0.0619, 0.0911] | 0.0323 [0.0224, 0.0439] | -0.0246 [-0.0335, -0.0148] | -0.0094 [-0.0128, -0.0067] |
| retrained | 8 | 0.1001 [0.0868, 0.1121] | 0.0644 [0.0535, 0.0757] | 0.0877 [0.0753, 0.0992] | 0.0433 [0.0342, 0.0533] | -0.0211 [-0.0337, -0.0079] | -0.0124 [-0.0179, -0.0071] |

Source: `freeze/tier4/compose/rc_oracle_n2.json`, `freeze/tier4/compose/rc_oracle_n4.json`, `freeze/tier4/compose/rc_oracle_n8.json`, `freeze/tier4/compose_u/rc_oracle_n2.json`, `freeze/tier4/compose_u/rc_oracle_n4.json`, `freeze/tier4/compose_u/rc_oracle_n8.json`; curves `c3soft/final_margin`, `c6/logp_sum`, `c6/final_margin`, `c3soft/logp_sum`; each value recomputed unrounded from `experiments/per_item/tier4/` by `scripts/analysis/verify_per_item.py` (same curves and bootstrap draws) and rounded once.
