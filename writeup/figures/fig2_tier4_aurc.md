**Figure 2 data.** Tier 4 AURC on the confabulation set (3,000 chains), oracle routing: soft handoff gated by the final reader's margin against C6-tau (text gated by the writer's log-probability). CI = person-clustered paired bootstrap.

| set | N | soft | C6-tau | soft - C6-tau |
|---|---|---|---|---|
| original | 2 | 0.039 [0.032, 0.047] | 0.151 [0.128, 0.176] | [-0.133, -0.092] |
| original | 4 | 0.060 [0.050, 0.071] | 0.195 [0.172, 0.220] | [-0.158, -0.114] |
| original | 8 | 0.070 [0.059, 0.080] | 0.197 [0.177, 0.219] | [-0.146, -0.110] |
| retrained | 2 | 0.028 [0.019, 0.038] | 0.091 [0.075, 0.109] | [-0.080, -0.048] |
| retrained | 4 | 0.032 [0.022, 0.044] | 0.086 [0.071, 0.101] | [-0.069, -0.037] |
| retrained | 8 | 0.043 [0.034, 0.053] | 0.100 [0.087, 0.112] | [-0.071, -0.043] |

Source: `freeze/tier4/compose/rc_oracle_n2.json`, `freeze/tier4/compose/rc_oracle_n4.json`, `freeze/tier4/compose/rc_oracle_n8.json`, `freeze/tier4/compose_u/rc_oracle_n2.json`, `freeze/tier4/compose_u/rc_oracle_n4.json`, `freeze/tier4/compose_u/rc_oracle_n8.json`; curves `c3soft/final_margin`, `c6/logp_sum`.
