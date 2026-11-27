**Figure 3 data.** Tier 4 2-hop test accuracy (joint_test2) across N. Composed = text handoff (C6), original specialist set; generalists = each checkpoint selected by its run's rule, one point per seed.

| arm | N | seed | 2-hop test | n | source |
|---|---|---|---|---|---|
| composed C6, original, oracle | 2 | - | 0.9789 | 1656 | `freeze/tier4/compose/rc_oracle_n2.json` |
| composed C6, original, trained router | 2 | 42 | 0.9777 | 1656 | `freeze/tier4/compose/rc_router-n2-tier4-s42.json` |
| composed C6, original, oracle | 4 | - | 0.9770 | 2000 | `freeze/tier4/compose/rc_oracle_n4.json` |
| composed C6, original, trained router | 4 | 42 | 0.9760 | 2000 | `freeze/tier4/compose/rc_router-n4-tier4-s42.json` |
| composed C6, original, oracle | 8 | - | 0.9680 | 2000 | `freeze/tier4/compose/rc_oracle_n8.json` |
| composed C6, original, trained router | 8 | 42 | 0.9565 | 2000 | `freeze/tier4/compose/rc_router-n8-tier4-s42.json` |
| composed C6, original, trained router | 8 | 43 | 0.9510 | 2000 | `freeze/tier4/compose/rc_router-n8-tier4-s43.json` |
| composed C6, original, trained router | 8 | 44 | 0.9635 | 2000 | `freeze/tier4/compose/rc_router-n8-tier4-s44.json` |
| composed C6, retrained, oracle | 2 | - | 0.9656 | 1656 | `freeze/tier4/compose_u/rc_oracle_n2.json` |
| composed C6, retrained, trained router | 2 | 42 | 0.9650 | 1656 | `freeze/tier4/compose_u/rc_router-n2-tier4-s42.json` |
| composed C6, retrained, oracle | 4 | - | 0.9775 | 2000 | `freeze/tier4/compose_u/rc_oracle_n4.json` |
| composed C6, retrained, trained router | 4 | 42 | 0.9770 | 2000 | `freeze/tier4/compose_u/rc_router-n4-tier4-s42.json` |
| composed C6, retrained, oracle | 8 | - | 0.9650 | 2000 | `freeze/tier4/compose_u/rc_oracle_n8.json` |
| composed C6, retrained, trained router | 8 | 42 | 0.9540 | 2000 | `freeze/tier4/compose_u/rc_router-n8-tier4-s42.json` |
| composed C6, retrained, trained router | 8 | 43 | 0.9470 | 2000 | `freeze/tier4/compose_u/rc_router-n8-tier4-s43.json` |
| composed C6, retrained, trained router | 8 | 44 | 0.9600 | 2000 | `freeze/tier4/compose_u/rc_router-n8-tier4-s44.json` |
| 4B | 8 | 42 | 0.9885 | 2000 | `freeze/tier4/compose/c1calib_4b_n8_s42.json` |
| 1.7B constant epoch | 2 | 42 | 0.9789 | 1656 | `freeze/tier4/compose/c1calib_e_n2_s42.json` |
| 1.7B constant epoch | 4 | 42 | 0.9765 | 2000 | `freeze/tier4/compose/c1calib_e_n4_s42.json` |
| 1.7B constant epoch | 4 | 43 | 0.6805 | 2000 | `freeze/tier4/compose/c1calib_e_n4_s43.json` |
| 1.7B constant epoch | 4 | 44 | 0.9755 | 2000 | `freeze/tier4/compose/c1calib_e_n4_s44.json` |
| 1.7B constant epoch | 8 | 42 | 0.9615 | 2000 | `freeze/tier4/compose/c1calib_e_n8_s42.json` |
| 1.7B constant epoch | 8 | 43 | 0.7660 | 2000 | `freeze/tier4/compose/c1calib_e_n8_s43.json` |
| 1.7B constant epoch | 8 | 44 | 0.9535 | 2000 | `freeze/tier4/compose/c1calib_e_n8_s44.json` |
| 1.7B matched budget | 2 | 42 | 0.9028 | 1656 | `freeze/tier4/compose/c1calib_n2_s42.json` |
| 1.7B matched budget | 4 | 42 | 0.9185 | 2000 | `freeze/tier4/compose/c1calib_n4_s42.json` |
| 1.7B matched budget | 8 | 42 | 0.8970 | 2000 | `freeze/tier4/compose/c1calib_n8_s42.json` |
| 1.7B matched budget | 8 | 43 | 0.8895 | 2000 | `freeze/tier4/compose/c1calib_n8_s43.json` |
| 1.7B matched budget | 8 | 44 | 0.8980 | 2000 | `freeze/tier4/compose/c1calib_n8_s44.json` |
| 1.7B matched, recall-first | 2 | 42 | 0.5888 | 1656 | `freeze/tier4/compose/c1calib_r_n2_s42.json` |
| 1.7B matched, recall-first | 4 | 42 | 0.8495 | 2000 | `freeze/tier4/compose/c1calib_r_n4_s42.json` |
| 1.7B matched, recall-first | 8 | 42 | 0.8235 | 2000 | `freeze/tier4/compose/c1calib_r_n8_s42.json` |
| 1.7B matched, recall-first | 8 | 43 | 0.8895 | 2000 | `freeze/tier4/compose/c1calib_r_n8_s43.json` |
| 1.7B matched, recall-first | 8 | 44 | 0.8150 | 2000 | `freeze/tier4/compose/c1calib_r_n8_s44.json` |

`c1calib_4b_gpuh` (the 4B at matched GPU-h) is excluded from the figure; it is in `freeze/tier4/compose/c1calib_4b_gpuh_n8_s42.json`.
