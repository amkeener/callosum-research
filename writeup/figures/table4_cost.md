**Table 4.** Break-even K = S / (G - b): builds after which the modular route is cheaper. S = specialists + router, G = generalist GPU-h to the recall bar, b = one specialist retrain + router refit. GPU-h on one RTX 6000. K (whole run) charges that generalist run in full, the cost of its reported chain accuracy.

| N | specialist set | S | G | b | K | K (whole run) |
|---|---|---|---|---|---|---|
| 2 | original | 0.555 | not reached (lower bound) | 0.485 | upper bound only | - |
| 2 | retrained | 0.608 | not reached (lower bound) | 0.485 | upper bound only | - |
| 4 | original | 1.080 | not reached (lower bound) | 0.485 | upper bound only | - |
| 4 | retrained | 1.247 | not reached (lower bound) | 0.485 | upper bound only | - |
| 8 | original | 2.107 | 1.716 to the bar; 2.819 whole run (constant epoch s44) | 0.485 | 1.71 | 0.90 |
| 8 | retrained | 2.562 | 1.716 to the bar; 2.819 whole run (constant epoch s44) | 0.485 | 2.08 | 1.10 |

Retrained specialists: 0.203, 0.347, 0.232, 0.263, 0.437, 0.144, 0.116, 0.117 GPU-h (sum 1.859); the router is shared by both sets. G at N = 8 is the one generalist run that reached the bar (`c1cot17e-n8-tier4-s44`, 2.819 GPU-h total, 11500 steps); the other seeds and N give G as a lower bound (`experiments/tier4/results.md` break-even table).
Sources: `freeze/tier4/s_of_n.json`, `freeze/tier4/b_of_n8.json`, `freeze/tier4/runs/spec-d{0..7}u-tier4-s0/summary.json`, `experiments/tier4/results.md` (G).
