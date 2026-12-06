**Table B1.** Tier 2 patch ladder: B's 2-hop accuracy when a name is written into its prompt as hidden states at layer L (joint_ood_key, n = 1000; codebook fit on 12792 rows). Baselines on the same rows: no write 0.002, literal name as text 1.000.

| layer | exact/pad | exact/names | exact/drop | mean/pad | mean/names | mean/drop | mix/pad |
|---|---|---|---|---|---|---|---|
| 0 (emb) | 0.913 | 0.084 | 1.000 | 0.766 | 0.074 | 0.890 | 0.809 |
| 1 (block 0) | 0.978 | 0.116 | 1.000 | 0.506 | 0.036 | 0.604 | 0.542 |
| 2 (block 1) | 0.987 | 0.182 | 1.000 | 0.296 | 0.042 | 0.413 | 0.392 |
| 3 (block 2) | 1.000 | 0.241 | 1.000 | 0.293 | 0.052 | 0.371 | 0.378 |
| 4 (block 3) | 0.999 | 0.246 | 1.000 | 0.328 | 0.064 | 0.390 | 0.374 |
| 8 (block 7) | 0.997 | 0.369 | 0.994 | 0.238 | 0.087 | 0.316 | 0.317 |

exact = B's own states from the literal run: an oracle, not states produced by a deployable bridge; mean = class-mean codebook fit on the training rows; class averaging scored below the exact states at every tested layer and masking. pad / names / drop = leading span tokens padded, kept, or masked.
Source: `freeze/tier2/diag/ladder_ood.json` key `rows`.
