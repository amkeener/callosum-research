**Figure B1 data.** Ridge probes on writer A's states, held-out keys of joint_ood_key (n = 2307 key occurrences; chance 0.10 per digit).

| block | state | tens | units | value |
|---|---|---|---|---|
| 25 | prompt pass, key token | 0.590 | 0.112 | 0.016 |
| 26 | prompt pass, key token | 0.782 | 0.117 | 0.049 |
| 27 | prompt pass, key token | 0.898 | 0.137 | 0.066 |
| 25 | after one writer step | 0.912 | 0.600 | 0.270 |
| 26 | after one writer step | 0.928 | 0.830 | 0.357 |
| 27 | after one writer step | 0.964 | 0.917 | 0.406 |
| 25 | key + step states | 0.919 | 0.541 | 0.214 |
| 26 | key + step states | 0.930 | 0.783 | 0.284 |
| 27 | key + step states | 0.949 | 0.897 | 0.342 |

Source: `freeze/tier1/step_probe/a_step_probe_digits.json` key `ridge` (test = held-out-key accuracy).
Blocks 23-24 of the prompt-pass probe are in `experiments/tier1/README.md` "Training-free pipeline" only (console output, no JSON).
