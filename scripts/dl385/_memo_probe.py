"""Debug probe: does specialist A's recipe memorise keys at all at a smaller key count?

    python3 scripts/dl385/_memo_probe.py <n_keys> <lr> <steps> [fp16 0|1]

Added 2026-10-24: the 10k-key run sat at chance (loss 1.42, a_train 0.2 %) for 7.7 epochs in both
fp16 and fp32. Restricts every a_* file to keys K0000..K<n-1> and evaluates both a_train (trained
phrasings) and a_id_test (held-out phrasing) every 250 steps.
"""
import sys
from pathlib import Path

import callosum.train.loop as loop
from callosum.train.config import RunConfig

n_keys, lr, steps = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
fp16 = len(sys.argv) > 4 and sys.argv[4] == "1"
keep = {f"K{i:04d}" for i in range(n_keys)}
cfg = RunConfig.from_yaml("configs/tier1/specialist_a.yaml")
cfg.train.lr, cfg.train.fp16 = lr, fp16
cfg.train.eval_steps, cfg.train.eval_rows, cfg.train.save_steps = 250, 500, 0
cfg.train.log_steps, cfg.early_stop = 50, None
_load = loop.load_rows
loop.load_rows = lambda p: [r for r in _load(p) if r["keys"] and r["keys"][0] in keep]
out = Path(f"./scratch/tier1/runs/debug-memo-k{n_keys}-lr{lr:g}-fp16{int(fp16)}")
loop.train(cfg, 0, out, device="cuda", max_steps=steps)
