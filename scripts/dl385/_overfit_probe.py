"""Debug probe: can the full-FT path overfit 64 a_train rows?

    python3 scripts/dl385/_overfit_probe.py <lr> <cpu|cuda> <fp16 0|1> [steps] [log_steps]

Added 2026-10-24 after specialist A did not learn on the GPU (scale -> 0, loss at chance) while
fp32 on CPU overfit the same rows in 40 steps.
"""
import sys
from pathlib import Path

import callosum.train.loop as loop
from callosum.train.config import RunConfig

lr, device, fp16 = float(sys.argv[1]), sys.argv[2], sys.argv[3] == "1"
cfg = RunConfig.from_yaml("configs/tier1/specialist_a.yaml")
cfg.train.batch, cfg.train.fp16, cfg.train.lr = 16, fp16, lr
cfg.train.eval_steps = cfg.train.save_steps = 0
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 40
cfg.train.log_steps = int(sys.argv[5]) if len(sys.argv) > 5 else 5
cfg.train.warmup_frac, cfg.early_stop = 0.0, None
_load = loop.load_rows
loop.load_rows = lambda p: _load(p)[:64]
out = Path(f"./scratch/tier1/runs/debug-overfit-{device}-fp16{int(fp16)}-lr{lr:g}")
loop.train(cfg, 0, out, device=device, max_steps=steps)
