"""Debug (2026-10-25): can the C3 bridge overfit a handful of joint_train rows at all?

    python3 scripts/dl385/_bridge_overfit.py <lr> [steps] [rows] [config yaml] [cpu|cuda] [batch]
`batch` defaults to `rows` (full-batch); set it for a row-count ladder (2026-10-25: 256 / 1024 / 4096 rows
at batch 128, to find where the span-masked interpolating bridge stops learning content).

Pipeline check after the decisive arms plateaued at loss ~1.3: with 32 rows the writer can read the
key tokens off A's states whatever A retrieves, so a bridge whose gradient path works must drive the
loss toward 0. Logs every 10 steps, no eval, no checkpoints.
"""
import sys
from pathlib import Path

import callosum.train.loop as loop
from callosum.train.config import RunConfig

lr = float(sys.argv[1])
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 150
rows = int(sys.argv[3]) if len(sys.argv) > 3 else 32
yaml = sys.argv[4] if len(sys.argv) > 4 else "configs/tier1/c3-tier1-k16.yaml"
device = sys.argv[5] if len(sys.argv) > 5 else "cpu"
batch = int(sys.argv[6]) if len(sys.argv) > 6 else rows
cfg = RunConfig.from_yaml(yaml)
cfg.train.batch, cfg.train.lr, cfg.train.fp16 = batch, lr, device == "cuda"
cfg.train.eval_steps = cfg.train.save_steps = 0
cfg.train.log_steps = 10
cfg.train.warmup_frac, cfg.early_stop = 0.0, None
_load = loop.load_rows
loop.load_rows = lambda p: _load(p)[:rows]
out = Path(f"./scratch/tier1/runs/debug-{cfg.run}-overfit-{device}-lr{lr:g}-r{rows}-b{batch}")
loop.train(cfg, 0, out, device=device, max_steps=steps)
