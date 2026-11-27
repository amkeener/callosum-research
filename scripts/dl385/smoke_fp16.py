#!/usr/bin/env python3
"""smoke_fp16.py - prove the GPU environment can do what Callosum needs.

Checks, in order, and prints one line each:
  1. torch imports, CUDA is available, device name and compute capability
  2. bf16 is NOT native here (Turing); the training recipe must be fp16 + GradScaler
  3. an fp16 matmul on the GPU is finite and fast
  4. a tiny fp16 autocast training step with GradScaler converges (loss decreases)
  5. transformers / peft / bitsandbytes import and report versions
  6. HF_HOME and the scratch dir are writable

Exit 0 if every check passes, 5 otherwise. Stdlib + torch only for the hard checks;
the library-version check is informational and never fails the run.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

fails: list[str] = []


def ok(msg: str) -> None:
    print(f"  ok   {msg}")


def bad(msg: str) -> None:
    fails.append(msg)
    print(f"  FAIL {msg}")


def main() -> int:
    import torch

    print(f"torch {torch.__version__} cuda {torch.version.cuda}")
    if not torch.cuda.is_available():
        bad("torch.cuda.is_available() is False")
        return finish()
    dev = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(dev)
    name = torch.cuda.get_device_name(dev)
    total = torch.cuda.get_device_properties(dev).total_memory / 2**30
    ok(f"{name} sm_{cap[0]}{cap[1]} {total:.1f} GiB")
    if cap < (7, 5):
        bad(f"compute capability {cap} below sm_75; kernels may be missing")

    bf16 = torch.cuda.is_bf16_supported(including_emulation=False) if "including_emulation" in torch.cuda.is_bf16_supported.__code__.co_varnames else torch.cuda.is_bf16_supported()
    if bf16:
        ok("bf16 reported native (unexpected on Turing; recipe may use it)")
    else:
        ok("bf16 not native -> train fp16 + GradScaler + fp32 master weights")

    a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
    for _ in range(3):  # warm-up: cuBLAS handle creation and kernel selection
        c = a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 10
    tflops = 2 * 4096**3 / dt / 1e12
    if torch.isfinite(c).all():
        ok(f"fp16 matmul 4096^3: {dt*1e3:.1f} ms/iter, {tflops:.0f} TFLOP/s")
    else:
        bad("fp16 matmul produced non-finite values")

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.GELU(), torch.nn.Linear(512, 1)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(1024, 256, device=dev)
    y = (x[:, :1] * 3 + 0.5)
    losses = []
    for step in range(60):
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.mse_loss(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
    if losses[-1] < losses[0] * 0.5 and all(map(lambda v: v == v, losses)):
        ok(f"fp16 autocast + GradScaler step: loss {losses[0]:.3f} -> {losses[-1]:.3f}, scale {scaler.get_scale():.0f}")
    else:
        bad(f"fp16 training step did not converge: {losses[0]:.3f} -> {losses[-1]:.3f}")

    for mod in ("transformers", "peft", "bitsandbytes", "accelerate", "datasets", "safetensors"):
        try:
            m = __import__(mod)
            print(f"  info {mod} {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            print(f"  info {mod} not importable: {e.__class__.__name__}")

    for var in ("HF_HOME", "CALLOSUM_SCRATCH"):
        p = os.environ.get(var)
        if not p:
            bad(f"{var} unset (source scripts/remote/env.sh)")
            continue
        try:
            Path(p).mkdir(parents=True, exist_ok=True)
            probe = Path(p) / ".callosum-write-probe"
            probe.write_text("ok")
            probe.unlink()
            ok(f"{var}={p} writable")
        except OSError as e:
            bad(f"{var}={p} not writable: {e}")
    return finish()


def finish() -> int:
    if fails:
        print(f"smoke_fp16: {len(fails)} check(s) failed")
        return 5
    print("smoke_fp16: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
