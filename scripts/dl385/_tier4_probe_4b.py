#!/usr/bin/env python3
"""Tier 4 step 3: the Qwen3-4B probe that fixes the corpus scale (plan-adw-phase4-tier4, Phase B).

    python3 scripts/dl385/_tier4_probe_4b.py [--data ~/callosum/data/tier2] [--rows 256] [--steps 200]
        [--json $CALLOSUM_SCRATCH/tier4/probe_4b.json] [--model Qwen/Qwen3-4B] [--skip-overflow] [--skip-fit]

(a) fp16 overflow check. `--rows` C1-CoT rows of tier 2 (the c1cot-tier2-lora train files, CoT targets, seeded
    sample) go through Qwen3-4B in fp16 on the GPU with hooks on every decoder layer (block output, attention
    output, MLP output, the down_proj input = act(gate) * up): per-layer max |activation| against fp16's 65504 and
    inf/nan counts. The fp16 logits at every non-pad position are kept on the CPU, the fp16 model is freed, and the
    same rows run in fp32 for max / mean |delta logit| and argmax agreement. fp32 4B is 16 GB of weights: it runs on
    the GPU when the card is free; if that load or forward runs out of memory it falls back to the CPU on the first
    `--fp32-cpu-rows` rows (default 64), and the report names the device and row count (`overflow.fp32`).
(b) Fit and throughput through the real trainer (callosum.train.loop.train) on the C1-CoT config with the 4B swapped
    in: LoRA on all seven projections, gradient checkpointing, fp16 + GradScaler over fp32 LoRA weights (never bf16),
    `--steps` steps, no eval, no checkpoint (save_steps 0; the adapter save at the end is disabled, the tokenizer-only
    final/ is removed). Attempts, each only if the previous one ran out of memory: r256 AdamW batch 64, then 32 x 2
    (grad_accum), then 8-bit AdamW (64, 32 x 2), then r128 (AdamW 64, 32 x 2, 8-bit 64, 32 x 2). The first that fits
    is reported: peak GB, s/step, rows/GPU-h, nonfinite and skipped steps.

Writes only the JSON report and run logs under $CALLOSUM_SCRATCH/tier4/probe_4b/ (never under /path/to/local-judges).
Exit: 0 ok, 1 fp16 overflow found (inf/nan or |activation| >= 65504), 2 no attempt fits, 3 inputs missing (data,
config, CUDA, or a bad argument / output path).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FP16_MAX = 65504.0
CONFIG = ROOT / "configs/tier2/c1cot-tier2-lora.yaml"
FORBIDDEN = Path("/path/to/local-judges")
# (rank, optim_8bit, batch, grad_accum) in fallback order
ATTEMPTS = [(256, False, 64, 1), (256, False, 64, 2), (256, True, 64, 1), (256, True, 64, 2),
            (128, False, 64, 1), (128, False, 64, 2), (128, True, 64, 1), (128, True, 64, 2)]


def scratch() -> Path:
    return Path(os.environ.get("CALLOSUM_SCRATCH", "./scratch"))


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # exit 3, not argparse's 2 (2 = nothing fits)
        self.print_usage(sys.stderr)
        print(f"probe_4b: {message}", file=sys.stderr)
        raise SystemExit(3)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = _Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/callosum/data/tier2", help="tier 2 data dir (C1-CoT train files)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--rows", type=int, default=256, help="rows for the overflow check")
    ap.add_argument("--steps", type=int, default=200, help="training steps per fit attempt")
    ap.add_argument("--json", default=None, help="report path (default $CALLOSUM_SCRATCH/tier4/probe_4b.json)")
    ap.add_argument("--batch", type=int, default=16, help="overflow-check forward batch")
    ap.add_argument("--fp32-cpu-rows", type=int, default=64, help="rows for the fp32 reference if it must run on CPU")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-overflow", action="store_true")
    ap.add_argument("--skip-fit", action="store_true")
    a = ap.parse_args(argv)
    a.data = Path(os.path.expanduser(a.data))
    a.json = Path(os.path.expanduser(a.json)) if a.json else scratch() / "tier4" / "probe_4b.json"
    for v, name in ((a.rows, "--rows"), (a.steps, "--steps"), (a.batch, "--batch"), (a.fp32_cpu_rows, "--fp32-cpu-rows")):
        if v < 1:
            ap.error(f"{name} must be >= 1")
    if _under(a.json, FORBIDDEN):
        ap.error(f"--json {a.json} is under {FORBIDDEN}")
    return a


def _under(p: Path, root: Path) -> bool:
    try:
        Path(os.path.abspath(p)).relative_to(root)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------- report shape (CPU-testable)


def empty_report(a: argparse.Namespace) -> dict:
    return {"probe": "tier4_probe_4b", "model": a.model, "data": str(a.data), "config": str(CONFIG.relative_to(ROOT)),
            "precision": "fp16 + GradScaler, fp32 LoRA weights (no bf16)", "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "overflow": None, "fit": None, "verdict": None}


def verdict(report: dict) -> dict:
    """Exit code and its reason from the filled report."""
    ov, fit = report.get("overflow"), report.get("fit")
    overflow = bool(ov and ov.get("overflow"))
    fits = None if fit is None else fit.get("chosen") is not None
    code = 1 if overflow else 2 if fits is False else 0
    return {"overflow": overflow, "fits": fits, "exit": code,
            "reason": "fp16 overflow" if overflow else "no attempt fits" if fits is False else "ok"}


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")


def rows_per_gpu_hour(steps: int, batch: int, gpu_hours: float) -> float | None:
    return round(steps * batch / gpu_hours) if gpu_hours > 0 else None


# ---------------------------------------------------------------- data


def c1cot_rows(data: Path) -> list[dict]:
    from callosum.data.adapters import load_rows
    from callosum.eval.scoring import cot_target
    from callosum.train.config import RunConfig

    cfg = RunConfig.from_yaml(CONFIG)
    rows = [r for f in cfg.train_files for r in load_rows(data / f"{f}.jsonl")]
    return [{**r, "answer": cot_target(r)} for r in rows]


def missing_inputs(a: argparse.Namespace) -> list[str]:
    miss = [] if CONFIG.is_file() else [str(CONFIG)]
    if CONFIG.is_file():
        from callosum.train.config import RunConfig
        miss += [str(a.data / f"{f}.jsonl") for f in RunConfig.from_yaml(CONFIG).train_files
                 if not (a.data / f"{f}.jsonl").is_file()]
    return miss


# ---------------------------------------------------------------- (a) overflow


def _hook_stats(model):
    """Forward hooks on every decoder layer; returns (stats, handles): stats[layer][site] = max |x|, nonfinite."""
    import torch

    from callosum.models.specialists import decoder_layers

    stats: dict[int, dict[str, dict]] = {}

    def record(i, site, x):
        if isinstance(x, (tuple, list)):
            x = x[0]
        if not torch.is_tensor(x):
            return
        s = stats.setdefault(i, {}).setdefault(site, {"max_abs": 0.0, "nonfinite": 0})
        finite = torch.isfinite(x)
        s["nonfinite"] += int((~finite).sum())
        s["max_abs"] = max(s["max_abs"], float(x.detach().abs().masked_fill(~finite, 0).max()))

    handles = []
    for i, layer in enumerate(decoder_layers(model)):
        handles.append(layer.register_forward_hook(lambda m, inp, out, i=i: record(i, "block", out)))
        handles.append(layer.self_attn.register_forward_hook(lambda m, inp, out, i=i: record(i, "attn", out)))
        handles.append(layer.mlp.register_forward_hook(lambda m, inp, out, i=i: record(i, "mlp", out)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(
            lambda m, inp, i=i: record(i, "down_proj_in", inp)))
    return stats, handles


def _forward_logits(model, batches, device, keep_fp16: bool):
    """Logits at the non-pad positions of each batch, on the CPU (fp16 storage for the fp16 run)."""
    import torch

    out = []
    with torch.no_grad():
        for b in batches:
            ids, mask = b["input_ids"].to(device), b["attention_mask"].to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits[mask.bool()]
            out.append(logits.to(torch.float16 if keep_fp16 else torch.float32).cpu())
    return out


def overflow_check(a: argparse.Namespace, tok, rows: list[dict]) -> dict:
    import torch
    from transformers import AutoModelForCausalLM

    from callosum.train.data import collate_train, encode

    sample = random.Random(f"{a.seed}:overflow").sample(rows, min(a.rows, len(rows)))
    enc = encode(tok, sample, a.max_len)
    batches = [{k: collate_train(enc[i:i + a.batch], tok.pad_token_id)["reader"][k]
                for k in ("input_ids", "attention_mask")} for i in range(0, len(enc), a.batch)]
    t0 = time.time()
    m16 = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).to("cuda").eval()
    stats, handles = _hook_stats(m16)
    l16 = _forward_logits(m16, batches, "cuda", keep_fp16=True)
    for h in handles:
        h.remove()
    del m16
    gc.collect()
    torch.cuda.empty_cache()
    fp16_s = time.time() - t0

    fp32 = {"device": "cuda", "rows": len(sample)}
    t0 = time.time()
    try:
        m32 = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to("cuda").eval()
        l32 = _forward_logits(m32, batches, "cuda", keep_fp16=False)
    except torch.cuda.OutOfMemoryError:
        m32 = None
        gc.collect()
        torch.cuda.empty_cache()
        n_rows = min(a.fp32_cpu_rows, len(sample))
        fp32 = {"device": "cpu", "rows": n_rows, "reason": "fp32 out of memory on the GPU"}
        keep = (n_rows + a.batch - 1) // a.batch
        batches, l16 = batches[:keep], l16[:keep]
        if n_rows % a.batch:  # trim the last batch to n_rows rows, and its fp16 logits to its positions
            last = n_rows - (keep - 1) * a.batch
            full_mask = batches[-1]["attention_mask"]
            n_pos = int(full_mask[:last].sum())
            batches[-1] = {k: v[:last] for k, v in batches[-1].items()}
            l16[-1] = l16[-1][:n_pos]
        m32 = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
        l32 = _forward_logits(m32, batches, "cpu", keep_fp16=False)
    del m32
    gc.collect()
    torch.cuda.empty_cache()
    fp32["seconds"] = round(time.time() - t0, 1)

    max_d, sum_d, n, agree, nonfinite16 = 0.0, 0.0, 0, 0, 0
    for x16, x32 in zip(l16, l32):
        x16 = x16.float()
        finite = torch.isfinite(x16)
        nonfinite16 += int((~finite).sum())
        d = (x16 - x32).abs().masked_fill(~finite, 0)
        max_d = max(max_d, float(d.max()))
        sum_d += float(d.mean(-1).sum())
        n += x16.shape[0]
        agree += int((x16.argmax(-1) == x32.argmax(-1)).sum())
    layers = {str(i): stats[i] for i in sorted(stats)}
    act_max = max((s["max_abs"] for st in stats.values() for s in st.values()), default=0.0)
    act_nonfinite = sum(s["nonfinite"] for st in stats.values() for s in st.values())
    worst = max(((i, site, s["max_abs"]) for i, st in stats.items() for site, s in st.items()),
                key=lambda t: t[2], default=None)
    return {"rows": len(sample), "positions_compared": n, "fp16_seconds": round(fp16_s, 1), "fp32": fp32,
            "max_abs_delta_logit": round(max_d, 4), "mean_abs_delta_logit": round(sum_d / max(n, 1), 5),
            "argmax_agreement": round(agree / max(n, 1), 5), "fp16_logits_nonfinite": nonfinite16,
            "activation_nonfinite": act_nonfinite, "activation_max_abs": round(act_max, 2),
            "activation_max_frac_of_fp16": round(act_max / FP16_MAX, 4),
            "worst_site": None if worst is None else {"layer": worst[0], "site": worst[1], "max_abs": round(worst[2], 2)},
            "per_layer": layers,
            "overflow": bool(nonfinite16 or act_nonfinite or act_max >= FP16_MAX)}


# ---------------------------------------------------------------- (b) fit


def fit_attempt(a: argparse.Namespace, rank: int, optim_8bit: bool, batch: int, accum: int) -> dict:
    import torch

    from callosum.train import loop
    from callosum.train.config import RunConfig

    tag = f"r{rank}-{'adam8' if optim_8bit else 'adamw'}-b{batch // accum}x{accum}"
    out = scratch() / "tier4" / "probe_4b" / tag
    d = RunConfig.from_yaml(CONFIG).to_dict()
    d.update({"run": f"probe4b-{tag}", "models": {"g": a.model}, "tokenizer": a.model, "data_dir": str(a.data)})
    d["lora"] = {**d["lora"], "rank": rank}
    d["train"].update({"batch": batch, "grad_accum": accum, "optim_8bit": optim_8bit, "grad_checkpointing": True,
                       "fp16": True, "eval_steps": 0, "save_steps": 0, "max_steps": a.steps, "select_file": None,
                       "keep": None, "save_at_gpu_hours": None, "budget_gpu_hours": None})
    cfg = RunConfig.from_dict(d)
    real_build = loop.build_trainee

    def build_no_save(*args, **kw):  # the probe writes no adapter
        tr = real_build(*args, **kw)
        tr.save = lambda path: None
        return tr

    rec = {"tag": tag, "rank": rank, "optim_8bit": optim_8bit, "batch": batch, "grad_accum": accum,
           "micro_batch": batch // accum, "steps": a.steps}
    loop.build_trainee = build_no_save
    try:
        s = loop.train(cfg, a.seed, out, device="cuda", log=lambda *x: None)
    except torch.cuda.OutOfMemoryError as e:
        rec.update({"fits": False, "error": f"OOM: {str(e).splitlines()[0][:200]}"})
        return rec
    except (ImportError, RuntimeError) as e:  # bitsandbytes missing, or a CUDA error other than OOM
        rec.update({"fits": False, "error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"})
        return rec
    finally:
        loop.build_trainee = real_build
        shutil.rmtree(out / "final", ignore_errors=True)  # tokenizer files only
        gc.collect()
        torch.cuda.empty_cache()
    steps = s["steps_done"]
    rec.update({"fits": True, "trainable_params": s.get("trainable_params"), "rows": s["rows"],
                "steps_done": steps, "gpu_hours": s["gpu_hours"], "peak_gb": s["peak_mem_gb"],
                "s_per_step": round(s["gpu_hours"] * 3600 / max(steps, 1), 3),
                "rows_per_gpu_hour": rows_per_gpu_hour(steps, batch, s["gpu_hours"]),
                "nonfinite": s["nonfinite"], "skipped_steps": s["skipped_steps"], "min_scale": s["min_scale"],
                "run_dir": str(out)})
    return rec


def fit(a: argparse.Namespace) -> dict:
    attempts = []
    for rank, o8, batch, accum in ATTEMPTS:
        rec = fit_attempt(a, rank, o8, batch, accum)
        attempts.append(rec)
        if rec["fits"]:
            return {"attempts": attempts, "chosen": rec}
        if not rec["error"].startswith("OOM") and not (o8 and rec["error"].startswith("ImportError")):
            break  # not a memory problem: report it rather than trying smaller settings
    return {"attempts": attempts, "chosen": None}


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    report = empty_report(a)
    miss = missing_inputs(a)
    try:
        import torch
        if not torch.cuda.is_available():
            miss.append("CUDA device")
    except ImportError:
        miss.append("torch")
    if miss:
        report["verdict"] = {"exit": 3, "reason": "inputs missing", "missing": miss}
        write_report(report, a.json)
        print(f"probe_4b: missing {miss}", file=sys.stderr)
        return 3
    from callosum.train.trainees import load_tokenizer

    tok = load_tokenizer(a.model)
    if not a.skip_overflow:
        report["overflow"] = overflow_check(a, tok, c1cot_rows(a.data))
        write_report(report, a.json)
        print(f"overflow: max|dlogit| {report['overflow']['max_abs_delta_logit']} act max "
              f"{report['overflow']['activation_max_abs']} overflow {report['overflow']['overflow']}")
    if not a.skip_fit:
        report["fit"] = fit(a)
        c = report["fit"]["chosen"]
        print("fit: " + (f"{c['tag']} peak {c['peak_gb']} GB {c['s_per_step']} s/step {c['rows_per_gpu_hour']} rows/GPU-h"
                         if c else "nothing fits"))
    report["verdict"] = verdict(report)
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_report(report, a.json)
    print(f"-> {a.json}  exit {report['verdict']['exit']} ({report['verdict']['reason']})")
    return report["verdict"]["exit"]


if __name__ == "__main__":
    sys.exit(main())
