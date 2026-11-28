"""Config-driven trainer for every tier 1 condition (bridge, LoRA, full fine-tune).

    python -m callosum.train.loop --config configs/tier1/c3-tier1-k16.yaml --seed 42 \
        [--out DIR] [--resume-from DIR|auto] [--max-steps N] [--device cuda|cpu] [--print]

fp16 on CUDA: frozen fp16 specialists with an fp32 bridge or fp32 LoRA adapters, or fp32 master
weights under fp16 autocast for full fine-tunes; GradScaler throughout. Writes `train.log`
(stdout), `metrics.jsonl`, `summary.json`, `final/`, and `checkpoint-<step>/` every save_steps
(trainable state, optimizer, scheduler, scaler, data position, RNG) so `--resume-from` continues
bit-for-bit in data order. Tier 4 options (TrainSpec): `grad_accum` (row-slice micro-batches), `keep: best+final`
(adapter-only final/ = the selected state as always, plus last/ = the last step; the selection is staged in
selected/ while running, and the resumable checkpoint is kept only while running), `save_at_gpu_hours` (one extra
adapter save + eval), glob patterns in train_files / eval_files. Exit: 0 ok, 2 usage, 3 config, 4 train error, 6 budget reached before
the first step, 8 non-finite steps above 1 %.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import os
import shutil
import sys
import time
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.eval.tier1_eval import COT_NEW_TOKENS, predict
from callosum.eval.scoring import cot_final, cot_target, score_rows
from callosum.train.config import RunConfig, expand_files
from callosum.train.data import IGNORE, EpochOrder, batches, collate_train, encode, to_device
from callosum.train.trainees import Trainee, build_trainee, load_tokenizer

NONFINITE_MAX_FRAC = 0.01


def latest_checkpoint(out: Path) -> Path | None:
    cks = sorted((p for p in out.glob("checkpoint-*") if (p / "state.pt").is_file()),
                 key=lambda p: int(p.name.split("-")[1]))
    return cks[-1] if cks else None


def _lr_lambda(total: int, warmup: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))
    return f


def _optimizer(params, cfg: RunConfig):
    t = cfg.train
    if t.optim_8bit:
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=t.lr, weight_decay=t.weight_decay)
    return torch.optim.AdamW(params, lr=t.lr, weight_decay=t.weight_decay)


def early_stop_met(es: dict | None, acc: dict) -> bool:
    """{"file", "accuracy"} or {"all": [{"file", "accuracy"}, ...]}: every listed bar must hold."""
    if not es:
        return False
    bars = es.get("all", [es])
    return all(acc.get(b["file"], 0.0) >= b["accuracy"] for b in bars)


def select_key(select_file: str, gate: dict | None, acc: dict) -> tuple:
    """Checkpoint rank (larger wins): (meets every gate bar, min margin to the bars when it does not, select_file
    accuracy). Without a gate the first two entries are constant, so select_file decides as before."""
    a = acc.get(select_file, -1.0)
    if not gate:
        return (0, 0.0, a)
    bars = gate.get("all", [gate])
    margins = [acc.get(b["file"], 0.0) - b["accuracy"] for b in bars]
    ok = all(m >= 0 for m in margins)
    return (1 if ok else 0, 0.0 if ok else min(margins), a)


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """n rows drawn round-robin over the groups `owners[:2]` (rows without owners form one group), each group shuffled
    with `seed`; the file order of the kept rows is preserved."""
    rng = random.Random(seed)
    groups: dict = {}
    for i, r in enumerate(rows):
        groups.setdefault(tuple((r.get("owners") or [None])[:2]), []).append(i)
    for g in groups.values():
        rng.shuffle(g)
    keys, keep = sorted(groups, key=str), []
    while len(keep) < n and any(groups[k] for k in keys):
        for k in keys:
            if groups[k] and len(keep) < n:
                keep.append(groups[k].pop())
    return [rows[i] for i in sorted(keep)]


def split_batch(batch: dict, n: int) -> list[dict]:
    """`n` equal row slices of a collated training batch: every tensor in its dict entries and every list (ids) is
    sliced on dim 0; the padding is kept, so each slice's logits are those of the whole batch."""
    size = len(batch["ids"])
    if size % n:
        raise ValueError(f"batch of {size} rows does not split into {n} micro-batches")
    if "aux" in batch:
        raise ValueError("train.grad_accum > 1 does not support aux targets (their row indices span the batch)")
    m = size // n

    def cut(v, i):
        if isinstance(v, dict):
            return {k: cut(x, i) for k, x in v.items()}
        if isinstance(v, (torch.Tensor, list)):
            return v[i * m:(i + 1) * m]
        return v

    return [{k: cut(v, i) for k, v in batch.items()} for i in range(n)]


def target_tokens(batch: dict) -> int:
    """Target positions answer_loss averages over (labels shifted by one)."""
    return int((batch["reader"]["labels"][:, 1:] != IGNORE).sum())


def accumulate(trainee: Trainee, batch: dict, n: int, scaler, autocast: bool) -> tuple[torch.Tensor, int]:
    """Forward + backward of one optimiser step; returns (the batch loss, non-finite loss count). n = 1 is the
    original single pass. n > 1: the batch is cut into n row slices, each slice's loss weighted by its share of the
    batch's target tokens, so the summed gradient is that of the whole batch (answer_loss is a token mean)."""
    if n == 1:
        with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
            loss = trainee.loss(batch)
        bad = int(not torch.isfinite(loss))
        scaler.scale(loss).backward()
        return loss, bad
    total = target_tokens(batch)
    out = torch.zeros((), device=batch["reader"]["labels"].device)
    bad = 0
    for part in split_batch(batch, n):
        with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
            loss = trainee.loss(part) * (target_tokens(part) / max(total, 1))
        bad += int(not torch.isfinite(loss))
        scaler.scale(loss).backward()
        out = out + loss.detach().float()
    return out, bad


def _replace_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    src.rename(dst)


def quick_eval(trainee: Trainee, tok, cfg: RunConfig, files: list[str], rows_per_file: int,
               device, batch: int) -> dict[str, float]:
    out = {}
    trainee.train_mode(False)
    for f in files:
        rows = load_rows(Path(cfg.data_dir) / f"{f}.jsonl")[:rows_per_file]
        if cfg.cot:
            preds = predict(trainee, tok, rows, device, batch=batch, max_len=cfg.train.max_len,
                            max_new_tokens=COT_NEW_TOKENS)
            preds = {k: cot_final(v) for k, v in preds.items()}
        else:
            preds = predict(trainee, tok, rows, device, batch=batch, max_len=cfg.train.max_len)
        out[f] = score_rows(rows, preds)["accuracy"]
    trainee.train_mode(True)
    return out


def train(cfg: RunConfig, seed: int, out: Path, device: str = "cuda",
          resume_from: str | None = None, max_steps: int | None = None, log=print,
          config_path: str | None = None, stop_step: int | None = None) -> dict:
    """`stop_step`: stop after that step (its eval and save run first) on the unchanged schedule: `max_steps` would
    shorten the LR schedule, this keeps the trajectory of the full run up to that step (stop_reason "stop_step")."""
    t = cfg.train
    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(cfg.tokenizer or cfg.models.get(cfg.reader) or
                         next(iter(cfg.models.values())))
    train_files = expand_files(cfg.data_dir, cfg.train_files)
    eval_files = expand_files(cfg.data_dir, cfg.eval_files)
    rows, limited = [], {}
    for f in train_files:
        fr = load_rows(Path(cfg.data_dir) / f"{f}.jsonl")
        if t.row_limit and f in t.row_limit and t.row_limit[f] < len(fr):
            fr = stratified_sample(fr, int(t.row_limit[f]), seed)
            limited[f] = len(fr)
        rows += fr
    if cfg.cot:
        rows = [{**r, "answer": cot_target(r)} for r in rows]
    # the literal-prompt alignment (aux) is needed for an aux target and for building a write codebook
    trainee = build_trainee(cfg, device, seed)
    vocab = getattr(trainee, "vocab", None)  # tier 2: entity tokens (the literal alignment needs no keys.jsonl)
    values = ({r["key"]: r["value"] for r in load_rows(Path(cfg.data_dir) / "keys.jsonl")}
              if (cfg.aux.kind or cfg.bus.write == "codebook") and vocab is None else None)
    data = encode(tok, rows, t.max_len, values=values if cfg.aux.kind else None,
                  vocab=vocab if cfg.aux.kind else None)
    trainee.pad = tok.pad_token_id
    if cfg.aux.kind in ("codebook", "digit_ce") or cfg.bus.write == "codebook":
        cb_path = out / "codebook.pt"
        if resume_from and Path(resume_from, "codebook.pt").is_file():
            cb_path = Path(resume_from) / "codebook.pt"
        if cb_path.is_file():
            trainee.set_codebook(torch.load(cb_path, map_location=device))
        else:
            cb_rows = encode(tok, load_rows(Path(cfg.data_dir) / "joint_train.jsonl")[:cfg.aux.codebook_rows],
                             t.max_len, values=values, vocab=vocab)
            cb = trainee.build_codebook(to_device(collate_train(cb_rows[i:i + t.batch], tok.pad_token_id,
                                                                cfg.bus.writer_steps), device)
                                        for i in range(0, len(cb_rows), t.batch))
            torch.save(cb.cpu(), out / "codebook.pt")
        log(f"codebook: {trainee.info.get('codebook_classes', '?')} classes from {cfg.aux.codebook_rows} rows")
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    params = trainee.params()
    opt = _optimizer(params, cfg)
    steps_per_epoch = len(data) // t.batch
    total = max_steps or t.max_steps or math.ceil(t.epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(total, int(t.warmup_frac * total)))
    use_scaler = cuda and t.fp16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    autocast = cfg.target == "full" and use_scaler
    order = EpochOrder(len(data), seed)
    step, epoch, batch_in_epoch = 0, 0, 0
    stats = {"nonfinite": 0, "min_scale": float("inf")}
    best = {"acc": -1.0, "step": None, "state": None, "key": (-1, float("-inf"), -1.0)}  # train.select_file
    if resume_from:
        ck = latest_checkpoint(out) if resume_from == "auto" else Path(resume_from)
        if ck is not None:
            st = torch.load(ck / "state.pt", map_location=device, weights_only=False)
            trainee.load_trainable_state(st["trainable"])
            opt.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["scheduler"])
            scaler.load_state_dict(st["scaler"])
            step, epoch, batch_in_epoch = st["step"], st["epoch"], st["batch_in_epoch"]
            stats = st["stats"]
            best = st.get("best", best)
            if t.keep and (out / "selected" / "selected.json").is_file():
                # selected/ may be newer than this checkpoint: it was written on the same (replayed) trajectory
                sel = json.loads((out / "selected" / "selected.json").read_text())
                best = {"acc": sel["acc"], "step": sel["step"], "state": None,
                        "key": tuple(sel.get("key") or select_key(t.select_file, t.select_gate, {t.select_file: sel["acc"]}))}
            # map_location=device moved these ByteTensors to CUDA; the RNG setters need CPU tensors
            torch.set_rng_state(st["rng_cpu"].cpu())
            if cuda and st.get("rng_cuda") is not None:
                torch.cuda.set_rng_state(st["rng_cuda"].cpu())
            if hasattr(trainee, "shuffle_counter"):
                trainee.shuffle_counter = st.get("shuffle_counter", trainee.shuffle_counter)
                trainee.rng.setstate(st["derange_rng"])
            log(f"[resume] from {ck}: step={step} epoch={epoch} batch_in_epoch={batch_in_epoch}")
    info = {"run": cfg.run_name(seed), "condition": cfg.condition, "target": cfg.target,
            "seed": seed, "config_path": config_path, "rows": len(data), "steps_total": total, "batch": t.batch,
            **trainee.info}
    if t.grad_accum > 1:
        info["grad_accum"] = t.grad_accum
    if eval_files != cfg.eval_files:
        info["eval_files"] = eval_files
    if train_files != cfg.train_files:
        info["train_files"] = train_files
    if limited:
        info["rows_limited"] = limited
    log(json.dumps(info))
    (out / "run_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    metrics = (out / "metrics.jsonl").open("a")
    t0 = time.time()
    start_step = step
    train_seconds_before = stats.get("train_seconds", 0.0)
    tokens = 0
    trainee.train_mode(True)

    def save_state(path: Path):
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"trainable": trainee.trainable_state(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "epoch": epoch, "batch_in_epoch": batch_in_epoch,
                    "stats": {**stats, "train_seconds": train_seconds_before + time.time() - t0},
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if cuda else None,
                    "shuffle_counter": getattr(trainee, "shuffle_counter", None), "best": best,
                    "derange_rng": getattr(getattr(trainee, "rng", None), "getstate",
                                           lambda: None)()},
                   path / "state.pt")
        if t.keep:  # one resumable checkpoint at a time
            for old in out.glob("checkpoint-*"):
                if old != path and old.is_dir():
                    shutil.rmtree(old)

    def save_adapter(name: str, meta: dict) -> None:
        tmp = out / f"{name}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        trainee.save(tmp)
        tok.save_pretrained(tmp)
        (tmp / "selected.json").write_text(json.dumps(meta))
        _replace_dir(tmp, out / name)

    def evaluate() -> dict:
        """Quick eval at `step`, logged; the checkpoint becomes the selection when its key beats the best so far."""
        nonlocal best
        acc = quick_eval(trainee, tok, cfg, eval_files, t.eval_rows, device, t.batch)
        metrics.write(json.dumps({"step": step, "eval": acc}) + "\n")
        metrics.flush()
        log(f"eval step {step}: {acc}")
        key = select_key(t.select_file, t.select_gate, acc) if t.select_file else None
        if key is not None and key > best["key"]:
            if t.keep:  # adapter-only selected/ on disk (final/ at the end); nothing in memory or state.pt
                best = {"acc": acc.get(t.select_file, -1.0), "step": step, "state": None, "key": key}
                save_adapter("selected", {"step": step, "acc": best["acc"], "file": t.select_file,
                                          "key": list(key), "gate_ok": key[0] == 1 if t.select_gate else None})
            else:
                best = {"acc": acc.get(t.select_file, -1.0), "step": step, "key": key,
                        "state": {k: v.detach().cpu().clone() for k, v in trainee.trainable_state().items()}}
        return acc

    at_hours = stats.get("at_gpu_hours")  # {"hours", "step", "dir", "eval"} once crossed (kept across resume)
    stop_reason = "steps"
    while step < total:
        for batch in batches(data, order, epoch, t.batch, tok.pad_token_id, batch_in_epoch,
                             cfg.bus.writer_steps if cfg.target == "bridge" else 0):
            if step >= total:
                break
            hours = (train_seconds_before + time.time() - t0) / 3600
            if t.budget_gpu_hours is not None and hours >= t.budget_gpu_hours:
                stop_reason = "budget"
                break
            batch = to_device(batch, device)
            if cfg.aux.kind and hasattr(trainee, "aux_scale"):
                trainee.aux_scale = 1.0 if cfg.aux.epochs is None or epoch < cfg.aux.epochs else 0.0
                trainee.ce_scale = 0.0 if cfg.aux.ce_from_epoch is not None and epoch < cfg.aux.ce_from_epoch else 1.0
                trainee.teacher_force = cfg.aux.teacher_force_epochs is not None and epoch < cfg.aux.teacher_force_epochs
            loss, bad = accumulate(trainee, batch, t.grad_accum, scaler, autocast)
            stats["nonfinite"] += bad
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(params, t.grad_clip)
            scale_before = scaler.get_scale() if use_scaler else None
            scaler.step(opt)
            scaler.update()
            if use_scaler and scaler.get_scale() < scale_before:
                stats["skipped"] = stats.get("skipped", 0) + 1  # inf/NaN grads: step skipped
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            batch_in_epoch += 1
            tokens += int(batch["reader"]["attention_mask"].sum())
            if use_scaler:
                stats["min_scale"] = min(stats["min_scale"], float(scaler.get_scale()))
            if step % t.log_steps == 0 or step == total:
                el = time.time() - t0
                m = {"step": step, "epoch": epoch, "loss": loss.item(), "lr": sched.get_last_lr()[0],
                     "scale": float(scaler.get_scale()) if use_scaler else None,
                     "nonfinite": stats["nonfinite"], "skipped": stats.get("skipped", 0),
                     "grad_norm": float(gnorm), "tok_per_s": tokens / max(el, 1e-9),
                     "s_per_step": el / max(1, step - start_step)}
                if hasattr(trainee, "gate_stats"):
                    m["gates"] = trainee.gate_stats()
                if getattr(trainee, "last_losses", None):
                    m["losses"] = dict(trainee.last_losses)
                if hasattr(trainee, "shuffle_counter") and trainee.shuffle:
                    m["shuffle"] = dict(trainee.shuffle_counter)
                metrics.write(json.dumps(m) + "\n")
                metrics.flush()
                log(f"step {step}/{total} loss {m['loss']:.4f} lr {m['lr']:.2e} "
                    f"scale {m['scale']} {m['s_per_step']:.3f} s/step")
            if t.save_at_gpu_hours is not None and at_hours is None and \
                    (train_seconds_before + time.time() - t0) / 3600 >= t.save_at_gpu_hours:
                hrs = round((train_seconds_before + time.time() - t0) / 3600, 4)
                name = f"gpuh-{t.save_at_gpu_hours:g}"
                save_adapter(name, {"step": step, "gpu_hours": hrs})
                acc = quick_eval(trainee, tok, cfg, eval_files, t.eval_rows, device, t.batch)
                at_hours = {"hours": t.save_at_gpu_hours, "gpu_hours": hrs, "step": step, "dir": name, "eval": acc}
                stats["at_gpu_hours"] = at_hours
                metrics.write(json.dumps({"step": step, "eval": acc, "at_gpu_hours": at_hours["hours"]}) + "\n")
                metrics.flush()
                log(f"save_at_gpu_hours {t.save_at_gpu_hours}: step {step} -> {name}/ eval {acc}")
            if t.eval_steps and step % t.eval_steps == 0:
                acc = evaluate()
                if early_stop_met(cfg.early_stop, acc):
                    stop_reason = "early_stop"
                    break
            if t.save_steps and step % t.save_steps == 0:
                save_state(out / f"checkpoint-{step}")
            if stop_step is not None and step >= stop_step:
                stop_reason = "stop_step"
                break
        if stop_reason in ("budget", "early_stop", "stop_step"):
            break
        epoch += 1
        batch_in_epoch = 0
    if t.eval_steps and t.select_file and stop_reason in ("steps", "budget", "stop_step") and step % t.eval_steps and step > start_step:
        evaluate()  # the last step is a candidate too (2026-11-01: c1cot17ee-n2 ended at step 2980, evals every 1000)
    metrics.close()
    train_seconds = train_seconds_before + time.time() - t0
    if step == 0 and stop_reason == "budget":
        raise BudgetExhausted("budget reached before the first step")
    if best["state"] is not None:  # final/ = the selected state, not the last one
        trainee.load_trainable_state({k: v.to(device) for k, v in best["state"].items()})
        log(f"select: final = step {best['step']} ({t.select_file} {best['acc']:.4f})")
    if t.keep:  # final/ = the selected state (as without keep), last/ = the last step; final/ is written last
        save_adapter("last", {"step": step})
        if (out / "selected").is_dir():
            _replace_dir(out / "selected", out / "final")
            log(f"select: final = step {best['step']} ({t.select_file} {best['acc']:.4f}); last/ = step {step}")
        else:  # no selection: final/ = the last step too
            save_adapter("final", {"step": step})
        for ck in out.glob("checkpoint-*"):
            shutil.rmtree(ck)
    else:
        trainee.save(out / "final")
        tok.save_pretrained(out / "final")
    summary = {**info, "steps_done": step, "stop_reason": stop_reason,
               "nonfinite": stats["nonfinite"], "skipped_steps": stats.get("skipped", 0),
               "min_scale": None if stats["min_scale"] == float("inf") else stats["min_scale"],
               "gpu_hours": round(train_seconds / 3600, 4),
               "selected_step": best["step"], "selected_acc": None if best["step"] is None else best["acc"],
               "selected_gate_ok": (best["key"][0] == 1) if t.select_gate and best["step"] is not None else None,
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
               "shuffle_counter": getattr(trainee, "shuffle_counter", None)
               if cfg.shuffle_writer else None}
    if t.keep:
        summary["keep"] = t.keep
        summary["kept"] = sorted(d.name for d in out.iterdir() if d.is_dir())
    if t.save_at_gpu_hours is not None:
        summary["at_gpu_hours"] = at_hours
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps(summary))
    return summary


class BudgetExhausted(RuntimeError):
    pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=None, help="default $CALLOSUM_SCRATCH/tier1/runs/<run>-s<seed>")
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--stop-step", type=int, default=None,
                    help="stop after this step on the unchanged schedule (keep: last/ = that step)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget-gpu-hours", type=float, default=None)
    ap.add_argument("--save-at-gpu-hours", type=float, default=None, help="override train.save_at_gpu_hours")
    ap.add_argument("--epochs", type=float, default=None, help="override train.epochs (constant-epoch generalists)")
    ap.add_argument("--batch", type=int, default=None, help="override train.batch (probes)")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    try:
        cfg = RunConfig.from_yaml(a.config)
    except (OSError, ValueError, TypeError) as e:
        print(f"loop: config: {e}", file=sys.stderr)
        return 3
    if a.budget_gpu_hours is not None:
        cfg.train.budget_gpu_hours = a.budget_gpu_hours
    if a.save_at_gpu_hours is not None:
        cfg.train.save_at_gpu_hours = a.save_at_gpu_hours
    if a.epochs is not None:
        cfg.train.epochs = a.epochs
    if a.batch is not None:
        cfg.train.batch = a.batch
    scratch = os.environ.get("CALLOSUM_SCRATCH", "./scratch")
    out = Path(a.out or f"{scratch}/tier1/runs/{cfg.run_name(a.seed)}")
    if a.print:
        print(json.dumps({"out": str(out), **cfg.to_dict()}, indent=2))
        return 0
    try:
        s = train(cfg, a.seed, out, a.device, a.resume_from, a.max_steps, config_path=a.config,
                  stop_step=a.stop_step)
    except BudgetExhausted as e:
        print(f"loop: {e}", file=sys.stderr)
        return 6
    except (RuntimeError, ValueError, OSError) as e:
        print(f"loop: train error: {e!r}", file=sys.stderr)
        return 4
    if s["steps_done"] and s["nonfinite"] / s["steps_done"] > NONFINITE_MAX_FRAC:
        return 8
    return 0


if __name__ == "__main__":
    sys.exit(main())
