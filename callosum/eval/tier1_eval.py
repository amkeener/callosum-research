"""Batched greedy evaluation of any tier 1 condition on every split.

    python -m callosum.eval.tier1_eval --run DIR [--eval-shuffle]     # a trained run (final/)
    python -m callosum.eval.tier1_eval --model PATH --condition specialist-b
    common: [--files a_id_test ...] [--limit N] [--device cuda|cpu] [--batch 128]
            [--results $CALLOSUM_SCRATCH/tier1/results.jsonl] [--print]

Prompts are the training format (`callosum.train.data`), left-padded; `max_new_tokens` 12 covers
every tier 1 answer (|answer| <= 1e6) plus eos. One results row per split:
{condition, k, seed, split, n, accuracy, no_answer, config_path, checkpoint, gpu_hours_train,
trainable_params, pct_of_2N, eval_shuffle, git_head, data_sha256, timestamp}.
Exit: 0 ok, 2 usage, 3 run or data missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.data.tier1 import FILE_ORDER
from callosum.data.tier2 import FILE_ORDER as TIER2_FILE_ORDER
from callosum.eval.scoring import cot_bridge, cot_final, exact_match, score_rows
from callosum.train.data import collate_prompt, encode, to_device

TEST_FILES = [f for f in FILE_ORDER if not f.endswith("_train")]
TIER2_TEST_FILES = [f for f in TIER2_FILE_ORDER if not f.endswith(("_train", "_train_seen"))]
TIER3_TEST_FILES = ["vqa_test", "cogent_b_test", "presup_test", "hub_conflict_test", "irrelevant_test", "joint_test",
                    "clutter_test"]
TIER4_DOMAIN_TEST_GLOBS = ("d*_id_test", "d*_inline_test", "d*_unknown_test")
QWEN3_06B_PARAMS =596_049_920
MAX_NEW_TOKENS = 12
COT_NEW_TOKENS = 40  # C1-CoT: "<r1>: <bridge>. <r2>: <answer>"


def predict(trainee, tok, rows: list[dict], device, batch: int = 128, max_len: int = 128,
            eval_shuffle: bool = False, max_new_tokens: int = MAX_NEW_TOKENS) -> dict[str, str]:
    """id -> generated text for each row (greedy)."""
    enc = encode(tok, rows, max_len)
    out: dict[str, str] = {}
    steps = int(getattr(trainee, "writer_steps", 0) or 0)  # phase 1b step bridges need key_ends / step_index
    for i in range(0, len(enc), batch):
        b = to_device(collate_prompt(enc[i:i + batch], tok.pad_token_id, steps), device)
        if eval_shuffle and len(b["ids"]) < 2:
            continue
        with torch.no_grad():
            gen = trainee.generate(b, max_new_tokens, eval_shuffle=eval_shuffle)
        n_in = b["reader"]["input_ids"].shape[1]
        texts = tok.batch_decode(gen[:, n_in:], skip_special_tokens=True)
        out.update(zip(b["ids"], texts))
    return out


class _PlainModel:
    """A frozen model evaluated on its own (specialists, C1 final, base models)."""

    def __init__(self, path: str, device, dtype):
        from transformers import AutoModelForCausalLM
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
        self.pad = None

    def generate(self, batch, max_new_tokens, eval_shuffle=False):
        r = batch["reader"]
        return self.model.generate(input_ids=r["input_ids"], attention_mask=r["attention_mask"],
                                   max_new_tokens=max_new_tokens, do_sample=False,
                                   pad_token_id=self.pad)

    def train_mode(self, on):
        pass


def load_run(run_dir: Path, device, sub: str = "final"):
    """Rebuild a trained run's predictor from run_config.json and final/ (or `sub`: last/ or gpuh-<x>/ of a
    `train.keep: best+final` run)."""
    from callosum.train.config import RunConfig
    from callosum.train.trainees import build_trainee

    cfg = RunConfig.from_dict(json.loads((run_dir / "run_config.json").read_text()))
    summary = json.loads((run_dir / "summary.json").read_text())
    final = run_dir / sub
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    if cfg.target == "full":
        return cfg, summary, _PlainModel(str(final), device, dtype)
    if cfg.target == "lora":
        cfg.lora.rank = summary["lora_rank"]
    tr = build_trainee(cfg, device, summary["seed"])
    if cfg.target == "bridge":
        tr.load_trainable_state(torch.load(final / "bus.pt", map_location=device))
        if (run_dir / "codebook.pt").is_file() and hasattr(tr, "set_codebook"):
            tr.set_codebook(torch.load(run_dir / "codebook.pt", map_location=device))
    elif cfg.target == "router":
        tr.load_trainable_state(torch.load(final / "router.pt", map_location=device))
    elif cfg.target == "vision":  # tier 3 (callosum.train.vision)
        tr.load_trainable_state(torch.load(final / "vision.pt", map_location=device))
    else:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(tr.model, load_file(str(final / "adapter_model.safetensors")))
    tr.train_mode(False)
    return cfg, summary, tr


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def write_preds(preds_dir: str | Path, meta: dict, split: str, rows: list[dict],
                preds: dict[str, str]) -> Path:
    """Per-item outcome for the key-clustered bootstrap: {id, keys, correct, pred}. Tier 2 rows cluster on the
    A-hop subject (the person; B-only rows on their B subject)."""
    from callosum.eval.scoring import exact_match
    tag = meta["condition"] + (f"-k{meta['k']}" if meta.get("k") is not None else "") + \
        (f"-s{meta['seed']}" if meta.get("seed") is not None else "")
    path = Path(preds_dir) / f"{tag}-{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"id": r["id"], "keys": r["keys"] if "keys" in r else [r.get("subject")],
                                        "correct": int(exact_match(preds.get(r["id"]), r["answer"])),
                                        "pred": preds.get(r["id"])}) + "\n" for r in rows))
    return path


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--model")
    ap.add_argument("--condition", default=None, help="label for --model rows")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--files", nargs="*", default=None, help="default: every test split of the data dir")
    ap.add_argument("--data", default=None, help="default: the run's data_dir (--run) or data/tier1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=None, help="default: the run's train.eval_batch, else 128")
    ap.add_argument("--eval-shuffle", action="store_true")
    ap.add_argument("--force-gate", type=float, default=None,
                    help="hold every reader's gate at this value on the span (H3 readout: unsuppressed writes); "
                         "condition gets '-forced'")
    ap.add_argument("--force-hide", type=float, default=None,
                    help="hold the hide gate at this value (bus.hide runs; 0 = no hiding); condition gets '-hide<v>'")
    ap.add_argument("--hide-span", action="store_true",
                    help="with --force-hide: hide every span token (the phrase-removed landmark); condition '-hidespan'")
    ap.add_argument("--head-temp", type=float, default=None, help="a_unembed head temperature; condition '-t<v>'")
    ap.add_argument("--checkpoint", type=int, default=None,
                    help="--run: evaluate checkpoint-<step>/ instead of final/ (val selection after the fact); "
                         "condition gets '-ck<step>'")
    ap.add_argument("--subdir", default="final",
                    help="--run: the saved state to evaluate (last, gpuh-<x> of a keep: best+final run); "
                         "condition gets '-<subdir>' unless final")
    ap.add_argument("--no-step-cache", action="store_true",
                    help="writer steps re-run each prefix (the pre-2026-10-28 path) instead of reusing the prompt cache")
    # scratch, not the repo: scripts/remote/sync.sh rsyncs yoga -> dl385 with --delete, which would
    # remove a results file written into the dl385 checkout; experiments/tier1/collect.py pulls it
    ap.add_argument("--results", default=os.path.join(_scratch(), "tier1", "results.jsonl"))
    ap.add_argument("--preds-dir", default=os.path.join(_scratch(), "tier1", "preds"))
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    data_default = "data/tier1"
    if a.run and a.data is None and (Path(a.run) / "run_config.json").is_file():  # v4 runs evaluate on v4
        data_default = json.loads((Path(a.run) / "run_config.json").read_text()).get("data_dir", data_default)
    data = Path(a.data or data_default)
    if a.files is None:  # tier 2 data dirs carry facts.jsonl (callosum.data.tier2)
        a.files = TIER2_TEST_FILES if (data / "facts.jsonl").is_file() else TEST_FILES
        if (data / "vqa_test.jsonl").is_file():  # tier 3 (callosum.data.tier3): every image test split; blind_test
            a.files = TIER3_TEST_FILES             # (no image) is named explicitly for C2 / C7
        if a.files is TIER2_TEST_FILES:  # data generated before a split was added (H3 dis_*, 2026-10-29): skip it
            a.files = [f for f in a.files if (data / f"{f}.jsonl").is_file()]
        if (data / "d0_id_test.jsonl").is_file():  # tier 4 (callosum.data.tier4): the run's own eval files, or the
            a.files = (json.loads((Path(a.run) / "run_config.json").read_text())["eval_files"]  # domain tests
                       if a.run and (Path(a.run) / "run_config.json").is_file()
                       else list(TIER4_DOMAIN_TEST_GLOBS))
    from callosum.train.config import expand_files  # glob patterns (d*_id_test); a plain list is unchanged
    try:
        a.files = expand_files(data, a.files)
    except ValueError as e:
        print(f"tier1_eval: {e}", file=sys.stderr)
        return 3
    missing = [f for f in a.files if not (data / f"{f}.jsonl").is_file()]
    if a.run and not (Path(a.run) / a.subdir).is_dir():
        missing.append(f"{a.run}/{a.subdir}")
    if a.run and a.checkpoint is not None and not (Path(a.run) / f"checkpoint-{a.checkpoint}" / "state.pt").is_file():
        missing.append(f"{a.run}/checkpoint-{a.checkpoint}")
    if a.print:
        print(f"tier1_eval: {a.run or a.model} files={a.files} limit={a.limit} "
              f"shuffle={a.eval_shuffle} -> {a.results}" + (f" MISSING {missing}" if missing else ""))
        return 0
    if missing:
        print(f"tier1_eval: missing {missing}", file=sys.stderr)
        return 3
    from callosum.train.trainees import load_tokenizer
    if a.run:
        cfg, summary, pred = load_run(Path(a.run), a.device, a.subdir)
        ck = Path(a.run) / f"checkpoint-{a.checkpoint}"
        if a.checkpoint is not None:
            pred.load_trainable_state(torch.load(ck / "state.pt", map_location=a.device,
                                                 weights_only=False)["trainable"])
        if a.no_step_cache and cfg.target == "bridge":
            pred.cm.step_kv_cache = False
        if cfg.target == "vision":  # tier 3: the write gate (--force-gate) and hide gate on the image slots
            pred.set_force(write=a.force_gate, hide=a.force_hide)
        elif a.force_gate is not None:
            pred.cm.bus.set_force_gate(a.force_gate)
        if a.force_hide is not None and cfg.target != "vision":
            pred.cm.bus.set_hide(a.force_hide, a.hide_span)
        if a.head_temp is not None:
            pred.cm.bus.set_head_temp(a.head_temp)
        a.batch = a.batch or cfg.train.eval_batch
        tok = load_tokenizer(cfg.tokenizer or cfg.models.get(cfg.reader) or
                             next(iter(cfg.models.values())))
        meta = {"condition": cfg.condition + ("-evalshuf" if a.eval_shuffle else "") +
                             ("-forced" if a.force_gate is not None else "") +
                             ("" if a.force_hide is None else f"-hide{a.force_hide:g}" + ("span" if a.hide_span else "")) +
                             ("" if a.head_temp is None else f"-t{a.head_temp:g}") +
                             ("" if a.checkpoint is None else f"-ck{a.checkpoint}") +
                             ("" if a.subdir == "final" else f"-{a.subdir}"),
                "k": cfg.bus.k if cfg.target == "bridge" else None, "seed": summary["seed"],
                "config_path": summary.get("config_path"), "checkpoint": str(ck if a.checkpoint is not None else Path(a.run) / a.subdir),
                "gpu_hours_train": summary["gpu_hours"],
                "trainable_params": summary.get("trainable_params_reader_path",
                                                summary["trainable_params"]),
                "trainable_params_total": summary["trainable_params"]}
    else:
        dtype = torch.float16 if torch.device(a.device).type == "cuda" else torch.float32
        pred = _PlainModel(a.model, a.device, dtype)
        tok = load_tokenizer(a.tokenizer or a.model)
        meta = {"condition": a.condition or "model", "k": None, "seed": None,
                "config_path": None, "checkpoint": a.model, "gpu_hours_train": None,
                "trainable_params": None, "trainable_params_total": None}
    a.batch = a.batch or 128
    pred.pad = tok.pad_token_id
    if meta["trainable_params"]:
        meta["pct_of_2N"] = round(100 * meta["trainable_params"] / (2 * QWEN3_06B_PARAMS), 3)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = Path(a.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    head = _git_head()
    for f in a.files:
        path = data / f"{f}.jsonl"
        rows = load_rows(path)[:a.limit] if a.limit else load_rows(path)
        cot = bool(a.run) and cfg.cot
        preds = predict(pred, tok, rows, a.device, a.batch, eval_shuffle=a.eval_shuffle,
                        max_new_tokens=COT_NEW_TOKENS if cot else MAX_NEW_TOKENS)
        rows = [r for r in rows if r["id"] in preds] if a.eval_shuffle else rows
        extra = {}
        if cot:  # score the final answer; report how often the intermediate was right
            two = [r for r in rows if r.get("bridge")]
            extra["bridge_accuracy"] = (round(sum(exact_match(cot_bridge(preds.get(r["id"])), r["bridge"])
                                                  for r in two) / len(two), 4) if two else None)
            preds = {k: cot_final(v) for k, v in preds.items()}
        s = score_rows(rows, preds)
        write_preds(a.preds_dir, meta, f, rows, preds)
        row = {**meta, "split": f, "n": s["n"], "accuracy": round(s["accuracy"], 4),
               "no_answer": s["no_answer"], **extra, "eval_shuffle": a.eval_shuffle, "limit": a.limit,
               "step_cache": not a.no_step_cache,
               "git_head": head, "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "timestamp": stamp}
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{f:20s} n={s['n']:5d} acc={s['accuracy']:.4f} no_answer={s['no_answer']}" +
              (f" bridge_acc={extra['bridge_accuracy']}" if extra.get("bridge_accuracy") is not None else ""),
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
