"""Write a C2C unified_evaluator YAML for one (mode, dataset) job.

Starts from the repo's recipe/eval_recipe/unified_eval.yaml (as shipped, so the
generation config, use_template, answer_method and token budget match Table 4) and
overrides only what the job needs. CPU-safe; Python 3.10.

Modes map to Table 4 columns:
  receiver  -> plain HF model Qwen/Qwen3-0.6B
  sharer    -> plain HF model Qwen/Qwen2.5-0.5B-Instruct
  two_stage -> text-to-text baseline: sharer writes background, receiver answers (C6)
  rosetta   -> C2C fuser checkpoint (receiver + sharer + projectors)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

RECEIVER = "Qwen/Qwen3-0.6B"
SHARER = "Qwen/Qwen2.5-0.5B-Instruct"
MODES = ("receiver", "sharer", "two_stage", "rosetta")
DATASETS = ("mmlu-redux", "openbookqa", "ai2-arc", "ceval", "triviaqa-cb", "nq-open")
# Closed-book free-form QA (note appendix A2): run by closedbook.py, greedy, 32 new tokens (pre-registered).
CLOSEDBOOK = ("triviaqa-cb", "nq-open")
CLOSEDBOOK_MAX_NEW_TOKENS = 32



def lane_gpu_id(env: dict | None = None, query=None) -> int:
    """The physical index of the card this job may use. The evaluator drops CUDA_VISIBLE_DEVICES ("to use all
    GPUs") and addresses cards by index, so under the host GPU queue (GPUQ_LANE_UUID = the lane's card) index 0
    would be another job's card. Outside the queue: 0, as before."""
    env = os.environ if env is None else env
    uuid = env.get("GPUQ_LANE_UUID")
    if not uuid:
        return 0
    if query is None:
        def query() -> str:
            return subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                                  capture_output=True, text=True, check=True).stdout
    for line in query().splitlines():
        idx, _, u = line.partition(",")
        if u.strip() == uuid:
            return int(idx)
    raise RuntimeError(f"GPUQ_LANE_UUID {uuid} is not a card on this host")


def build_config(
    base: Dict[str, Any],
    mode: str,
    dataset: str,
    output_dir: str,
    checkpoint: Optional[str] = None,
    answer_method: Optional[str] = None,
    include_response: bool = False,
    limit: Optional[int] = None,
    receiver: str = RECEIVER,
    sharer: str = SHARER,
) -> Dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    cfg = copy.deepcopy(base)
    model: Dict[str, Any] = {"generation_config": copy.deepcopy(cfg["model"].get("generation_config", {}))}
    if dataset in CLOSEDBOOK:
        if mode == "two_stage":
            raise ValueError("closed-book datasets cover receiver / sharer / rosetta only")
        model["generation_config"].update({"do_sample": False, "max_new_tokens": CLOSEDBOOK_MAX_NEW_TOKENS})
    if mode == "receiver":
        model["model_name"] = receiver
    elif mode == "sharer":
        model["model_name"] = sharer
    elif mode == "two_stage":
        model["model_name"] = "two_stage"
        model["answer_model_path"] = receiver
        model["context_model_path"] = sharer
        # background_prompt deliberately omitted: the evaluator's built-in default is used.
    else:
        if not checkpoint:
            raise ValueError("rosetta mode needs --checkpoint (dir holding projector_*.pt)")
        rc = copy.deepcopy(cfg["model"].get("rosetta_config", {}))
        rc.update({"base_model": receiver, "teacher_model": sharer, "checkpoints_dir": checkpoint})
        rc.setdefault("is_do_alignment", False)
        rc["include_response"] = bool(include_response)
        model["model_name"] = "Rosetta"
        model["rosetta_config"] = rc
    cfg["model"] = model
    cfg["output"] = {"output_dir": output_dir}
    ev = cfg["eval"]
    ev["dataset"] = dataset
    ev["gpu_ids"] = [lane_gpu_id()]
    if dataset in CLOSEDBOOK:
        ev["answer_method"] = "generate"
        ev["use_cot"] = False
    if answer_method:
        if dataset in CLOSEDBOOK and answer_method != "generate":
            raise ValueError("closed-book datasets are generate-only")
        if answer_method not in ("generate", "logits"):
            raise ValueError("answer_method must be generate|logits")
        ev["answer_method"] = answer_method
    if limit is not None and limit > 0:
        ev["limit"] = int(limit)
    else:
        ev.pop("limit", None)
    return cfg


def job_meta(cfg: Dict[str, Any], mode: str, dataset: str, approach: str, tag: str, seed: Optional[int],
             source_shuffle: str = "none") -> Dict[str, Any]:
    rc = cfg["model"].get("rosetta_config", {})
    model = cfg["model"]
    if mode == "receiver":
        receiver, sharer = model["model_name"], None
    elif mode == "sharer":
        receiver, sharer = None, model["model_name"]
    elif mode == "two_stage":
        receiver, sharer = model["answer_model_path"], model["context_model_path"]
    else:
        receiver, sharer = rc.get("base_model"), rc.get("teacher_model")
    return {
        "receiver": receiver,
        "sharer": sharer,
        "source_shuffle": source_shuffle,
        "approach": approach,
        "mode": mode,
        "dataset": dataset,
        "tag": tag,
        "seed": seed,
        "answer_method": cfg["eval"]["answer_method"],
        "include_response": bool(rc.get("include_response", False)),
        "limit": cfg["eval"].get("limit"),
        "checkpoint": rc.get("checkpoints_dir"),
        "max_new_tokens": cfg["model"].get("generation_config", {}).get("max_new_tokens"),
        "use_template": cfg["eval"].get("use_template"),
    }


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="path to C2C recipe/eval_recipe/unified_eval.yaml")
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--output-dir", required=True, help="evaluator output dir (summary JSON lands here)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--answer-method", default=None, choices=(None, "generate", "logits"))
    ap.add_argument("--include-response", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--approach", default="A")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--receiver", default=RECEIVER, help="receiver model name or merged-LoRA dir (control L)")
    ap.add_argument("--sharer", default=SHARER, help="sharer / context model (Qwen/Qwen3-0.6B for controls S and T)")
    ap.add_argument("--source-shuffle", default="none", choices=("none", "prev"),
                    help="recorded in meta; eval_released.sh exports C2C_SOURCE_SHUFFLE (control E)")
    ap.add_argument("--out", required=True, help="YAML to write")
    ap.add_argument("--meta", default=None, help="optional meta.json to write next to the results")
    a = ap.parse_args(argv)

    base = yaml.safe_load(Path(a.base).read_text())
    cfg = build_config(base, a.mode, a.dataset, a.output_dir, a.checkpoint, a.answer_method,
                       a.include_response, a.limit, receiver=a.receiver, sharer=a.sharer)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    if a.meta:
        m = job_meta(cfg, a.mode, a.dataset, a.approach, a.tag, a.seed, a.source_shuffle)
        m["config_path"] = str(out)
        Path(a.meta).parent.mkdir(parents=True, exist_ok=True)
        Path(a.meta).write_text(json.dumps(m, indent=2))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
