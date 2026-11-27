"""Merge a peft LoRA adapter saved by C2C's baseline trainer into a plain HF checkpoint.

  c2c-venv/bin/python experiments/c2c/merge_lora.py <ckpt>/final [--base Qwen/Qwen3-0.6B] [--out DIR]

Writes <ckpt>/final/merged-Qwen3-0.6B (the name keeps "Qwen" so unified_evaluator takes its
Qwen path) with config, fp16 weights and the tokenizer, loadable by `load_hf_model`. Runs on
dl385 (loads a real checkpoint). Exit: 0 ok, 1 error, 7 adapter missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter_dir")
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", default=None, help="default: <adapter_dir>/merged-<base basename>")
    a = ap.parse_args(argv)

    adapter = Path(a.adapter_dir)
    if not (adapter / "adapter_config.json").exists():
        print(f"merge_lora: no adapter_config.json in {adapter}", file=sys.stderr)
        return 7
    out = Path(a.out) if a.out else adapter / f"merged-{a.base.split('/')[-1]}"
    if (out / "config.json").exists():
        print(f"merge_lora: already merged at {out}")
        return 0

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, str(adapter))
    n_adapter = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    merged = model.merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    tok_src = adapter if (adapter / "tokenizer_config.json").exists() else a.base
    AutoTokenizer.from_pretrained(str(tok_src)).save_pretrained(out)
    (out / "merge_meta.json").write_text(json.dumps({
        "base": a.base, "adapter_dir": str(adapter), "adapter_params": n_adapter,
        "adapter_config": json.loads((adapter / "adapter_config.json").read_text()),
    }, indent=2))
    print(f"merge_lora: merged {n_adapter/1e6:.1f}M adapter params into {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
