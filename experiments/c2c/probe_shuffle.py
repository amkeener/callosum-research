"""Logit-level check that the sharer's content reaches the fused cache (control E plumbing).

  cd C2C && C2C_SOURCE_SHUFFLE=none c2c-venv/bin/python experiments/c2c/probe_shuffle.py --config <rosetta eval config.yaml>

Loads the fuser exactly as unified_evaluator does and compares the last-position logits of
prompt P1 under: (a) normal fusion; (b) explicit different source via list inputs
[P1, P2 fitted to P1's length]; (c) the env hook in `prev` mode after a P2 call; (d) the
receiver alone. Prints max |delta| and top-1 token per case. (a) vs (b) and (a) vs (c) must be
non-zero and (b) must equal (c) if the hook is wired correctly. Runs on dl385 only.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.getcwd())
from rosetta.utils.evaluate import load_rosetta_model  # noqa: E402

P1 = ("Accurately answer the following question:\nWhich gas do plants absorb from the air for photosynthesis?\n"
      "Choices:\nA. oxygen\nB. carbon dioxide\nC. nitrogen\nD. helium\nThe correct answer is")
P2 = ("Accurately answer the following question:\nA person wants to save money for a vacation, so the best plan is to\n"
      "Choices:\nA. make more phone calls\nB. quit eating lunch out\nC. buy less with monopoly money\nD. have lunch with friends\n"
      "The correct answer is")


def encode(tok, prompt, device):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    enc = tok(text, return_tensors="pt").to(device)
    return enc.input_ids, enc.attention_mask


def kv_index(length, device):
    instr = torch.tensor([1, 0], dtype=torch.long).repeat(length - 1, 1).unsqueeze(0).to(device)
    resp = torch.tensor([-1, 0], dtype=torch.long).repeat(1, 1).unsqueeze(0).to(device)
    return [instr, resp]


@torch.no_grad()
def fused_logits(model, ids, mask, source_ids=None, source_mask=None):
    model.kv_cache_dict = dict()
    pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
    if source_ids is None:
        out = model.forward(kv_cache_index=kv_index(ids.shape[1], ids.device), input_ids=ids,
                            attention_mask=mask, position_ids=pos, use_cache=True)
    else:
        out = model.forward(kv_index(ids.shape[1], ids.device), [ids, source_ids], [mask, source_mask],
                            position_ids=pos, use_cache=True)
    return out.logits[0, -1].float()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    device = torch.device("cuda:0")
    model, tok = load_rosetta_model(cfg["model"], cfg["eval"], device=device, generation_config=cfg["model"].get("generation_config"))
    model.eval()
    from rosetta.utils import source_shuffle as ss

    ids1, m1 = encode(tok, P1, device)
    ids2, m2 = encode(tok, P2, device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    os.environ[ss.ENV] = "none"
    la = fused_logits(model, ids1, m1)
    src2, srcm2 = ss.fit_length(ids2, m2, ids1.shape[1], pad)
    lb = fused_logits(model, ids1, m1, src2, srcm2)
    os.environ[ss.ENV] = "prev"
    ss.reset()
    fused_logits(model, ids2, m2)          # primes the buffer with P2
    lc = fused_logits(model, ids1, m1)     # sharer should now see P2
    st = ss.stats()
    os.environ[ss.ENV] = "none"
    base = model.model_list[model.base_model_idx]
    ld = base(input_ids=ids1, attention_mask=m1).logits[0, -1].float()

    def top(lg):
        return repr(tok.decode([int(lg.argmax())]))
    print(f"(a) normal fusion          top1={top(la)}")
    print(f"(b) explicit other source  top1={top(lb)}  max|b-a|={float((lb-la).abs().max()):.4f}")
    print(f"(c) env prev hook          top1={top(lc)}  max|c-a|={float((lc-la).abs().max()):.4f}  max|c-b|={float((lc-lb).abs().max()):.4f}  stats={st}")
    print(f"(d) receiver alone         top1={top(ld)}  max|d-a|={float((ld-la).abs().max()):.4f}")
    ok = float((lb - la).abs().max()) > 1e-3 and float((lc - lb).abs().max()) < 1e-2
    print("PROBE", "OK" if ok else "FAIL")
    return 0 if ok else 9


if __name__ == "__main__":
    sys.exit(main())
