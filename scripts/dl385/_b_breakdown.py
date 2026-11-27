"""Specialist B accuracy on b_id_test broken down by n_ops, operator and answer magnitude."""
import sys
from collections import defaultdict

import torch

from callosum.data.adapters import load_rows
from callosum.eval.scoring import exact_match
from callosum.eval.tier1_eval import _PlainModel, predict
from callosum.train.trainees import load_tokenizer

ckpt, device = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cpu"
rows = load_rows("data/tier1/b_id_test.jsonl")
tok = load_tokenizer("Qwen/Qwen3-0.6B")
dtype = torch.float16 if device == "cuda" else torch.float32
if ckpt.rstrip("/").split("/")[-1].startswith("checkpoint-"):  # trainer state, not an HF dir
    m = _PlainModel("Qwen/Qwen3-0.6B", device, dtype)
    sd = torch.load(f"{ckpt}/state.pt", map_location="cpu", weights_only=False)["trainable"]
    m.model.load_state_dict({k: v.to(dtype) for k, v in sd.items()})
    print(f"loaded {ckpt}/state.pt")
else:
    m = _PlainModel(ckpt, device, dtype)
m.pad = tok.pad_token_id
preds = predict(m, tok, rows, device, batch=64)
g = defaultdict(lambda: [0, 0])
for r in rows:
    ok = exact_match(preds[r["id"]], r["answer"])
    mag = len(str(abs(int(r["answer"]))))
    for key in (f"n_ops={r['n_ops']}", f"digits={mag}", *(f"has {o}" for o in r["ops"]),
                "only +-" if set(r["ops"]) <= {"+", "-"} else "uses * // %"):
        g[key][0] += ok
        g[key][1] += 1
for k in sorted(g):
    print(f"{k:14s} n={g[k][1]:5d} acc={g[k][0] / g[k][1]:.3f}")
