"""Specialist A recall split by held-out vs joint-train keys (a_id_test, held-out phrasing)."""
import sys

from callosum.data.adapters import load_rows
from callosum.eval.scoring import score_rows
from callosum.eval.tier1_eval import _PlainModel, predict
from callosum.train.trainees import load_tokenizer

ckpt, device = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cpu"
import torch  # noqa: E402

held = {r["key"] for r in load_rows("data/tier1/keys.jsonl") if r["heldout"]}
rows = load_rows("data/tier1/a_id_test.jsonl")
tok = load_tokenizer("Qwen/Qwen3-0.6B")
m = _PlainModel(ckpt, device, torch.float16 if device == "cuda" else torch.float32)
m.pad = tok.pad_token_id
preds = predict(m, tok, rows, device, batch=64)
for name, sub in (("heldout", [r for r in rows if r["keys"][0] in held]),
                  ("joint-train keys", [r for r in rows if r["keys"][0] not in held])):
    s = score_rows(sub, preds)
    print(f"{name:17s} n={s['n']} acc={s['accuracy']:.4f}")
