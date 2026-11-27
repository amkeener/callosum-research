"""Debug: decode a real specialist-A training batch: inputs, loss positions, truncation."""

from callosum.data.adapters import load_rows
from callosum.train.data import EpochOrder, IGNORE, batches, encode
from callosum.train.trainees import load_tokenizer

tok = load_tokenizer("Qwen/Qwen3-0.6B")
rows = load_rows("data/tier1/a_train.jsonl")
data = encode(tok, rows, 128)
print("max prompt+target tokens:", max(len(e.prompt) + len(e.target) for e in data))
b = next(batches(data, EpochOrder(len(data), 0), 0, 4, tok.pad_token_id))
ids, lab, mask = b["reader"]["input_ids"], b["reader"]["labels"], b["reader"]["attention_mask"]
by_id = {r["id"]: r for r in rows}
for i in range(4):
    r = by_id[b["ids"][i]]
    toks = [tok.decode([t]) for t in ids[i][mask[i].bool()]]
    sup = [tok.decode([int(t)]) for t in lab[i] if t != IGNORE]
    print(repr(r["question"]), "->", r["answer"])
    print("   input :", toks)
    print("   loss on:", sup, f"({len(sup)} of {int(mask[i].sum())} tokens)")
    w = b["writer"]["input_ids"][i][b["writer"]["attention_mask"][i].bool()]
    print("   writer:", repr(tok.decode(w)))
print("pad id", tok.pad_token_id, "eos id", tok.eos_token_id, "pad==eos", tok.pad_token_id == tok.eos_token_id)
