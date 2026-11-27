"""Tier rows -> token batches. One plain format for every condition (no chat template):

    prompt = "<question>\\nAnswer:"      target = " <answer><eos>"

Rows flagged `inline` (A's inline recall, plan-03 deviation 8) use the question itself as the
prompt and the bare answer as the target, so the value follows the key with no separator.
The reader (or a fine-tuned model) sees prompt + target with loss on the target only; a writer
sees the prompt alone. Training batches are right-padded, generation batches left-padded.

Tier 2 rows (callosum.data.tier2: they carry `span`, the character span of the A-hop phrase "<P>'s <rel>",
and `literal`, the question with the phrase replaced by the bridge entity) use that span instead of the
key regex: one span per prompt, its last token is the writer's step origin, and with `vocab` (entity token
id -> class, `entity_vocab`) the bridge entity's tokens are right-aligned on the span end exactly as tier 1's
digits are (mode pad), with class = offset slot * n_classes + token class (leading = the last class).

`Encoded.span` marks the prompt tokens that belong to a key (`K\\d{4}`, Qwen3: ` K` `0` `7` `1` `4`);
batches carry it as `reader["write_mask"]`, the positions a `write: interp` bridge may rewrite
(2026-10-25). Rows without a key (B's own items) have an all-False mask, so the bridge is the
identity on them by construction.

Dense channel target (plan deviation 6): with `values` (key -> int), `encode` also tokenises the
literal prompt (keys replaced by their values, the c6o prompt) and aligns it to the key span the way
the activation-patching probe did (`align_pairs`, mode `pad`: value digits right-aligned on the key
digits, the leading key tokens take the position of the token before the value). Batches carry
`aux = {lit_ids, lit_mask, idx (3, P): row, reader position, literal position, cls (P,)}`; `cls` is the
codebook class of each pair (`span_class`: key index in the expression, offset from the span end,
digit or "leading"), the target of `aux.kind: codebook` (class-mean patching recovered 0.71 of 0.95).
"""
from __future__ import annotations

import random
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import torch

IGNORE = -100
KEY = re.compile(r"K\d{4}")


def prompt_text(row: dict) -> str:
    return row["question"] if row.get("inline") else f"{row['question']}\nAnswer:"


def target_text(row: dict) -> str:
    # tier 2 inline rows carry sep " " (the entity follows the phrase after a space); tier 1 rows have none
    return row.get("sep", "") + row["answer"] if row.get("inline") else f" {row['answer']}"


@dataclass
class Encoded:
    id: str
    prompt: list[int]
    target: list[int]  # includes eos
    span: list[bool] = field(default_factory=list)  # per prompt token: inside a key
    lit: list[int] = field(default_factory=list)    # literal prompt tokens (dense target), or []
    pairs: list[tuple[int, int]] = field(default_factory=list)  # (prompt position, literal position)
    cls: list[int] = field(default_factory=list)    # codebook class per pair (span_class)
    slots: list[int] = field(default_factory=list)  # per prompt token: key index * 11 + offset, -1 off-span
    key_ends: list[int] = field(default_factory=list)  # prompt position of each key's last token (writer steps)


def key_spans(text: str, offsets: Sequence[tuple[int, int]]) -> list[bool]:
    """Per token: does it overlap a `K\\d{4}` match in `text` (character offsets from a fast tokenizer)."""
    spans = [(m.start(), m.end()) for m in KEY.finditer(text)]
    return [any(e > s and s < end and e > start for start, end in spans) for s, e in offsets]


def literal_prompt(text: str, values: dict[str, int]) -> tuple[str, list[tuple[int, int]], list[tuple[int, int]]]:
    """-> literal text, char spans of the keys in `text`, char spans of the values in the literal text."""
    out, kspans, vspans, last = [], [], [], 0
    for m in KEY.finditer(text):
        out.append(text[last:m.start()])
        v = str(values[m.group(0)])
        start = sum(len(x) for x in out)
        out.append(v)
        kspans.append((m.start(), m.end()))
        vspans.append((start, start + len(v)))
        last = m.end()
    out.append(text[last:])
    return "".join(out), kspans, vspans


def tok_spans(offsets: Sequence[tuple[int, int]], spans: list[tuple[int, int]]) -> list[list[int]]:
    """Token indices overlapping each char span (tokens with empty offsets, i.e. padding, never match)."""
    return [[i for i, (s, e) in enumerate(offsets) if e > s and s < end and e > start]
            for start, end in spans]


N_CLASSES = 3 * 11 * 11  # key index (< 3) x offset from the span end (< 11) x digit 0-9 or 10 = leading


def span_class(key_index: int, offset_from_end: int, digit: int | None) -> int:
    """Codebook class id of a key-span token: (which key in the expression, offset from the span end,
    its value digit, or 10 for a leading token that takes the space's state)."""
    return (min(key_index, 2) * 11 + min(offset_from_end, 10)) * 11 + (10 if digit is None else digit)


def slot_ids(n_tokens: int, key_toks: list[list[int]]) -> list[int]:
    """Per prompt token: (key index, offset from the span end) code for a `write: codebook` reader, -1 off-span."""
    out = [-1] * n_tokens
    for ki, kt in enumerate(key_toks):
        for j, p in enumerate(kt):
            out[p] = min(ki, 2) * 11 + min(len(kt) - j, 10)
    return out


def pair_classes(key_toks: list[list[int]], val_strs: list[str]) -> list[int]:
    """Class id per pair, in `align_pairs` (mode pad) order."""
    out = []
    for ki, (k, v) in enumerate(zip(key_toks, val_strs)):
        m = min(len(k), len(v))
        out += [span_class(ki, m - j, int(v[len(v) - m + j])) for j in range(m)]
        out += [span_class(ki, len(k) - j, None) for j in range(len(k) - m)]
    return out


def entity_vocab(tok, data_dir) -> list[int]:
    """Sorted token ids of every B-entity name as it follows a space (tier 2 data): the reader's class set
    (class i = vocab[i]; class len(vocab) = leading) and, with eos, the writer's step vocabulary."""
    from pathlib import Path

    from callosum.data.adapters import load_rows
    ids: set[int] = set()
    for e in load_rows(Path(data_dir) / "entities.jsonl"):
        if e["kind"] != "a_person":
            ids.update(tok(" " + e["name"], add_special_tokens=False)["input_ids"])
    return sorted(ids)


def token_pair_classes(key_toks: list[list[int]], val_ids: list[list[int]], vocab: dict[int, int],
                       n_classes: int) -> list[int]:
    """Tier 2 `pair_classes`: class id per pair in `align_pairs` (mode pad) order, with the value's token ids
    (mapped through `vocab`) in place of digits; leading = n_classes - 1."""
    out = []
    for ki, (k, v) in enumerate(zip(key_toks, val_ids)):
        m = min(len(k), len(v))
        out += [(min(ki, 2) * 11 + min(m - j, 10)) * n_classes + vocab[v[len(v) - m + j]] for j in range(m)]
        out += [(min(ki, 2) * 11 + min(len(k) - j, 10)) * n_classes + n_classes - 1 for j in range(len(k) - m)]
    return out


def align_pairs(key_toks: list[list[int]], val_toks: list[list[int]], mode: str = "pad") -> list[tuple[int, int]]:
    """(key position, literal position) pairs per key, as validated by activation patching
    (experiments/tier1/README.md): `tail` puts the value digits on the last key digits; `pad` also gives
    the leading key tokens the literal position just before the value (the space)."""
    out = []
    for k, v in zip(key_toks, val_toks):
        m = min(len(k), len(v))
        out += list(zip(k[-m:], v[-m:]))
        if mode == "pad" and len(k) > m:
            out += [(p, max(v[0] - 1, 0)) for p in k[:-m]]
    return out


def encode(tok, rows: Sequence[dict], max_len: int = 128,
           values: dict[str, int] | None = None, vocab: Sequence[int] | None = None) -> list[Encoded]:
    """`values` (tier 1 key -> value) or `vocab` (tier 2 entity token ids, `entity_vocab`) turns on the literal
    alignment (pairs, classes); without either, spans, slots and key ends only (what generation needs)."""
    if rows and "span" in rows[0]:
        return _encode_spans(tok, rows, max_len, vocab)
    texts = [prompt_text(r) for r in rows]
    fast = getattr(tok, "is_fast", False)
    enc = tok(texts, add_special_tokens=False, return_offsets_mapping=fast)
    prompts = enc["input_ids"]
    offsets = enc["offset_mapping"] if fast else [[(0, 0)] * len(p) for p in prompts]
    targets = tok([target_text(r) for r in rows], add_special_tokens=False)["input_ids"]
    lits: list[tuple] = [("", [], [])] * len(rows)
    lit_ids: list[list[int]] = [[] for _ in rows]
    lit_offs: list[list] = [[] for _ in rows]
    if values is not None and fast:
        lits = [literal_prompt(t, values) for t in texts]
        has = [i for i, (_, ks, _) in enumerate(lits) if ks]
        if has:
            le = tok([lits[i][0] for i in has], add_special_tokens=False, return_offsets_mapping=True)
            for j, i in enumerate(has):
                lit_ids[i], lit_offs[i] = le["input_ids"][j], le["offset_mapping"][j]
    out = []
    for i, (r, text, p, offs, t) in enumerate(zip(rows, texts, prompts, offsets, targets)):
        t = t + [tok.eos_token_id]
        if len(p) + len(t) > max_len:
            raise ValueError(f"{r['id']}: {len(p) + len(t)} tokens > max_len {max_len}")
        pairs: list[tuple[int, int]] = []
        cls: list[int] = []
        kt = tok_spans(offs, [(m.start(), m.end()) for m in KEY.finditer(text)]) if fast else []
        if lit_ids[i]:
            lit_text, ks, vs = lits[i]
            pairs = align_pairs(kt, tok_spans(lit_offs[i], vs))
            cls = pair_classes(kt, [lit_text[a:b] for a, b in vs])
        out.append(Encoded(r["id"], p, t, key_spans(text, offs), lit_ids[i], pairs, cls,
                           slot_ids(len(p), kt), [k[-1] for k in kt if k]))
    return out


def _encode_spans(tok, rows: Sequence[dict], max_len: int, vocab: Sequence[int] | None) -> list[Encoded]:
    """Tier 2: the span is the row's A-hop phrase (`span`, character offsets into the question; the prompt
    starts with the question for every row format, so the offsets hold in the prompt)."""
    texts = [prompt_text(r) for r in rows]
    enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True)
    targets = tok([target_text(r) for r in rows], add_special_tokens=False)["input_ids"]
    cmap = None if vocab is None else {t: i for i, t in enumerate(vocab)}
    n_cls = None if vocab is None else len(vocab) + 1
    lit_rows = [i for i, r in enumerate(rows) if cmap is not None and r.get("literal")]
    lit = tok([rows[i]["literal"] + ("" if rows[i].get("inline") else "\nAnswer:") for i in lit_rows],
              add_special_tokens=False, return_offsets_mapping=True) if lit_rows else None
    lit_of = {i: j for j, i in enumerate(lit_rows)}
    out = []
    for i, (r, p, offs, t) in enumerate(zip(rows, enc["input_ids"], enc["offset_mapping"], targets)):
        t = t + [tok.eos_token_id]
        if len(p) + len(t) > max_len:
            raise ValueError(f"{r['id']}: {len(p) + len(t)} tokens > max_len {max_len}")
        if r.get("span") is None:  # rows without an A-hop (B's own items): the bridge is the identity on them
            out.append(Encoded(r["id"], p, t, [False] * len(p), slots=[-1] * len(p)))
            continue
        (kt,) = tok_spans(offs, [tuple(r["span"])])
        span = [False] * len(p)
        for j in kt:
            span[j] = True
        lit_ids, pairs, cls = [], [], []
        if i in lit_of:
            j = lit_of[i]
            lit_ids, loffs = lit["input_ids"][j], lit["offset_mapping"][j]
            s0 = r["span"][0]
            (vt,) = tok_spans(loffs, [(s0, s0 + len(r["bridge"]))])
            pairs = align_pairs([kt], [vt])
            cls = token_pair_classes([kt], [[lit_ids[x] for x in vt]], cmap, n_cls)
        out.append(Encoded(r["id"], p, t, span, lit_ids, pairs, cls, slot_ids(len(p), [kt]), [kt[-1]]))
    return out


def _pad(seqs: list[list[int]], pad: int, left: bool) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        sl = slice(n - len(s), n) if left else slice(0, len(s))
        ids[i, sl] = torch.tensor(s)
        mask[i, sl] = 1
    return ids, mask


def _span_mask(items: Sequence[Encoded], n: int, left: bool) -> torch.Tensor:
    """(B, n) bool: key-span prompt positions, padded like the ids (targets / pads False)."""
    out = torch.zeros((len(items), n), dtype=torch.bool)
    for i, e in enumerate(items):
        span = e.span if len(e.span) == len(e.prompt) else [False] * len(e.prompt)
        start = n - len(e.prompt) if left else 0
        out[i, start:start + len(e.prompt)] = torch.tensor(span, dtype=torch.bool)
    return out


def _slot_ids(items: Sequence[Encoded], n: int, left: bool) -> torch.Tensor:
    """(B, n) long: per-token (key index, offset) code for the codebook write, -1 elsewhere."""
    out = torch.full((len(items), n), -1, dtype=torch.long)
    for i, e in enumerate(items):
        if len(e.slots) == len(e.prompt):
            start = n - len(e.prompt) if left else 0
            out[i, start:start + len(e.prompt)] = torch.tensor(e.slots, dtype=torch.long)
    return out


def _key_ends(items: Sequence[Encoded], n: int, left: bool) -> torch.Tensor:
    """(B, K) long: prompt position (in the padded batch) of each key's last token, -1 where a row has fewer keys."""
    k = max([len(e.key_ends) for e in items] + [1])
    out = torch.full((len(items), k), -1, dtype=torch.long)
    for i, e in enumerate(items):
        start = n - len(e.prompt) if left else 0
        for j, pos in enumerate(e.key_ends):
            out[i, j] = start + pos
    return out


def step_index(items: Sequence[Encoded], n: int, left: bool, n_writer: int, steps: int) -> torch.Tensor:
    """(B, n) long, phase 1b writer steps: for a reader span token of key ki at offset o from the span end
    (1 = the last key token, whose codebook class is the units digit; 2 = tens; ...), the position in the
    writer's extended sequence (prompt states ++ step states) its aligned read comes from = the state in
    which the writer DECIDES that digit: the key's last token for the leading digit, step t for the next.
        1 <= o <= steps:  n_writer + ki * steps + (steps - o)   (the state after step steps - o + 1)
        o == steps + 1:   the key's last token (its prompt position; A's decision for the first digit)
        o > steps + 1:    -1 = the token's own position (leading tokens, class 10, as without steps)
    With one step: offset 1 reads the state after the step (A's units decision, 0.917 by ridge), offset 2
    the key token's state (the tens decision, 0.898); README "Phase 1b: writer steps, training-free".
    Without steps every span token reads its own position (phase 1)."""
    out = torch.full((len(items), n), -1, dtype=torch.long)
    if steps <= 0:
        return out
    for i, e in enumerate(items):
        if len(e.slots) != len(e.prompt):
            continue
        start = n - len(e.prompt) if left else 0
        w_start = n_writer - len(e.prompt) if left else 0
        for p, code in enumerate(e.slots):
            if code < 0:
                continue
            ki, o = divmod(code, 11)
            if ki >= len(e.key_ends):
                continue
            if 1 <= o <= steps:
                out[i, start + p] = n_writer + ki * steps + (steps - o)
            elif o == steps + 1:
                out[i, start + p] = w_start + e.key_ends[ki]
    return out


def collate_train(items: Sequence[Encoded], pad: int, writer_steps: int = 0) -> dict:
    """reader: prompt+target with labels on the target; writer: prompt only. With `writer_steps` > 0 the
    writer batch also carries `key_ends` and the reader `step_index` (see `step_index`)."""
    full = [e.prompt + e.target for e in items]
    ids, mask = _pad(full, pad, left=False)
    labels = torch.full_like(ids, IGNORE)
    for i, e in enumerate(items):
        labels[i, len(e.prompt):len(e.prompt) + len(e.target)] = torch.tensor(e.target)
    wids, wmask = _pad([e.prompt for e in items], pad, left=False)
    batch = {"reader": {"input_ids": ids, "attention_mask": mask, "labels": labels,
                        "write_mask": _span_mask(items, ids.shape[1], left=False),
                        "slot_ids": _slot_ids(items, ids.shape[1], left=False)},
             "writer": {"input_ids": wids, "attention_mask": wmask},
             "ids": [e.id for e in items]}
    if writer_steps > 0:
        batch["writer"]["key_ends"] = _key_ends(items, wids.shape[1], left=False)
        batch["reader"]["step_index"] = step_index(items, ids.shape[1], False, wids.shape[1], writer_steps)
    if any(e.lit for e in items):
        lids, lmask = _pad([e.lit or [pad] for e in items], pad, left=False)
        idx = [(i, kp, lp) for i, e in enumerate(items) for kp, lp in e.pairs]
        batch["aux"] = {"lit_ids": lids, "lit_mask": lmask,
                        "idx": torch.tensor(idx, dtype=torch.long).T.reshape(3, -1),
                        "cls": torch.tensor([c for e in items for c in e.cls], dtype=torch.long)}
    return batch


def collate_prompt(items: Sequence[Encoded], pad: int, writer_steps: int = 0) -> dict:
    """Left-padded prompts for generation (reader and writer see the same prompt)."""
    ids, mask = _pad([e.prompt for e in items], pad, left=True)
    inp = {"input_ids": ids, "attention_mask": mask}
    n = ids.shape[1]
    reader = {**inp, "write_mask": _span_mask(items, n, left=True), "slot_ids": _slot_ids(items, n, left=True)}
    writer = dict(inp)
    if writer_steps > 0:
        writer["key_ends"] = _key_ends(items, n, left=True)
        reader["step_index"] = step_index(items, n, True, n, writer_steps)
    return {"reader": reader, "writer": writer, "ids": [e.id for e in items]}


def to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, dict):
            out[k] = {kk: vv.to(device) for kk, vv in v.items()}
        else:
            out[k] = v
    return out


class EpochOrder:
    """Seeded permutation per epoch; `skip` drops the first n indices of one pass (resume)."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed = n, seed

    def indices(self, epoch: int, skip: int = 0) -> list[int]:
        perm = list(range(self.n))
        random.Random(f"{self.seed}:{epoch}").shuffle(perm)
        return perm[skip:]


def batches(data: Sequence[Encoded], order: EpochOrder, epoch: int, batch_size: int, pad: int,
            skip_batches: int = 0, writer_steps: int = 0) -> Iterator[dict]:
    idx = order.indices(epoch, skip_batches * batch_size)
    for i in range(0, len(idx) - batch_size + 1, batch_size):  # drop the ragged tail
        yield collate_train([data[j] for j in idx[i:i + batch_size]], pad, writer_steps)


def answer_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Next-token CE on target positions only, in fp32 (only those rows are upcast)."""
    tgt = labels[:, 1:]
    keep = tgt != IGNORE
    return torch.nn.functional.cross_entropy(logits[:, :-1][keep].float(), tgt[keep])
