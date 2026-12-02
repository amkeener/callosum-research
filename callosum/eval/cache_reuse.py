"""Cache reuse between same-base specialists (plan-adw-channel-options E3; speed only, eval only: nothing trains).

A shared context of exactly L tokens (a WikiText-103 passage, the same one for writer and reader and for every arm
of a row) is put in front of each question. The reader then prefills only its question on top of a context cache
taken from somewhere, and answers greedily. Arms (whose K/V the reader attends to over the context):

  own                  its own encoding (the baseline; equal to plain full-prompt decoding, tests)
  writer-all           the writer's, every layer
  writer-lower         the writer's K/V for layers < n_layers // 2; above, the reader's own layers run over the
                       writer's residual stream at the split (so the reader skips the lower half of the context
                       prefill: the deployable reading of "its own above")
  base-all             one encoding by the un-fine-tuned base, every layer
  base-lower           the base's K/V below the split, the reader's own layers above it on the base's residual
  shuffled             the reader's own encoding of another row's passage (a seeded derangement inside one
                       reader batch: the passage-noise floor; all passages have L tokens, so caches are
                       interchangeable position for position; rows alone in their reader group are pooled and
                       deranged among themselves, each reading its own reader's encoding of the donor's passage)
  writer-lower-splice  descriptive: the writer's K/V below the split, the reader's own full-pass K/V above (needs the
  base-lower-splice    reader's own context pass, so it saves nothing; it separates "foreign lower K/V" from
                       "foreign residual")

RoPE: context positions are 0..L-1; the question segment (left-padded inside the segment, the pads masked) takes
positions L, L+1, ... from its first real token, exactly as in one unpadded full-prompt pass.

Writer for a joint (2-hop) row: owners[0] writes the bridge name (tier 4's C6 writer: greedy over the entity-name
tokens + eos, 4 steps) after the context, on its own context cache, once per row; every arm's reader reads the same
C6 text form `form_text(row, 1, name)`. Writer for a one-hop row (owners = [k]): the "writer" only encodes the
context; it is domain (k + 1) mod N, a same-base fine-tune that does not own the fact (`roles`).

Timing (`time_prefill`): the reader's prefill cost per arm, synchronised on cuda (perf_counter on cpu):
full = one forward of context + question from nothing (what the reader pays without reuse); *-all = the question
on top of the reused cache; *-lower = the reader's upper layers over the source's residual + the question. Only the
first-token logits are computed (`logits_to_keep=1`).

Turing: fp16 on cuda, fp32 on cpu; never bf16 (the caller loads the models).
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from callosum.eval.chain import ANSWER_SUFFIX, form_text, name_text, writer_text
from callosum.eval.scoring import exact_match

ARMS = ("own", "writer-all", "writer-lower", "base-all", "base-lower", "shuffled")
SPLICE_ARMS = ("writer-lower-splice", "base-lower-splice")
ALL_ARMS = ARMS + SPLICE_ARMS
LENGTHS = (200, 800, 2000)
SEP = "\n\n"                       # between the passage and the question segment (part of the question segment)
WIKITEXT = ("Salesforce/wikitext", "wikitext-103-raw-v1", "test")
KV = list  # list of (keys, values) per layer, each (B, kv_heads, L, head_dim)


# ---------------------------------------------------------------- passages


def paragraphs_from_lines(lines: Sequence[str]) -> list[str]:
    """WikiText raw lines -> paragraphs: stripped, empty lines and section headings (" = Title = ") dropped."""
    out = []
    for line in lines:
        s = line.strip()
        if not s or (s.startswith("=") and s.endswith("=")):
            continue
        out.append(s)
    return out


def load_wikitext_paragraphs(local: str | Path | None = None) -> list[str]:
    """WikiText-103 (raw, test split) paragraphs from the HF datasets cache, or from `local` (a JSON list of
    paragraphs, or a text file with one raw line per line)."""
    if local is not None:
        p = Path(local)
        if p.suffix == ".json":
            return list(json.loads(p.read_text()))
        return paragraphs_from_lines(p.read_text().splitlines())
    from datasets import load_dataset
    name, config, split = WIKITEXT
    try:
        ds = load_dataset(name, config, split=split)
    except Exception:  # noqa: BLE001  older hub layout
        ds = load_dataset("wikitext", config, split=split)
    return paragraphs_from_lines(ds["text"])


def passage_index(row_id: str, seed: int, n: int) -> int:
    """The row's start paragraph: a seeded hash of its id (independent of arm, L and model)."""
    h = hashlib.sha256(f"cache-reuse:{seed}:{row_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") % n


def _ids(tok, text: str) -> list[int]:
    return list(tok(text, add_special_tokens=False)["input_ids"]) if text else []


class PassageSource:
    """Token passages of exactly L tokens: from the start paragraph, consecutive paragraphs (wrapping round the
    split) are joined with a newline until the text has at least L tokens under the reader's tokenizer, then the
    token ids are cut to L."""

    def __init__(self, tok, paragraphs: Sequence[str]):
        if not paragraphs:
            raise ValueError("no paragraphs")
        self.tok, self.paras = tok, list(paragraphs)
        self._memo: dict[tuple[int, int], list[int]] = {}

    def start(self, row_id: str, seed: int) -> int:
        return passage_index(row_id, seed, len(self.paras))

    def by_start(self, start: int, length: int) -> list[int]:
        key = (start, length)
        if key not in self._memo:
            j, text = start, self.paras[start]
            ids = _ids(self.tok, text)
            while len(ids) < length:
                j = (j + 1) % len(self.paras)
                if j == start:
                    raise ValueError(f"the paragraphs hold fewer than {length} tokens")
                text = text + "\n" + self.paras[j]
                ids = _ids(self.tok, text)
            self._memo[key] = ids[:length]
        return self._memo[key]

    def ids(self, row_id: str, seed: int, length: int) -> list[int]:
        return self.by_start(self.start(row_id, seed), length)


def ctx_sha(ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- model plumbing (HF Qwen3-style decoders)


def decoder(model):
    """The decoder stack (embed_tokens, layers, norm, rotary_emb) of a *ForCausalLM."""
    return model.model if hasattr(model, "model") else model.get_decoder()


def n_layers(model) -> int:
    return len(decoder(model).layers)


def split_layer(model) -> int:
    """The lower / upper boundary: layers [0, split) are "lower"."""
    return n_layers(model) // 2


@contextmanager
def _layer_range(model, lo: int, hi: int, keep_norm: bool):
    """Run only layers [lo, hi) of the decoder (their attention keeps its original layer_idx, so the cache slots
    are the true layer indices); without the final norm when keep_norm is False (the raw residual comes out)."""
    dec = decoder(model)
    layers, norm = dec.layers, dec.norm
    try:
        dec.layers = torch.nn.ModuleList(list(layers)[lo:hi])
        if not keep_norm:
            dec.norm = torch.nn.Identity()
        yield dec
    finally:
        dec.layers, dec.norm = layers, norm


def cache_tensors(cache) -> KV:
    """(keys, values) per layer of an HF cache (kv_handoff._cache_tensors; uninitialised layers give None)."""
    out = []
    for layer in cache.layers:
        k = getattr(layer, "keys", None)
        v = getattr(layer, "values", None)
        if k is None and hasattr(layer, "key_cache"):
            k, v = layer.key_cache, layer.value_cache
        out.append((k, v))
    return out


def build_cache(kv: KV):
    """A fresh DynamicCache holding kv (the tensors are not modified: a later update concatenates)."""
    from transformers import DynamicCache
    cache = DynamicCache()
    for i, (k, v) in enumerate(kv):
        cache.update(k, v, i)
    return cache


@dataclass
class ContextKV:
    kv: KV                          # every layer's K/V over the context
    resid: torch.Tensor | None      # the residual stream entering layer `split` (B, L, d)
    split: int


@torch.no_grad()
def encode_context(model, ctx: torch.Tensor, split: int | None = None) -> ContextKV:
    """One full pass of the decoder over the context ids (B, L), no LM head; the residual entering layer `split`
    is captured by a hook on layer split - 1."""
    from transformers import DynamicCache
    dec = decoder(model)
    split = split_layer(model) if split is None else split
    grab: dict = {}

    def hook(_m, _inp, out):
        grab["h"] = out[0] if isinstance(out, tuple) else out

    handle = dec.layers[split - 1].register_forward_hook(hook) if split > 0 else None
    pos = torch.arange(ctx.shape[1], device=ctx.device)[None].expand(ctx.shape[0], -1)
    cache = DynamicCache()
    try:
        dec(input_ids=ctx, attention_mask=torch.ones_like(ctx), position_ids=pos, past_key_values=cache,
            use_cache=True)
    finally:
        if handle is not None:
            handle.remove()
    return ContextKV(cache_tensors(cache), grab.get("h"), split)


@torch.no_grad()
def upper_from(model, resid: torch.Tensor, split: int) -> KV:
    """The model's own layers [split, n) over a residual stream (B, L, d) at context positions 0..L-1 -> their
    K/V (n - split entries)."""
    from transformers import DynamicCache
    B, L = resid.shape[:2]
    pos = torch.arange(L, device=resid.device)[None].expand(B, -1)
    mask = torch.ones(B, L, dtype=torch.long, device=resid.device)
    cache = DynamicCache()
    with _layer_range(model, split, n_layers(model), keep_norm=False) as dec:
        dec(inputs_embeds=resid, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True)
    return cache_tensors(cache)[split:]


def compose(lower: KV, upper: KV, split: int) -> KV:
    """Layers [0, split) from `lower`, [split, n) from `upper` (upper given for the upper layers only, or whole)."""
    up = upper if len(upper) == len(lower) - split else upper[split:]
    if len(up) != len(lower) - split:
        raise ValueError(f"upper has {len(upper)} layers; need {len(lower) - split} (or {len(lower)})")
    return list(lower[:split]) + list(up)


def permute_rows(kv: KV, perm: Sequence[int]) -> KV:
    idx = torch.tensor(list(perm), device=kv[0][0].device)
    return [(k.index_select(0, idx), v.index_select(0, idx)) for k, v in kv]


def derangement(n: int, rng: random.Random) -> list[int] | None:
    """A permutation of range(n) with no fixed point (None for n < 2)."""
    if n < 2:
        return None
    perm = list(range(n))
    while any(a == b for a, b in enumerate(perm)):
        rng.shuffle(perm)
    return perm


def arm_kv(arm: str, own: ContextKV, writer: ContextKV | None, base: ContextKV | None, reader, perm=None) -> KV:
    """The context K/V the reader uses in `arm` (see the module docstring)."""
    if arm == "own":
        return own.kv
    if arm == "shuffled":
        return own.kv if perm is None else permute_rows(own.kv, perm)
    src = writer if arm.startswith("writer") else base
    if src is None:
        raise ValueError(f"arm {arm} needs its source encoding")
    if arm.endswith("-all"):
        return src.kv
    if arm.endswith("-lower"):
        return compose(src.kv, upper_from(reader, src.resid, src.split), src.split)
    if arm.endswith("-lower-splice"):
        return compose(src.kv, own.kv, src.split)
    raise ValueError(f"arm {arm!r} not in {ALL_ARMS}")


def _segment(seqs: Sequence[Sequence[int]], pad: int, L: int, device) -> tuple[torch.Tensor, ...]:
    """Left-pad the question segments; -> ids (B, n), the mask over context + segment (B, L + n), positions (B, n)
    continuing at L from each row's first real token."""
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad, dtype=torch.long)
    qm = torch.zeros(len(seqs), n, dtype=torch.long)
    for b, s in enumerate(seqs):
        if s:
            ids[b, n - len(s):] = torch.tensor(list(s))
            qm[b, n - len(s):] = 1
    pos = L + (qm.cumsum(1) - 1).clamp_min(0)
    mask = torch.cat([torch.ones(len(seqs), L, dtype=torch.long), qm], 1)
    return ids.to(device), mask.to(device), pos.to(device)


@torch.no_grad()
def greedy_on_cache(model, kv: KV | None, seqs: Sequence[Sequence[int]], steps: int, eos: int,
                    allowed: torch.Tensor | None = None) -> tuple[list[list[int]], list[float], list[list[float]]]:
    """Greedy decoding of the segments `seqs` after the context cache `kv` (None: no context). `allowed` restricts
    every decision to those ids. -> per row the emitted tokens (eos excluded), the first decision's top-1 - top-2
    logit margin, and the log-probability (full softmax, or over `allowed`) of each emitted token."""
    from transformers import DynamicCache
    dev = model.get_input_embeddings().weight.device
    L = 0 if kv is None else kv[0][0].shape[2]
    ids, mask, pos = _segment(seqs, eos, L, dev)
    cache = DynamicCache() if kv is None else build_cache(kv)
    al = None if allowed is None else allowed.to(dev)
    toks: list[list[int]] = [[] for _ in seqs]
    lps: list[list[float]] = [[] for _ in seqs]
    alive = [True] * len(seqs)
    margins: list[float] = []
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True,
                logits_to_keep=1)
    logits, cache, last = out.logits[:, -1].float(), out.past_key_values, pos[:, -1:]
    for t in range(steps):
        lg = logits if al is None else logits[:, al]
        if t == 0:
            top = lg.topk(min(2, lg.shape[-1]), -1).values
            margins = (top[:, 0] - top[:, -1]).tolist()
        pick = lg.argmax(-1)
        lp = lg.log_softmax(-1).gather(1, pick[:, None])[:, 0].tolist()
        nxt = pick if al is None else al[pick]
        for b, (x, keep) in enumerate(zip(nxt.tolist(), alive)):
            if not keep:
                continue
            if x == eos:
                alive[b] = False
                continue
            toks[b].append(x)
            lps[b].append(lp[b])
        if t == steps - 1 or not any(alive):
            break
        feed = torch.where(torch.tensor(alive, device=dev), nxt, torch.full_like(nxt, eos))
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        last = last + 1
        out = model(input_ids=feed[:, None], attention_mask=mask, position_ids=last, past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        logits, cache = out.logits[:, -1].float(), out.past_key_values
    return toks, margins, lps


# ---------------------------------------------------------------- rows and roles


def kind_of(row: dict) -> str:
    return "joint" if row.get("hops", 1) >= 2 else "onehop"


def roles(row: dict, n: int) -> tuple[int, int]:
    """(writer, reader) specialist indices: a joint row's hop owners; a one-hop row's owner k reads and domain
    (k + 1) mod N is the writer (it only encodes the shared context)."""
    owners = row.get("owners") or []
    if kind_of(row) == "joint":
        if row["hops"] != 2 or len(owners) < 2 or owners[0] is None or owners[1] is None:
            raise ValueError(f"{row['id']}: E3 reads known 2-hop chains only")
        return int(owners[0]), int(owners[1])
    k = int(owners[0] if owners else row["domain"])
    return (k + 1) % n, k


def writer_prompt(row: dict, sep: str) -> str:
    return sep + writer_text(row, 1, None, "prefix")


def reader_prompt(row: dict, name: str | None, sep: str) -> str:
    if kind_of(row) == "joint":
        return sep + form_text(row, 1, name or "") + ANSWER_SUFFIX
    return sep + row["question"] + ANSWER_SUFFIX


def chunks(idx: list[int], size: int) -> list[list[int]]:
    """Consecutive chunks of at most `size` (>= 2); a trailing one-row chunk is merged into the one before (a
    derangement needs two rows)."""
    size = max(2, size)
    out = [idx[i:i + size] for i in range(0, len(idx), size)]
    if len(out) > 1 and len(out[-1]) == 1:
        last = out.pop()
        out[-1] += last
    return out


def batch_for(length: int, token_budget: int, cap: int = 128) -> int:
    return max(2, min(cap, token_budget // max(1, length)))


# ---------------------------------------------------------------- the executor


class CacheReuse:
    """specs[k] = domain k's frozen specialist; base = the un-fine-tuned base (None: no base arms); `vocab` = the
    writer step vocabulary (entity-name token ids)."""

    def __init__(self, specs: Sequence, base, tok, vocab: Sequence[int], n: int | None = None, steps: int = 4,
                 max_new_tokens: int = 12, sep: str = SEP):
        self.specs, self.base, self.tok = list(specs), base, tok
        self.n = len(self.specs) if n is None else n
        self.eos = tok.eos_token_id
        self.allowed = torch.tensor(list(vocab) + [self.eos], dtype=torch.long)
        self.steps, self.max_new, self.sep = steps, max_new_tokens, sep

    def _device(self):
        return self.specs[0].get_input_embeddings().weight.device

    def _groups(self, rows: Sequence[dict]) -> dict[tuple[str, int, int], list[int]]:
        """Row indices by (kind, writer, reader), in order of first appearance."""
        g: dict[tuple[str, int, int], list[int]] = {}
        for i, r in enumerate(rows):
            g.setdefault((kind_of(r), *roles(r, self.n)), []).append(i)
        return g

    def _write(self, w: int, rows: list[dict], kv: KV | None) -> list[str]:
        toks, _, _ = greedy_on_cache(self.specs[w], kv, [_ids(self.tok, writer_prompt(r, self.sep if kv else ""))
                                                         for r in rows], self.steps, self.eos, self.allowed)
        return [name_text(self.tok.decode(t, skip_special_tokens=True)) for t in toks]

    def _answer(self, k: int, rows: list[dict], names: list[str | None], kv: KV | None) -> list[dict]:
        seqs = [_ids(self.tok, reader_prompt(r, nm, self.sep if kv else "")) for r, nm in zip(rows, names)]
        toks, margins, lps = greedy_on_cache(self.specs[k], kv, seqs, self.max_new, self.eos)
        out = []
        for r, t, m, lp in zip(rows, toks, margins, lps):
            pred = self.tok.decode(t, skip_special_tokens=True)
            out.append({"pred": pred, "correct": int(exact_match(pred, r["answer"])), "margin": m,
                        "logp": sum(lp)})
        return out

    def _base_record(self, r: dict, w: int, k: int, L: int, seed: int | None) -> dict:
        return {"id": r["id"], "kind": kind_of(r), "keys": [r.get("subject")], "answer": r["answer"],
                "writer": w, "reader": k, "L": L, "seed": seed, "name": None, "name_ok": None, "arms": {}}

    def run_nocontext(self, rows: Sequence[dict], batch: int = 64) -> list[dict]:
        """The reference: no passage at all (the specialists' own prompt format)."""
        rows = list(rows)
        recs: list[dict | None] = [None] * len(rows)
        for (_, w, k), idx in self._groups(rows).items():
            for part in chunks(idx, batch):
                rs = [rows[i] for i in part]
                names = self._write(w, rs, None) if kind_of(rs[0]) == "joint" else [None] * len(rs)
                res = self._answer(k, rs, names, None)
                for i, r, nm, a in zip(part, rs, names, res):
                    rec = self._base_record(r, w, k, 0, None)
                    rec.update(name=nm, name_ok=None if nm is None else int(exact_match(nm, r["bridges"][0])))
                    rec["arms"]["nocontext"] = a
                    recs[i] = rec
        return recs  # type: ignore[return-value]

    @torch.no_grad()
    def run(self, rows: Sequence[dict], passages: PassageSource, length: int, seed: int,
            arms: Sequence[str] = ARMS, batch: int = 16) -> list[dict]:
        """Every arm on every row at context length `length`, passage seed `seed` (also the shuffle seed). One
        record per row with every arm's answer; rows grouped by (writer, reader) and batched."""
        bad = [a for a in arms if a not in ALL_ARMS]
        if bad:
            raise ValueError(f"arms {bad} not in {ALL_ARMS}")
        if self.base is None and any(a.startswith("base") for a in arms):
            raise ValueError("base arms need the base model")
        rows = list(rows)
        dev = self._device()
        recs: list[dict | None] = [None] * len(rows)
        pending: list[int] = []
        for (_, w, k), idx in self._groups(rows).items():
            for part in chunks(idx, batch):
                rs = [rows[i] for i in part]
                starts = [passages.start(r["id"], seed) for r in rs]
                ctx_list = [passages.by_start(s, length) for s in starts]
                if any(len(c) != length for c in ctx_list):
                    raise ValueError("a passage is not exactly L tokens")
                ctx = torch.tensor(ctx_list, dtype=torch.long, device=dev)
                reader = self.specs[k]
                split = split_layer(reader)
                own = encode_context(reader, ctx, split)
                wr = encode_context(self.specs[w], ctx, split) if (
                    kind_of(rs[0]) == "joint" or any(a.startswith("writer") for a in arms)) else None
                bs = encode_context(self.base, ctx, split) if any(a.startswith("base") for a in arms) else None
                names = self._write(w, rs, wr.kv) if kind_of(rs[0]) == "joint" else [None] * len(rs)
                perm = derangement(len(rs), random.Random(f"{seed}:cache-shuf:{length}:{rs[0]['id']}"))
                for i, r, s, c, nm in zip(part, rs, starts, ctx_list, names):
                    rec = self._base_record(r, w, k, length, seed)
                    rec.update(passage_start=s, ctx_sha=ctx_sha(c), split=split, name=nm,
                               name_ok=None if nm is None else int(exact_match(nm, r["bridges"][0])))
                    recs[i] = rec
                for j, i in enumerate(part):
                    recs[i]["shuffled_from"] = None if perm is None else rs[perm[j]]["id"]
                if perm is None and "shuffled" in arms:
                    pending += part                 # a one-row group: shuffled from the pooled singletons below
                for arm in arms:
                    if arm == "shuffled" and perm is None:
                        continue
                    kv = arm_kv(arm, own, wr, bs, reader, perm)
                    for i, a in zip(part, self._answer(k, rs, names, kv)):
                        recs[i]["arms"][arm] = a
        if pending:
            self._shuffle_singletons(rows, recs, pending, passages, length, seed)
        return recs  # type: ignore[return-value]

    def _shuffle_singletons(self, rows: list[dict], recs: list, pending: list[int], passages: PassageSource,
                            length: int, seed: int) -> None:
        """Rows alone in their (kind, writer, reader) group get their shuffled arm here: the singletons are pooled
        and deranged with `<seed>:cache-shuf:<L>:singletons` (one singleton: a seeded draw from every other row of
        the call); each reads its own reader's encoding of the donor's passage. With no possible donor (a one-row
        call) the row is left unshuffled: shuffled_from None and the own answer, excluded by the analysis."""
        dev = self._device()
        rng = random.Random(f"{seed}:cache-shuf:{length}:singletons")
        perm = derangement(len(pending), rng)
        if perm is not None:
            donors = [pending[j] for j in perm]
        else:
            others = [j for j in range(len(rows)) if j != pending[0]]
            donors = [rng.choice(others)] if others else [None]
        for i, d in zip(pending, donors):
            rec = recs[i]
            if d is None:
                rec["shuffled_from"] = None
                rec["arms"]["shuffled"] = rec["arms"]["own"]
                continue
            reader = self.specs[rec["reader"]]
            ctx = torch.tensor([passages.ids(rows[d]["id"], seed, length)], dtype=torch.long, device=dev)
            kv = encode_context(reader, ctx, split_layer(reader)).kv
            rec["shuffled_from"] = rows[d]["id"]
            rec["arms"]["shuffled"] = self._answer(rec["reader"], [rows[i]], [rec["name"]], kv)[0]


# ---------------------------------------------------------------- timing


def _sync(dev) -> None:
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize(dev)


def timed(fn: Callable[[], object], dev) -> float:
    """Wall seconds of fn(), synchronised before and after on cuda."""
    _sync(dev)
    t0 = time.perf_counter()
    fn()
    _sync(dev)
    return time.perf_counter() - t0


@torch.no_grad()
def time_prefill(reader, ctx: torch.Tensor, seqs: Sequence[Sequence[int]], sources: dict[str, ContextKV],
                 pad: int, repeats: int = 3, warmup: int = 1) -> dict[str, float]:
    """The reader's prefill seconds for one batch (ctx (B, L), question segments `seqs`), median over `repeats`:
    `full` (context + question in one forward from nothing), `<src>-all` (the question on top of the source's
    cache) and `<src>-lower` (the reader's upper layers over the source's residual, then the question), for each
    source in `sources` ("writer", "base"; the source encodings are computed beforehand, untimed)."""
    from transformers import DynamicCache
    dev = ctx.device
    B, L = ctx.shape
    q, qmask, qpos = _segment(seqs, pad, L, dev)
    full_ids = torch.cat([ctx, q], 1)
    full_mask = qmask
    full_pos = torch.cat([torch.arange(L, device=dev)[None].expand(B, -1), qpos], 1)

    def full():
        reader(input_ids=full_ids, attention_mask=full_mask, position_ids=full_pos, past_key_values=DynamicCache(),
               use_cache=True, logits_to_keep=1)

    def on(kv_fn):
        def go():
            reader(input_ids=q, attention_mask=qmask, position_ids=qpos, past_key_values=build_cache(kv_fn()),
                   use_cache=True, logits_to_keep=1)
        return go

    fns: dict[str, Callable[[], None]] = {"full": full}
    for name, src in sources.items():
        fns[f"{name}-all"] = on(lambda src=src: src.kv)
        fns[f"{name}-lower"] = on(lambda src=src: compose(src.kv, upper_from(reader, src.resid, src.split),
                                                          src.split))
    for _ in range(warmup):
        for fn in fns.values():
            fn()
    out = {}
    for name, fn in fns.items():
        ts = sorted(timed(fn, dev) for _ in range(max(1, repeats)))
        out[name] = ts[len(ts) // 2]
    return out


def savings(t: dict[str, float]) -> dict[str, float]:
    """1 - t(arm) / t(full) for every timed arm."""
    return {k: 1.0 - v / t["full"] for k, v in t.items() if k != "full" and t["full"] > 0}
