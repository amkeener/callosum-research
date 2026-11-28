"""Real-data two-model handoff executor (plan-adw-7b-scale-check, Design: The chain and its arms; Cost control).
Eval only: nothing trains, no weight is updated, and no gate is added.

A row (callosum.data.musique_split) gives the writer the hop-1 passages and the reader the hop-2 passages. The
writer answers the hop-1 sub-question (greedy, at most `max_new` tokens, stopped by an end token or a newline); for
every emitted token its top-`topk` logits are kept (ids and fp32 values) with tier 2's confidence statistics over
the full vocabulary at temperature 1 (`callosum.eval.chain.token_stats`). The reader answers the hop-2 sub-question
with the handoff at `#1`.

Prompt layout (both roles; `Prompts`, configs/scale7b/prompts.yaml). Everything before the question is the
**prefix**, encoded once per batch; every arm is a short **suffix** run against that prefix's KV cache:

    <chat head: system turn, start of the user turn>
    Passages:\\n[1] <title>: <text>\\n...\\n<form note>[<reader rule>]          <- prefix (tokenised on its own)
    [<writer rule>]Question:<question><end of user turn, start of the assistant turn><prefill "Answer:">

The assistant turn is prefilled with "Answer:", so the first generated token is the answer's first token and
carries its leading space (" Steve"), as tier 4's name tokens did. That is what makes the splice exact: the hop-2
question `<pre> #1<post>` becomes `Question:[ <pre>]` + the name's tokens + `<post>`, and the text form is the
same string re-tokenised.

Reader arms (what crosses the handoff; tier 4's names in brackets):
  text      [c6]        the writer's argmax name (first line, whitespace folded) as a string, re-tokenised
  textwu    [c6 + writer-unknown] text from the writer pass whose rule allows "unknown"; a writer "unknown" ends the
                        chain with the answer "unknown" (the reader's output is discarded)
  argmax    [c3argmax]  the writer's tokens spliced as the reader's own embeddings; must equal text
  soft-tT-kK [c3soft]   per name position softmax(top-K logits / T), terminators dropped and renormalised, times
                        the reader's embeddings of those tokens, mixed in fp32
  c6o                   the true bridge as text (ceiling)          c2   the reader alone on the full question (floor)
  shuftext, shufsoft-tT-kK  the handoff of another row with a different bridge entity (seeded derangement)
  c1ctx                 the hop-1 supporting paragraph appended as an additional passage plus the full question (the
                        generalist's role; it rides the same prefix, so it costs a suffix, not a pass)
  cb                    closed book: no passages, the true bridge (the reader's parametric knowledge of hop 2)
Writer modes: plain (the rule does not mention "unknown"), wu (it does), closed (no passages).

Preds rows keep tier 4's fields (`id`, `keys`, `correct`, `scores{pmax_min, pmax_mean, logp_sum, margin_min,
neg_ent, final_margin, final_logp}`) so `scripts/dl385/_tier4_risk_coverage.py`'s `curves_for` reads them. `keys` =
the bridge entity (the bootstrap cluster). `correct` is the primary scoring S-paper (a known row matches gold; a
withheld row is "unknown" or matches gold); `correct_gold` and `unknown` give S-gold.

fp16 on cuda, fp32 on cpu; never bf16 (Turing). The soft mixture is always computed in fp32.
"""
from __future__ import annotations

import copy
import hashlib
import random
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch

from callosum.eval.chain import NEUTRAL, SCORES, Handoff, aggregate, name_text, token_stats
from callosum.eval.scoring import answer_match, is_unknown

SENTINEL = "§§SPLIT§§"
WRITER_MODES = ("plain", "wu", "closed")
ARM_KINDS = ("text", "textwu", "argmax", "soft", "c6o", "c2", "shuftext", "shufsoft", "c1ctx", "cb")
GRID_KINDS = ("soft", "shufsoft")
DTYPES = ("fp16", "fp32")


# ---------------------------------------------------------------- prompts


@dataclass(frozen=True)
class Prompts:
    system: str
    passages_head: str
    passage: str
    form_note: str
    writer_rule: str
    writer_rule_wu: str
    writer_rule_closed: str
    reader_rule: str
    reader_rule_closed: str
    question: str
    extra_passage: str
    prefill: str

    @classmethod
    def from_dict(cls, d: dict) -> Prompts:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})

    @classmethod
    def load(cls, path: str | Path) -> Prompts:
        import yaml
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))

    def passages(self, paras: Sequence[dict]) -> str:
        return self.passages_head + "".join(self.passage.format(k=k + 1, title=p["title"], text=p["text"])
                                            for k, p in enumerate(paras))

    def sha256(self) -> str:
        return hashlib.sha256(repr(sorted(self.__dict__.items())).encode()).hexdigest()


@dataclass(frozen=True)
class Template:
    """The chat frame around the user content: `head` + content + `tail` (the tail ends with the prefill)."""
    head: str
    tail: str

    @classmethod
    def from_tokenizer(cls, tok, prompts: Prompts) -> Template:
        msgs = [{"role": "system", "content": prompts.system}, {"role": "user", "content": SENTINEL}]
        try:   # Qwen3: thinking off through the template; other templates ignore the argument
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        head, tail = s.split(SENTINEL)
        return cls(head, tail + prompts.prefill)

    @classmethod
    def plain(cls, prompts: Prompts) -> Template:
        """No chat template (tiny test models)."""
        return cls(prompts.system + "\n", "\n" + prompts.prefill)


def writer_prefix(row: dict, pr: Prompts, tm: Template, closed: bool = False) -> str:
    return tm.head + ("" if closed else pr.passages(row["writer_paras"])) + pr.form_note


def writer_suffix(row: dict, pr: Prompts, tm: Template, mode: str) -> str:
    rule = {"plain": pr.writer_rule, "wu": pr.writer_rule_wu, "closed": pr.writer_rule_closed}[mode]
    return rule + pr.question + " " + row["hop1"] + tm.tail


def reader_prefix(row: dict, pr: Prompts, tm: Template, closed: bool = False) -> str:
    if closed:
        return tm.head + pr.form_note + pr.reader_rule_closed
    return tm.head + pr.passages(row["reader_paras"]) + pr.form_note + pr.reader_rule


def question_base(row: dict, pr: Prompts) -> str:
    """"Question:" plus the hop-2 text before `#1`, without the space the name's first token owns."""
    pre = row["hop2_pre"]
    return pr.question + (" " + pre[:-1] if pre else "")


def handoff_text(row: dict, pr: Prompts, name: str) -> str:
    """The hop-2 question with `name` at `#1` (an empty name leaves no double space)."""
    return question_base(row, pr) + (" " + name if name else "") + row["hop2_post"]


# ---------------------------------------------------------------- pieces and the writer's output


@dataclass(frozen=True)
class Soft:
    """A soft token: a sparse distribution over token ids, applied to the reader's own embedding table."""
    ids: torch.Tensor   # (K,) long
    p: torch.Tensor     # (K,) fp32, sums to 1


def _ids(tok, text: str) -> list[int]:
    return list(tok(text, add_special_tokens=False)["input_ids"]) if text else []


def terminators(tok, vocab: int) -> torch.Tensor:
    """(vocab,) bool: the end tokens, every special / added token (chat markers, <think>), every token whose text
    holds a newline, and ids the tokenizer does not have (untrained embedding rows)."""
    term = torch.zeros(vocab, dtype=torch.bool)
    n = min(len(tok), vocab)
    term[n:] = True
    for name in ("eos_token_id", "pad_token_id"):
        i = getattr(tok, name, None)
        if i is not None and 0 <= i < vocab:
            term[i] = True
    conv = getattr(tok, "convert_tokens_to_ids", None)
    if conv is not None:
        for t in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
            i = conv(t)
            if isinstance(i, int) and 0 <= i < vocab and i != getattr(tok, "unk_token_id", None):
                term[i] = True
    added = getattr(tok, "get_added_vocab", None)
    for i in (added().values() if added is not None else ()):
        if 0 <= i < vocab:
            term[i] = True
    for i in range(n):
        if "\n" in tok.decode([i]):
            term[i] = True
    return term


def soft_pieces(w: dict, temp: float, k: int, is_term: torch.Tensor) -> list[Soft]:
    """The writer record's name positions as soft tokens: softmax(top-k logits / T), terminators dropped and
    renormalised (fp32). `is_term` is the reader's: an id past its embedding table (Qwen2.5-7B has 152,064 rows,
    Qwen3-8B 151,936; the rows past the shared tokenizer are untrained) is dropped like a terminator. The emitted
    token is the top-1 and never a terminator of the writer; a position left empty raises."""
    if temp <= 0 or k < 1:
        raise ValueError("temp > 0 and k >= 1")
    out = []
    for ids, vals in zip(w["topk_ids"], w["topk_vals"]):
        i = torch.tensor(ids[:k], dtype=torch.long)
        p = (torch.tensor(vals[:k], dtype=torch.float32) / temp).softmax(-1)
        term = is_term.cpu()
        keep = i < len(term)
        keep[keep.clone()] = ~term[i[keep]]
        if not keep.any():
            raise ValueError(f"soft piece of row {w.get('id')}: every top-{k} token is a terminator for the reader")
        p = p[keep]
        out.append(Soft(i[keep], p / p.sum()))
    return out


def to_handoff(w: dict) -> Handoff:
    return Handoff(list(w["ids"]), w["text"], None, list(w["stats"]))


def derange(keys: Sequence[str], seed: int) -> list[int]:
    """perm with perm[i] != i and keys[perm[i]] != keys[i] (row i receives row perm[i]'s handoff: another row of
    another bridge entity). Seeded; raises ValueError when no such permutation is found."""
    n = len(keys)
    if len(set(keys)) < 2:
        raise ValueError("a derangement needs two bridge entities")
    rng = random.Random(f"{seed}:derange")
    perm = list(range(n))
    rng.shuffle(perm)
    for _ in range(200):
        bad = [i for i in range(n) if keys[perm[i]] == keys[i]]
        if not bad:
            return perm
        for i in bad:
            j = rng.randrange(n)
            perm[i], perm[j] = perm[j], perm[i]
    raise ValueError("no derangement found (one bridge entity holds most rows?)")


# ---------------------------------------------------------------- the engine


@dataclass
class Prefix:
    ids: torch.Tensor            # (B, L) left-padded
    mask: torch.Tensor           # (B, L)
    cache: object | None = None  # the prefix's KV cache (None: not encoded, the uncached reference path)


@dataclass
class Gen:
    tokens: list[int] = field(default_factory=list)       # emitted tokens, the terminator excluded
    text: str = ""
    first_margin: float = float("nan")                    # top-1 - top-2 logit at the first decision
    logp: float = 0.0                                     # sum of log p of the emitted tokens
    terminated: bool = False                              # a terminator was reached within max_new
    topk_ids: list[list[int]] = field(default_factory=list)     # per emitted token (keep_topk)
    topk_vals: list[list[float]] = field(default_factory=list)
    stats: list[dict] = field(default_factory=list)
    first_logits: torch.Tensor | None = None              # (V,) fp32 on cpu (keep_first; tests and the probe)


class Engine:
    """One frozen model: prefix encoding with a reusable KV cache, and greedy suffix decoding against it."""

    def __init__(self, model, tok, topk: int = 64):
        self.model, self.tok, self.topk = model, tok, topk
        self.E = model.get_input_embeddings().weight
        self.dev = self.E.device
        self.is_term = terminators(tok, self.E.shape[0]).to(self.dev)
        self.eos = tok.eos_token_id if tok.eos_token_id is not None else int(self.is_term.nonzero()[0])
        self.core = getattr(model, "model", None) if hasattr(model, "lm_head") else None
        self.tokens_in = 0          # prompt tokens pushed through the model (throughput)
        self.seconds = 0.0

    # -- model calls
    def _call(self, emb, mask, pos, cache, last: bool):
        """-> (the last position's logits in fp32 or None, the KV cache). Only the last position goes through the
        LM head: a full-prompt pass never builds (tokens x vocabulary) logits."""
        kw = {"inputs_embeds": emb, "attention_mask": mask, "position_ids": pos, "past_key_values": cache,
              "use_cache": True}
        if self.core is not None:
            out = self.core(**kw)
            lg = self.model.lm_head(out.last_hidden_state[:, -1:])[:, 0].float() if last else None
        else:
            out = self.model(**kw)
            lg = out.logits[:, -1].float() if last else None
        return lg, out.past_key_values

    def _pad(self, seqs: Sequence[Sequence[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        n = max(1, max(len(s) for s in seqs))
        ids = torch.full((len(seqs), n), self.eos, dtype=torch.long)
        mask = torch.zeros(len(seqs), n, dtype=torch.long)
        for b, s in enumerate(seqs):
            if s:
                ids[b, n - len(s):] = torch.tensor(list(s), dtype=torch.long)
                mask[b, n - len(s):] = 1
        return ids.to(self.dev), mask.to(self.dev)

    def embed(self, seqs: Sequence[Sequence]) -> tuple[torch.Tensor, torch.Tensor]:
        """Left-padded input embeddings of piece sequences; a `Soft` piece is p @ E[ids], mixed in fp32."""
        n = max(1, max(len(s) for s in seqs))
        ids = torch.full((len(seqs), n), self.eos, dtype=torch.long)
        mask = torch.zeros(len(seqs), n, dtype=torch.long)
        soft: list[tuple[int, int, Soft]] = []
        for b, s in enumerate(seqs):
            off = n - len(s)
            mask[b, off:] = 1
            for j, x in enumerate(s):
                if isinstance(x, Soft):
                    soft.append((b, off + j, x))
                else:
                    ids[b, off + j] = int(x)
        emb = self.E[ids.to(self.dev)]
        for b, j, x in soft:
            mix = x.p.to(self.dev, torch.float32) @ self.E[x.ids.to(self.dev)].float()
            emb[b, j] = mix.to(emb.dtype)
        return emb, mask.to(self.dev)

    @torch.no_grad()
    def prefix(self, seqs: Sequence[Sequence[int]], encode: bool = True) -> Prefix:
        ids, mask = self._pad(seqs)
        if not encode:
            return Prefix(ids, mask, None)
        t0 = time.time()
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        _, cache = self._call(self.E[ids], mask, pos, None, last=False)
        self.tokens_in += int(mask.sum())
        self.seconds += time.time() - t0
        return Prefix(ids, mask, cache)

    @torch.no_grad()
    def generate(self, pre: Prefix, suffixes: Sequence[Sequence], max_new: int, keep_topk: bool = False,
                 keep_first: bool = False) -> list[Gen]:
        """Greedy decoding of each row's suffix after its prefix. With `pre.cache` the suffix runs against the
        cached prefix (left intact for the next arm); without it prefix and suffix go through in one pass (the
        reference path: same padding, same positions, so the logits are equal)."""
        t0 = time.time()
        emb, smask = self.embed(suffixes)
        mask = torch.cat([pre.mask, smask], 1)
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        n_pre = pre.mask.shape[1]
        cache = None
        if pre.cache is None:
            logits, cache = self._call(torch.cat([self.E[pre.ids], emb], 1), mask, pos, None, last=True)
            self.tokens_in += int(mask.sum())
        else:
            cache = pre.cache if hasattr(pre.cache, "crop") else copy.deepcopy(pre.cache)
            logits, cache = self._call(emb, mask, pos[:, n_pre:], cache, last=True)
            self.tokens_in += int(smask.sum())
        out = [Gen() for _ in suffixes]
        alive = [True] * len(out)
        last = pos[:, -1:]
        for t in range(max_new):
            top = logits.topk(max(2, self.topk if keep_topk else 2), -1)
            lsm = logits.log_softmax(-1)
            nxt = top.indices[:, 0]
            stop = self.is_term[nxt].tolist()
            for b, g in enumerate(out):
                if t == 0:
                    g.first_margin = float(top.values[b, 0] - top.values[b, 1])
                    if keep_first:
                        g.first_logits = logits[b].cpu()
                if not alive[b]:
                    continue
                if stop[b]:
                    alive[b], g.terminated = False, True
                    continue
                x = int(nxt[b])
                g.tokens.append(x)
                g.logp += float(lsm[b, x])
                if keep_topk:
                    g.topk_ids.append(top.indices[b, :self.topk].tolist())
                    g.topk_vals.append(top.values[b, :self.topk].tolist())
                    g.stats.append(token_stats(logits[b]))
            if t == max_new - 1 or not any(alive):
                break
            feed = torch.where(torch.tensor(alive, device=self.dev), nxt, torch.full_like(nxt, self.eos))
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            last = last + 1
            logits, cache = self._call(self.E[feed][:, None], mask, last, cache, last=True)
        if pre.cache is not None and hasattr(pre.cache, "crop"):
            # in place: drop this arm's suffix and generated tokens, keep the prefix for the next arm (a negative
            # argument removes that many tokens in transformers 4.x and 5.x alike)
            extra = pre.cache.get_seq_length() - n_pre
            if extra > 0:
                pre.cache.crop(-extra)
            if pre.cache.get_seq_length() != n_pre:
                raise RuntimeError("prefix cache not restored to the prefix length")
        for g in out:
            g.text = self.tok.decode(g.tokens, skip_special_tokens=True)
        self.seconds += time.time() - t0
        return out


def load_model(model_id: str, device: str, dtype: str = "fp16"):
    """A frozen causal LM: fp16 on cuda, fp32 on cpu. Never bf16 (Turing has none)."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype {dtype!r}: fp16 | fp32 (never bf16)")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    td = torch.float32 if dtype == "fp32" or str(device) == "cpu" else torch.float16
    if str(device) == "cpu":   # the host is shared: a CPU run is capped (SCALE7B_CPU_THREADS, default 4)
        import os
        torch.set_num_threads(max(1, int(os.environ.get("SCALE7B_CPU_THREADS", "4"))))
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=td).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


# ---------------------------------------------------------------- stage 1: the writer


def _chunks(rows: Sequence[dict], batch: int) -> Iterator[list[dict]]:
    """Batches in descending prompt length (less padding); the caller's order does not matter downstream."""
    for c in range(0, len(rows), batch):
        yield list(rows[c:c + batch])


def writer_record(row: dict, mode: str, g: Gen) -> dict:
    text = name_text(g.text)
    return {"id": row["id"], "mode": mode, "ids": g.tokens, "text": text,
            "name_ok": bool(answer_match(text, row["bridge"])), "unknown": is_unknown(text),
            "stats": g.stats, "topk_ids": g.topk_ids, "topk_vals": g.topk_vals, "first_margin": g.first_margin,
            "logp": g.logp, "terminated": g.terminated, "withheld": row["withheld"]}


def iter_writer(eng: Engine, rows: Sequence[dict], pr: Prompts, tm: Template, modes: Sequence[str] = ("plain", "wu"),
                batch: int = 8, max_new: int = 12, cached: bool = True) -> Iterator[dict[str, list[dict]]]:
    """Per batch: {mode: [writer record per row]}. plain and wu share one prefix pass (the passages)."""
    for m in modes:
        if m not in WRITER_MODES:
            raise ValueError(f"writer mode {m!r} not in {WRITER_MODES}")
    for chunk in _chunks(rows, batch):
        out: dict[str, list[dict]] = {}
        for closed in (False, True):
            ms = [m for m in modes if (m == "closed") == closed]
            if not ms:
                continue
            pre = eng.prefix([_ids(eng.tok, writer_prefix(r, pr, tm, closed)) for r in chunk], encode=cached)
            for m in ms:
                gens = eng.generate(pre, [_ids(eng.tok, writer_suffix(r, pr, tm, m)) for r in chunk], max_new,
                                    keep_topk=True)
                out[m] = [writer_record(r, m, g) for r, g in zip(chunk, gens)]
        yield out


# ---------------------------------------------------------------- stage 2: the reader


@dataclass(frozen=True)
class Arm:
    kind: str
    temp: float | None = None
    k: int | None = None

    def __post_init__(self):
        if self.kind not in ARM_KINDS:
            raise ValueError(f"arm kind {self.kind!r} not in {ARM_KINDS}")
        if (self.kind in GRID_KINDS) != (self.temp is not None and self.k is not None):
            raise ValueError(f"{self.kind}: T and K are for {GRID_KINDS} only, and required there")

    @property
    def name(self) -> str:
        return f"{self.kind}-t{self.temp:g}-k{self.k}" if self.kind in GRID_KINDS else self.kind

    @property
    def closed(self) -> bool:
        return self.kind == "cb"

    @property
    def writer_mode(self) -> str | None:
        """Which writer pass the arm reads (None: no writer handoff, the neutral scores)."""
        if self.kind == "textwu":
            return "wu"
        return "plain" if self.kind in ("text", "argmax", "soft", "shuftext", "shufsoft") else None

    @property
    def shuffled(self) -> bool:
        return self.kind in ("shuftext", "shufsoft")


def parse_arm(name: str) -> Arm:
    """"soft-t0.7-k8" -> Arm("soft", 0.7, 8); "text" -> Arm("text")."""
    kind, _, rest = name.partition("-")
    if not rest:
        return Arm(kind)
    t, _, k = rest.partition("-")
    if not (t.startswith("t") and k.startswith("k")):
        raise ValueError(f"arm {name!r}: <kind>-t<T>-k<K>")
    return Arm(kind, float(t[1:]), int(k[1:]))


def expand_arms(kinds: Sequence[str], temps: Sequence[float], ks: Sequence[int]) -> list[Arm]:
    """Arm kinds (or full names) -> arms; soft and shufsoft expand over the T x K grid."""
    out: list[Arm] = []
    for kd in kinds:
        arms = [Arm(kd, float(t), int(k)) for t in temps for k in ks] if kd in GRID_KINDS else [parse_arm(kd)]
        out += [a for a in arms if a not in out]
    return out


def arm_suffix(row: dict, arm: Arm, w: dict | None, eng: Engine, pr: Prompts, tail: list[int]) -> list:
    """The reader's suffix pieces for one row under one arm; `w` = the writer record that crosses (the donor's
    under a shuffled arm)."""
    tok = eng.tok
    if arm.kind == "c2":
        return _ids(tok, pr.question + " " + row["question"]) + tail
    if arm.kind == "c1ctx":
        p = row["h1_para"]
        extra = pr.extra_passage.format(k=len(row["reader_paras"]) + 1, title=p["title"], text=p["text"])
        return _ids(tok, extra + pr.question + " " + row["question"]) + tail
    if arm.kind in ("c6o", "cb"):
        return _ids(tok, handoff_text(row, pr, row["bridge"])) + tail
    if w is None:
        raise ValueError(f"arm {arm.name}: no writer record for row {row['id']}")
    if arm.kind in ("text", "textwu", "shuftext"):
        return _ids(tok, handoff_text(row, pr, w["text"])) + tail
    name = list(w["ids"]) if arm.kind == "argmax" else soft_pieces(w, arm.temp, arm.k, eng.is_term)
    return _ids(tok, question_base(row, pr)) + name + _ids(tok, row["hop2_post"]) + tail


def reader_record(row: dict, arm: Arm, g: Gen, w: dict | None, donor: str | None = None) -> dict:
    pred, stopped = g.text, None
    margin, logp = g.first_margin, g.logp
    if arm.kind == "textwu" and w is not None and w["unknown"]:
        pred, stopped, margin, logp = "unknown", "writer-unknown", float("nan"), float("nan")
    scores = aggregate([to_handoff(w)]) if arm.writer_mode and w is not None else dict(NEUTRAL)
    gold = bool(answer_match(pred, row["answer"], row.get("aliases") or ()))
    unk = is_unknown(pred)
    return {"id": row["id"], "keys": [row["bridge_key"]], "arm": arm.name, "T": arm.temp, "K": arm.k,
            "withheld": bool(row["withheld"]), "answer": row["answer"], "pred": pred,
            "correct": int(gold or (unk and row["withheld"])), "correct_gold": int(gold), "unknown": unk,
            "name": None if w is None else w["text"], "name_ok": None if w is None else w["name_ok"],
            "scores": {**{s: scores[s] for s in SCORES}, "final_margin": margin, "final_logp": logp},
            "stopped": stopped, "donor": donor}


def iter_reader(eng: Engine, rows: Sequence[dict], writer: dict[str, dict[str, dict]], arms: Sequence[Arm],
                pr: Prompts, tm: Template, batch: int = 8, max_new: int = 12, seed: int = 0, cached: bool = True,
                perm_rows: Sequence[dict] | None = None, todo: set[str] | None = None,
                keep_first: bool = False) -> Iterator[dict[str, list[dict]]]:
    """Per batch: {arm name: [preds row per row]} (+ "_first": {arm: logits} with keep_first). `writer[mode][id]` =
    the writer records. The derangement is drawn over `perm_rows` (default `rows`: pass the whole file when `rows`
    is a resumed remainder) so a shuffled arm's donor does not depend on batching; `todo` limits which rows run."""
    base = list(perm_rows if perm_rows is not None else rows)
    donor: dict[str, str] = {}
    if any(a.shuffled for a in arms):
        perm = derange([r["bridge_key"] for r in base], seed)
        donor = {r["id"]: base[perm[i]]["id"] for i, r in enumerate(base)}
    tail = _ids(eng.tok, tm.tail)
    for a in arms:
        if a.writer_mode and a.writer_mode not in writer:
            raise ValueError(f"arm {a.name} needs the writer's {a.writer_mode!r} pass")
    run = [r for r in rows if todo is None or r["id"] in todo]
    def one(chunk: list[dict]) -> dict:
        out: dict = {}
        for closed in (False, True):
            group = [a for a in arms if a.closed == closed]
            if not group:
                continue
            pre = eng.prefix([_ids(eng.tok, reader_prefix(r, pr, tm, closed)) for r in chunk], encode=cached)
            for a in group:
                ws = [None if a.writer_mode is None else
                      writer[a.writer_mode][donor[r["id"]] if a.shuffled else r["id"]] for r in chunk]
                gens = eng.generate(pre, [arm_suffix(r, a, w, eng, pr, tail) for r, w in zip(chunk, ws)], max_new,
                                    keep_first=keep_first)
                out[a.name] = [reader_record(r, a, g, w, donor.get(r["id"]) if a.shuffled else None)
                               for r, g, w in zip(chunk, gens, ws)]
                if keep_first:
                    out.setdefault("_first", {})[a.name] = [g.first_logits for g in gens]
        return out

    # A batch that does not fit the card is halved and retried (the first, longest batches are the tight ones);
    # rows are independent, so only padding changes. `oom_splits` on the engine counts how often this happened.
    stack = [c for c in _chunks(run, batch)][::-1]
    while stack:
        chunk = stack.pop()
        part = None
        try:
            part = one(chunk)
        except torch.OutOfMemoryError:
            if len(chunk) == 1:
                raise
        if part is None:  # outside the handler, so the failed batch's tensors are released before the retry
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            eng.oom_splits = getattr(eng, "oom_splits", 0) + 1
            half = len(chunk) // 2
            stack += [chunk[half:], chunk[:half]]
            continue
        yield part


def sort_by_length(rows: Sequence[dict], role: str = "reader") -> list[dict]:
    """Rows by descending passage length (characters), so a batch pads little; ties by id."""
    return sorted(rows, key=lambda r: (-sum(len(p["text"]) for p in r[f"{role}_paras"]), r["id"]))
