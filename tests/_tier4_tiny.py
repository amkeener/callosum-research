"""Test helpers for the tier 4 chain executor (no transformers needed): a tiny random Qwen3-like causal LM (RMSNorm,
rotary attention, SwiGLU, tied head) with the HF call surface the executor uses (inputs_embeds / input_ids,
attention_mask, position_ids, past_key_values, use_cache; get_input_embeddings) and an HF-style greedy `generate`
that recomputes the whole sequence each step (an independent path from the executor's KV-cache loop); a
word-level tokenizer with offsets whose splices are consistent (word tokens carry their leading space); and a
row builder over callosum.data.tier4's question forms."""
from __future__ import annotations

import re
from types import SimpleNamespace

import torch
from torch import nn

from callosum.data import tier4 as t4


class RMSNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


def rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """x (B, h, T, hd), pos (B, T)."""
    hd = x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    ang = pos.float()[:, None, :, None] * inv[None, None, None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2).to(x.dtype)


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up, self.gate, self.down = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), \
            nn.Linear(2 * d, d, bias=False)

    def forward(self, x, bias, pos, kv):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = rope(q, pos), rope(k, pos)
        if kv is not None:
            k, v = torch.cat([kv[0], k], 2), torch.cat([kv[1], v], 2)
        att = (q @ k.transpose(-1, -2)) / self.hd ** 0.5 + bias
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, d)
        x = x + self.o(y)
        h = self.n2(x)
        return x + self.down(nn.functional.silu(self.gate(h)) * self.up(h)), (k, v)


class TinyLM(nn.Module):
    def __init__(self, vocab: int, seed: int, d: int = 32, layers: int = 2, heads: int = 4, eos: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = RMSNorm(d)
        self.eos_token_id = eos
        self.eval()

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, position_ids=None,
                past_key_values=None, use_cache=False, **_):
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        B, T = x.shape[:2]
        past = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        if attention_mask is None:
            attention_mask = torch.ones(B, past + T, dtype=torch.long)
        if position_ids is None:
            position_ids = (attention_mask.cumsum(1) - 1).clamp_min(0)[:, -T:]
        qi = torch.arange(past, past + T)[:, None]
        allow = (torch.arange(past + T)[None, :] <= qi)[None, None] & attention_mask.bool()[:, None, None, :]
        bias = torch.where(allow, 0.0, -1e9)
        cache = []
        for i, b in enumerate(self.blocks):
            x, kv = b(x, bias, position_ids, None if past_key_values is None else past_key_values[i])
            cache.append(kv)
        logits = self.norm(x) @ self.embed.weight.T
        return SimpleNamespace(logits=logits, past_key_values=cache if use_cache else None)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, max_new_tokens, do_sample=False, pad_token_id=0, **_):
        """HF greedy semantics without a cache: rows that emitted eos continue with pad (mask 1)."""
        ids, mask = input_ids.clone(), attention_mask.clone()
        done = torch.zeros(ids.shape[0], dtype=torch.bool)
        for _ in range(max_new_tokens):
            nxt = self(input_ids=ids, attention_mask=mask).logits[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, pad_token_id), nxt)
            done |= nxt == self.eos_token_id
            ids = torch.cat([ids, nxt[:, None]], 1)
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            if done.all():
                break
        return ids


class WordTok:
    """Word-level tokenizer: id 0 = eos = pad; words keep their leading space; unknown strings split by maximal
    munch over the vocabulary; ids beyond the corpus words decode to " w<k>"."""
    is_fast = True
    PAT = re.compile(r"\n|'s| ?[A-Za-z0-9<>]+| ?[^\sA-Za-z0-9<>]")

    def __init__(self, texts: list[str], size: int):
        words = list(dict.fromkeys(m.group(0) for t in texts for m in self.PAT.finditer(t)))
        self.itos = ["<eos>"] + words
        self.itos += [f" w{k}" for k in range(len(self.itos), size)]
        if len(self.itos) > size:
            raise ValueError(f"{len(self.itos)} tokens > size {size}")
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.eos_token_id = self.pad_token_id = 0
        self.unk_token_id = None

    def __len__(self):
        return len(self.itos)

    def _munch(self, s: str, start: int) -> list[tuple[int, tuple[int, int]]]:
        out, i = [], 0
        while i < len(s):
            j = max((j for j in range(i + 1, len(s) + 1) if s[i:j] in self.stoi), default=None)
            if j is None:
                raise KeyError(f"cannot tokenize {s!r}")
            out.append((self.stoi[s[i:j]], (start + i, start + j)))
            i = j
        return out

    def _enc(self, text: str):
        ids, offs = [], []
        for m in self.PAT.finditer(text):
            for t, o in ([(self.stoi[m.group(0)], m.span())] if m.group(0) in self.stoi
                         else self._munch(m.group(0), m.start())):
                ids.append(t)
                offs.append(o)
        return ids, offs

    def __call__(self, texts, add_special_tokens=False, return_offsets_mapping=False):
        single = isinstance(texts, str)
        encs = [self._enc(t) for t in ([texts] if single else texts)]
        out = {"input_ids": [e[0] for e in encs]}
        if return_offsets_mapping:
            out["offset_mapping"] = [e[1] for e in encs]
        return {k: v[0] for k, v in out.items()} if single else out

    def decode(self, ids, skip_special_tokens=False):
        ids = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
        return "".join(self.itos[i] for i in ids if not (skip_special_tokens and i == 0))

    def batch_decode(self, seqs, skip_special_tokens=False):
        return [self.decode(s, skip_special_tokens) for s in seqs]


def chain_row(rid: str, subject: str, rels: tuple[str, ...], path: tuple[str, ...], owners: tuple, phr: int = 0,
              unknown_hop: int | None = None) -> dict:
    """A tier 4 chain row built with the generator's own question forms."""
    c = t4.Chain(subject, rels, path, owners, unknown_hop, "orphan" if unknown_hop else None)
    f = t4._question(c, phr)
    return {"id": rid, "family": "chain", "question": f["question"], "answer": c.answer, "subject": subject,
            "relations": list(rels), "hops": len(rels), "phrasing_id": phr, "bridge": c.bridges[0],
            "bridges": c.bridges, "span": f["span"], "literal": f["literal"], "literals": f["literals"],
            "spans": f["spans"], "owners": list(owners), "unknown_hop": unknown_hop,
            "unknown_kind": c.unknown_kind, "inline": False, "sep": ""}
