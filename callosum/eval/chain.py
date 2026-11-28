"""Tier 4 N-way multi-hop executor (plan-adw-phase4-tier4, Design: Routing, Arms; steps 8 and 11). Eval only:
nothing trains.

A chain row (callosum.data.tier4) of H = 2 or 3 hops is executed hop by hop. At hop h a router (the oracle, i.e. the
row's `owners`, or a trained router's prediction) picks the specialist owning the hop's subject. At a writer hop
(h < H) that specialist writes the intermediate: greedy steps over the entity-name tokens + eos (tier 2's
`step_vocab: names`, T = `steps`) after the hop's phrase; the handoff goes into the next hop's question form. At the
final hop the routed specialist answers the rewritten question greedily (the training prompt "<q>\\nAnswer:").

Question forms (asserted against the generator's `literals` in tests): after k substitutions with intermediate x,
    form_k(x) = q[:start_k] + x + q[spans[0][1]:]
where start_k is the start of the hop-k phrase (spans[0][0] for hop 1; for a 3-hop row the hop-2 phrase
"the <noun2> of <hop-1 phrase>" starts len("the <noun2> of ") earlier). With x = the true bridge this is
`literals[k - 1]`. Router input at hop h > 1 = form_{h-1} with the argmax name as text (C6's text form).

Writer prompt (`writer_prompt`): "prefix" (default; tier 2's C3 / C6-tau writer: the current form up to the end of
the hop's phrase, i.e. q[:spans[0][1]] at hop 1 and q[:start_h] + "<x_{h-1}>'s <noun_h>" later: the hop's phrase
in the possessive form hop 1 has, because the specialists only continue "<E>'s <noun>"; the rewritten question's
"the <noun_h> of <x_{h-1}>" ends at the entity and the writer emits eos there, 3-hop C6 0.000 on 2026-11-01) or
"phrase" (tier 2's c6s: the phrase alone in the specialists' inline format, "<E>'s <noun>", at every hop).

Arms (what crosses each handoff):
  c6        text: the writer's argmax name (tier 2's normalisation: first line, whitespace folded) is substituted
            into the next form as a string and re-tokenised.
  c3argmax  the same tokens spliced into the next reader's input embeddings (one-hot = the reader's own token
            embedding): text through the embeddings; equal to c6 whenever tokenisation is splice-consistent.
  c3soft    at each name position the writer's softmax at temperature T over the name tokens (eos dropped and
            renormalised) mixes the next reader's token embeddings (tier 2's codebook: embed, CIPHER). The phrase
            is replaced by the name positions: tier 2's hide gate held at 1 ("drop": tokens gone, no RoPE gap).
  c6o       landmark: the true intermediates as text (writers still run on the true forms, so their per-hop step
            accuracy is recorded, but their output is not used); a hop past an unknown entity falls back to c6.
  c2        landmark: the final-hop specialist (oracle) alone on the original question.
  shuf      c6 with the writer's handoff deranged across rows at every handoff (seeded); `shuffle=True` applies the
            same derangement to any writer arm.

Splicing a name into token pieces drops one space before the insertion point (the name's first token carries it,
as the writer emitted it after the phrase); the c6 string insert does the same, so the two agree token for token
under a splice-consistent tokenizer (tests) and C3-argmax = C6 is an empirical check on Qwen3 (tier 2's F1).

Confidence (C6-tau, tier 2's `_tier2_a_conf.py` statistics, extended over handoffs): at each emitted name token the
writer's distribution over the name tokens + eos at temperature 1; per row over all handoff tokens: logp_sum (sum
of log max p: the pre-registered C6-tau score), pmax_min, pmax_mean, margin_min (top-1 - top-2 p), neg_ent. A
handoff with no name token gives -inf on every score (tier 2). A row with no handoff (c2, a "none" route at hop 1,
c6o on known rows) gives the neutral values (0, 1, 1, 1, 0). The final reader's first-token logit margin and the
log-probability of its answer tokens are recorded as `final_margin` / `final_logp`.

Routing: the oracle routes a known subject to its owner and an unknown one to a seeded random domain (the abstention
must come from confidence). A trained router outputs "<dk>" or "none"; "none" ends the chain with the answer
"unknown". Per hop the route, its correctness (owner, or "none" for an unknown subject) and the writer's correctness
(name = true bridge) are recorded; `fail` names the first hop that went wrong and how (route, handoff, final, or
unknown = the system did not abstain at the hop whose subject nobody knows).
"""
from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from callosum.data.tier4 import RELATIONS, UNKNOWN
from callosum.eval.scoring import exact_match, normalize_text

ARMS = ("c6", "c3soft", "c3argmax", "c6o", "c2", "shuf")
WRITER_ARMS = ("c6", "c3soft", "c3argmax", "shuf")
SCORES = ("pmax_min", "pmax_mean", "logp_sum", "margin_min", "neg_ent")
NEUTRAL = {"pmax_min": 1.0, "pmax_mean": 1.0, "logp_sum": 0.0, "margin_min": 1.0, "neg_ent": 0.0}
ROUTE = re.compile(r"<d(\d+)>")
ANSWER_SUFFIX = "\nAnswer:"

Piece = "int | torch.Tensor"  # a token id, or a distribution over the name vocabulary (soft token)


# ---------------------------------------------------------------- forms


def name_text(text: str | None) -> str:
    """Tier 2 c6s: the first line, whitespace folded."""
    return " ".join((text or "").strip().split("\n", 1)[0].split())


def phrase_starts(row: dict) -> list[int]:
    """Start of the hop-k phrase, k = 1..H-1 (char offsets that every form shares: the text before is never
    rewritten)."""
    s0 = row["spans"][0][0]
    starts = [s0]
    if row["hops"] == 3:
        starts.append(s0 - len(f"the {RELATIONS[row['relations'][1]][2]} of "))
    return starts


def insert(prefix: str, name: str, suffix: str) -> str:
    """prefix + name + suffix, with the space before the insertion point owned by the name (an empty name leaves
    no double space); for a non-empty name this is the plain concatenation."""
    if prefix.endswith(" "):
        return prefix[:-1] + (" " + name if name else "") + suffix
    return prefix + name + suffix


def form_text(row: dict, k: int, name: str) -> str:
    """The question after k >= 1 substitutions, `name` = the k-th intermediate (= literals[k - 1] for the truth)."""
    q = row["question"]
    return insert(q[:phrase_starts(row)[k - 1]], name, q[row["spans"][0][1]:])


def writer_text(row: dict, h: int, prev: str | None, mode: str) -> str:
    """The hop-h writer's prompt (h = 1..H-1) as text; prev = the (h-1)-th intermediate."""
    q, sp = row["question"], row["spans"][0]
    noun = RELATIONS[row["relations"][h - 1]][2]
    if mode == "phrase":
        return q[sp[0]:sp[1]] if h == 1 else f"{prev}'s {noun}"
    if mode != "prefix":
        raise ValueError(f"writer_prompt {mode!r}: prefix | phrase")
    return q[:sp[1]] if h == 1 else insert(q[:phrase_starts(row)[h - 1]], prev or "", f"'s {noun}")


# ---------------------------------------------------------------- handoffs


@dataclass
class Handoff:
    ids: list[int]                       # the writer's argmax name tokens (eos excluded)
    text: str                            # name_text(decode(ids)), or the true bridge (c6o)
    soft: torch.Tensor | None = None     # (len(ids), n_vocab) at temperature T, eos dropped (c3soft)
    stats: list[dict] = field(default_factory=list)  # per name token: pmax, logp, margin, ent (temperature 1)
    true: bool = False                   # c6o: the true bridge, not the writer's output

    def pieces(self, soft: bool) -> list:
        if soft:
            if self.soft is None:
                raise ValueError("c3soft handoff without a soft distribution")
            return list(self.soft)
        return list(self.ids)


def token_stats(lg: torch.Tensor) -> dict:
    """lg: restricted logits (C,) at one emitted token -> tier 2 a_conf statistics at temperature 1."""
    p = lg.float().softmax(-1)
    top = p.topk(min(2, p.numel())).values
    return {"pmax": top[0].item(), "logp": top[0].clamp_min(1e-12).log().item(),
            "margin": (top[0] - (top[1] if top.numel() > 1 else 0)).item(),
            "ent": -(p * p.clamp_min(1e-12).log()).sum().item()}


def aggregate(handoffs: Sequence[Handoff | None]) -> dict:
    """Row confidence over the writer handoffs (the c6o true bridges and missing hops excluded)."""
    hs = [h for h in handoffs if h is not None and not h.true]
    if not hs:
        return dict(NEUTRAL)
    if any(not h.stats for h in hs):
        return {s: float("-inf") for s in SCORES}
    st = [t for h in hs for t in h.stats]
    return {"pmax_min": min(t["pmax"] for t in st), "pmax_mean": sum(t["pmax"] for t in st) / len(st),
            "logp_sum": sum(t["logp"] for t in st), "margin_min": min(t["margin"] for t in st),
            "neg_ent": -sum(t["ent"] for t in st) / len(st)}


# ---------------------------------------------------------------- model calls


def _embed(model, seqs: Sequence[Sequence], vocab: torch.Tensor | None):
    """Left-padded input embeddings for sequences of pieces; a soft piece is p @ E[vocab] in fp32."""
    E = model.get_input_embeddings().weight
    dev = E.device
    n = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), n, dtype=torch.long)
    mask = torch.zeros(len(seqs), n, dtype=torch.long)
    pos, soft = [], []
    for b, s in enumerate(seqs):
        off = n - len(s)
        mask[b, off:] = 1
        for j, x in enumerate(s):
            if isinstance(x, torch.Tensor):
                pos.append((b, off + j))
                soft.append(x)
            else:
                ids[b, off + j] = int(x)
    emb = E[ids.to(dev)]
    if soft:
        if vocab is None:
            raise ValueError("soft pieces need the name vocabulary")
        mix = torch.stack(soft).to(dev, torch.float32) @ E[vocab.to(dev)].float()
        bi, pj = zip(*pos)
        emb[list(bi), list(pj)] = mix.to(E.dtype)
    return emb, mask.to(dev)


def _step(model, emb, mask, pos, cache):
    out = model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True)
    return out.logits[:, -1].float(), out.past_key_values


@torch.no_grad()
def greedy(model, seqs: Sequence[Sequence], steps: int, eos: int, allowed: torch.Tensor | None = None,
           vocab: torch.Tensor | None = None) -> tuple[list[list[int]], list[list[torch.Tensor]], list[float]]:
    """Greedy decoding from embedded piece sequences with a KV cache. `allowed` restricts each decision to those
    token ids (tier 2's step vocabulary). -> per row the emitted tokens (eos excluded) and, per emitted token,
    the logits it was decided on (restricted to `allowed` when given), on the CPU in fp32; and per row the
    first decision's top-1 - top-2 logit margin (whatever it emitted, eos included)."""
    emb, mask = _embed(model, seqs, vocab)
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    logits, cache = _step(model, emb, mask, pos, None)
    E = model.get_input_embeddings().weight
    al = None if allowed is None else allowed.to(logits.device)
    toks: list[list[int]] = [[] for _ in seqs]
    lgs: list[list[torch.Tensor]] = [[] for _ in seqs]
    alive = [True] * len(seqs)
    last = pos[:, -1:]
    margins: list[float] = []
    for t in range(steps):
        lg = logits if al is None else logits[:, al]
        if t == 0:
            top = lg.topk(min(2, lg.shape[-1]), -1).values
            margins = (top[:, 0] - top[:, -1]).tolist()
        pick = lg.argmax(-1)
        nxt = pick if al is None else al[pick]
        for b, (x, keep) in enumerate(zip(nxt.tolist(), alive)):
            if not keep:
                continue
            if x == eos:
                alive[b] = False
                continue
            toks[b].append(x)
            lgs[b].append(lg[b].cpu())
        if t == steps - 1 or not any(alive):
            break
        feed = torch.where(torch.tensor(alive, device=nxt.device), nxt, torch.full_like(nxt, eos))
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        last = last + 1
        logits, cache = _step(model, E[feed][:, None], mask, last, cache)
    return toks, lgs, margins


# ---------------------------------------------------------------- routers


def parse_route(text: str | None, n: int) -> int | None:
    """"<dk>" with k < n -> k; "none", or anything else, -> None (the chain answers "unknown")."""
    m = ROUTE.search(text or "")
    return int(m.group(1)) if m and int(m.group(1)) < n else None


def oracle_route(row: dict, hop: int, n: int, seed: int) -> int:
    """The owner of the hop's subject; an unknown subject goes to a seeded random domain."""
    owners = row.get("owners") or []
    k = owners[hop - 1] if hop - 1 < len(owners) else None
    if k is not None:
        return int(k)
    return random.Random(f"{seed}:{row['id']}:{hop}").randrange(n)


class Router:
    """A trained router (callosum.data.tier4 router rows: "<q>\\nAnswer:" -> " <dk>" | " none")."""

    def __init__(self, model, tok, n: int, max_new_tokens: int = 8):
        self.model, self.tok, self.n, self.max_new = model, tok, n, max_new_tokens

    def route(self, questions: Sequence[str], batch: int) -> tuple[list[int | None], list[str]]:
        out, raw = [], []
        for i in range(0, len(questions), batch):
            seqs = [_ids(self.tok, q + ANSWER_SUFFIX) for q in questions[i:i + batch]]
            toks, _, _ = greedy(self.model, seqs, self.max_new, self.tok.eos_token_id)
            texts = [self.tok.decode(t, skip_special_tokens=True) for t in toks]
            raw += texts
            out += [parse_route(t, self.n) for t in texts]
        return out, raw


def _ids(tok, text: str) -> list[int]:
    return list(tok(text, add_special_tokens=False)["input_ids"]) if text else []


# ---------------------------------------------------------------- the executor


SOFT_MODES = ("mix", "tailperm", "tailflat")


def soft_transform(p: torch.Tensor, mode: str, gen: torch.Generator | None = None) -> torch.Tensor:
    """Entropy-against-identity diagnostic on the soft handoff (reviewer request, 2026-11-28). `p` = (positions,
    vocab) rows summing to 1. Every mode keeps each row's top-1 token and its mass:
      mix       unchanged (the c3soft arm);
      tailperm  the other tokens' masses are permuted at random among the other tokens: the same entropy and the
                same sorted profile, the identity of the alternatives destroyed;
      tailflat  the other tokens share the remaining mass equally: the alternatives' identity and profile both gone,
                only the top-1 mass (how unsure the writer was) left.
    """
    if mode == "mix" or p.numel() == 0 or p.shape[-1] < 3:
        return p
    q = p.clone()
    v = p.shape[-1]
    for r in range(p.shape[0]):
        top = int(p[r].argmax())
        rest = torch.cat([torch.arange(top), torch.arange(top + 1, v)])
        if mode == "tailperm":
            q[r, rest] = p[r, rest][torch.randperm(v - 1, generator=gen)].to(q.dtype)
        else:
            q[r, rest] = (1.0 - p[r, top]) / (v - 1)
    return q


@dataclass
class ExecConfig:
    n: int
    arm: str
    temp: float = 1.0                 # c3soft: the writer's softmax temperature
    soft_mode: str = "mix"            # c3soft diagnostic (2026-11-28): mix | tailperm | tailflat, see `soft_transform`
    steps: int = 4                    # writer name steps (tier 4 names are 1-4 tokens)
    writer_prompt: str = "prefix"     # prefix | phrase
    shuffle: bool = False             # derange the handoffs across rows at every handoff (arm shuf: c6 + this)
    writer_unknown: bool = False      # a writer name "unknown" ends the chain with the answer "unknown"
    seed: int = 0
    max_new_tokens: int = 12
    batch: int = 64

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm {self.arm!r} not in {ARMS}")
        if self.writer_prompt not in ("prefix", "phrase"):
            raise ValueError("writer_prompt: prefix | phrase")
        if self.temp <= 0:
            raise ValueError("temp > 0")
        if self.soft_mode not in SOFT_MODES:
            raise ValueError(f"soft_mode {self.soft_mode!r} not in {SOFT_MODES}")


class Executor:
    """specialists[k] = domain k's frozen model (N of them); `vocab` = the writer step vocabulary (entity-name
    token ids; None = unrestricted, c6 only); router None = the oracle."""

    def __init__(self, specialists: Sequence, tok, vocab: Sequence[int] | None, router: Router | None = None):
        self.specs = list(specialists)
        self.tok = tok
        self.eos = tok.eos_token_id
        self.vocab = None if vocab is None else torch.tensor(list(vocab), dtype=torch.long)
        self.allowed = None if vocab is None else torch.tensor(list(vocab) + [self.eos], dtype=torch.long)
        self.router = router

    def _gen(self, cfg: ExecConfig) -> torch.Generator:
        if getattr(self, "_soft_gen_seed", None) != cfg.seed:
            self._soft_gen, self._soft_gen_seed = torch.Generator().manual_seed(cfg.seed), cfg.seed
        return self._soft_gen

    # -- one hop, grouped by routed specialist
    def _write(self, jobs: list[tuple[int, list]], cfg: ExecConfig) -> list[Handoff]:
        out: list[Handoff | None] = [None] * len(jobs)
        for k in sorted({j[0] for j in jobs}):
            idx = [i for i, j in enumerate(jobs) if j[0] == k]
            for c in range(0, len(idx), cfg.batch):
                part = idx[c:c + cfg.batch]
                toks, lgs, _ = greedy(self.specs[k], [jobs[i][1] for i in part], cfg.steps, self.eos,
                                      self.allowed, self.vocab)
                for i, t, lg in zip(part, toks, lgs):
                    soft = None
                    if cfg.arm == "c3soft":
                        p = torch.stack(lg).div(cfg.temp).softmax(-1)[:, :-1] if lg else torch.zeros(0, len(self.vocab))
                        soft = soft_transform(p / p.sum(-1, keepdim=True).clamp_min(1e-12), cfg.soft_mode, self._gen(cfg))
                    out[i] = Handoff(t, name_text(self.tok.decode(t, skip_special_tokens=True)), soft,
                                     [token_stats(x) for x in lg])
        return out  # type: ignore[return-value]

    def _answer(self, jobs: list[tuple[int, list]], cfg: ExecConfig) -> list[tuple[str, float, float]]:
        out: list = [None] * len(jobs)
        for k in sorted({j[0] for j in jobs}):
            idx = [i for i, j in enumerate(jobs) if j[0] == k]
            for c in range(0, len(idx), cfg.batch):
                part = idx[c:c + cfg.batch]
                toks, lgs, margins = greedy(self.specs[k], [jobs[i][1] for i in part], cfg.max_new_tokens,
                                            self.eos, None, self.vocab)
                for i, t, lg, margin in zip(part, toks, lgs, margins):
                    lp = sum(x.log_softmax(-1)[tt].item() for x, tt in zip(lg, t))
                    out[i] = (self.tok.decode(t, skip_special_tokens=True), margin, lp)
        return out

    def _route(self, rows: list[dict], hop: int, texts: list[str], cfg: ExecConfig) -> tuple[list, list]:
        if self.router is None or cfg.arm == "c2":
            return [oracle_route(r, hop, cfg.n, cfg.seed) for r in rows], [None] * len(rows)
        return self.router.route(texts, cfg.batch)

    # -- inputs per arm
    def _soft(self, cfg: ExecConfig) -> bool:
        return cfg.arm == "c3soft"

    def _tokens(self, cfg: ExecConfig) -> bool:
        return cfg.arm in ("c3soft", "c3argmax")

    def _writer_input(self, row: dict, h: int, prev: Handoff | None, cfg: ExecConfig) -> list:
        if not self._tokens(cfg) or prev is None or prev.true:
            return _ids(self.tok, writer_text(row, h, prev.text if prev else None, cfg.writer_prompt))
        if cfg.writer_prompt == "phrase":
            noun = RELATIONS[row["relations"][h - 1]][2]
            return prev.pieces(self._soft(cfg)) + _ids(self.tok, f"'s {noun}")
        noun = RELATIONS[row["relations"][h - 1]][2]
        return self._splice(row["question"][:phrase_starts(row)[h - 1]], prev, f"'s {noun}", cfg)

    def _splice(self, pre: str, name: Handoff, post: str, cfg: ExecConfig) -> list:
        pre = pre[:-1] if pre.endswith(" ") else pre
        return _ids(self.tok, pre) + name.pieces(self._soft(cfg)) + _ids(self.tok, post)

    def _reader_input(self, row: dict, prev: Handoff | None, cfg: ExecConfig) -> list:
        H = row["hops"]
        if cfg.arm == "c2" or prev is None:
            return _ids(self.tok, row["question"] + ANSWER_SUFFIX)
        if not self._tokens(cfg) or prev.true:
            return _ids(self.tok, form_text(row, H - 1, prev.text) + ANSWER_SUFFIX)
        q = row["question"]
        return self._splice(q[:phrase_starts(row)[H - 2]], prev, q[row["spans"][0][1]:] + ANSWER_SUFFIX, cfg)

    # -- the chain
    def run(self, rows: Sequence[dict], cfg: ExecConfig) -> list[dict]:
        rows = list(rows)
        out: list[dict] = []
        step = max(2, cfg.batch)
        for c in range(0, len(rows), step):
            chunk = rows[c:c + step]
            if len(chunk) == 1 and out and c:  # never a one-row chunk (a derangement needs two)
                chunk = rows[c - 1:c + 1]
                out.pop()
            out += self._run_chunk(chunk, cfg, c)
        return out

    def _run_chunk(self, rows: list[dict], cfg: ExecConfig, offset: int) -> list[dict]:
        shuffle = cfg.shuffle or cfg.arm == "shuf"
        rng = random.Random(f"{cfg.seed}:shuffle:{offset}")
        st = [{"routes": [], "route_raw": [], "route_ok": [], "names": [], "name_ok": [], "hop_scores": [],
               "handoffs": [], "pred": None, "final_margin": float("nan"), "final_logp": float("nan"),
               "stopped": None, "shuffled": []} for _ in rows]
        if cfg.arm == "c2":
            ks = [oracle_route(r, r["hops"], cfg.n, cfg.seed) for r in rows]
            res = self._answer([(k, self._reader_input(r, None, cfg)) for k, r in zip(ks, rows)], cfg)
            for s, r, k, (txt, m, lp) in zip(st, rows, ks, res):
                s.update(pred=txt, final_margin=m, final_logp=lp, routes=[None] * (r["hops"] - 1) + [k],
                         route_ok=[None] * (r["hops"] - 1) + [_route_ok(r, r["hops"], k)])
            return [self._record(r, s, cfg) for r, s in zip(rows, st)]
        for h in range(1, max(r["hops"] for r in rows) + 1):
            act = [i for i, r in enumerate(rows) if h <= r["hops"] and st[i]["stopped"] is None]
            if not act:
                break
            texts = [rows[i]["question"] if h == 1 else form_text(rows[i], h - 1, st[i]["handoffs"][-1].text)
                     for i in act]
            ks, raw = self._route([rows[i] for i in act], h, texts, cfg)
            go = []
            for i, k, rw in zip(act, ks, raw):
                s, r = st[i], rows[i]
                s["routes"].append("none" if k is None else k)
                s["route_raw"].append(rw)
                s["route_ok"].append(_route_ok(r, h, k))
                if k is None:
                    s["stopped"], s["pred"] = f"route-none@{h}", UNKNOWN
                else:
                    go.append((i, k))
            wr = [(i, k) for i, k in go if h < rows[i]["hops"]]
            fin = [(i, k) for i, k in go if h == rows[i]["hops"]]
            if wr:
                prev = {i: (st[i]["handoffs"][-1] if h > 1 else None) for i, _ in wr}
                hs = self._write([(k, self._writer_input(rows[i], h, prev[i], cfg)) for i, k in wr], cfg)
                for (i, _), ho in zip(wr, hs):
                    r, s = rows[i], st[i]
                    truth = (r.get("bridges") or [None] * h)[h - 1]
                    s["names"].append(ho.text)
                    s["name_ok"].append(None if truth is None else exact_match(ho.text, truth))
                    s["hop_scores"].append({**aggregate([ho]), "n_tokens": len(ho.ids)})
                    if cfg.arm == "c6o" and truth is not None:
                        ho = Handoff(_ids(self.tok, " " + truth), truth, true=True)
                    s["handoffs"].append(ho)
                if shuffle:
                    self._derange([i for i, _ in wr], st, rng)
                if cfg.writer_unknown:
                    for i, _ in wr:
                        if normalize_text(st[i]["handoffs"][-1].text) == UNKNOWN:
                            st[i]["stopped"], st[i]["pred"] = f"writer-unknown@{h}", UNKNOWN
            if fin:
                res = self._answer([(k, self._reader_input(rows[i], st[i]["handoffs"][-1] if h > 1 else None, cfg))
                                    for i, k in fin], cfg)
                for (i, _), (txt, m, lp) in zip(fin, res):
                    st[i].update(pred=txt, final_margin=m, final_logp=lp)
        return [self._record(r, s, cfg) for r, s in zip(rows, st)]

    def _derange(self, idx: list[int], st: list[dict], rng: random.Random) -> None:
        """Each row in idx receives another row's latest handoff (a derangement); one row cannot be deranged."""
        if len(idx) < 2:
            for i in idx:
                st[i]["shuffled"].append(False)
            return
        perm = list(range(len(idx)))
        while any(a == b for a, b in enumerate(perm)):
            rng.shuffle(perm)
        hs = [st[i]["handoffs"][-1] for i in idx]
        for a, b in enumerate(perm):
            st[idx[a]]["handoffs"][-1] = hs[b]
            st[idx[a]]["shuffled"].append(True)

    def _record(self, r: dict, s: dict, cfg: ExecConfig) -> dict:
        pred = s["pred"]
        correct = exact_match(pred, r["answer"])
        sc = aggregate(s["handoffs"]) if cfg.arm != "c2" else dict(NEUTRAL)
        if s["stopped"] and s["stopped"].startswith("route-none"):
            s["final_margin"] = float("inf")
            s["final_logp"] = 0.0
        return {"id": r["id"], "keys": [r.get("subject")], "hops": r["hops"], "answer": r["answer"], "pred": pred,
                "correct": int(correct), "owners": r.get("owners"), "unknown_hop": r.get("unknown_hop"),
                "unknown_kind": r.get("unknown_kind"), "routes": s["routes"],
                "route_raw": s["route_raw"] if any(x is not None for x in s["route_raw"]) else None,
                "route_ok": s["route_ok"], "names": s["names"], "name_ok": s["name_ok"],
                "hop_scores": s["hop_scores"], "scores": {**sc, "final_margin": s["final_margin"],
                                                          "final_logp": s["final_logp"]},
                "stopped": s["stopped"], "shuffled": s["shuffled"] or None,
                "fail": first_fail(r, s["route_ok"], s["name_ok"], correct, cfg.arm)}


def _route_ok(row: dict, hop: int, k: int | None) -> bool:
    owners = row.get("owners") or []
    truth = owners[hop - 1] if hop - 1 < len(owners) else None
    k = None if k == "none" else k
    return k is None if truth is None else k == truth


def first_fail(row: dict, route_ok: list, name_ok: list, correct: bool, arm: str = "c6") -> dict | None:
    """The first hop that went wrong: kind route (wrong specialist), handoff (the writer's name is not the true
    bridge), final (the final specialist's answer is wrong), unknown (the hop's subject is unknown to the N-world
    and the system did not answer "unknown"). None when nothing failed. c6o's handoffs are the truth, so only its
    routes and final answer can fail; c2 has only a final hop."""
    H, uh = row["hops"], row.get("unknown_hop")
    if arm == "c2":
        return None if correct else {"hop": uh or H, "kind": "unknown" if uh else "final"}
    for h in range(1, len(route_ok) + 1):
        if uh is not None and h == uh:
            return None if correct else {"hop": h, "kind": "unknown"}
        if route_ok[h - 1] is False:
            return {"hop": h, "kind": "route"}
        if h < H and arm not in ("c6o", "c2") and h - 1 < len(name_ok) and name_ok[h - 1] is False:
            return {"hop": h, "kind": "handoff"}
    if uh is not None and uh > len(route_ok):  # stopped before reaching the unknown hop
        return None if correct else {"hop": len(route_ok), "kind": "unknown"}
    return None if correct else {"hop": H, "kind": "final"}


# ---------------------------------------------------------------- summaries


def summarise(recs: Sequence[dict]) -> dict:
    """Accuracy, per-hop routing and writer accuracy, the first-failure split, accuracy by hops and unknown hop."""
    n = len(recs)
    out: dict = {"n": n, "accuracy": round(sum(r["correct"] for r in recs) / n, 4) if n else 0.0}
    H = max((r["hops"] for r in recs), default=0)
    route, writer = {}, {}
    for h in range(1, H + 1):
        ok = [r["route_ok"][h - 1] for r in recs if len(r["route_ok"]) >= h and r["route_ok"][h - 1] is not None]
        if ok:
            route[f"hop{h}"] = {"n": len(ok), "top1": round(sum(ok) / len(ok), 4)}
        wo = [r["name_ok"][h - 1] for r in recs if len(r["name_ok"]) >= h and r["name_ok"][h - 1] is not None]
        if wo:
            writer[f"hop{h}"] = {"n": len(wo), "acc": round(sum(wo) / len(wo), 4)}
    out["route"], out["writer"] = route, writer
    out["fail"] = dict(sorted(Counter(f"hop{r['fail']['hop']}:{r['fail']['kind']}" for r in recs if r["fail"]
                                      and not r["correct"]).items()))
    out["fail_kind"] = dict(sorted(Counter(r["fail"]["kind"] for r in recs if r["fail"] and not r["correct"]).items()))
    groups: dict[str, list[int]] = {}
    for r in recs:
        groups.setdefault(f"hops{r['hops']}", []).append(r["correct"])
        groups.setdefault(f"unknown_hop{r['unknown_hop']}" if r["unknown_hop"] else "known", []).append(r["correct"])
    out["by"] = {k: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)} for k, v in sorted(groups.items())}
    sh = [x for r in recs for x in (r.get("shuffled") or [])]
    if sh:
        out["shuffled_frac"] = round(sum(sh) / len(sh), 4)
    return out


def error_split(oracle: Sequence[dict], routed: Sequence[dict]) -> dict:
    """Plan "Routing": handoff error = 1 - acc(oracle); routing error = acc(oracle) - acc(router), on the same rows."""
    ro = {r["id"]: r for r in routed}
    pairs = [(o, ro[o["id"]]) for o in oracle if o["id"] in ro]
    if not pairs:
        return {"n": 0}
    ao = sum(o["correct"] for o, _ in pairs) / len(pairs)
    ar = sum(r["correct"] for _, r in pairs) / len(pairs)
    return {"n": len(pairs), "acc_oracle": round(ao, 4), "acc_router": round(ar, 4),
            "handoff_error": round(1 - ao, 4), "routing_error": round(ao - ar, 4),
            "routing_share_of_errors": round((ao - ar) / (1 - ar), 4) if ar < 1 else None}


def name_vocab(tok, entities: Sequence[dict], unknown: bool = False) -> list[int]:
    """Sorted token ids of every entity name as it follows a space (every pool: any entity can be a handoff), plus
    " unknown"'s tokens when `unknown`."""
    ids: set[int] = set()
    for e in entities:
        ids.update(_ids(tok, " " + e["name"]))
    if unknown:
        ids.update(_ids(tok, " " + UNKNOWN))
    return sorted(ids)


def preds_tag(arm: str, n: int, router_tag: str, temp: float | None = None, shuffle: bool = False) -> str:
    """File stem shared by the compose and risk-coverage scripts: <arm>[-t<T>][-shuf]-<router>-n<N> (c2 is always
    the oracle's)."""
    t = f"-t{temp:g}" if arm == "c3soft" and temp is not None else ""
    s = "-shuf" if shuffle and arm != "shuf" else ""
    return f"{arm}{t}{s}-{'oracle' if arm == 'c2' else router_tag}-n{n}"
