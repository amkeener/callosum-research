"""N-best whole candidates on the tier 4 chain executor (plan-adw-channel-options, E1). Eval only: nothing trains.

The soft handoff (c3soft) blends pieces of different names position by position. Here the writer's top k COMPLETE
names cross the handoff with their probabilities, so the alternatives stay intact. Built on `callosum.eval.chain`
without editing it: `NBestExecutor` runs the chain exactly as arm c3argmax (routes, greedy writers, confidence
scores) and replaces only what the final reader is given. Every rule below is pre-registered in
`experiments/tier4/README.md` ("N-best whole candidates: pre-registration").

Candidates (`beam`, `NBestExecutor._candidates`)
  Beam search of width 4 over the writer's step vocabulary (entity-name tokens + eos, `steps` name tokens at most,
  temperature 1), from the same prompt the greedy writer read. A hypothesis is complete when it emits eos (the eos
  log-probability is part of its score) or holds `steps` name tokens (no eos term, as the greedy writer stops there).
  Its score is the sum of the restricted log-probabilities of its tokens. Pruning keeps the best 4 of (complete so
  far + expansions) at every step.
  Candidate 1 is always the greedy writer's name (the name c6 / c3argmax send): its path is kept in the beam even
  if it would be pruned, and it stays first even if another hypothesis scores higher. Candidates 2..k are the best
  other complete hypotheses by score, skipping the empty name and any name whose text equals an earlier candidate.
  A row can have fewer than k candidates; the arms then use what exists.
  Weights: softmax of the k scores (probabilities renormalised over the k that are used).

More than one handoff (3-hop chains): n-best on the LAST handoff only. Earlier handoffs cross as the argmax tokens
  (c3argmax). The final hop is routed from the argmax name as text (the executor's rule), and that one specialist
  reads every candidate.

Arms (what the final reader gets at the last handoff)
  k1               one candidate through the n-best code path. Must equal c3argmax exactly (tests).
  nbest-marginal   k reader passes, candidate c spliced as tokens (as c3argmax). The answer distribution is the
                   mixture of the k passes as distributions over answer SEQUENCES:
                       p(y) = sum_c w_c p_c(y).
                   Decoding is greedy on that mixture: at step t the next-token distribution is
                       p(y_t | y_<t) = sum_c w_c(t) p_c(y_t | y_<t),   w_c(t) proportional to w_c p_c(y_<t),
                   every pass is fed the token the mixture chose, and the weights are updated by Bayes' rule after
                   each emitted token (`mixture_decode`). At the first token this is the plain probability-weighted
                   mixture. Stops at eos or `max_new_tokens`.
  nbest-embed      one pass; one span. Candidates are aligned from the left, token position by token position.
                   Position i is part of the span while the candidates that have a token at i hold at least half
                   of the weight (the span's length is the weighted-majority length: candidate 1's length whenever
                   its weight is above 0.5). The embedding at position i is the weighted sum of the token
                   embeddings at i of the candidates that have a token there, their weights renormalised to sum
                   to 1; a shorter candidate contributes nothing after its last token and a longer one's tokens
                   beyond the span are dropped.
  nbest-text       one pass; the string "<name 1> (<w 1>) or <name 2> (<w 2>)[ or <name 3> (<w 3>)]", weights with
                   two decimals, replaces the phrase as text and is re-tokenised (as c6). One candidate: the name.
  shuffled alternatives (any arm, `Arm.shuffle_seed`): candidates 2..k are another row's candidates 2..k, the
                   row's own candidate 1 and its own k weights kept. Donors: a derangement (a row never donates to
                   itself) among the rows of one reader call that have at least k candidates, seeded by
                   "<seed>:nbest-alt:<k>:<first row id of the call>"; a call with one such row leaves it unshuffled
                   (`shuffled: false` in its record).

Scores recorded per row, in the row format of `_tier4_compose.py` (so `_tier4_risk_coverage.py` reads them):
  scores.pmax_min / pmax_mean / logp_sum / margin_min / neg_ent   the WRITER's confidence over every handoff, from
                   the greedy writer: identical to c3argmax's and c6's (C6-tau's gate is logp_sum).
  scores.final_margin   single-pass arms: the reader's first-decision top-1 - top-2 logit margin (chain.py's).
                   nbest-marginal with more than one candidate: top-1 - top-2 of the MIXTURE's log-probabilities at
                   the first answer token ("the mixture's margin"). For one pass the two are the same quantity
                   (a logit margin equals a log-probability margin).
  scores.final_logp     the log-probability of the emitted answer tokens (eos excluded), under the mixture for
                   nbest-marginal: log sum_c w_c p_c(answer).
  scores.nbest_w1       candidate 1's weight among the used candidates (descriptive; not a pre-registered gate).
  nbest            {arm, k, cands (up to kmax: name, logp, n_tokens), used, w, gold (the true bridge at the last
                   handoff), gold_rank (its index among cands, or null), shuffled, post (nbest-marginal: the
                   weights after the answer was emitted)}; null when the chain stopped before the final hop.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from callosum.eval.chain import (
    ANSWER_SUFFIX,
    ExecConfig,
    Executor,
    Handoff,
    _embed,
    _ids,
    _step,
    first_fail,
    form_text,
    name_text,
    phrase_starts,
)
from callosum.eval.scoring import exact_match

WIDTH = 4
KS = (2, 3)
MODES = ("marginal", "embed", "text")
BASE_ARM = "c3argmax"


@dataclass(frozen=True)
class Arm:
    mode: str                        # k1 | marginal | embed | text
    k: int = 1
    shuffle_seed: int | None = None  # shuffled-alternatives control (seed of the derangement)

    def __post_init__(self):
        if self.mode == "k1":
            if self.k != 1 or self.shuffle_seed is not None:
                raise ValueError("k1 takes one candidate and no shuffle")
        elif self.mode not in MODES or self.k < 2:
            raise ValueError(f"arm {self.mode!r} k={self.k}: mode in {MODES} with k >= 2, or k1")

    @property
    def tag(self) -> str:
        if self.mode == "k1":
            return "nbest-k1"
        s = "" if self.shuffle_seed is None else f"-shufalt{self.shuffle_seed}"
        return f"nbest-{self.mode}-k{self.k}{s}"


def arm_set(ks: Sequence[int] = KS, shuffle_seeds: Sequence[int] = (), modes: Sequence[str] = MODES) -> list[Arm]:
    """k1, every mode at every k, then their shuffled-alternatives controls per seed."""
    arms = [Arm("k1")] + [Arm(m, k) for m in modes for k in ks]
    return arms + [Arm(m, k, s) for s in shuffle_seeds for m in modes for k in ks]


def preds_stem(arm: Arm, n: int, router_tag: str) -> str:
    """File stem in chain.preds_tag's pattern: <arm>-<router>-n<N>."""
    return f"{arm.tag}-{router_tag}-n{n}"


@dataclass
class Candidate:
    ids: list[int]   # name tokens (eos excluded)
    text: str        # name_text(decode(ids))
    logp: float      # beam score: restricted log-probability of the tokens (+ eos when it ended on eos)


@dataclass
class Hyp:
    ids: list[int]
    logp: float
    done: bool = False
    forced: bool = False   # the greedy writer's path


def weights(logps: Sequence[float]) -> list[float]:
    """Probabilities renormalised over the candidates used (softmax of the beam scores)."""
    if not logps:
        return []
    m = max(logps)
    e = [math.exp(x - m) for x in logps]
    z = sum(e)
    return [x / z for x in e]


# ---------------------------------------------------------------- beam search


@torch.no_grad()
def beam(model, seqs: Sequence[Sequence], forced: Sequence[Sequence[int]], steps: int, eos: int,
         allowed: torch.Tensor, vocab: torch.Tensor | None = None, width: int = WIDTH,
         batch: int = 128) -> list[list[Hyp]]:
    """Beam search over `allowed` (the step vocabulary with eos) after each prompt in `seqs` (piece sequences).
    -> per row its complete hypotheses, best first. `forced[b]` = the greedy writer's tokens: that path is always
    kept and is flagged `forced` (it ends on eos when shorter than `steps`). No KV cache: every step re-reads
    prompt + hypothesis, which is cheap at 4 steps and needs no cache reordering."""
    al = allowed.cpu()
    al_list = al.tolist()
    if eos not in al_list:
        raise ValueError("beam: `allowed` must contain eos")
    live: list[list[Hyp]] = [[Hyp([], 0.0, forced=True)] for _ in seqs]
    done: list[list[Hyp]] = [[] for _ in seqs]
    for t in range(steps):
        flat = [(b, h) for b, hs in enumerate(live) for h in hs]
        if not flat:
            break
        lps: list[torch.Tensor] = []
        for c in range(0, len(flat), batch):
            part = flat[c:c + batch]
            emb, mask = _embed(model, [list(seqs[b]) + h.ids for b, h in part], vocab)
            pos = (mask.cumsum(1) - 1).clamp_min(0)
            logits, _ = _step(model, emb, mask, pos, None)
            lps += list(logits[:, al.to(logits.device)].log_softmax(-1).cpu())
        pools: list[list[Hyp]] = [list(d) for d in done]
        for (b, h), lp in zip(flat, lps):
            want = None
            if h.forced:
                want = forced[b][len(h.ids)] if len(h.ids) < len(forced[b]) else eos
            top = lp.topk(min(width, lp.numel()))
            picks = {al_list[j]: v for v, j in zip(top.values.tolist(), top.indices.tolist())}
            if want is not None and want not in picks:
                picks[want] = lp[al_list.index(want)].item()
            for tok, v in picks.items():
                end = tok == eos
                pools[b].append(Hyp(h.ids if end else h.ids + [tok], h.logp + v, done=end,
                                    forced=h.forced and tok == want))
        for b, pool in enumerate(pools):
            pool.sort(key=lambda h: (-h.logp, h.ids))
            keep = pool[:width] + [h for h in pool[width:] if h.forced]
            if t == steps - 1:
                for h in keep:
                    h.done = True
            done[b] = [h for h in keep if h.done]
            live[b] = [h for h in keep if not h.done]
    return done


# ---------------------------------------------------------------- the mixture of k reader passes


def mixture_logprobs(lps: torch.Tensor, lw: torch.Tensor) -> torch.Tensor:
    """lps (B, S, V) per-pass log-probabilities, lw (B, S) log weights summing to 1 in probability (-inf = an
    absent slot) -> (B, V) log of the probability-weighted mixture."""
    return (lps + lw[:, :, None]).logsumexp(1)


@torch.no_grad()
def mixture_decode(model, streams: Sequence[Sequence[Sequence]], logw: torch.Tensor, max_new: int, eos: int,
                   vocab: torch.Tensor | None = None):
    """Greedy decoding of the mixture of S reader passes (module docstring, nbest-marginal). streams[c][b] = the
    reader's piece sequence for row b with candidate c; logw (B, S) = log weights (-inf for an absent slot; its
    stream can be any valid input). -> per row: the emitted tokens (eos excluded), the first decision's top-1 -
    top-2 margin of the mixture's log-probabilities, the mixture's log-probability of the emitted tokens, and the
    weights after the last emitted token."""
    E = model.get_input_embeddings().weight
    state = []
    for seqs in streams:
        emb, mask = _embed(model, seqs, vocab)
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        logits, cache = _step(model, emb, mask, pos, None)
        state.append([logits, cache, mask, pos[:, -1:]])
    dev = state[0][0].device
    n = len(streams[0])
    lw = logw.to(dev, torch.float32)
    lw = lw - lw.logsumexp(-1, keepdim=True)
    toks: list[list[int]] = [[] for _ in range(n)]
    logps = [0.0] * n
    alive = [True] * n
    margins: list[float] = []
    for t in range(max_new):
        lps = torch.stack([s[0].log_softmax(-1) for s in state], 1)
        mix = mixture_logprobs(lps, lw)
        if t == 0:
            top = mix.topk(min(2, mix.shape[-1]), -1).values
            margins = (top[:, 0] - top[:, -1]).tolist()
        pick = mix.argmax(-1)
        step_lp = mix.gather(1, pick[:, None])[:, 0].tolist()
        for b, x in enumerate(pick.tolist()):
            if not alive[b]:
                continue
            if x == eos:
                alive[b] = False
                continue
            toks[b].append(x)
            logps[b] += step_lp[b]
        keep = torch.tensor(alive, device=dev)
        new = lw + lps.gather(2, pick[:, None, None].expand(-1, lps.shape[1], 1))[:, :, 0]
        lw = torch.where(keep[:, None], new - new.logsumexp(-1, keepdim=True), lw)
        del lps, mix
        if t == max_new - 1 or not any(alive):
            break
        feed = torch.where(keep, pick, torch.full_like(pick, eos))
        for s in state:
            s[2] = torch.cat([s[2], torch.ones_like(s[2][:, :1])], 1)
            s[3] = s[3] + 1
            s[0], s[1] = _step(model, E[feed][:, None], s[2], s[3], s[1])
    return toks, margins, logps, lw.exp().tolist()


# ---------------------------------------------------------------- the executor


@dataclass
class _Job:
    row: dict
    prev: Handoff | None
    base: list   # c3argmax's reader input (unused except when there is no handoff)


def nbest_text(names: Sequence[str], w: Sequence[float]) -> str:
    """The nbest-text handoff string: "<name> (<w>) or <name> (<w>) ..."; one candidate: the name alone."""
    if len(names) == 1:
        return names[0]
    return " or ".join(f"{x} ({p:.2f})" for x, p in zip(names, w))


class NBestExecutor(Executor):
    """`run_arms` runs the chain once as c3argmax up to the final hop, beam-searches the last handoff, and answers
    once per arm. `run` (inherited) with no arms set is the plain executor."""

    _arms: list[Arm] | None = None

    def run_arms(self, rows: Sequence[dict], cfg: ExecConfig, arms: Sequence[Arm], kmax: int | None = None,
                 width: int = WIDTH) -> dict[str, list[dict]]:
        """-> {arm.tag: one record per row}. cfg.arm must be c3argmax (the chain every n-best arm shares)."""
        if cfg.arm != BASE_ARM or cfg.shuffle or cfg.writer_unknown:
            raise ValueError("n-best runs on the c3argmax chain, no handoff shuffle, no writer-unknown")
        if self.vocab is None:
            raise ValueError("n-best needs the writer step vocabulary")
        arms = list(arms)
        if not any(a.mode == "k1" for a in arms):
            arms = [Arm("k1"), *arms]
        rows = list(rows)
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("row ids must be unique")
        self._arms, self._stash, self._width = arms, {}, width
        self._kmax = max([kmax or 1] + [a.k for a in arms])
        try:
            base = self.run(rows, cfg)
        finally:
            self._arms = None
        out: dict[str, list[dict]] = {a.tag: [] for a in arms}
        for r, rec in zip(rows, base):
            per = self._stash.get(r["id"])
            for a in arms:
                out[a.tag].append(self._arm_record(r, rec, per, a))
        return out

    # -- hooks into the chain (chain.py is not edited)
    def _write(self, jobs, cfg):
        hs = super()._write(jobs, cfg)
        if self._arms is not None:
            for (k, seq), ho in zip(jobs, hs):
                ho.nbest_src = (k, seq)   # the writer and its prompt, for the beam at the last handoff
        return hs

    def _reader_input(self, row, prev, cfg):
        base = super()._reader_input(row, prev, cfg)
        return base if self._arms is None else _Job(row, prev, base)

    def _answer(self, jobs, cfg):
        if self._arms is None or not jobs or not isinstance(jobs[0][1], _Job):
            return super()._answer(jobs, cfg)
        ks = [k for k, _ in jobs]
        pay = [p for _, p in jobs]
        cands = self._candidates(pay, cfg)
        k1 = None
        for arm in self._arms:
            used, shuffled = self._used(pay, cands, arm)
            ws = [weights([c.logp for c in own[:len(u)]]) for own, u in zip(cands, used)]
            res = self._arm_answer(ks, pay, used, ws, arm, cfg)
            for p, own, u, w, sh, (txt, margin, lp, post) in zip(pay, cands, used, ws, shuffled, res):
                slot = self._stash.setdefault(p.row["id"], {"cands": own, "arms": {}})
                slot["cands"] = own
                slot["arms"][arm.tag] = {"pred": txt, "final_margin": margin, "final_logp": lp, "w": w,
                                         "used": [c.text for c in u], "shuffled": sh, "post": post}
            if arm.mode == "k1":
                k1 = [(txt, margin, lp) for txt, margin, lp, _ in res]
        return k1

    # -- candidates at the last handoff
    def _candidates(self, pay: list[_Job], cfg: ExecConfig) -> list[list[Candidate]]:
        out: list[list[Candidate]] = [[] for _ in pay]
        src = [getattr(p.prev, "nbest_src", None) if p.prev is not None else None for p in pay]
        for i, (p, s) in enumerate(zip(pay, src)):   # no handoff, or no beam wanted: the greedy name alone
            if p.prev is not None and (s is None or self._kmax < 2):
                out[i] = [Candidate(list(p.prev.ids), p.prev.text, sum(t["logp"] for t in p.prev.stats))]
        if self._kmax < 2:
            return out
        for k in sorted({s[0] for s in src if s is not None}):
            idx = [i for i, s in enumerate(src) if s is not None and s[0] == k]
            for c in range(0, len(idx), cfg.batch):
                part = idx[c:c + cfg.batch]
                hyps = beam(self.specs[k], [src[i][1] for i in part], [pay[i].prev.ids for i in part], cfg.steps,
                            self.eos, self.allowed, self.vocab, self._width, cfg.batch)
                for i, hs in zip(part, hyps):
                    out[i] = self._pick(pay[i].prev, hs)
        return out

    def _pick(self, greedy_ho: Handoff, hyps: list[Hyp]) -> list[Candidate]:
        top = next(h for h in hyps if h.forced)
        cands = [Candidate(list(greedy_ho.ids), greedy_ho.text, top.logp)]
        seen = {greedy_ho.text}
        for h in hyps:
            if len(cands) >= self._kmax:
                break
            if h.forced or not h.ids:
                continue
            text = name_text(self.tok.decode(h.ids, skip_special_tokens=True))
            if not text or text in seen:
                continue
            seen.add(text)
            cands.append(Candidate(list(h.ids), text, h.logp))
        return cands

    def _used(self, pay: list[_Job], cands: list[list[Candidate]], arm: Arm):
        """The candidates each row's reader gets, and whether its alternatives came from another row."""
        used = [c[:arm.k] for c in cands]
        if arm.shuffle_seed is None:
            return used, [None] * len(pay)
        shuffled = [False] * len(pay)
        idx = [i for i, c in enumerate(cands) if len(c) >= arm.k]
        if len(idx) >= 2:
            rng = random.Random(f"{arm.shuffle_seed}:nbest-alt:{arm.k}:{pay[0].row['id']}")
            perm = list(range(len(idx)))
            while any(a == b for a, b in enumerate(perm)):
                rng.shuffle(perm)
            for a, b in enumerate(perm):
                used[idx[a]] = cands[idx[a]][:1] + cands[idx[b]][1:arm.k]
                shuffled[idx[a]] = True
        return used, shuffled

    # -- reader inputs
    def _span(self, row: dict, pieces: list) -> list:
        """The final reader's input with `pieces` in place of the last handoff's phrase (chain.Executor._splice)."""
        q = row["question"]
        pre = q[:phrase_starts(row)[row["hops"] - 2]]
        pre = pre.removesuffix(" ")
        return _ids(self.tok, pre) + list(pieces) + _ids(self.tok, q[row["spans"][0][1]:] + ANSWER_SUFFIX)

    def _blend(self, used: list[Candidate], w: list[float]) -> list:
        """nbest-embed pieces: left-aligned; position i is kept while the candidates with a token there hold at
        least half of the weight; per position the weights are renormalised over the candidates present."""
        if not hasattr(self, "_vix"):
            self._vix = {t: j for j, t in enumerate(self.vocab.tolist())}
        pieces: list = []
        for i in range(max((len(c.ids) for c in used), default=0)):
            here = [(c.ids[i], x) for c, x in zip(used, w) if len(c.ids) > i]
            z = sum(x for _, x in here)
            if z < 0.5 - 1e-9:
                break
            if len({t for t, _ in here}) == 1:
                pieces.append(here[0][0])
                continue
            p = torch.zeros(len(self.vocab), dtype=torch.float32)
            for t, x in here:
                p[self._vix[t]] += x / z
            pieces.append(p)
        return pieces

    def _arm_answer(self, ks: list[int], pay: list[_Job], used, ws, arm: Arm, cfg: ExecConfig):
        """-> per row (text, final_margin, final_logp, post)."""
        none = [i for i, u in enumerate(used) if not u]   # no handoff reached the reader: the question as is
        if arm.mode == "marginal" and any(len(u) > 1 for u in used):
            streams = [[p.base if not u else self._span(p.row, (u[c] if c < len(u) else u[0]).ids)
                        for p, u in zip(pay, used)] for c in range(arm.k)]
            logw = torch.full((len(pay), arm.k), float("-inf"))
            for i, w in enumerate(ws):
                logw[i, :max(1, len(w))] = torch.tensor(w or [1.0]).log()
            return self._mix_answer(ks, streams, logw, cfg)
        if arm.mode == "embed":
            seqs = [self._span(p.row, self._blend(u, w)) for p, u, w in zip(pay, used, ws)]
        elif arm.mode == "text":
            seqs = [_ids(self.tok, form_text(p.row, p.row["hops"] - 1, nbest_text([c.text for c in u], w))
                         + ANSWER_SUFFIX) if u else p.base for p, u, w in zip(pay, used, ws)]
        else:   # k1, or a marginal where no row has a second candidate: one candidate as tokens
            seqs = [self._span(p.row, u[0].ids) if u else p.base for p, u in zip(pay, used)]
        for i in none:
            seqs[i] = pay[i].base
        res = Executor._answer(self, list(zip(ks, seqs)), cfg)
        return [(txt, m, lp, None) for txt, m, lp in res]

    def _mix_answer(self, ks: list[int], streams, logw: torch.Tensor, cfg: ExecConfig):
        """`Executor._answer`'s grouping (by routed specialist, chunks of cfg.batch) over the mixture decode."""
        out: list = [None] * len(ks)
        for k in sorted(set(ks)):
            idx = [i for i, x in enumerate(ks) if x == k]
            for c in range(0, len(idx), cfg.batch):
                part = idx[c:c + cfg.batch]
                toks, margins, lps, post = mixture_decode(
                    self.specs[k], [[s[i] for i in part] for s in streams], logw[part], cfg.max_new_tokens,
                    self.eos, self.vocab)
                for i, t, m, lp, po in zip(part, toks, margins, lps, post):
                    out[i] = (self.tok.decode(t, skip_special_tokens=True), m, lp, po)
        return out

    # -- records
    def _arm_record(self, r: dict, base: dict, per: dict | None, arm: Arm) -> dict:
        rec = dict(base)
        if per is None:   # the chain stopped before the final hop (a "none" route)
            rec["nbest"] = None
            return rec
        a = per["arms"][arm.tag]
        cands: list[Candidate] = per["cands"]
        correct = exact_match(a["pred"], r["answer"])
        bridges = r.get("bridges") or []
        gold = bridges[r["hops"] - 2] if len(bridges) > r["hops"] - 2 else None
        rank = None
        if gold:
            rank = next((i for i, c in enumerate(cands) if exact_match(c.text, gold)), None)
        rec.update(pred=a["pred"], correct=int(correct),
                   scores={**base["scores"], "final_margin": a["final_margin"], "final_logp": a["final_logp"],
                           "nbest_w1": a["w"][0] if a["w"] else 1.0},
                   fail=first_fail(r, base["route_ok"], base["name_ok"], correct, BASE_ARM),
                   nbest={"arm": arm.tag, "k": arm.k,
                          "cands": [{"name": c.text, "logp": c.logp, "n_tokens": len(c.ids)} for c in cands],
                          "used": a["used"], "w": a["w"], "gold": gold or None, "gold_rank": rank,
                          "shuffled": a["shuffled"], "post": a["post"]})
        return rec
