"""Reciprocal handoff (A to B to A) on the tier 4 chain executor (plan-adw-reciprocal-handoff). Eval only: nothing
trains. Built on `callosum.eval.chain` without editing it; the existing arms are untouched.

A 3-hop chain whose owners alternate, (a, b, a), is two handoffs between two frozen specialists: A (owner of hops 1
and 3) writes X, B (owner of hop 2) reads X and writes Y, A reads Y and answers. `chain.Executor` gives every
handoff of a chain the same form (one arm per chain). `ReciprocalExecutor.run_arm` chooses the form of handoff 1
(X, A to B) and of handoff 2 (Y, B to A) independently. Oracle routing only. Every rule below is pre-registered in
`experiments/tier4/README.md` ("Reciprocal handoff (A to B to A): pre-registration").

Modes (what the reader of a handoff is given in place of the phrase the handoff resolves)
  soft     the writer's softmax at temperature T over the name tokens at each name position (eos dropped and
           renormalised) mixes the reader's own token embeddings: chain.py's c3soft handoff.
  argmax   the writer's greedy name tokens spliced as tokens: c3argmax's handoff.
  text     the writer's greedy name as a string, re-tokenised with the rest of the prompt: c6's handoff.
  gold     the true bridge as text; the writer still runs (its name and step accuracy are recorded) but its output
           is not used: c6o's handoff.
  hidden   no message crosses. The reader's input keeps the phrase the message would have replaced, as text:
             handoff 1 hidden: B's writer prompt is the usual hop-2 prompt with the hop-1 phrase "<subject>'s
               <noun 1>" standing where X would be: q[:start_2] + "<subject>'s <noun 1>" + "'s <noun 2>"
               (`chain.writer_text(row, 2, <hop-1 phrase>, "prefix")`).
             handoff 2 hidden: A's final input is the question as it stood before handoff 2's substitution: form 1,
               "... the <noun 2> of <X> ...", with X in the form handoff 1 has in that arm (A wrote X itself, so
               it needs no channel to have it): text or gold -> the string; soft / argmax -> spliced into A's own
               embeddings; hidden -> the original question (so hidden-hidden is the final-hop specialist alone on
               the original question: chain.py's c2, pred for pred).
           The writers still run in every arm (their names and step accuracy are recorded); a hidden handoff only
           withholds the message from its reader.

Shuffled handoff (`Arm.shuffle`, `Arm.seed`): at a shuffled handoff a row's reader gets another row's message of
  that handoff (in the handoff's mode, the donor's full message: its name positions and their distributions).
  Donors: a derangement (no row donates to itself) among the rows of one reader call that have the same owner
  order, i.e. the rows of one executor chunk (cfg.batch rows in file order) whose `owners` are equal; under oracle
  routing at N = 2 that is exactly one reader call. Seed string "<seed>:recip-shuf:<handoff>:<first row id of the
  group>". A group of one row is left unshuffled (`shuffled: false` in its record).
  Both handoffs shuffled: handoff 1 is deranged, B writes Y from the foreign X, and handoff 2 is deranged again
  with one more constraint: the donor's Y must not derive from the row's own X (donor d of row i at handoff 2 has
  donor_1(d) != i), so no row is handed a message that traces back to its own chain. A group of two rows cannot
  satisfy that; it takes the plain derangement and its rows are flagged `own_source: true`.
  Chance matches are not removed: a donor whose message names the row's true bridge stays a donor; `msg_ok` in the
  record says whether the delivered message's argmax name is the row's true bridge.

Arms and their tags (`Arm.tag`)
  soft-soft, argmax-argmax, text-text   = c3soft at T, c3argmax, c6 (pred for pred and score for score; tests)
  oracle (gold, gold)                   = c6o
  none (hidden, hidden)                 = c2 (the final-hop specialist, A, alone on the original question)
  forward-only (soft, hidden), return-only (hidden, soft), soft-text, text-soft
  shuffle-1-s<seed>, shuffle-2-s<seed>, shuffle-both-s<seed>   soft-soft with handoff 1, 2 or both shuffled
  alone-a, alone-b                      one specialist alone on the original question ("<q>\\nAnswer:"), no writer
                                        runs: A = the owner of hops 1 and 3 (the same call as `none` and c2),
                                        B = the owner of hop 2.

Records: the row format of `chain.Executor._record` (so the compose-format readers work) plus
  recip   {arm, modes [h1, h2], T, donors [id | null, id | null], shuffled [bool | null, bool | null],
           own_source (shuffle-both: the handoff-2 message derives from the row's own X), msg_ok [bool | null, bool |
           null] (the delivered message names the row's true bridge; null for a hidden handoff)}.
  names / name_ok / hop_scores are the row's OWN writers' outputs (before any shuffle or gold substitution);
  scores.* aggregate the messages that were delivered (a donor's at a shuffled handoff; gold and hidden excluded,
  as chain.py does for c6o and c2).
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from callosum.data.tier4 import RELATIONS
from callosum.eval.chain import (
    ANSWER_SUFFIX,
    NEUTRAL,
    ExecConfig,
    Executor,
    Handoff,
    _ids,
    _route_ok,
    aggregate,
    first_fail,
    form_text,
    oracle_route,
    phrase_starts,
    writer_text,
)
from callosum.eval.scoring import exact_match

MODES = ("soft", "argmax", "text", "gold", "hidden")
TOKEN_MODES = ("soft", "argmax")
BASE_ARM = "c3soft"   # the chain.ExecConfig arm every run_arm call is made under (the writer then keeps its soft)
NAMED = {("gold", "gold"): "oracle", ("hidden", "hidden"): "none", ("soft", "hidden"): "forward-only",
         ("hidden", "soft"): "return-only"}
# arm tag -> the chain.py arm it must reproduce row for row
IDENTITIES = {"soft-soft": "c3soft", "argmax-argmax": "c3argmax", "text-text": "c6", "oracle": "c6o", "none": "c2"}
REQUIRED_IDENTITIES = ("soft-soft", "argmax-argmax", "text-text")
MAX_DERANGE_TRIES = 10000


@dataclass(frozen=True)
class Arm:
    h1: str = "soft"                  # handoff 1 (X, A to B)
    h2: str = "soft"                  # handoff 2 (Y, B to A)
    shuffle: tuple[int, ...] = ()     # handoffs whose message comes from another row: (1,), (2,) or (1, 2)
    seed: int | None = None           # the derangement's seed
    alone: str | None = None          # "a" | "b": that specialist alone on the original question (h1, h2 unused)

    def __post_init__(self):
        if self.alone is not None:
            if self.alone not in ("a", "b") or self.shuffle or self.seed is not None:
                raise ValueError("alone: 'a' or 'b', no shuffle")
            return
        if self.h1 not in MODES or self.h2 not in MODES:
            raise ValueError(f"handoff modes from {MODES} (got {self.h1!r}, {self.h2!r})")
        if tuple(sorted(set(self.shuffle))) != tuple(self.shuffle) or not set(self.shuffle) <= {1, 2}:
            raise ValueError("shuffle: (), (1,), (2,) or (1, 2)")
        if bool(self.shuffle) != (self.seed is not None):
            raise ValueError("a shuffled arm needs a seed, and only a shuffled arm takes one")
        for h in self.shuffle:
            if (self.h1, self.h2)[h - 1] in ("gold", "hidden"):
                raise ValueError("only a writer's message (soft, argmax, text) can be shuffled")

    @property
    def tag(self) -> str:
        if self.alone is not None:
            return f"alone-{self.alone}"
        base = NAMED.get((self.h1, self.h2), f"{self.h1}-{self.h2}")
        if not self.shuffle:
            return base
        which = "both" if self.shuffle == (1, 2) else str(self.shuffle[0])
        return (f"shuffle-{which}" if base == "soft-soft" else f"{base}-shuffle-{which}") + f"-s{self.seed}"

    @property
    def modes(self) -> tuple[str, str]:
        return self.h1, self.h2


INTEGRITY_ARMS = (Arm("soft", "soft"), Arm("argmax", "argmax"), Arm("text", "text"), Arm("gold", "gold"),
                  Arm("hidden", "hidden"))
PRE_ARMS = (*INTEGRITY_ARMS, Arm(alone="b"), Arm("soft", "hidden"), Arm("hidden", "soft"))


def arm_set(shuffle_seeds: Sequence[int] = (0, 1, 2)) -> list[Arm]:
    """Every arm of the experiment, the five identity arms first."""
    arms = [*PRE_ARMS, Arm("soft", "text"), Arm("text", "soft")]
    for s in shuffle_seeds:
        arms += [Arm(shuffle=(1,), seed=s), Arm(shuffle=(2,), seed=s), Arm(shuffle=(1, 2), seed=s)]
    return arms


def preds_stem(arm: Arm | str, n: int) -> str:
    """File stem: recip-<arm tag>-oracle-n<N> (chain.preds_tag's <arm>-<router>-n<N> pattern)."""
    return f"recip-{arm if isinstance(arm, str) else arm.tag}-oracle-n{n}"


def owner_order(row: dict) -> str:
    """"010" for owners (0, 1, 0): the label every per-order split uses."""
    return "".join(str(k) for k in row["owners"])


def derange(n: int, rng: random.Random, avoid: Sequence[int] | None = None) -> tuple[list[int], bool]:
    """A permutation p of range(n) with p[a] != a; with `avoid`, also p[a] != avoid[a]. -> (p, constrained):
    `constrained` is False when `avoid` could not be honoured (n < 3, or no draw in MAX_DERANGE_TRIES), in which
    case p is a plain derangement. n < 2 has no derangement: ValueError."""
    if n < 2:
        raise ValueError("a derangement needs two rows")
    perm = list(range(n))
    if avoid is not None and n >= 3:
        state = rng.getstate()
        for _ in range(MAX_DERANGE_TRIES):
            rng.shuffle(perm)
            if all(a != b and avoid[a] != b for a, b in enumerate(perm)):
                return perm, True
        rng.setstate(state)
        perm = list(range(n))
    while any(a == b for a, b in enumerate(perm)):
        rng.shuffle(perm)
    return perm, avoid is None


def mismatches(got: Sequence[dict], ref: Sequence[dict], fields: Sequence[str] = ("pred", "correct"),
               strip: bool = False) -> list[str]:
    """Ids of the rows where `got` and `ref` differ on any of `fields` (matched by id; `strip` compares `pred`
    without surrounding whitespace, for the per-item export). The two must hold the same ids: ValueError."""
    by = {r["id"]: r for r in ref}
    if len(by) != len(ref) or {r["id"] for r in got} != set(by) or len(got) != len(ref):
        raise ValueError(f"integrity: the two sides hold different rows ({len(got)} against {len(ref)})")

    def val(r: dict, f: str):
        v = r.get(f)
        return v.strip() if strip and f == "pred" and isinstance(v, str) else v

    return [r["id"] for r in got if any(val(r, f) != val(by[r["id"]], f) for f in fields)]


@dataclass
class _Msg:
    """What reached a handoff's reader: the handoff (None = hidden), its donor row and shuffle flag."""
    ho: Handoff | None
    donor: int | None = None       # chunk index of the row whose writer produced it (None = the row's own)
    shuffled: bool | None = None   # None = the handoff is not a shuffled one in this arm


class ReciprocalExecutor(Executor):
    """`run_arm` runs every row (a known 3-hop chain, oracle routing) under one `Arm`. `run` (inherited) is the
    plain executor, so the reference arms come from the same object."""

    _recip: Arm | None = None

    def run_arm(self, rows: Sequence[dict], arm: Arm, cfg: ExecConfig) -> list[dict]:
        """cfg: a chain.ExecConfig with arm c3soft (its temp is T; batch, steps, seed, max_new_tokens as the
        reference arms'), no shuffle, the prefix writer prompt."""
        if cfg.arm != BASE_ARM or cfg.shuffle or cfg.writer_unknown or cfg.soft_mode != "mix" \
                or cfg.writer_prompt != "prefix":
            raise ValueError("reciprocal arms run under ExecConfig(arm='c3soft'), prefix prompt, no shuffle")
        if self.router is not None:
            raise ValueError("reciprocal arms run under oracle routing")
        if self.vocab is None:
            raise ValueError("reciprocal arms need the writer step vocabulary")
        rows = list(rows)
        for r in rows:
            ow = r.get("owners") or []
            if r["hops"] != 3 or len(ow) != 3 or any(k is None for k in ow) or r.get("unknown_hop"):
                raise ValueError(f"row {r['id']}: reciprocal arms take known 3-hop chains")
            if len(r.get("bridges") or []) < 2:
                raise ValueError(f"row {r['id']}: no true bridges")
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("row ids must be unique")
        self._recip = arm
        try:
            return self.run(rows, cfg)   # chain.Executor.run's chunking (never a one-row chunk)
        finally:
            self._recip = None

    def _run_chunk(self, rows: list[dict], cfg: ExecConfig, offset: int) -> list[dict]:
        if self._recip is None:
            return super()._run_chunk(rows, cfg, offset)
        if self._recip.alone is not None:
            return self._alone_chunk(rows, cfg, self._recip)
        return self._recip_chunk(rows, cfg, self._recip)

    # -- one specialist alone on the original question
    def _alone_chunk(self, rows: list[dict], cfg: ExecConfig, arm: Arm) -> list[dict]:
        hop = 1 if arm.alone == "a" else 2
        ks = [oracle_route(r, hop, cfg.n, cfg.seed) for r in rows]
        res = self._answer([(k, _ids(self.tok, r["question"] + ANSWER_SUFFIX)) for k, r in zip(ks, rows)], cfg)
        out = []
        for r, k, (txt, m, lp) in zip(rows, ks, res):
            correct = exact_match(txt, r["answer"])
            out.append({"id": r["id"], "keys": [r.get("subject")], "hops": r["hops"], "answer": r["answer"],
                        "pred": txt, "correct": int(correct), "owners": r.get("owners"),
                        "unknown_hop": r.get("unknown_hop"), "unknown_kind": r.get("unknown_kind"),
                        "routes": [None, None, k], "route_raw": None, "route_ok": [None, None, None], "names": [],
                        "name_ok": [], "hop_scores": [],
                        "scores": {**NEUTRAL, "final_margin": m, "final_logp": lp}, "stopped": None,
                        "shuffled": None, "fail": None if correct else {"hop": 3, "kind": "final"},
                        "recip": {"arm": arm.tag, "modes": None, "T": None, "alone_domain": k,
                                  "donors": [None, None], "shuffled": [None, None], "own_source": None,
                                  "msg_ok": [None, None]}})
        return out

    # -- the two handoffs
    def _recip_chunk(self, rows: list[dict], cfg: ExecConfig, arm: Arm) -> list[dict]:
        tok = self.tok
        ks = [[oracle_route(r, h, cfg.n, cfg.seed) for h in (1, 2, 3)] for r in rows]
        own: list[list[Handoff]] = [[] for _ in rows]
        msgs: list[list[_Msg]] = [[] for _ in rows]
        own_source = [None] * len(rows)
        for h in (1, 2):
            mode = arm.modes[h - 1]
            if h == 1:
                jobs = [(k[0], _ids(tok, writer_text(r, 1, None, "prefix"))) for k, r in zip(ks, rows)]
            else:
                jobs = [(k[1], self._writer_in(r, m[0], arm.h1)) for k, r, m in zip(ks, rows, msgs)]
            hs = self._write(jobs, cfg)
            for i, ho in enumerate(hs):
                own[i].append(ho)
            sent = self._deliver(rows, hs, mode, h)
            if h in arm.shuffle:
                avoid = None
                if arm.shuffle == (1, 2) and h == 2:   # the donor's Y must not derive from the row's own X
                    avoid = [m[0].donor for m in msgs]
                flags = self._shuffle(rows, sent, arm.seed, h, avoid)
                if avoid is not None:
                    own_source = flags
            for i, m in enumerate(sent):
                msgs[i].append(m)
        res = self._answer([(k[2], self._reader_in(r, m, arm)) for k, r, m in zip(ks, rows, msgs)], cfg)
        return [self._recip_record(r, k, o, m, src, out, arm, cfg, rows)
                for r, k, o, m, src, out in zip(rows, ks, own, msgs, own_source, res)]

    def _deliver(self, rows: list[dict], hs: list[Handoff], mode: str, h: int) -> list[_Msg]:
        if mode == "hidden":
            return [_Msg(None) for _ in rows]
        if mode == "gold":
            return [_Msg(Handoff(_ids(self.tok, " " + r["bridges"][h - 1]), r["bridges"][h - 1], true=True))
                    for r in rows]
        return [_Msg(ho) for ho in hs]

    def _shuffle(self, rows: list[dict], sent: list[_Msg], seed: int, h: int,
                 avoid: list[int | None] | None) -> list[bool | None]:
        """Derange `sent` in place within each owner-order group of the chunk. -> per row, for the constrained
        (second of two) shuffle: whether the delivered message still derives from the row's own X."""
        groups: dict[str, list[int]] = {}
        for i, r in enumerate(rows):
            groups.setdefault(owner_order(r), []).append(i)
        own_source: list[bool | None] = [None] * len(rows)
        for idx in groups.values():
            if len(idx) < 2:
                for i in idx:
                    sent[i].shuffled = False
                    if avoid is not None:
                        own_source[i] = avoid[i] is None
                continue
            rng = random.Random(f"{seed}:recip-shuf:{h}:{rows[idx[0]]['id']}")
            local = None
            if avoid is not None:
                # avoid[i] = the row whose X row i was handed at handoff 1. Row a must not take the Y of the row
                # d that was handed a's X: forbid perm[a] = d where avoid[idx[d]] == idx[a].
                pos = {i: a for a, i in enumerate(idx)}
                local = [-1] * len(idx)
                for d, i in enumerate(idx):
                    src = i if avoid[i] is None else avoid[i]
                    if src in pos:
                        local[pos[src]] = d
            perm, _ = derange(len(idx), rng, local)
            old = [sent[i] for i in idx]
            for a, b in enumerate(perm):
                sent[idx[a]] = _Msg(old[b].ho, donor=idx[b], shuffled=True)
                if avoid is not None:
                    src = idx[b] if avoid[idx[b]] is None else avoid[idx[b]]
                    own_source[idx[a]] = src == idx[a]
        return own_source

    # -- inputs
    def _writer_in(self, row: dict, m: _Msg, mode: str) -> list:
        """B's hop-2 writer prompt given handoff 1 in `mode` (chain.Executor._writer_input per mode)."""
        q, sp = row["question"], row["spans"][0]
        if mode == "hidden":
            return _ids(self.tok, writer_text(row, 2, q[sp[0]:sp[1]], "prefix"))
        if mode not in TOKEN_MODES:
            return _ids(self.tok, writer_text(row, 2, m.ho.text, "prefix"))
        noun = RELATIONS[row["relations"][1]][2]
        return self._pieces(q[:phrase_starts(row)[1]], m.ho, mode, f"'s {noun}")

    def _reader_in(self, row: dict, m: list[_Msg], arm: Arm) -> list:
        """A's final input given both handoffs (chain.Executor._reader_input per mode)."""
        q, st = row["question"], phrase_starts(row)
        tail = q[row["spans"][0][1]:] + ANSWER_SUFFIX
        if arm.h2 in TOKEN_MODES:
            return self._pieces(q[:st[1]], m[1].ho, arm.h2, tail)
        if arm.h2 != "hidden":
            return _ids(self.tok, form_text(row, 2, m[1].ho.text) + ANSWER_SUFFIX)
        if arm.h1 == "hidden":   # no message at all: the original question
            return _ids(self.tok, q + ANSWER_SUFFIX)
        if arm.h1 in TOKEN_MODES:
            return self._pieces(q[:st[0]], m[0].ho, arm.h1, tail)
        return _ids(self.tok, form_text(row, 1, m[0].ho.text) + ANSWER_SUFFIX)

    def _pieces(self, pre: str, ho: Handoff, mode: str, post: str) -> list:
        """chain.Executor._splice with the handoff's form chosen per handoff."""
        return _ids(self.tok, pre.removesuffix(" ")) + ho.pieces(mode == "soft") + _ids(self.tok, post)

    # -- records
    def _recip_record(self, r: dict, ks: list[int], own: list[Handoff], msgs: list[_Msg], own_source, res,
                      arm: Arm, cfg: ExecConfig, rows: list[dict]) -> dict:
        txt, margin, lp = res
        truth = r["bridges"]
        delivered = [m.ho for m in msgs if m.ho is not None]
        sh = [m.shuffled for m in msgs if m.shuffled is not None]
        s = {"routes": list(ks), "route_raw": [None] * 3, "route_ok": [_route_ok(r, h, k) for h, k in zip((1, 2, 3), ks)],
             "names": [ho.text for ho in own], "name_ok": [exact_match(ho.text, t) for ho, t in zip(own, truth)],
             "hop_scores": [{**aggregate([ho]), "n_tokens": len(ho.ids)} for ho in own],
             "handoffs": delivered, "pred": txt, "final_margin": margin, "final_logp": lp, "stopped": None,
             "shuffled": sh}
        rec = self._record(r, s, cfg)
        rec["fail"] = first_fail(r, s["route_ok"], s["name_ok"], bool(rec["correct"]),
                                 "c6o" if arm.modes == ("gold", "gold") else cfg.arm)
        rec["recip"] = {"arm": arm.tag, "modes": list(arm.modes), "T": cfg.temp if "soft" in arm.modes else None,
                        "donors": [None if m.donor is None else rows[m.donor]["id"] for m in msgs],
                        "shuffled": [m.shuffled for m in msgs], "own_source": own_source,
                        "msg_ok": [None if m.ho is None else bool(exact_match(m.ho.text, t))
                                   for m, t in zip(msgs, truth)]}
        return rec
