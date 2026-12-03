"""One vector per entity (plan-adw-channel-options E2; pre-registration in experiments/tier2/README.md, "Entity
vector (E2)"). Nothing in the specialists trains: the writer A2 and the reader B2 stay frozen, only a small map from
A2's state to B2's input embeddings is fitted (closed-form ridge, or a two-layer MLP by regression, no gradient
through the reader).

The handoff (tier 2: A2 writes, B2 reads; T = 4 name slots)
  Writer state     A2 reads the joint prompt up to and including the last token of the A-hop phrase "<P>'s <rel>"
                   (exactly the tokens before C3-soft's first writer step: the step origin `key_ends`) in ONE pass.
                   The state is the final-norm output at that last position (`model.model(...).last_hidden_state`,
                   what A2's head reads); A2's first-step logits come from the same pass (`writer_pass`).
  Targets          the name's token ids as it follows a space (B-entity names are 1-4 tokens), left-aligned in T
                   slots: slot i = B2's input embedding of name token i; slots past the name's length are absent
                   (masked out of every fit). The length L in 1..T is a separate target.
  vec-ridge        per slot a closed-form ridge from the standardised state to the slot embedding, fitted on the
                   rows whose name has that slot; a ridge classifier (one-hot targets) for L. lambda from `LAMS`,
                   chosen on the fit-val people (person-disjoint from the fit-train people): EACH SLOT by its own
                   validation MSE (amendment 1), L by the highest validation accuracy; ties go to the larger lambda.
                   The parameters are those fitted on the fit-train people (no refit). The length head's L-hat
                   is recorded, not spliced (amendment 2: the splice length is the decoded entity's).
  vec-ridge-snap   vec-ridge, each of the first K slots (the same K as vec-ridge) replaced by the nearest (L2) of B2's token embeddings
                   among the step vocabulary (entity-name tokens): text-equivalent, spliced as token ids.
  vec-mlp          Linear(d, H) -> GELU -> Dropout -> Linear(H, T*d + T): the T slot vectors (standardised targets,
                   masked MSE) and the length logits (cross-entropy), AdamW, early stop per output on the fit-val
                   people (amendment 1: each slot keeps its best-MSE epoch, the length its best-CE epoch;
                   `MLPConfig`). fp32 on any device.
  Splice           B2's prompt with the A-hop phrase replaced by the first K slot vectors, K = the token count of
                   the nearest B entity under `EntityCodes.decode` (amendment 2; the length head is recorded only): the question before
                   the phrase (its trailing space dropped: the name's first token carries the space), the vectors as
                   input embeddings, then the rest of the question and "\\nAnswer:" as tokens, rotary positions
                   contiguous. This is where C3-soft writes its soft span (the aligned name positions, the pre-name
                   tokens hidden with the positions closed up); here the phrase is dropped outright (the "drop" of
                   the tier 2 ladder, which C3-soft's hide gate at g = 1 approximates up to its 1e-4 floor). With
                   the true name embeddings the splice is the argmax splice exactly (tests).
Arms (`ARMS`; what B2 reads in place of the phrase)
  argmax           A2's greedy name (T steps over the step vocabulary + eos), spliced as token ids. Text-equivalent.
  text             the same name as text, re-tokenised (c6s). Equal to argmax when tokenisation is consistent.
  text-1step       A2's FIRST greedy name token only, as text: the matched-cost text bar (one writer pass).
  c3soft           the frozen C3-soft bridge (`callosum.eval.inhibition.ChainPasses.write`) at its T.
  vec-ridge, vec-ridge-snap, vec-mlp   above.
  shuffled state   (`shuf_perm`) the writer state of another row of the same reader call, then the map: a seeded
                   derangement (a row never takes its own state) seeded by "<seed>:entity-vec-shuf:<first row id>".
Scores per row: the reader's first-answer-token top-1 - top-2 logit margin (`margin`, the gate of every AURC on
confab_fresh), the log-probability of the emitted answer, and the greedy writer's confidence over its name tokens
(tier 2's a_conf statistics at temperature 1: logp_sum gates C6-tau).

Identity probe (the precondition; amendment 1 after run 1): a multinomial logistic regression state -> bridge entity
(`fit_logistic`), classes = the bridge entities of the fit-train rows, lambda by fit-val accuracy. Scored on the
held-out people's rows (joint_val_key) whose bridge entity is a class; the others are counted, not scored. Run 1's
probe (ridge decoded at the predicted length only) is kept on record in the README. The map's own identity read
(`EntityCodes.decode`, descriptive) scores every candidate of every length on the slots it has.

Timing (`time_writer`): the writer's time per query at a given batch, cuda-synchronised: "steps" = one prompt pass
and T - 1 cached steps, always all of them (C3-soft's bus also takes every step); "vec" = one prompt pass (with
the state) and the map.
"""
from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch
from torch import nn

from callosum.eval.chain import _embed, _ids, name_text, token_stats

T_SLOTS = 4
LAMS = (1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6)
FIT_VAL_FRAC = 0.15
SEEDS = (0, 1, 2)
PROBE_MIN = 0.90
ANSWER_SUFFIX = "\nAnswer:"
VEC_ARMS = ("vec-ridge", "vec-ridge-snap", "vec-mlp")
SHUF_ARMS = ("vec-ridge-shuf", "vec-mlp-shuf")
FIXED_ARMS = ("argmax", "text", "text-1step", "c3soft")
ARMS = FIXED_ARMS + VEC_ARMS + SHUF_ARMS
SCORES = ("pmax_min", "pmax_mean", "logp_sum", "margin_min", "neg_ent")


# ---------------------------------------------------------------- splits


def person_split(rows: Sequence[dict], frac: float = FIT_VAL_FRAC, seed: int = 0) -> tuple[list[int], list[int]]:
    """Row indices of the fit-train and fit-val people: a seeded `frac` of the distinct subjects (sorted, then
    shuffled by "<seed>:entity-vec-fitval") are validation people; every row of a person is on one side."""
    people = sorted({r["subject"] for r in rows})
    rng = random.Random(f"{seed}:entity-vec-fitval")
    rng.shuffle(people)
    n_val = max(1, round(frac * len(people))) if len(people) > 1 else 0
    val = set(people[:n_val])
    tr = [i for i, r in enumerate(rows) if r["subject"] not in val]
    va = [i for i, r in enumerate(rows) if r["subject"] in val]
    return tr, va


def people(rows: Sequence[dict], idx: Sequence[int] | None = None) -> set[str]:
    return {rows[i]["subject"] for i in (range(len(rows)) if idx is None else idx)}


def overlaps(**groups: set[str]) -> dict[str, int]:
    """The number of shared people for every pair of named person sets ("a&b" -> n)."""
    names = list(groups)
    return {f"{a}&{b}": len(groups[a] & groups[b]) for i, a in enumerate(names) for b in names[i + 1:]}


def check_disjoint(**groups: set[str]) -> None:
    """Raise if any two named person sets share a person (fit-train, fit-val, probe, test)."""
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = groups[a] & groups[b]
            if common:
                raise ValueError(f"{a} and {b} share {len(common)} people, e.g. {sorted(common)[:3]}")


# ---------------------------------------------------------------- cache keys

WRITER_RULE = "prompt through the phrase's last token (offsets of the whole prompt); final-norm state; v1"
FIT_RULE = "per-slot ridge with intercept and per-slot lambda; ridge length classifier; per-output MLP early stop; v2"
PROBE_RULE = "multinomial logistic, L-BFGS, classes = fit-train labels, scored on rows whose label is a class; v1"


def cache_key(**parts) -> str:
    """A short hash of the settings an output depends on (sorted JSON); a cached output with another key is redone."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def states_key(steps: int, writer: str, allowed: Sequence[int]) -> str:
    return cache_key(rule=WRITER_RULE, steps=steps, writer=str(writer), allowed=sorted(int(x) for x in allowed))


def fits_key(states: str, seed: int) -> str:
    return cache_key(states=states, seed=seed, lams=list(LAMS), T=T_SLOTS, select="per-slot fit-val MSE",
                     fit_val_frac=FIT_VAL_FRAC, fit_rule=FIT_RULE, probe=PROBE_RULE, logit_lams=list(LOGIT_LAMS),
                     lbfgs=LBFGS, mlp=asdict(MLPConfig()))


# ---------------------------------------------------------------- writer


def writer_prefix(tok, row: dict) -> list[int]:
    """A2's input: the prompt's tokens up to and including the last token of the A-hop phrase (the C3-soft step
    origin; tokenised as the whole prompt is, then cut, so the ids are the bus writer's own)."""
    text = row["question"] + ANSWER_SUFFIX
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    s0, s1 = row["span"]
    last = max(i for i, (a, b) in enumerate(offs) if b > a and a < s1 and b > s0)
    return list(ids[:last + 1])


@dataclass
class WriterOut:
    state: torch.Tensor          # (B, d) fp32 cpu: final-norm output at the last prompt position
    toks: list[list[int]]        # the greedy name tokens (eos excluded), <= steps
    stats: list[list[dict]]      # per emitted token: token_stats of the restricted logits (temperature 1)

    def scores(self) -> list[dict]:
        """Per row the writer's confidence over its name tokens (chain.aggregate's statistics); -inf when the
        writer emitted no name token."""
        out = []
        for st in self.stats:
            if not st:
                out.append({s: float("-inf") for s in SCORES})
                continue
            out.append({"pmax_min": min(t["pmax"] for t in st), "pmax_mean": sum(t["pmax"] for t in st) / len(st),
                        "logp_sum": sum(t["logp"] for t in st), "margin_min": min(t["margin"] for t in st),
                        "neg_ent": -sum(t["ent"] for t in st) / len(st)})
        return out


@torch.no_grad()
def writer_pass(model, seqs: Sequence[Sequence[int]], steps: int, eos: int, allowed: torch.Tensor,
                full: bool = False) -> WriterOut:
    """One prompt pass (the state and the first decision), then greedy steps over `allowed` with a KV cache, as
    `chain.greedy` (the same tokens; tests). `full`: run every step even when all rows have stopped (timing)."""
    emb, mask = _embed(model, seqs, None)
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    out = model.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=steps > 1)
    h = out.last_hidden_state[:, -1]
    logits = model.lm_head(h).float()
    cache = out.past_key_values
    state = h.float().cpu()
    E = model.get_input_embeddings().weight
    al = allowed.to(logits.device)
    toks: list[list[int]] = [[] for _ in seqs]
    stats: list[list[dict]] = [[] for _ in seqs]
    alive = [True] * len(seqs)
    last = pos[:, -1:]
    for t in range(steps):
        lg = logits[:, al]
        nxt = al[lg.argmax(-1)]
        for b, (x, keep) in enumerate(zip(nxt.tolist(), alive)):
            if not keep:
                continue
            if x == eos:
                alive[b] = False
                continue
            toks[b].append(x)
            stats[b].append(token_stats(lg[b]))
        if t == steps - 1 or (not full and not any(alive)):
            break
        feed = torch.where(torch.tensor(alive, device=nxt.device), nxt, torch.full_like(nxt, eos))
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        last = last + 1
        o = model(inputs_embeds=E[feed][:, None], attention_mask=mask, position_ids=last, past_key_values=cache,
                  use_cache=True)
        logits, cache = o.logits[:, -1].float(), o.past_key_values
    return WriterOut(state, toks, stats)


# ---------------------------------------------------------------- targets


def name_ids(tok, name: str) -> list[int]:
    """The name's token ids as it follows a space (the step vocabulary's form)."""
    return _ids(tok, " " + name)


def slot_targets(E: torch.Tensor, ids: Sequence[Sequence[int]], T: int = T_SLOTS):
    """-> Y (n, T, d) fp32 (zeros where absent), M (n, T) bool, L (n,) long (1..T)."""
    n, d = len(ids), E.shape[1]
    Y = torch.zeros(n, T, d, dtype=torch.float32)
    M = torch.zeros(n, T, dtype=torch.bool)
    L = torch.zeros(n, dtype=torch.long)
    Ef = E.detach().float().cpu()
    for i, x in enumerate(ids):
        if not 1 <= len(x) <= T:
            raise ValueError(f"row {i}: a name of {len(x)} tokens (needs 1..{T})")
        Y[i, :len(x)] = Ef[torch.tensor(list(x))]
        M[i, :len(x)] = True
        L[i] = len(x)
    return Y, M, L


# ---------------------------------------------------------------- ridge


@dataclass
class RidgeMap:
    mx: torch.Tensor        # (d_in,) feature mean (fit-train rows)
    sx: torch.Tensor        # (d_in,) feature sd
    W: torch.Tensor         # (T, d_in, d_out) slot maps (standardised features -> target)
    b: torch.Tensor         # (T, d_out) slot intercepts
    Wl: torch.Tensor        # (d_in, T) length classifier
    bl: torch.Tensor        # (T,)
    lam: list               # per slot: the lambda chosen by that slot's fit-val MSE
    lam_len: float
    val: dict               # validation metrics per lambda

    def z(self, X: torch.Tensor) -> torch.Tensor:
        return (X.float().cpu() - self.mx) / self.sx

    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> slot vectors (n, T, d_out) fp32 and the predicted length (n,) in 1..T."""
        Z = self.z(X).double()
        Y = torch.einsum("nd,tde->nte", Z, self.W.double()) + self.b.double()[None]
        L = (Z @ self.Wl.double() + self.bl.double()).argmax(-1) + 1
        return Y.float(), L

    def state_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_state(cls, d: dict) -> RidgeMap:
        return cls(**d)


class _Eig:
    """Ridge solutions for many lambdas from one eigendecomposition of Z^T Z."""

    def __init__(self, Z: torch.Tensor):
        self.s, self.V = torch.linalg.eigh(Z.T @ Z)
        self.Zt = Z.T

    def solve(self, Y: torch.Tensor, lam: float) -> torch.Tensor:
        R = self.V.T @ (self.Zt @ Y)
        return self.V @ (R / (self.s.clamp_min(0) + lam)[:, None])


def _best(scores: dict[float, float], higher: bool) -> float:
    """The lambda with the best score; a tie goes to the larger lambda."""
    key = (lambda lam: (scores[lam], lam)) if higher else (lambda lam: (-scores[lam], lam))
    return max(scores, key=key)


def fit_ridge(X: torch.Tensor, Y: torch.Tensor, M: torch.Tensor, L: torch.Tensor, tr: Sequence[int],
              va: Sequence[int], lams: Sequence[float] = LAMS) -> RidgeMap:
    """Closed-form ridge per slot (fitted on the `tr` rows that have the slot, with an unpenalised intercept) and a
    ridge length classifier, fitted on `tr`. Lambda is chosen PER SLOT by that slot's MSE on the `va` rows that have
    the slot (amendment 1: a pooled lambda let the sparse later slots flatten slot 0); the length's lambda by `va`
    accuracy. Ties go to the larger lambda. A slot with no `va` row takes the largest lambda."""
    T, d_out = Y.shape[1], Y.shape[2]
    tr_t, va_t = torch.as_tensor(list(tr)), torch.as_tensor(list(va))
    Xf = X.float().cpu()
    mx, sx = Xf[tr_t].mean(0), Xf[tr_t].std(0, unbiased=False) + 1e-6
    Z = ((Xf - mx) / sx).double()
    Yd = Y.double()
    W = torch.zeros(T, X.shape[1], d_out, dtype=torch.float64)
    b = torch.zeros(T, d_out, dtype=torch.float64)
    lam_slot: list[float] = []
    mse_all: dict[str, dict[float, float]] = {}
    for i in range(T):
        rows = tr_t[M[tr_t, i]]
        vrows = va_t[M[va_t, i]]
        if len(rows) == 0:
            lam_slot.append(float(max(lams)))
            continue
        ym, zm = Yd[rows, i].mean(0), Z[rows].mean(0)
        eig = _Eig(Z[rows] - zm)
        sol = {}
        for lam in lams:
            w = eig.solve(Yd[rows, i] - ym, lam)
            sol[lam] = (w, ym - zm @ w)
        if len(vrows):
            mse = {lam: ((Z[vrows] @ w + bb - Yd[vrows, i]).pow(2).mean()).item() for lam, (w, bb) in sol.items()}
            lam_i = _best(mse, higher=False)
        else:
            mse, lam_i = {}, max(lams)
        mse_all[str(i)] = mse
        W[i], b[i] = sol[lam_i]
        lam_slot.append(float(lam_i))
    Yl = torch.nn.functional.one_hot(L - 1, T).double()
    bl = Yl[tr_t].mean(0)
    eig = _Eig(Z[tr_t])
    Wls = {lam: eig.solve(Yl[tr_t] - bl, lam) for lam in lams}
    len_acc = {lam: ((Z[va_t] @ Wls[lam] + bl).argmax(-1) + 1 == L[va_t]).double().mean().item() for lam in lams}
    lam_len = _best(len_acc, higher=True)
    return RidgeMap(mx, sx, W.float(), b.float(), Wls[lam_len].float(), bl.float(), lam_slot, float(lam_len),
                    {"mse_per_slot": mse_all, "len_acc": len_acc})


# ---------------------------------------------------------------- the linear identity probe


LOGIT_LAMS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
LBFGS = {"max_iter": 500, "tolerance_grad": 1e-6, "tolerance_change": 1e-9, "history_size": 20}


@dataclass
class LogisticProbe:
    mx: torch.Tensor
    sx: torch.Tensor
    W: torch.Tensor          # (d_in, C)
    b: torch.Tensor          # (C,)
    classes: list            # the labels seen on the fit-train rows
    lam: float
    val: dict                # fit-val accuracy per lambda, iterations, the number of fit-val rows scored

    @torch.no_grad()
    def predict(self, X: torch.Tensor) -> list:
        z = (X.float().cpu() - self.mx) / self.sx
        return [self.classes[j] for j in (z @ self.W + self.b).argmax(-1).tolist()]

    def state_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_state(cls, d: dict) -> LogisticProbe:
        return cls(**d)


def scored(labels: Sequence, classes: Sequence) -> list[int]:
    """Indices of the rows whose label is a class (the only rows a classifier over `classes` can get right)."""
    cs = set(classes)
    return [i for i, y in enumerate(labels) if y in cs]


def logistic_path(Z: torch.Tensor, y: torch.Tensor, n_cls: int, tr: Sequence[int], lams: Sequence[float],
                  lbfgs: dict | None = None) -> dict[float, tuple[torch.Tensor, torch.Tensor, int]]:
    """One multinomial logistic fit per lambda on the `tr` rows of standardised features Z (labels y: class ids in 0..n_cls-1):
    loss = mean cross-entropy + lam * ||W||^2 (bias free), zero initialisation, full-batch L-BFGS (`LBFGS`, or
    `lbfgs` in its place, strong Wolfe) in fp32: deterministic. -> lam -> (W cpu, b cpu, L-BFGS iterations)."""
    tr_l = list(tr)
    out = {}
    for lam in lams:
        W = torch.zeros(Z.shape[1], n_cls, device=Z.device, requires_grad=True)
        b = torch.zeros(n_cls, device=Z.device, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, line_search_fn="strong_wolfe", **(LBFGS if lbfgs is None else lbfgs))
        zt, yt = Z[tr_l], y[tr_l]

        def closure(W=W, b=b, opt=opt, zt=zt, yt=yt, lam=lam):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(zt @ W + b, yt) + lam * W.pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        out[lam] = (W.detach().cpu(), b.detach().cpu(), int(opt.state[opt._params[0]].get("n_iter", 0)))
    return out


def fit_logistic(X: torch.Tensor, labels: Sequence, tr: Sequence[int], va: Sequence[int],
                 lams: Sequence[float] = LOGIT_LAMS, device="cpu", lbfgs: dict | None = None) -> LogisticProbe:
    """Multinomial logistic regression (amendment 1: the spec's "linear probe"): standardised features (fit-train
    mean and sd), classes = the labels on the `tr` rows, `logistic_path` per lambda (`lbfgs`: the L-BFGS settings,
    default `LBFGS`). Lambda by accuracy on the `va` rows whose label is a class (ties to the larger); the
    parameters are the `tr` fit."""
    Xf = X.float().cpu()
    tr_l, va_l = list(tr), list(va)
    classes = sorted({labels[i] for i in tr_l}, key=str)
    cix = {c: j for j, c in enumerate(classes)}
    mx, sx = Xf[tr_l].mean(0), Xf[tr_l].std(0, unbiased=False) + 1e-6
    Z = ((Xf - mx) / sx).to(device)
    y = torch.tensor([cix.get(labels[i], -1) for i in range(len(labels))], device=device)
    va_s = [i for i in va_l if labels[i] in cix]
    path = logistic_path(Z, y, len(classes), tr_l, lams, lbfgs)
    fits, acc, iters = {}, {}, {}
    for lam, (W, b, it) in path.items():
        iters[lam] = it
        with torch.no_grad():
            pred = (Z[va_s].cpu() @ W + b).argmax(-1)
            acc[lam] = (pred == y[va_s].cpu()).float().mean().item() if va_s else 0.0
        fits[lam] = (W, b)
    lam = _best(acc, higher=True)
    return LogisticProbe(mx, sx, fits[lam][0], fits[lam][1], classes, float(lam),
                         {"acc": acc, "iters": iters, "n_val_scored": len(va_s), "n_val": len(va_l)})


# ---------------------------------------------------------------- identity decoding and snap


class EntityCodes:
    """The B entities as slot embeddings (the candidates of the map's descriptive identity read)."""

    def __init__(self, tok, E: torch.Tensor, names: Sequence[str], T: int = T_SLOTS):
        Ef = E.detach().float().cpu()
        keep = [(n, name_ids(tok, n)) for n in dict.fromkeys(names)]
        keep = [(n, ids) for n, ids in keep if 1 <= len(ids) <= T]
        self.names = [n for n, _ in keep]
        self.lens = [len(ids) for _, ids in keep]
        self.C = torch.zeros(len(keep), T, Ef.shape[1], dtype=torch.float64)
        self.Mc = torch.zeros(len(keep), T, dtype=torch.bool)
        for j, (_, ids) in enumerate(keep):
            self.C[j, :len(ids)] = Ef[torch.tensor(ids)].double()
            self.Mc[j, :len(ids)] = True

    def decode(self, P: torch.Tensor) -> list[str | None]:
        """Every candidate of every length, scored on the slots it has (amendment 1: no longer gated on the
        predicted length). Per row and slot, the squared L2 distances to the candidates that have the slot are
        standardised over those candidates; a candidate's score is the mean of its slots' standardised distances;
        the lowest wins."""
        n, T = P.shape[0], self.C.shape[1]
        tot = torch.zeros(n, len(self.names), dtype=torch.float64)
        for i in range(T):
            have = self.Mc[:, i]
            if not bool(have.any()):
                continue
            d = torch.cdist(P[:, i].double(), self.C[have, i]).pow(2)
            z = (d - d.mean(1, keepdim=True)) / (d.std(1, keepdim=True, unbiased=False) + 1e-12)
            tot[:, have] += z
        score = tot / self.Mc.sum(1).double()[None]
        return [self.names[j] for j in score.argmin(-1).tolist()]

    def decode_len(self, P: torch.Tensor) -> tuple[list[str], list[int]]:
        """`decode` and the decoded entity's token count (amendment 2: the splice length of the vec arms)."""
        names = self.decode(P)
        ix = {n: k for n, k in zip(self.names, self.lens)}
        return names, [ix[n] for n in names]


def snap(P: torch.Tensor, E: torch.Tensor, vocab: Sequence[int]) -> torch.Tensor:
    """(n, T, d) slot vectors -> (n, T) token ids: per slot the nearest (L2) of E's rows among `vocab`."""
    V = torch.as_tensor(list(vocab))
    C = E.detach().float().cpu()[V]
    n, T, d = P.shape
    j = torch.cdist(P.reshape(n * T, d).float().cpu(), C).argmin(-1)
    return V[j].view(n, T)


# ---------------------------------------------------------------- MLP


@dataclass
class MLPConfig:
    hidden: int = 2048
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch: int = 256
    max_epochs: int = 100
    patience: int = 8
    len_weight: float = 1.0


class EntityMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, T: int = T_SLOTS, hidden: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.T, self.d_out = T, d_out
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, T * d_out + T))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        o = self.net(z)
        return o[:, :self.T * self.d_out].view(-1, self.T, self.d_out), o[:, self.T * self.d_out:]


def _part(net: EntityMLP, rows: slice) -> dict:
    """What one output (a slot, or the length) needs from a network: the first layer and its output rows."""
    l1, l2 = net.net[0], net.net[3]
    return {"w1": l1.weight.detach().cpu().clone(), "b1": l1.bias.detach().cpu().clone(),
            "w2": l2.weight[rows].detach().cpu().clone(), "b2": l2.bias[rows].detach().cpu().clone()}


def _run_part(p: dict, z: torch.Tensor) -> torch.Tensor:
    return nn.functional.gelu(z @ p["w1"].T + p["b1"]) @ p["w2"].T + p["b2"]


@dataclass
class MLPMap:
    mx: torch.Tensor
    sx: torch.Tensor
    my: torch.Tensor        # (T, d_out) slot target means
    sy: torch.Tensor        # () target scale (sd over present slots)
    parts: list             # T + 1 dicts: slot i from its best fit-val epoch, then the length head from its own
    d_in: int
    d_out: int
    T: int
    cfg: dict
    val: dict

    @torch.no_grad()
    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = (X.float().cpu() - self.mx) / self.sx
        Y = torch.stack([_run_part(self.parts[i], z) for i in range(self.T)], 1)
        return Y * self.sy + self.my[None], _run_part(self.parts[self.T], z).argmax(-1) + 1

    def state_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_state(cls, d: dict) -> MLPMap:
        return cls(**d)


def fit_mlp(X: torch.Tensor, Y: torch.Tensor, M: torch.Tensor, L: torch.Tensor, tr: Sequence[int],
            va: Sequence[int], seed: int, cfg: MLPConfig | None = None, device="cpu") -> MLPMap:
    """Regression on the slot targets (masked MSE in standardised units) + length cross-entropy, fp32. Early stop
    PER OUTPUT (amendment 1): each slot keeps the network of its best fit-val MSE epoch, the length head that of
    its best fit-val cross-entropy; training stops when none of them improved for `patience` epochs."""
    cfg = cfg or MLPConfig()
    tr_t, va_t = torch.as_tensor(list(tr)), torch.as_tensor(list(va))
    Xf = X.float().cpu()
    mx, sx = Xf[tr_t].mean(0), Xf[tr_t].std(0, unbiased=False) + 1e-6
    T, d_out = Y.shape[1], Y.shape[2]
    my = torch.stack([Y[tr_t][M[tr_t, i], i].mean(0) if bool(M[tr_t, i].any()) else torch.zeros(d_out)
                      for i in range(T)])
    cen = (Y[tr_t] - my[None])[M[tr_t]]
    sy = cen.std() + 1e-6 if cen.numel() > 1 else torch.tensor(1.0)
    Zx = ((Xf - mx) / sx).to(device)
    Zy = ((Y - my[None]) / sy).to(device)
    Md, Ld = M.to(device), (L - 1).to(device)
    g = torch.Generator().manual_seed(int(seed))
    torch.manual_seed(int(seed))
    net = EntityMLP(X.shape[1], d_out, T, cfg.hidden, cfg.dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rows = [slice(i * d_out, (i + 1) * d_out) for i in range(T)] + [slice(T * d_out, T * d_out + T)]

    def losses(idx: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
        P, lg = net(Zx[idx])
        m = Md[idx]
        se = (P - Zy[idx]).pow(2).mean(-1)
        mse = se[m].mean()
        ce = nn.functional.cross_entropy(lg, Ld[idx])
        per = [float(se[m[:, i], i].mean().detach()) if bool(m[:, i].any()) else math.inf for i in range(T)]
        return mse + cfg.len_weight * ce, per + [float(ce.detach())]

    best = [math.inf] * (T + 1)
    parts: list = [_part(net, r) for r in rows]
    best_ep = [0] * (T + 1)
    bad, hist = 0, []
    for ep in range(cfg.max_epochs):
        net.train()
        order = tr_t[torch.randperm(len(tr_t), generator=g)].to(device)
        for c in range(0, len(order), cfg.batch):
            loss, _ = losses(order[c:c + cfg.batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            _, per = losses(va_t.to(device))
        hist.append(per)
        improved = False
        for k, v in enumerate(per):
            if v < best[k] - 1e-6:
                best[k], best_ep[k], parts[k], improved = v, ep, _part(net, rows[k]), True
        bad = 0 if improved else bad + 1
        if bad >= cfg.patience:
            break
    return MLPMap(mx, sx, my, torch.as_tensor(float(sy)), parts, X.shape[1], d_out, T, asdict(cfg),
                  {"val_per_output": hist, "best": best, "best_epoch": best_ep, "epochs": len(hist)})


# ---------------------------------------------------------------- the reader


def splice(tok, row: dict, pieces: Sequence) -> list:
    """B2's input with the A-hop phrase replaced by `pieces` (token ids or (d,) embedding vectors)."""
    q = row["question"]
    if row.get("span") is None:
        return _ids(tok, q + ANSWER_SUFFIX)
    s0, s1 = row["span"]
    return _ids(tok, q[:s0].removesuffix(" ")) + list(pieces) + _ids(tok, q[s1:] + ANSWER_SUFFIX)


def text_input(tok, row: dict, name: str) -> list[int]:
    """c6s: the name as text in place of the phrase, re-tokenised (text_channel.build_rows_tier2's string)."""
    q = row["question"]
    if row.get("span") is None:
        return _ids(tok, q + ANSWER_SUFFIX)
    s0, s1 = row["span"]
    return _ids(tok, q[:s0] + name + q[s1:] + ANSWER_SUFFIX)


def _embed_vec(model, seqs: Sequence[Sequence]):
    """Left-padded input embeddings; an int piece is a token id, a tensor piece IS the embedding (cast to E's
    dtype)."""
    E = model.get_input_embeddings().weight
    n = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), n, dtype=torch.long)
    mask = torch.zeros(len(seqs), n, dtype=torch.long)
    vec: list[tuple[int, int, torch.Tensor]] = []
    for b, s in enumerate(seqs):
        off = n - len(s)
        mask[b, off:] = 1
        for j, x in enumerate(s):
            if isinstance(x, torch.Tensor):
                vec.append((b, off + j, x))
            else:
                ids[b, off + j] = int(x)
    emb = E[ids.to(E.device)]
    if vec:
        bi, pj, xs = zip(*vec)
        emb[list(bi), list(pj)] = torch.stack(xs).to(E.device, E.dtype)
    return emb, mask.to(E.device)


@dataclass
class ReaderOut:
    toks: list[list[int]]
    margin: list[float]      # first answer token: top-1 - top-2 logit (full vocabulary)
    logp: list[float]        # log-probability of the emitted answer tokens (stop excluded)


@torch.no_grad()
def reader_greedy(model, seqs: Sequence[Sequence], max_new: int, stop: set[int]) -> ReaderOut:
    """Greedy answer of B2 from piece sequences (ids or embedding vectors), KV-cached."""
    emb, mask = _embed_vec(model, seqs)
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    o = model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
    logits, cache = o.logits[:, -1].float(), o.past_key_values
    E = model.get_input_embeddings().weight
    n = len(seqs)
    toks: list[list[int]] = [[] for _ in range(n)]
    logp = [0.0] * n
    alive = [True] * n
    last = pos[:, -1:]
    top = logits.topk(2, -1).values
    margin = (top[:, 0] - top[:, 1]).tolist()
    eos = min(stop)
    for t in range(max_new):
        lp = logits.log_softmax(-1)
        pick = logits.argmax(-1)
        step = lp.gather(1, pick[:, None])[:, 0].tolist()
        for b, x in enumerate(pick.tolist()):
            if not alive[b]:
                continue
            if x in stop:
                alive[b] = False
                continue
            toks[b].append(x)
            logp[b] += step[b]
        if t == max_new - 1 or not any(alive):
            break
        feed = torch.where(torch.tensor(alive, device=pick.device), pick, torch.full_like(pick, eos))
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        last = last + 1
        o = model(inputs_embeds=E[feed][:, None], attention_mask=mask, position_ids=last, past_key_values=cache,
                  use_cache=True)
        logits, cache = o.logits[:, -1].float(), o.past_key_values
    return ReaderOut(toks, margin, logp)


def stop_ids(model, tok) -> set[int]:
    stop = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    stop = [] if stop is None else (list(stop) if isinstance(stop, (list, tuple)) else [stop])
    return {int(x) for x in stop} | {int(tok.eos_token_id)}


# ---------------------------------------------------------------- arms


def shuf_perm(n: int, seed: int, first_id: str) -> list[int]:
    """The shuffled-state donors of one reader call: a seeded derangement (perm[i] != i). A one-row call cannot be
    deranged: it returns the identity, and `arm_inputs` marks that row `shuffled: false` (the analysis leaves such
    rows out of the S gate)."""
    if n < 2:
        return list(range(n))
    rng = random.Random(f"{seed}:entity-vec-shuf:{first_id}")
    perm = list(range(n))
    while any(i == p for i, p in enumerate(perm)):
        rng.shuffle(perm)
    return perm


def vec_pieces(P: torch.Tensor, L: torch.Tensor) -> list[list[torch.Tensor]]:
    """The first L-hat slot vectors of each row."""
    return [[P[b, i] for i in range(int(L[b]))] for b in range(P.shape[0])]


def snap_pieces(ids: torch.Tensor, L: torch.Tensor) -> list[list[int]]:
    return [ids[b, :int(L[b])].tolist() for b in range(ids.shape[0])]


@dataclass
class Maps:
    ridge: RidgeMap
    mlp: MLPMap | None


SPLICE_RULE = "vec arms: length = token count of the nearest B entity under EntityCodes.decode (amendment 2)"


def arm_inputs(arm: str, tok, rows: Sequence[dict], w: WriterOut, maps: Maps | None, E: torch.Tensor,
               vocab: Sequence[int], seed: int = 0, codes: EntityCodes | None = None) -> tuple[list[list], list[dict]]:
    """Reader inputs of one arm on one reader call (c3soft excluded: it runs through the bus) and per row the extra
    record fields (the name that crossed, the lengths, the donor of a shuffled state). Vec arms (amendment 2): the
    splice length is the token count of the entity `codes.decode` finds for the map's slots (every length scored);
    the map's own vectors (vec-ridge, vec-mlp) or their snapped tokens (vec-ridge-snap) fill that many slots. The
    length head's prediction is recorded, not used."""
    n = len(rows)
    if arm == "argmax":
        return ([splice(tok, r, t) for r, t in zip(rows, w.toks)],
                [{"name": name_text(tok.decode(t)), "n_tokens": len(t)} for t in w.toks])
    if arm == "text":
        names = [name_text(tok.decode(t)) for t in w.toks]
        return [text_input(tok, r, x) for r, x in zip(rows, names)], [{"name": x} for x in names]
    if arm == "text-1step":
        names = [name_text(tok.decode(t[:1])) for t in w.toks]
        return [text_input(tok, r, x) for r, x in zip(rows, names)], [{"name": x} for x in names]
    if maps is None or codes is None:
        raise ValueError(f"arm {arm!r} needs the fitted maps and the entity codes")
    state, extra = w.state, [{} for _ in range(n)]
    if arm.endswith("-shuf"):
        perm = shuf_perm(n, seed, rows[0]["id"])
        state = state[torch.as_tensor(perm)]
        extra = [{"donor": rows[p]["id"], "shuffled": p != i} for i, p in enumerate(perm)]
        arm = arm.removesuffix("-shuf")
    m = maps.mlp if arm == "vec-mlp" else maps.ridge
    if m is None:
        raise ValueError("vec-mlp needs the fitted MLP")
    P, L_head = m.predict(state)
    dec, L = codes.decode_len(P)
    Lt = torch.tensor(L)
    sid = snap(P, E, vocab)
    snapped = [name_text(tok.decode(x)) for x in snap_pieces(sid, Lt)]
    for x, r, s, k, kh, d in zip(extra, rows, snapped, L, L_head.tolist(), dec):
        true = len(name_ids(tok, r["bridge"])) if r.get("bridge") else None
        x.update(L_hat=int(k), pred_len_decode=int(k), pred_len_head=int(kh), decoded_name=d, snap_name=s,
                 len_decode_ok=None if true is None else int(k) == true,
                 len_head_ok=None if true is None else int(kh) == true)
    if arm == "vec-ridge-snap":
        return [splice(tok, r, p) for r, p in zip(rows, snap_pieces(sid, Lt))], extra
    if arm in ("vec-ridge", "vec-mlp"):
        return [splice(tok, r, p) for r, p in zip(rows, vec_pieces(P, Lt))], extra
    raise ValueError(f"unknown arm {arm!r}")


# ---------------------------------------------------------------- timing


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def writer_lean(model, seqs: Sequence[Sequence[int]], steps: int, eos: int, allowed: torch.Tensor):
    """The writer's computation alone, for timing: the prompt pass and every one of the steps - 1 cached greedy
    steps over `allowed`, no confidence statistics, no per-step host transfer. -> the state (B, d) on the model's
    device in its dtype and the greedy tokens (B, steps) on the device (eos after a row stopped). Its tokens are
    `writer_pass`'s (tests)."""
    emb, mask = _embed(model, seqs, None)
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    out = model.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, use_cache=steps > 1)
    h = out.last_hidden_state[:, -1]
    logits, cache = model.lm_head(h), out.past_key_values
    E = model.get_input_embeddings().weight
    al = allowed.to(h.device)
    alive = torch.ones(h.shape[0], dtype=torch.bool, device=h.device)
    picks, last = [], pos[:, -1:]
    for t in range(steps):
        nxt = al[logits[:, al].argmax(-1)]
        nxt = torch.where(alive, nxt, torch.full_like(nxt, eos))
        alive = alive & (nxt != eos)
        picks.append(nxt)
        if t == steps - 1:
            break
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        last = last + 1
        o = model(inputs_embeds=E[nxt][:, None], attention_mask=mask, position_ids=last, past_key_values=cache,
                  use_cache=True, logits_to_keep=1)
        logits, cache = o.logits[:, -1], o.past_key_values
    return h, torch.stack(picks, 1)


def device_map(m: RidgeMap | MLPMap, device, dtype):
    """The map moved to `device` in `dtype` (the model's): X (B, d) on that device -> slot vectors and L-hat there.
    Built once, outside the timed region."""
    mx, sx = m.mx.to(device, dtype), m.sx.to(device, dtype)
    if isinstance(m, RidgeMap):
        W, b = m.W.to(device, dtype), m.b.to(device, dtype)
        Wl, bl = m.Wl.to(device, dtype), m.bl.to(device, dtype)

        def run(X):
            z = (X - mx) / sx
            return torch.einsum("nd,tde->nte", z, W) + b[None], (z @ Wl + bl).argmax(-1) + 1
        return run
    parts = [{k: v.to(device, dtype) for k, v in p.items()} for p in m.parts]
    my, sy = m.my.to(device, dtype), m.sy.to(device, dtype)

    def run_mlp(X):
        z = (X - mx) / sx
        Y = torch.stack([_run_part(parts[i], z) for i in range(m.T)], 1)
        return Y * sy + my[None], _run_part(parts[m.T], z).argmax(-1) + 1
    return run_mlp


@torch.no_grad()
def time_writer(model, seqs: Sequence[Sequence[int]], mode: str, steps: int, eos: int, allowed: torch.Tensor,
                maps: Maps | None = None, batch: int = 128, warmup: int = 2, device="cpu") -> dict:
    """Writer seconds per query at `batch`: per full batch, synchronise, run, synchronise; the median and mean
    over the timed batches (the first `warmup` batches are run and not timed). Both modes run `writer_lean` (no
    statistics, no per-step host transfer). mode "steps": the prompt pass and every one of the T - 1 cached steps;
    "vec-ridge" / "vec-mlp": the prompt pass and the map, on the model's device in its dtype."""
    chunks = [seqs[i:i + batch] for i in range(0, len(seqs) - batch + 1, batch)]
    if len(chunks) <= warmup:
        raise ValueError(f"timing needs more than {warmup} full batches of {batch} (got {len(chunks)})")
    E = model.get_input_embeddings().weight
    run = None
    if mode != "steps":
        m = maps.mlp if mode == "vec-mlp" else maps.ridge
        run = device_map(m, E.device, E.dtype)
    per: list[float] = []
    for j, c in enumerate(chunks):
        _sync(device)
        t0 = time.perf_counter()
        if mode == "steps":
            writer_lean(model, c, steps, eos, allowed)
        else:
            h, _ = writer_lean(model, c, 1, eos, allowed)
            run(h)
        _sync(device)
        if j >= warmup:
            per.append((time.perf_counter() - t0) / len(c))
    per.sort()
    return {"mode": mode, "batch": batch, "n_batches": len(per), "median_s_per_query": per[len(per) // 2],
            "mean_s_per_query": sum(per) / len(per), "path": "writer_lean + device_map"}
