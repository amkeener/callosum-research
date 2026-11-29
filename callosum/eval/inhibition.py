"""Two-way, confidence-driven inhibition between frozen specialists (specs/plan/plan-adw-two-way-inhibition.md;
pre-registration in experiments/tier2/README.md). Eval only: nothing here trains, every scalar is set on the
selection split by a closed-form rule or a small grid.

Gate map (the plan's gate rule; a sigmoid on a bounded pre-activation, its start from the base rate):
    g = sigmoid(k * (clip(z, -4, 4) - tau))
z = the confidence signal standardised on the selection split (mean and sd of its finite values; a non-finite
signal counts as the clip's end: -inf and nan -> -4, +inf -> +4), tau in [-4, 4] set by bisection so that the mean
gate on the selection split equals the base rate of rows on which the gate should be open, k from K_GRID.

Part R (chain: A writes, B reads). Two passes of the reader per row: the write pass (C3-soft: A's soft handoff at
temperature T at the name positions, the pre-name span tokens hidden) and the hidden-span pass (tier 2's
`--force-gate 0 --force-hide 1 --hide-span`: every span token leaves B's attention and the rotary positions close
up). The two inputs differ in length, so they are not blended position by position: the write weight w in [0, 1]
blends B's FIRST-ANSWER-TOKEN LOGITS,
    z = w * z_write + (1 - w) * z_hide          (w = 1 and w = 0 return the pass's logits untouched)
and R3-signed, where g_B > 0.5, uses z = z_hide + lam * (z_hide - z_write).

Decode rule for the rest of a multi-token answer (fixed here, `decide`): the first token is the argmax of the
blended logits; the answer is then continued greedily by ONE pass, the one with the larger blended weight (the
write pass when w >= 0.5, the hidden-span pass otherwise; a pushed R3-signed row continues from the hidden-span
pass), with the chosen first token fed to it. When the chosen token is that pass's own first token the
continuation is the pass's own greedy answer, so w = 1 is C3-soft and w = 0 the hidden-span pass token for token.
Only the first token is blended: the tier 2 answers are entity names whose first token nearly always fixes the
entity, and blending later steps would need both passes to be fed a token one of them did not choose at every
step.

Extra arm R3-emb (owner decision 2, exploratory): the same weight applied in the reader's embedding space in one
pass, the soft token blended toward the neutral name (`Bus.set_row_mix`: w * p + (1 - w) * uniform over the name
vocabulary, i.e. the embedding blended toward the mean name embedding); w = 1 is C3-soft, w = 0 is NOT the
hidden-span pass (a neutral name is still written).

Part P (peers): one shared greedy decode from the weighted mixture of the parts' next-token distributions,
log sum_i w_i p_i computed in fp64 (`mixture_decode`); the same chosen token is fed to every part at every step. A
row whose weight is one-hot decides on that part's own logits, so weight (1, 0) is part A's greedy answer exactly.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import torch

Z_CLIP = 4.0
K_GRID = (1.0, 2.0, 4.0, 8.0)
LAM_GRID = (0.5, 1.0)
T_GRID = (0.5, 0.7, 1.0, 1.5, 2.0, 3.0)   # tier 2's C3-soft grid (README "C3 fix arm"); ties go to the first
SHUF_SEEDS = (0, 1, 2)
SIGNAL_A = "pmax_min"                     # c_A: the writer's smallest top-1 mass over its handoff tokens
SIGNAL_B = "margin"                       # c_B0: B's first-token logit margin on the hidden-span pass
R_BLEND_ARMS = ("R0", "R-hide", "R1", "R2", "R3", "R3-signed", "R-hard", "R-oracle") + tuple(
    f"R-shuf-s{s}" for s in SHUF_SEEDS)
R_ARMS = R_BLEND_ARMS + ("R-pick", "R3-emb")
P_ARMS = ("P0", "P-self", "P2", "P-wta", "P-oracle", "A-alone", "B-alone") + tuple(f"P-shuf-s{s}" for s in SHUF_SEEDS)


def _t(x) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float64)


# ---------------------------------------------------------------- the gate map


def zscore(raw, mu: float, sd: float) -> torch.Tensor:
    """(raw - mu) / sd clipped to [-Z_CLIP, Z_CLIP]; nan and -inf -> -Z_CLIP, +inf -> +Z_CLIP."""
    z = (_t(raw) - mu) / sd
    return torch.nan_to_num(z, nan=-Z_CLIP, posinf=Z_CLIP, neginf=-Z_CLIP).clamp(-Z_CLIP, Z_CLIP)


def gate_map(z, k: float, tau: float) -> torch.Tensor:
    """g = sigmoid(k * (clip(z, -4, 4) - tau)), in (0, 1)."""
    return torch.sigmoid(float(k) * (_t(z).clamp(-Z_CLIP, Z_CLIP) - float(tau)))


def fit_tau(z, k: float, base_rate: float) -> float:
    """tau in [-Z_CLIP, Z_CLIP] with mean gate = base_rate (the mean gate falls as tau rises: bisection). A base
    rate outside what tau can reach in that range returns the nearer end."""
    z = _t(z)
    lo, hi = -Z_CLIP, Z_CLIP
    if float(gate_map(z, k, lo).mean()) <= base_rate:
        return lo
    if float(gate_map(z, k, hi).mean()) >= base_rate:
        return hi
    for _ in range(80):
        mid = (lo + hi) / 2
        if float(gate_map(z, k, mid).mean()) > base_rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass
class GateSpec:
    """One gate: the signal's standardiser (selection split) and the two scalars k, tau."""
    signal: str
    mu: float
    sd: float
    k: float
    tau: float
    base_rate: float
    mean_gate: float          # the mean gate on the selection split (= base_rate unless tau hit an end)
    n: int = 0

    def __call__(self, raw) -> torch.Tensor:
        return gate_map(zscore(raw, self.mu, self.sd), self.k, self.tau)

    def z(self, raw) -> torch.Tensor:
        return zscore(raw, self.mu, self.sd)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> GateSpec:
        return cls(**{k: d[k] for k in ("signal", "mu", "sd", "k", "tau", "base_rate", "mean_gate", "n") if k in d})


def standardiser(raw) -> tuple[float, float]:
    """Mean and (population) sd of the finite values; sd floored at 1e-6."""
    x = _t(raw)
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return 0.0, 1.0
    return float(x.mean()), max(float(x.std(unbiased=False)), 1e-6)


def fit_gate(signal: str, raw, k: float, base_rate: float) -> GateSpec:
    """The gate for one signal from its selection-split values: standardise, then tau from the base rate."""
    if not 0.0 < base_rate < 1.0:
        raise ValueError(f"base rate {base_rate} outside (0, 1): the gate would be a constant")
    mu, sd = standardiser(raw)
    z = zscore(raw, mu, sd)
    tau = fit_tau(z, k, base_rate)
    return GateSpec(signal, mu, sd, float(k), tau, float(base_rate), float(gate_map(z, k, tau).mean()), int(z.numel()))


def auc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """P(a positive's score > a negative's), ties half; None when either side is empty. Non-finite scores are
    ordered as floats (-inf lowest); nan counts as -inf."""
    if not len(pos) or not len(neg):
        return None
    x = torch.nan_to_num(_t(pos), nan=-math.inf)[:, None]
    y = torch.nan_to_num(_t(neg), nan=-math.inf)[None, :]
    return float(((x > y).double() + 0.5 * (x == y).double()).mean())


# ---------------------------------------------------------------- shuffled control


def derangement(n: int, seed: int) -> list[int]:
    """A seeded permutation with no fixed point: row i takes the confidence of row perm[i] != i."""
    if n < 2:
        raise ValueError("a derangement needs at least two rows")
    rng = random.Random(f"{seed}:inhibition-derange:{n}")
    perm = list(range(n))
    while any(i == p for i, p in enumerate(perm)):
        rng.shuffle(perm)
    return perm


def moved_fraction(perm: Sequence[int], kinds: Sequence, persons: Sequence) -> float:
    """Q-e: the share of rows whose donor is of the other kind or about another person."""
    n = len(perm)
    return sum(kinds[i] != kinds[p] or persons[i] != persons[p] for i, p in enumerate(perm)) / max(1, n)


# ---------------------------------------------------------------- Part R: write weights and the blend


def write_weight(arm: str, g_a, g_b, needs_a=None) -> torch.Tensor:
    """The write weight w in [0, 1] per row. g_a = g_A(c_A), g_b = g_B(c_B0) (for R-shuf: another row's);
    needs_a (R-oracle): 1 on rows that need A's write, 0 on distractors."""
    g_a, g_b = _t(g_a), _t(g_b)
    if arm == "R0":
        return torch.ones_like(g_a)
    if arm == "R-hide":
        return torch.zeros_like(g_a)
    if arm == "R1":
        return g_a.clone()
    if arm == "R2":
        return 1.0 - g_b
    if arm in ("R3", "R3-signed", "R3-emb") or arm.startswith("R-shuf"):
        return g_a * (1.0 - g_b)
    if arm == "R-hard":
        return ((g_a > 0.5) & ~(g_b > 0.5)).double()
    if arm == "R-oracle":
        if needs_a is None:
            raise ValueError("R-oracle needs the row kinds")
        return _t(needs_a).clone()
    raise ValueError(f"no write weight for arm {arm!r}")


def blend_logits(z_write: torch.Tensor, z_hide: torch.Tensor, w, lam: float | None = None,
                 push: torch.Tensor | None = None) -> torch.Tensor:
    """(B, V) first-token logits: w * z_write + (1 - w) * z_hide, the ends returned untouched; rows in `push`
    (R3-signed: g_B > 0.5) get z_hide + lam * (z_hide - z_write)."""
    w = torch.as_tensor(w).to(z_write.device, z_write.dtype).view(-1, 1)
    z = w * z_write + (1.0 - w) * z_hide
    z = torch.where(w >= 1.0, z_write, torch.where(w <= 0.0, z_hide, z))
    if push is not None and lam:
        z = torch.where(push.to(z.device).view(-1, 1), z_hide + float(lam) * (z_hide - z_write), z)
    return z


@dataclass
class Decision:
    first: torch.Tensor       # (B,) the chosen first answer token
    from_write: torch.Tensor  # (B,) bool: the write pass continues the answer (else the hidden-span pass)
    margin: torch.Tensor      # (B,) top-1 minus top-2 of the blended logits


def decide(z_write: torch.Tensor, z_hide: torch.Tensor, w, lam: float | None = None,
           push: torch.Tensor | None = None) -> Decision:
    """The decode rule (module docstring): argmax of the blend, continued by the pass with the larger weight."""
    z = blend_logits(z_write, z_hide, w, lam, push)
    top = z.float().topk(2, -1).values
    from_write = torch.as_tensor(w).to(z.device) >= 0.5
    if push is not None and lam:
        from_write = from_write & ~push.to(z.device)
    return Decision(z.argmax(-1), from_write, top[:, 0] - top[:, 1])


@dataclass
class ArmSpec:
    """One Part R arm on one batch: the write weight per row and, for R3-signed, lam and the pushed rows."""
    w: torch.Tensor
    lam: float | None = None
    push: torch.Tensor | None = None
    emb: bool = False         # R3-emb: one write pass with the soft token blended toward the neutral name


# ---------------------------------------------------------------- Part R: the two passes on the tier 2 bridge


@dataclass
class PassOut:
    gen: torch.Tensor           # (B, n_new) generated ids after the prompt
    first_logits: torch.Tensor  # (B, V) fp32 logits of the first answer token (before any forcing)
    first: torch.Tensor         # (B,) the first generated token
    margin: list[float]         # top-1 minus top-2 of first_logits
    logp: list[float]           # log-probability of the generated answer tokens (the terminator excluded)
    text: list[str] = field(default_factory=list)


class _ForceFirst:
    """Logits processor: the first generated token of row b is forced[b] (rows with forced < 0 are left alone)."""

    def __init__(self, forced: torch.Tensor, n_in: int):
        self.forced, self.n_in = forced, n_in

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] != self.n_in:
            return scores
        rows = self.forced >= 0
        if not bool(rows.any()):
            return scores
        out = scores.clone()
        out[rows] = -float("inf")
        out[rows, self.forced[rows]] = 0.0
        return out


class ChainPasses:
    """The write pass and the hidden-span pass of a tier 2 soft-token bridge (a `BridgeTrainee` with head
    a_unembed, the embed codebook and hide lead: `configs/tier2/c3softt05-tier2.yaml`). Each pass sets the bus's
    eval overrides itself, so the order of calls does not matter."""

    def __init__(self, trainee, tok, max_new_tokens: int = 12):
        self.tr, self.tok, self.max_new = trainee, tok, max_new_tokens
        model = trainee.cm.specialists[trainee.reader]
        stop = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        stop = [] if stop is None else (list(stop) if isinstance(stop, (list, tuple)) else [stop])
        self.stop = {int(x) for x in stop} | {int(tok.eos_token_id)}

    def _generate(self, batch: dict, forced: Sequence[int] | None, rows: Sequence[int] | None) -> PassOut:
        r, w = batch["reader"], batch["writer"]
        if rows is not None:
            idx = torch.as_tensor(list(rows), device=r["input_ids"].device)
            r = {k: v.index_select(0, idx) for k, v in r.items()}
            w = {k: v.index_select(0, idx) for k, v in w.items()}
        n_in = r["input_ids"].shape[1]
        kw: dict = {"max_new_tokens": self.max_new, "pad_token_id": self.tr.pad, "output_logits": True,
                    "return_dict_in_generate": True}
        if forced is not None:
            from transformers import LogitsProcessorList
            f = torch.as_tensor(list(forced), device=r["input_ids"].device, dtype=torch.long)
            kw["logits_processor"] = LogitsProcessorList([_ForceFirst(f, n_in)])
        out = self.tr.cm.generate(self.tr.reader, r, {n: w for n in self.tr.writers}, **kw)
        gen = out.sequences[:, n_in:]
        z0 = out.logits[0].float()
        top = z0.topk(2, -1).values
        logp = [0.0] * gen.shape[0]
        alive = [True] * gen.shape[0]
        for t, lg in enumerate(out.logits):
            lp = lg.float().log_softmax(-1).gather(1, gen[:, t:t + 1]).squeeze(1).tolist()
            for b, tk in enumerate(gen[:, t].tolist()):
                if not alive[b]:
                    continue
                if tk in self.stop:
                    alive[b] = False
                else:
                    logp[b] += lp[b]
        return PassOut(gen, z0, gen[:, 0], (top[:, 0] - top[:, 1]).tolist(), logp,
                       self.tok.batch_decode(gen, skip_special_tokens=True))

    def write(self, batch: dict, temp: float, forced: Sequence[int] | None = None,
              rows: Sequence[int] | None = None, row_mix: torch.Tensor | None = None) -> PassOut:
        """C3-soft: write gate 1, the pre-name tokens hidden, A's head at temperature `temp`."""
        bus = self.tr.cm.bus
        bus.set_force_gate(1.0)
        bus.set_hide(1.0, False)
        bus.set_head_temp(temp)
        bus.set_row_mix(row_mix)
        try:
            return self._generate(batch, forced, rows)
        finally:
            bus.set_row_mix(None)

    def hide(self, batch: dict, forced: Sequence[int] | None = None, rows: Sequence[int] | None = None) -> PassOut:
        """The hidden-span pass: no write, every span token hidden (tier 2's phrase-removed landmark)."""
        bus = self.tr.cm.bus
        bus.set_force_gate(0.0)
        bus.set_hide(1.0, True)
        bus.set_row_mix(None)
        return self._generate(batch, forced, rows)

    def writer_conf(self, batch: dict) -> list[dict]:
        """c_A per row, read off the bus after a full-batch `write` (tier 2's `_tier2_a_conf.py` statistics at
        temperature 1 over the aligned name positions): pmax_min, pmax_mean, logp_sum, margin_min, neg_ent,
        n_steps, and the name A emitted. A row with no aligned position gets -inf on every score."""
        mod = self.tr.cm.bus.readers[0][self.tr.reader]
        raw = next(iter(mod.last_logits.values())).float()
        aligned = batch["reader"]["write_mask"].bool() & (raw[..., -1] < 1e3)
        p = (raw * float(mod.temp)).softmax(-1)
        top = p.topk(2, -1)
        ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
        vocab = self.tr.vocab
        out = []
        for j in range(raw.shape[0]):
            m = aligned[j]
            if not bool(m.any()):
                out.append({"n_steps": 0, "name": "", **{s: float("-inf") for s in
                                                         ("pmax_min", "pmax_mean", "logp_sum", "margin_min", "neg_ent")}})
                continue
            pm, mg, en = top.values[j, m, 0], top.values[j, m, 0] - top.values[j, m, 1], ent[j, m]
            ids = [vocab[c] for c in top.indices[j, m, 0].tolist() if c < len(vocab)]
            out.append({"n_steps": int(m.sum()), "name": " ".join(self.tok.decode(ids).split()),
                        "pmax_min": pm.min().item(), "pmax_mean": pm.mean().item(),
                        "logp_sum": pm.clamp_min(1e-12).log().sum().item(), "margin_min": mg.min().item(),
                        "neg_ent": -en.mean().item()})
        return out


def _pass_rows(po: PassOut) -> list[dict]:
    return [{"pred": t, "margin": m, "logp": lp, "first": int(f)}
            for t, m, lp, f in zip(po.text, po.margin, po.logp, po.first.tolist())]


@torch.no_grad()
def run_chain_batch(passes: ChainPasses, batch: dict, temp: float, arms: dict[str, ArmSpec] | None = None,
                    hide: bool = True) -> dict:
    """Both passes on one batch and every arm's answer under the decode rule. -> {"write": [...], "hide": [...],
    "c_a": [...], "arms": {name: [{pred, margin, first, src, forced, w}]}} with one dict per row. Forced
    continuations (the chosen first token is not the continuing pass's own) run on the rows that need them, one
    extra generate per distinct (pass, token) round. `hide=False` runs the write pass alone (no arms)."""
    pw = passes.write(batch, temp)
    out: dict = {"write": _pass_rows(pw), "c_a": passes.writer_conf(batch), "hide": None, "arms": {}}
    if not hide:
        return out
    ph = passes.hide(batch)
    out["hide"] = _pass_rows(ph)
    arms = arms or {}
    own = {"write": pw, "hide": ph}
    plans: dict[str, Decision] = {}
    need: dict[str, dict[int, list[int]]] = {"write": {}, "hide": {}}
    for name, a in arms.items():
        if a.emb:
            continue
        d = plans[name] = decide(pw.first_logits, ph.first_logits, a.w, a.lam, a.push)
        for b, (tk, fw) in enumerate(zip(d.first.tolist(), d.from_write.tolist())):
            src = "write" if fw else "hide"
            if tk != int(own[src].first[b]):
                toks = need[src].setdefault(b, [])
                if tk not in toks:
                    toks.append(tk)
    forced: dict[tuple[str, int, int], str] = {}
    for src, by_row in need.items():
        rnd = 0
        while True:
            rows = [b for b, toks in by_row.items() if len(toks) > rnd]
            if not rows:
                break
            toks = [by_row[b][rnd] for b in rows]
            po = passes.write(batch, temp, toks, rows) if src == "write" else passes.hide(batch, toks, rows)
            forced.update({(src, b, tk): txt for b, tk, txt in zip(rows, toks, po.text)})
            rnd += 1
    for name, a in arms.items():
        if a.emb:
            po = passes.write(batch, temp, row_mix=a.w.to(pw.first_logits.device))
            out["arms"][name] = [{**r, "src": "emb", "forced": False, "w": float(w)}
                                 for r, w in zip(_pass_rows(po), a.w.tolist())]
            continue
        d, recs = plans[name], []
        for b, (tk, fw, mg, w) in enumerate(zip(d.first.tolist(), d.from_write.tolist(), d.margin.tolist(),
                                                a.w.tolist())):
            src = "write" if fw else "hide"
            is_own = tk == int(own[src].first[b])
            recs.append({"pred": own[src].text[b] if is_own else forced[(src, b, tk)], "margin": mg, "first": tk,
                         "src": src, "forced": not is_own, "w": float(w)})
        out["arms"][name] = recs
    return out


def pick_pass(write: dict, hide: dict) -> dict:
    """R-pick: the finished answer of the pass with the larger first-token margin (a tie keeps the write pass)."""
    src = "hide" if hide["margin"] > write["margin"] else "write"
    r = hide if src == "hide" else write
    return {"pred": r["pred"], "margin": r["margin"], "first": r["first"], "src": src, "forced": False,
            "w": 1.0 if src == "write" else 0.0}


# ---------------------------------------------------------------- Part P: peers


def peer_weights(arm: str, g_a, g_b, z_a=None, z_b=None, owner_a=None, other_a=None, other_b=None) -> torch.Tensor:
    """(B, 2) normalised mixture weights (part A, part B). g_x = g(c_x) on the row; z_x = the standardised
    confidence (P-wta compares these: the parts' raw margins are on different scales); owner_a (P-oracle): 1 where
    A owns the question, 0 where B does; other_a / other_b (P-shuf): the OTHER part's gate from another row
    (default: the row's own). A row whose two weights are both zero falls back to (1/2, 1/2)."""
    g_a, g_b = _t(g_a), _t(g_b)
    if arm == "P0":
        wa, wb = torch.full_like(g_a, 0.5), torch.full_like(g_a, 0.5)
    elif arm == "P-self":
        wa, wb = g_a, g_b
    elif arm == "P2" or arm.startswith("P-shuf"):
        oa = g_a if other_a is None else _t(other_a)
        ob = g_b if other_b is None else _t(other_b)
        wa, wb = g_a * (1.0 - ob), g_b * (1.0 - oa)
    elif arm == "P-wta":
        za, zb = _t(z_a), _t(z_b)
        wa = (za > zb).double() + 0.5 * (za == zb).double()
        wb = 1.0 - wa
    elif arm == "P-oracle":
        wa = _t(owner_a)
        wb = 1.0 - wa
    elif arm == "A-alone":
        wa, wb = torch.ones_like(g_a), torch.zeros_like(g_a)
    elif arm == "B-alone":
        wa, wb = torch.zeros_like(g_a), torch.ones_like(g_a)
    else:
        raise ValueError(f"no peer weights for arm {arm!r}")
    w = torch.stack([wa, wb], 1)
    s = w.sum(1, keepdim=True)
    return torch.where(s > 1e-12, w / s.clamp_min(1e-12), torch.full_like(w, 0.5))


@torch.no_grad()
def mixture_decode(models: Sequence, seqs: Sequence[Sequence[int]], weights: torch.Tensor, steps: int,
                   eos: int) -> tuple[list[list[int]], list[float], list[float]]:
    """One shared greedy decode from the weighted mixture of the parts' next-token distributions. models: N
    frozen LMs over one vocabulary, each reading the same prompt (`seqs`: token ids per row); weights (B, N), rows
    summing to 1. -> per row the emitted tokens (eos excluded), the first decision's margin (top-1 minus top-2 of
    the mixture's log-probability; for a one-hot row the part's logit margin) and the mixture log-probability of
    the emitted tokens. KV-cached, as `callosum.eval.chain.greedy`; the chosen token is fed to every part."""
    from callosum.eval.chain import _embed, _step
    w = weights.to(torch.float64)
    one_hot = (w.max(1).values >= 1.0)
    sole = w.argmax(1)
    st = []
    for m in models:
        emb, mask = _embed(m, seqs, None)
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        logits, cache = _step(m, emb, mask, pos, None)
        st.append({"m": m, "mask": mask, "last": pos[:, -1:], "logits": logits, "cache": cache})
    B = len(seqs)
    toks: list[list[int]] = [[] for _ in seqs]
    logp = [0.0] * B
    alive = [True] * B
    margins: list[float] = []
    for t in range(steps):
        dev = st[0]["logits"].device
        logw = w.to(dev).log()
        lps = torch.stack([s["logits"].to(dev).double().log_softmax(-1) + logw[:, i:i + 1]
                           for i, s in enumerate(st)])
        mix = torch.logsumexp(lps, 0)
        pick = mix.argmax(-1)
        raw = torch.stack([s["logits"].to(dev) for s in st], 1)            # (B, N, V)
        own = raw[torch.arange(B, device=dev), sole.to(dev)]                # the sole part's logits
        oh = one_hot.to(dev)
        pick = torch.where(oh, own.argmax(-1), pick)
        if t == 0:
            tm = mix.topk(2, -1).values
            to = own.double().topk(2, -1).values
            margins = torch.where(oh, to[:, 0] - to[:, 1], tm[:, 0] - tm[:, 1]).tolist()
        lp = mix.gather(1, pick[:, None]).squeeze(1).tolist()
        for b, (x, keep) in enumerate(zip(pick.tolist(), alive)):
            if not keep:
                continue
            if x == eos:
                alive[b] = False
                continue
            toks[b].append(x)
            logp[b] += lp[b]
        if t == steps - 1 or not any(alive):
            break
        feed = torch.where(torch.tensor(alive, device=dev), pick, torch.full_like(pick, eos))
        for s in st:
            m = s["m"]
            E = m.get_input_embeddings().weight
            s["mask"] = torch.cat([s["mask"], torch.ones_like(s["mask"][:, :1])], 1)
            s["last"] = s["last"] + 1
            s["logits"], s["cache"] = _step(m, E[feed.to(E.device)][:, None], s["mask"], s["last"], s["cache"])
    return toks, margins, logp


# ---------------------------------------------------------------- selection


def j_metric(acc_joint: float, acc_dis: float) -> float:
    """The primary metric J: the mean of the accuracy on the rows that need A and on the type-matched distractors."""
    return 0.5 * (acc_joint + acc_dis)


def first_best(scores: dict, order: Sequence) -> object:
    """The candidate with the highest score; a tie goes to the earlier one in `order`."""
    best = None
    for c in order:
        if c in scores and (best is None or scores[c] > scores[best]):
            best = c
    if best is None:
        raise ValueError("no candidate scored")
    return best
