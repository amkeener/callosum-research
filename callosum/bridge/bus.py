"""The shared bus: k latent tokens per tapped depth, written by every model, read by every model.

Per slot s and model m (writer): `latents = Attn(Q_{s,m}, P_{s,m} h_m)` — k learned queries over the
projected prompt states (mode `narrow`), or the projected states themselves (mode `wide`, CALM-style
full width). Per slot s, reader r and other writer w:

    c_{r<-w} = Out_{s,r}( Attn(R_{s,r} h_r, latents_w) )
    c_{r<-w} <- a_{s,r<-w} * c_{r<-w} / rms(c_{r<-w})      (per token; a learned scalar, init 1)
    g_{r<-w} = tanh(W_{s,r<-w} [h_r ; c_{r<-w}] + b)     (zero-init, so g == 0 at step 0)
    h_r     <- h_r + sum_w g_{r<-w} * c_{r<-w}

The RMS bound (2026-10-25) keeps the residual add finite under fp16 at lr 1e-3: the 40-epoch
transport run's unbounded Out grew until B's forward overflowed (loss scale 65536 -> 0, NaN).
|delta| per token is at most sum_w |a| sqrt(d_model), whatever Out's weights do.

No softmax across writers. Mode `nogate` fixes g = 1 and zero-inits Out instead, so step 0 still
reproduces each specialist exactly.

Write `interp` (2026-10-25, plan deviations 4-5, after activation patching showed that B integrates
an operand only when the whole key span is rewritten): the reader interpolates towards the bus
content in h units at the positions it is told to write to, and leaves every other position alone:

    c_hat   = a * Out(ctx) / rms(Out(ctx))              (unit rms in standardised units)
    c_h     = mu + sd * c_hat                           (back in the reader's h units)
    m       = clamp(tanh(W [z ; c_hat] + b), 0, 1)      (zero-init -> m == 0; clamp passes gradient at 0)
    h      <- h + sum_w m_w * mask * (c_h,w - h)        mask = write_mask (the key-span tokens)

m in [0, 1] cannot express suppression (the H3 inhibition ablation needs a redesign after G1) and
the span mask tells the bridge where to write instead of letting it learn that (tier 1
simplification; an attention-based write is tier 2 work). `gate_stats` reports m on and off the span. Parameters are fp32; hidden states are cast up and the residual
is cast back to the reader's dtype. N writers scale the bus linearly (N x k tokens per slot).

Standardisation (2026-10-25, after the decisive arms failed): a Qwen3 residual stream carries one to
three massive-activation dims (|h| ~ 1e4 against a median of 1-6). Fed raw into a per-token LayerNorm
they own its variance, so the normalised vector is ~32 on those dims and ~0.03 everywhere else for
every token of every prompt: the writer's latents and the reader's query were content-blind, the
reader added a constant as large as h, and the gate (reading raw h) saturated in 40 steps. Every
`h` entering the bus is therefore first standardised per dimension, (h - mu) / sd, with mu and sd
frozen buffers calibrated on the first forward (so they are saved with the bridge and do not
train). `BusConfig.standardize=False` restores the raw path for the record.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

MODES = ("narrow", "wide", "nogate")
WRITES = ("add", "interp", "codebook")
READS = ("attn", "aligned")
N_SLOT_IDS = 33  # key index (< 3) x offset from the span end (< 11); tier 1 default (BusConfig.n_slot_ids)
N_DIGITS = 11    # 0-9, 10 = leading token (the space's state); tier 1 default (BusConfig.n_classes)
CORR_CAP = 4.0   # codebook write: |correction| <= CAP sd per dimension


@dataclass
class BusConfig:
    d_models: list[int]          # hidden size per model, in model order
    n_slots: int = 3
    k: int = 16
    d_bus: int = 512
    n_heads: int = 8
    mode: str = "narrow"
    names: list[str] = field(default_factory=list)  # model names; default m0, m1, ...
    standardize: bool = True     # per-dim (h - mu) / sd before the bus, calibrated on the first forward
    write: str = "add"           # "add": h + g * c (signed gate); "interp": span-masked (1 - m) h + m c_h;
                                 # "codebook": interp with the write = soft digit lookup in a fixed codebook + correction
    corr_cap: float = CORR_CAP   # codebook: bound on the correction in sd per dim; 0 = no correction (pure lookup)
    read: str = "attn"           # "attn": Perceiver cross-attention over the writer's latents; "aligned": the reader at
                                 # position p reads the writer's wide latent at position p (same prompt, same padding),
                                 # no attention, digit logits = Linear(latent) (plan deviation 12, 2026-10-26)
    step_mode: str = "token"     # phase 1b writer steps: "token" = the writer's argmax token is fed back (scaffolded);
                                 # "continuous" = its post-norm last-layer state through a trainable d x d adapter per
                                 # writer (Coconut-style, plan step 13 (b), 2026-10-28); the adapter lives in the Bus
    step_feed_norm: str = "embed"  # continuous: "embed" rescales the fed state to the writer's mean input-embedding norm
                                 # (LatentMAS); "none" feeds the raw post-norm state (~100x an embedding on Qwen3: the
                                 # thought dominates the residual and fp16 overflows once the adapter moves, 2026-10-28)
    n_slot_ids: int = N_SLOT_IDS  # codebook rows per slot id; tier 2 has one key per prompt: 11 offsets
    n_classes: int = N_DIGITS    # codebook classes per slot id (the reader's head size): tier 1 the ten digits +
                                 # leading; tier 2 the entity-name tokens + leading (BridgeTrainee sets both, 2026-10-29)
    gate: str = "clamp"          # interp / codebook: "clamp" m = clamp(tanh(s), 0, 1) (tier 1; dead below 0);
                                 # "signed" m = tanh(s) in [-1, 1] (tier 2, plan step 7): no dead zone, m < 0 moves
                                 # the state away from the write (suppression); zero-init keeps the step-0 identity
    head: str = "learned"        # codebook + aligned: "learned" = Linear(d_bus) on the writer's latent; "a_unembed" (tier 2
                                 # fix arm, 2026-10-29) = Linear(d_writer) on the writer's post-norm last-layer state at
                                 # the decision position, initialised from the writer's own LM-head rows over the class
                                 # tokens (eos = leading), so step 0 reproduces the writer's distribution; the writer's
                                 # latents (Writer) are bypassed and unaligned span tokens are leading
    head_write: str = "soft"     # codebook: "soft" = the codebook under the head's softmax (A's uncertainty reaches B);
                                 # "argmax" = the entry of the head's top class (discrete; the soft-information contrast)
    head_temp: float = 1.0       # a_unembed: the head's logits are divided by this (chosen on val people, 2026-10-29)
    gate_ctx: bool = False       # the write (and hide) gate also reads the writer's latent at the position (at the
                                 # embeddings B's own state is context-free; A's state there carries the prompt's context)
    hide: str = "none"           # gated hide (H3 split, Andrew 2026-10-29): "lead" = the span tokens without an aligned
                                 # decision (the pre-name tokens) get an attention bias log(1 - g) in every layer of the
                                 # reader, g = clamp(tanh(s), 0, 1) zero-init (g = 0: the identity; g = 1: removed)
    gate_bias_init: float = 0.0  # interp / codebook: m0 = clamp(tanh(b)); 0 keeps the step-0 identity. The clamp has no
                                 # gradient below 0, so a gate driven negative while the write is still wrong is dead
                                 # (c3step s43, 2026-10-27); a small positive b is the cheap fallback, teacher forcing
                                 # the write (Reader.teacher_digits) the fix that targets the cause

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode {self.mode!r} not in {MODES}")
        if self.write not in WRITES:
            raise ValueError(f"write {self.write!r} not in {WRITES}")
        if self.write in ("interp", "codebook") and self.mode == "nogate":
            raise ValueError(f"write {self.write} needs a gate (mode nogate fixes g = 1)")
        if self.read not in READS:
            raise ValueError(f"read {self.read!r} not in {READS}")
        if self.gate not in ("clamp", "signed"):
            raise ValueError(f"gate {self.gate!r} not in ('clamp', 'signed')")
        if self.step_mode not in ("token", "continuous"):
            raise ValueError(f"step_mode {self.step_mode!r} not in ('token', 'continuous')")
        if self.step_feed_norm not in ("embed", "none"):
            raise ValueError(f"step_feed_norm {self.step_feed_norm!r} not in ('embed', 'none')")
        if self.head not in ("learned", "a_unembed"):
            raise ValueError(f"head {self.head!r} not in ('learned', 'a_unembed')")
        if self.head_write not in ("soft", "argmax"):
            raise ValueError(f"head_write {self.head_write!r} not in ('soft', 'argmax')")
        if self.hide not in ("none", "lead"):
            raise ValueError(f"hide {self.hide!r} not in ('none', 'lead')")
        if self.hide != "none" and self.write != "codebook":
            raise ValueError("hide needs write codebook (the span and its alignment)")
        if self.head == "a_unembed" and self.read != "aligned":
            raise ValueError("head a_unembed needs read aligned (it reads the writer's decision states)")
        if self.read == "aligned" and (self.write != "codebook" or self.mode != "wide"):
            raise ValueError("read aligned needs write codebook and mode wide (per-token latents)")
        # corr_cap > 0 with read aligned = the H2 wide arm (2026-10-27): codebook mean + a bounded correction
        # Linear(z, latent) regressed on the reader's literal state (aux.literal_weight); c3al itself has corr_cap 0
        if not self.names:
            self.names = [f"m{i}" for i in range(len(self.d_models))]
        if len(self.names) != len(self.d_models) or len(self.d_models) < 2:
            raise ValueError("need >= 2 models and one name per model")

    @property
    def n(self) -> int:
        return len(self.d_models)


class Standardize(nn.Module):
    """(h - mu) / sd per dimension; mu, sd are buffers set once from the first forward's tokens."""

    def __init__(self, d_model: int, enabled: bool = True):
        super().__init__()
        self.enabled = enabled
        self.register_buffer("mu", torch.zeros(d_model))
        self.register_buffer("sd", torch.ones(d_model))
        self.register_buffer("calibrated", torch.tensor(False))

    @torch.no_grad()
    def calibrate(self, h: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        x = h.float()
        x = x[mask.bool()] if mask is not None and mask.shape == h.shape[:2] else x.reshape(-1, x.shape[-1])
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(1e-5))
        self.calibrated.fill_(True)

    def forward(self, h: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        hf = h.float()
        if not self.enabled:
            return hf
        if not bool(self.calibrated):
            self.calibrate(hf, mask)
        return (hf - self.mu) / self.sd


class Writer(nn.Module):
    def __init__(self, d_model: int, cfg: BusConfig):
        super().__init__()
        self.std = Standardize(d_model, cfg.standardize)
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, cfg.d_bus)
        self.narrow = cfg.mode != "wide"
        if self.narrow:
            self.queries = nn.Parameter(torch.randn(cfg.k, cfg.d_bus) * cfg.d_bus ** -0.5)
            self.attn = nn.MultiheadAttention(cfg.d_bus, cfg.n_heads, batch_first=True)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h (B, T, d_model), mask (B, T) True on prompt tokens -> latents (B, L, d_bus), their mask."""
        x = self.proj(self.norm(self.std(h, mask)))
        if not self.narrow:
            return x, mask.bool()
        q = self.queries.unsqueeze(0).expand(x.shape[0], -1, -1)
        lat, _ = self.attn(q, x, x, key_padding_mask=~mask.bool(), need_weights=False)
        return lat, torch.ones(lat.shape[:2], dtype=torch.bool, device=lat.device)


class Reader(nn.Module):
    def __init__(self, d_model: int, cfg: BusConfig, writers: list[str]):
        super().__init__()
        self.std = Standardize(d_model, cfg.standardize)
        self.aligned = cfg.read == "aligned"
        if not self.aligned:
            self.norm = nn.LayerNorm(d_model)
            self.query = nn.Linear(d_model, cfg.d_bus)
            self.attn = nn.MultiheadAttention(cfg.d_bus, cfg.n_heads, batch_first=True)
            self.out = nn.Linear(cfg.d_bus, d_model)
            self.scales = nn.ParameterDict({w: nn.Parameter(torch.ones(())) for w in writers})
        self.interp = cfg.write in ("interp", "codebook")
        self.signed = cfg.gate == "signed"
        self.codebook_write = cfg.write == "codebook"
        self.corr_cap = float(cfg.corr_cap)
        if self.codebook_write:
            self.n_classes = int(cfg.n_classes)
            self.a_unembed = cfg.head == "a_unembed"
            self.argmax_write = cfg.head_write == "argmax"
            d_in = {w: cfg.d_models[cfg.names.index(w)] if self.a_unembed else cfg.d_bus for w in writers}
            self.digit_head = nn.ModuleDict({w: nn.Linear(d_in[w], self.n_classes) for w in writers})
            # the correction is in standardised units, so its reach in raw units is corr_cap x sd per dim;
            # B's calibrated sd is ~1e3 in the massive-activation dims (2026-10-26: any trained correction
            # destroyed B's number state; corr_cap 0 writes the codebook mean alone)
            self.corr = nn.ModuleDict({w: nn.Linear(d_model + cfg.d_bus, d_model) for w in writers}
                                      ) if self.corr_cap > 0 else None
            for c in (self.corr or {}).values():
                nn.init.zeros_(c.weight)
                nn.init.zeros_(c.bias)
            self.register_buffer("codebook", torch.zeros(int(cfg.n_slot_ids), self.n_classes, d_model))
            self.register_buffer("codebook_set", torch.tensor(False))
        self.gated = cfg.mode != "nogate"
        self.gate_ctx = bool(cfg.gate_ctx)
        d_ctx = {w: (cfg.d_models[cfg.names.index(w)] if cfg.head == "a_unembed" else cfg.d_bus)
                 if self.gate_ctx else 0 for w in writers}
        self.temp = float(cfg.head_temp)
        self.hide = cfg.hide
        if self.hide != "none":
            self.hide_gates = nn.ModuleDict({w: nn.Linear(2 * d_model + d_ctx[w], 1) for w in writers})
            for g in self.hide_gates.values():
                nn.init.zeros_(g.weight)
                nn.init.zeros_(g.bias)
        self.force_hide: float | None = None  # eval: g = this value on the hide positions
        self.hide_span = False                # eval landmark: hide every span token, not only the pre-name ones
        self.last_hide: torch.Tensor | None = None  # (B, T) g at the last prefill (0 off the hide positions)
        # eval only (two-way inhibition, 2026-11-29): (B,) per-row weight w on the soft write; the aligned name
        # positions write w * p + (1 - w) * uniform over the name classes (= the embedding blended toward the mean
        # name embedding, the write being linear in p). None (default) and w = 1 leave the write untouched.
        self.row_mix: torch.Tensor | None = None
        if self.gated:
            self.gates = nn.ModuleDict({w: nn.Linear(2 * d_model + d_ctx[w], 1) for w in writers})
            for g in self.gates.values():
                nn.init.zeros_(g.weight)
                nn.init.constant_(g.bias, float(cfg.gate_bias_init) if self.interp else 0.0)
        else:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        self.last_gate: dict[str, torch.Tensor] = {}
        self.last_raw: dict[str, torch.Tensor] = {}  # interp: m before the span mask
        self.last_write: dict[str, torch.Tensor] = {}  # interp: the write in standardised units (with grad)
        self.last_logits: dict[str, torch.Tensor] = {}  # codebook: digit logits (B, T, 11) with grad
        self.last_ctx: dict[str, torch.Tensor] = {}  # codebook: the latent the head read per position (detached; probes)
        self.last_mask: torch.Tensor | None = None
        self.force_gate: float | None = None  # interp eval: m = this value on the span (the "patch" test)
        # codebook, training only: (B, T) true digit per span token (-1 elsewhere); where >= 0 it selects the
        # codebook entry instead of the digit head's softmax (teacher-forced write; the head still gets its CE)
        self.teacher_digits: torch.Tensor | None = None

    def forward(self, h: torch.Tensor, bus: dict[str, tuple[torch.Tensor, torch.Tensor]],
                write_mask: torch.Tensor | None = None, slot_ids: torch.Tensor | None = None,
                step_index: torch.Tensor | None = None):
        """h (B, T, d_model); bus: writer -> (latents, mask). Returns h + sum_w g_w * c_w, or with
        write `interp` / `codebook` h + sum_w m_w * write_mask * (c_h,w - h); write_mask (B, T) is then
        required, and `codebook` also needs slot_ids (B, T; -1 off the span). The aligned reader at
        position p reads the writer's latent at p, or at step_index[p] when that is >= 0 (phase 1b writer
        steps: `callosum.train.data.step_index`)."""
        if self.interp and write_mask is None:
            raise ValueError("write interp needs write_mask (B, T): the positions to rewrite")
        if self.codebook_write and slot_ids is None:
            raise ValueError("write codebook needs slot_ids (B, T): (key index, offset) per span token")
        if self.codebook_write and not bool(self.codebook_set):
            raise RuntimeError("write codebook: Bus.set_codebook() was not called")
        z = self.std(h)
        hf = h.float()
        q = None if self.aligned else self.query(self.norm(z))
        delta = torch.zeros_like(z)
        self.last_mask = write_mask.detach() if write_mask is not None else None
        for w, (lat, lmask) in bus.items():
            if self.aligned:
                # training batches are right-padded with the target after the prompt (reader longer than the
                # writer; positions coincide from 0), eval prompts are left-padded to the same length, the
                # writer's sequence may carry step states past its prompt (read through step_index), and a
                # KV-cache decode step has T = 1 (never inside a key span): gather / skip accordingly
                if h.shape[1] == 1 and lat.shape[1] > 1:
                    continue
                own = torch.arange(h.shape[1], device=h.device).unsqueeze(0).expand(h.shape[0], -1)
                idx = own if step_index is None else torch.where(step_index >= 0, step_index, own)
                idx = idx.clamp(max=lat.shape[1] - 1)
                ctx = lat.gather(1, idx.unsqueeze(-1).expand(-1, -1, lat.shape[-1]))
                if lat.shape[1] < h.shape[1]:  # target positions past the writer's prompt read nothing
                    ctx = ctx * (own < lat.shape[1]).unsqueeze(-1).to(ctx.dtype)
            else:
                ctx, _ = self.attn(q, lat, lat, key_padding_mask=~lmask, need_weights=False)
                c = self.out(ctx)
                c = c * (self.scales[w] / (c.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6))
            if self.codebook_write:
                logits = self.digit_head[w](ctx.float())
                if self.a_unembed and self.temp != 1.0:
                    logits = logits / self.temp
                if self.a_unembed:  # span tokens without an aligned decision state are leading
                    lead = torch.full_like(logits, -1e4)
                    lead[..., -1] = 1e4
                    al = step_index >= 0 if step_index is not None else torch.zeros_like(own, dtype=torch.bool)
                    logits = torch.where(al.unsqueeze(-1), logits, lead)
                self.last_logits[w] = logits
                self.last_ctx[w] = ctx.detach()
                cb = ((self.codebook - self.std.mu) / self.std.sd) if self.std.enabled else self.codebook
                wts = logits.softmax(-1)
                if self.argmax_write:
                    wts = torch.nn.functional.one_hot(logits.argmax(-1), self.n_classes).to(wts.dtype)
                if self.row_mix is not None and self.a_unembed and step_index is not None:
                    mix = self.row_mix.to(wts.device, wts.dtype).view(-1, 1, 1)
                    neutral = torch.zeros_like(wts[:1, :1])
                    neutral[..., :-1] = 1.0 / (self.n_classes - 1)
                    wts = torch.where((step_index >= 0).unsqueeze(-1), mix * wts + (1 - mix) * neutral, wts)
                if self.teacher_digits is not None:
                    td = self.teacher_digits
                    oh = torch.nn.functional.one_hot(td.clamp_min(0), self.n_classes).to(wts.dtype)
                    wts = torch.where((td >= 0).unsqueeze(-1), oh, wts)
                if self.n_classes == N_DIGITS:  # tier 1: the original gather (bit-identical numbers)
                    sel = cb[slot_ids.clamp_min(0)]                           # (B, T, 11, d)
                    c = torch.einsum("btk,btkd->btd", wts, sel)
                else:  # a few thousand classes: a (B, T, V, d) gather does not fit; one matmul per slot id
                    c = grouped_lookup(wts, cb, slot_ids)
                if self.corr is not None:
                    corr = self.corr[w](torch.cat([z, ctx], -1))
                    c = c + self.corr_cap * torch.tanh(corr / self.corr_cap)
            gin = torch.cat([z, c, ctx.float()] if self.gate_ctx else [z, c], dim=-1)
            if self.hide != "none" and h.shape[1] > 1:
                al = step_index >= 0 if step_index is not None else torch.zeros(h.shape[:2], dtype=torch.bool,
                                                                                device=h.device)
                pos = write_mask.bool() & (torch.ones_like(al) if self.hide_span else ~al)
                g = torch.clamp(torch.tanh(self.hide_gates[w](gin)), 0.0, 1.0).squeeze(-1)
                if self.force_hide is not None:
                    g = torch.full_like(g, float(self.force_hide))
                self.last_hide = g * pos.to(g.dtype)
            if self.interp:
                s = self.gates[w](gin)
                m = torch.tanh(s) if self.signed else torch.clamp(torch.tanh(s), 0.0, 1.0)
                if self.force_gate is not None:
                    m = torch.full_like(m, float(self.force_gate))
                self.last_raw[w] = m.detach()
                self.last_write[w] = c
                m = m * write_mask.to(s.dtype).unsqueeze(-1)
                self.last_gate[w] = m.detach()
                c_h = self.std.mu + self.std.sd * c if self.std.enabled else c
                delta = delta + m * (c_h - hf)
                continue
            if self.gated:
                g = torch.tanh(self.gates[w](torch.cat([z, c], dim=-1)))
                self.last_gate[w] = g.detach()
                c = g * c
            delta = delta + c
        return h + delta.to(h.dtype)


def grouped_lookup(wts: torch.Tensor, cb: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
    """sum_k wts[b, t, k] * cb[slot_ids[b, t], k] for span tokens (slot_ids >= 0), zeros elsewhere.
    wts (B, T, V), cb (S, V, d), slot_ids (B, T) -> (B, T, d) in cb's dtype."""
    out = torch.zeros(*wts.shape[:2], cb.shape[-1], dtype=cb.dtype, device=cb.device)
    for s in torch.unique(slot_ids[slot_ids >= 0]).tolist():
        pos = slot_ids == s
        out[pos] = wts[pos].to(cb.dtype) @ cb[s]
    return out


class Bus(nn.Module):
    def __init__(self, cfg: BusConfig):
        super().__init__()
        self.cfg = cfg
        names = cfg.names
        self.writers = nn.ModuleList(
            nn.ModuleDict({m: Writer(d, cfg) for m, d in zip(names, cfg.d_models)})
            for _ in range(cfg.n_slots))
        self.readers = nn.ModuleList(
            nn.ModuleDict({r: Reader(d, cfg, [w for w in names if w != r])
                           for r, d in zip(names, cfg.d_models)})
            for _ in range(cfg.n_slots))
        # continuous writer steps: e_next = adapter_w(h_last); identity init = Coconut's untrained feed
        self.step_adapter = None
        if cfg.step_mode == "continuous":
            self.step_adapter = nn.ModuleDict({w: nn.Linear(d, d) for w, d in zip(names, cfg.d_models)})
            for a in self.step_adapter.values():
                nn.init.eye_(a.weight)
                nn.init.zeros_(a.bias)

    def write(self, slot: int, model: str, h: torch.Tensor, mask: torch.Tensor):
        return self.writers[slot][model](h, mask)

    def read(self, slot: int, reader: str, h: torch.Tensor,
             bus: dict[str, tuple[torch.Tensor, torch.Tensor]],
             write_mask: torch.Tensor | None = None, slot_ids: torch.Tensor | None = None,
             step_index: torch.Tensor | None = None) -> torch.Tensor:
        return self.readers[slot][reader](h, {w: v for w, v in bus.items() if w != reader},
                                          write_mask, slot_ids, step_index)

    def set_codebook(self, reader: str, cb: torch.Tensor) -> None:
        """cb (n_slots, n_slot_ids * n_classes, d) class means in raw units (class id = slot_id * n_classes + class)."""
        for s, readers in enumerate(self.readers):
            mod = readers[reader]
            if getattr(mod, "codebook_write", False):
                mod.codebook.copy_(cb[s].reshape(self.cfg.n_slot_ids, self.cfg.n_classes, -1).to(mod.codebook.dtype))
                mod.codebook_set.fill_(True)

    def load_bridge_state(self, sd: dict) -> bool:
        """load_state_dict that also accepts a bridge saved before Standardize existed (2026-10-25):
        its raw path is restored (standardisation disabled everywhere). Returns True if that happened."""
        missing = [k for k in self.state_dict() if k not in sd]
        legacy = bool(missing) and all(".std." in k for k in missing)
        if legacy:
            for m in self.modules():
                if isinstance(m, Standardize):
                    m.enabled = False
        self.load_state_dict(sd, strict=not legacy)
        return legacy

    def set_teacher_digits(self, reader: str, digits: torch.Tensor | None) -> None:
        """Training-time teacher forcing of the codebook write for `reader` on every slot (None clears)."""
        for readers in self.readers:
            if reader in readers and getattr(readers[reader], "codebook_write", False):
                readers[reader].teacher_digits = digits

    def set_hide(self, value: float | None, span: bool = False) -> None:
        """Eval-time override of the hide gate (g = value on the hide positions; None = learned); `span` hides every
        span token (the "phrase removed" landmark) instead of only the pre-name ones."""
        for readers in self.readers:
            for mod in readers.values():
                mod.force_hide, mod.hide_span = value, span

    def set_row_mix(self, w: torch.Tensor | None) -> None:
        """Eval-time per-row write weight (B,) on the soft write (`Reader.row_mix`); None clears it."""
        for readers in self.readers:
            for mod in readers.values():
                mod.row_mix = w

    def set_head_temp(self, t: float) -> None:
        for readers in self.readers:
            for mod in readers.values():
                mod.temp = float(t)

    def hide_bias(self, reader: str) -> torch.Tensor | None:
        """(B, T) additive attention bias log(1 - g) from slot 0's hide gate at the last prefill (None: no hide)."""
        mod = self.readers[0][reader]
        if getattr(mod, "hide", "none") == "none" or mod.last_hide is None:
            return None
        return torch.log((1.0 - mod.last_hide).clamp_min(1e-4))

    def hide_shift(self, reader: str) -> torch.Tensor | None:
        """(B, T) cumulative hidden mass (sum of g up to each prompt position): the rotary positions close up by it."""
        mod = self.readers[0][reader]
        if getattr(mod, "hide", "none") == "none" or mod.last_hide is None:
            return None
        return mod.last_hide.float().cumsum(1)

    def set_force_gate(self, value: float | None, slots: list[int] | None = None) -> None:
        """Eval-time override for write interp / codebook: readers in `slots` (default all) write with
        m = value on the span; with `slots` given, the other slots are forced to 0 (no write)."""
        for s, readers in enumerate(self.readers):
            v = value if (slots is None or s in slots) else (None if value is None else 0.0)
            for mod in readers.values():
                mod.force_gate = v

    def calibrated(self) -> dict[str, bool]:
        """Per (slot, side, model): whether its Standardize has statistics (False when disabled)."""
        out = {}
        for s in range(self.cfg.n_slots):
            for m, w in self.writers[s].items():
                out[f"s{s}:write:{m}"] = bool(w.std.calibrated)
            for r, mod in self.readers[s].items():
                out[f"s{s}:read:{r}"] = bool(mod.std.calibrated)
        return out

    def gate_stats(self) -> dict[str, dict[str, float]]:
        """Per (slot, reader<-writer): mean g, mean |g|, fraction |g| > 0.1 of the last forward.
        With write interp also m on the span (`span_mean`, `span_frac_gt_0.5`) and the unmasked gate
        off the span (`off_mean`: what the gate would write where it is not allowed to)."""
        out = {}
        for s, readers in enumerate(self.readers):
            for r, mod in readers.items():
                for w, g in mod.last_gate.items():
                    a = g.abs().float()
                    d = {"mean": g.float().mean().item(), "abs_mean": a.mean().item(),
                         "frac_gt_0.1": (a > 0.1).float().mean().item()}
                    if mod.interp and mod.last_mask is not None and mod.last_mask.shape == g.shape[:2]:
                        on = mod.last_mask.bool()
                        mm = g.float().squeeze(-1)
                        d["span_mean"] = mm[on].mean().item() if on.any() else 0.0
                        d["span_frac_gt_0.5"] = (mm[on] > 0.5).float().mean().item() if on.any() else 0.0
                        if mod.signed:  # suppression: the share of span tokens the gate pushes away from the write
                            d["span_frac_lt_-0.1"] = (mm[on] < -0.1).float().mean().item() if on.any() else 0.0
                            d["span_hist"] = torch.histc(mm[on], bins=8, min=-1, max=1).tolist() if on.any() else []
                        d["span_frac"] = on.float().mean().item()
                        raw = mod.last_raw[w].float().squeeze(-1)
                        d["off_mean"] = raw[~on].mean().item() if (~on).any() else 0.0
                        d["off_frac_gt_0.5"] = (raw[~on] > 0.5).float().mean().item() if (~on).any() else 0.0
                    out[f"s{s}:{r}<-{w}"] = d
        return out

    def param_count(self, reader: str | None = None) -> int:
        """Trainable parameters (requires_grad): all, or only those in `reader`'s loss path (its read side + other
        writers)."""
        def count(ps) -> int:
            return sum(p.numel() for p in ps if p.requires_grad)

        if reader is None:
            return count(self.parameters())
        n = 0
        if self.step_adapter is not None:
            n += sum(count(a.parameters()) for w, a in self.step_adapter.items() if w != reader)
        for s in range(self.cfg.n_slots):
            n += count(self.readers[s][reader].parameters())
            if self.cfg.head == "a_unembed":  # the writers' latents are bypassed (decision states read directly)
                continue
            for w, mod in self.writers[s].items():
                if w != reader:
                    n += count(mod.parameters())
        return n

    @torch.no_grad()
    def init_head(self, reader: str, writer: str, weight: torch.Tensor) -> None:
        """head a_unembed: every slot's reader head for `writer` <- `weight` (n_classes, d_writer), bias 0."""
        for readers in self.readers:
            head = readers[reader].digit_head[writer]
            head.weight.copy_(weight.to(head.weight.dtype))
            head.bias.zero_()
