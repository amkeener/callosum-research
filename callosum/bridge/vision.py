"""Tier 3 stage 1: a frozen image encoder writes into the frozen hub's input embeddings (one way).

The hub's input is K reserved slots followed by the text (question, then the answer under teacher forcing). A slot
holds the hub's embedding p of a placeholder token (`slot_token_id`, e.g. Qwen's <|image_pad|>) until something
writes to it. Per condition (`VisionBridgeConfig.kind`):

- `llava` (C8-LLaVA) / `qformer` (C8-BLIP2): slot k = the projector's output c_k (no gate; LLaVA / BLIP-2 practice).
- `gated` (C3, C3-shuf, C5): tier 2's two gates moved to the image slots, both zero-initialised:
      c   = mlp2x_gelu(f)                                     (the C8-LLaVA projector, K = 196)
      gin = [rms(c_k) ; rms(q)]                               q = mean input embedding of the question tokens
      m_k = tanh(W_m gin + b_m)                 in [-1, 1]    signed write gate (C5 holds it at +1)
      e_k = p + m_k (c_k - p)                                 tier 2's interpolating write, at the slot
      g_k = clamp(tanh(W_h gin + b_h), 0, 1)                  hide gate
  and every self-attention of the hub adds log(1 - g_k) to slot k's key (callosum.bridge.composed.HideBias, unchanged),
  with the rotary positions closed up by the hidden mass. g = 1 is written as a masked key (exact removal), so
  `force_hide = 1` reproduces the plain hub on the question alone; m = g = 0 (step 0) reproduces the hub reading the
  question behind K placeholder tokens, whatever the image (tests/test_tier3_vision.py).

`blank = True` replaces p with one learned vector (trained alone on hub-owned text rows with m = g = 0, then
frozen for the arms), so step 0 is the hub behind K slots it has learned to ignore rather than K untrained pads.

Revised C3 recipe (Ender 2026-10-31; the blank failed, 0.38): the hide gate starts nearly closed (`hide_bias_init`,
g = 0.99, ~1 % attention weight, positions closed up by 0.99 per slot) and the projector starts from the trained
C8-LLaVA projector of the same seed (`VisionSpec.init_projector`), so step 0 is ~ the plain hub, the content is useful
from the first step, and C3 - C8 measures the gates. C8 itself keeps its slots visible, as LLaVA does.

Why step 0 is the slotted hub and not the plain one: any slot the hub cannot see at step 0 (a closed key) passes no
gradient to anything that writes it, so an input-site write cannot start exactly at the plain hub and still learn;
the plain hub is one gate setting away (`force_hide = 1`) and is reported beside the slotted C2.

Left-padded batches (generation) are laid out [pads][slots][text], so the slots sit right after each row's padding
as an image prefix would. `forward` returns logits at the text positions only (B, T, V), aligned with the batch's
labels; the hub's LM head never runs on the slots. Bridge parameters are fp32; the hub may be fp16.
"""
from __future__ import annotations

import contextlib
import random
from dataclasses import dataclass, field

import torch
from torch import nn

from callosum.bridge.composed import HideBias
from callosum.models.projectors import LlavaProjector, QFormerProjector, count_params

KINDS = ("gated", "llava", "qformer")
HIDE_FLOOR = 1e-4  # log(1 - g) is clamped at log(1e-4) for g < 1, as tier 2's Bus.hide_bias


@dataclass
class VisionBridgeConfig:
    kind: str = "gated"
    d_in: int = 768                    # SigLIP-B/16 width
    force_write: float | None = None   # gated: m held at this value (C5: +1)
    force_hide: float | None = None    # gated: g held at this value (eval: 1 = the plain hub, 0 = no hiding)
    qformer: dict = field(default_factory=dict)  # QFormerProjector kwargs (width, n_layers, n_queries, ...)
    hide_bias_init: float = 0.0        # gated: the hide gate's bias at init; 2.6467 = atanh(0.99): slots 99 % hidden
                                       # (key bias log 0.01 = -4.6), still with gradient (Ender 2026-10-31)
    blank: bool = False                # gated: p = a learned "blank" embedding (one vector, every slot) instead of
                                       # the slot token's embedding (Ender 2026-10-30: the untrained pad breaks the hub)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"vision kind {self.kind!r} not in {KINDS}")
        if self.kind != "gated" and (self.force_write is not None or self.force_hide is not None or self.blank):
            raise ValueError("force_write / force_hide / blank need kind gated (C8 has no gates)")


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def derangement(n: int, rng: random.Random) -> list[int]:
    """A permutation of range(n) with no fixed point (the shuffled-image control); n = 1 is refused."""
    if n < 2:
        raise ValueError("a derangement needs n >= 2 (n = 1 would be the identity)")
    perm = list(range(n))
    while any(i == p for i, p in enumerate(perm)):
        rng.shuffle(perm)
    return perm


class VisionHub(nn.Module):
    def __init__(self, hub: nn.Module, cfg: VisionBridgeConfig, slot_token_id: int):
        super().__init__()
        self.cfg = cfg
        self._hub = {"hub": hub}  # not a submodule: state_dict() is the bridge alone
        self.slot_token_id = int(slot_token_id)
        d = hub.config.hidden_size
        if cfg.kind == "qformer":
            self.projector: nn.Module = QFormerProjector(cfg.d_in, d, **cfg.qformer)
        else:
            self.projector = LlavaProjector(cfg.d_in, d)
        self.gated = cfg.kind == "gated"
        if self.gated:
            self.write_gate = nn.Linear(2 * d, 1)
            self.hide_gate = nn.Linear(2 * d, 1)
            for g in (self.write_gate, self.hide_gate):
                nn.init.zeros_(g.weight)
                nn.init.zeros_(g.bias)
            nn.init.constant_(self.hide_gate.bias, float(cfg.hide_bias_init))
        if cfg.blank:  # starts at the slot token's embedding: an untrained blank is the token-placeholder hub
            self.blank = nn.Parameter(hub.get_input_embeddings().weight[self.slot_token_id].detach().float().clone())
        self.last_write: torch.Tensor | None = None  # (B, K) m at the last forward (detached)
        self.last_hide: torch.Tensor | None = None   # (B, K) g
        self._bias: torch.Tensor | None = None
        self._shift: torch.Tensor | None = None

    @property
    def hub(self) -> nn.Module:
        return self._hub["hub"]

    def param_count(self) -> int:
        return count_params(self)

    def n_slots(self, n_in: int) -> int:
        return self.projector.n_slots(n_in)

    # ------------------------------------------------------------ slots and gates

    def slots(self, feats: torch.Tensor, input_ids: torch.Tensor,
              question_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(B, K, d) slot embeddings (fp32) and the hide gate g (B, K), None without gates."""
        c = self.projector(feats.float())
        if not self.gated:
            return c, None
        emb = self.hub.get_input_embeddings()
        p = self.blank if self.cfg.blank else emb.weight[self.slot_token_id].float()
        qm = question_mask.float().unsqueeze(-1)
        q = (emb(input_ids).float() * qm).sum(1) / qm.sum(1).clamp_min(1.0)  # (B, d)
        gin = torch.cat([_rms(c), _rms(q).unsqueeze(1).expand_as(c)], -1)
        m = torch.tanh(self.write_gate(gin)).squeeze(-1)
        if self.cfg.force_write is not None:
            m = torch.full_like(m, float(self.cfg.force_write))
        g = torch.clamp(torch.tanh(self.hide_gate(gin)), 0.0, 1.0).squeeze(-1)
        if self.cfg.force_hide is not None:
            g = torch.full_like(g, float(self.cfg.force_hide))
        self.last_write, self.last_hide = m.detach(), g.detach()
        return p + m.unsqueeze(-1) * (c - p), g

    def _layout(self, slot_emb: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """inputs_embeds, attention mask, (B, K) slot column index, (B, T) text column index, in the layout
        [left pads][slots][text ++ right pads]."""
        B, T = input_ids.shape
        K = slot_emb.shape[1]
        dev = input_ids.device
        text = self.hub.get_input_embeddings()(input_ids)
        npad = attention_mask.int().argmax(1)  # leading pads (0 for right-padded rows)
        j = torch.arange(T, device=dev).unsqueeze(0)
        text_col = torch.where(j < npad[:, None], j, j + K)                        # (B, T)
        slot_col = npad[:, None] + torch.arange(K, device=dev).unsqueeze(0)       # (B, K)
        x = torch.zeros(B, K + T, text.shape[-1], dtype=text.dtype, device=dev)
        x.scatter_(1, text_col.unsqueeze(-1).expand(-1, -1, text.shape[-1]), text)
        x = x.scatter(1, slot_col.unsqueeze(-1).expand(-1, -1, text.shape[-1]), slot_emb.to(text.dtype))
        am = torch.ones(B, K + T, dtype=attention_mask.dtype, device=dev)
        am.scatter_(1, text_col, attention_mask)
        return x, am, slot_col, text_col

    @contextlib.contextmanager
    def _hiding(self, g: torch.Tensor | None, slot_col: torch.Tensor, n: int):
        if g is None:
            yield
            return
        bias = torch.zeros(g.shape[0], n, dtype=torch.float32, device=g.device)
        hb = torch.where(g >= 1.0, torch.full_like(g, float("-inf")),
                         torch.log((1.0 - g).clamp_min(HIDE_FLOOR)))
        self._bias = bias.scatter(1, slot_col, hb)
        self._shift = torch.zeros_like(bias).scatter(1, slot_col, g.float()).cumsum(1)
        with HideBias(self.hub, lambda: self._bias, lambda: self._shift):
            yield
        self._bias = self._shift = None

    # ------------------------------------------------------------ forward / generate

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, feats: torch.Tensor,
                question_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Logits at the text positions (B, T, V). `question_mask` (B, T): the tokens the gates may read (the
        prompt; never the teacher-forced answer); default = attention_mask."""
        qm = attention_mask.bool() if question_mask is None else question_mask.bool()
        e, g = self.slots(feats, input_ids, qm)
        x, am, slot_col, text_col = self._layout(e, input_ids, attention_mask)
        with self._hiding(g, slot_col, x.shape[1]):
            h = self.hub.model(inputs_embeds=x, attention_mask=am).last_hidden_state
        h = h.gather(1, text_col.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        return self.hub.lm_head(h)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, feats: torch.Tensor,
                 **gen_kwargs) -> torch.Tensor:
        """input_ids ++ greedy continuation (the same layout predict() slices)."""
        e, g = self.slots(feats, input_ids, attention_mask.bool())
        x, am, slot_col, _ = self._layout(e, input_ids, attention_mask)
        gen_kwargs.setdefault("do_sample", False)
        with self._hiding(g, slot_col, x.shape[1]):
            out = self.hub.generate(inputs_embeds=x, attention_mask=am, **gen_kwargs)
        return torch.cat([input_ids, out.to(input_ids.device)], 1)

    def gate_stats(self) -> dict[str, float]:
        if self.last_write is None:
            return {}
        m, g = self.last_write.float(), self.last_hide.float()
        return {"write_mean": m.mean().item(), "write_abs_mean": m.abs().mean().item(),
                "write_frac_lt_-0.1": (m < -0.1).float().mean().item(),
                "write_frac_gt_0.5": (m > 0.5).float().mean().item(),
                "hide_mean": g.mean().item(), "hide_frac_gt_0.5": (g > 0.5).float().mean().item()}
