"""Frozen specialists joined through a `Bus`: pass 1 writes, pass 2 reads.

Pass 1 runs every writer on its **prompt only**, without the bridge and without gradient
(specialists are frozen), and writes each tapped block's output into the bus (bus parameters do get
gradient). Pass 2 runs the reader on its full input (prompt + answer under teacher forcing, or the
prompt then generated tokens) with each tapped block's output replaced by `bus.read(...)`. Writes
never see answer tokens, so nothing leaks under teacher forcing. One hop each way: a writer's
states are its bridge-free ones (plan-adw-phase1-tier1-bridge, decision 2).

Writer steps (phase 1b, design (a), 2026-10-26): with `writer_steps` T > 0 a writer also takes
T greedy token steps after each key (prefix = its prompt up to the key's last token; the argmax,
constrained to `step_token_ids` when given, is fed back; no KV cache, T <= 2), and the tapped states
at those step positions are appended to its prompt states before the bus write: the writer's
sequence becomes prompt (n) ++ steps (K x T, key-major), masked where a row has fewer keys. The
reader's `step_index` (callosum.train.data.step_index) says which of those positions each span
token reads. The step tokens never reach the reader. The step probe showed the state after one
step carries the writer's next decision (units digit 0.917 on held-out keys) and nothing else.

Continuous steps (plan step 13 (b), 2026-10-28, `bus.step_adapter` set): instead of a token, the writer's
post-final-norm last-layer state at the previous position goes through a trainable d x d adapter (identity
init) and is fed as the next input embedding (Coconut, arXiv 2412.06769 §3; LatentMAS feeds the same state
with a closed-form realignment that is the identity for tied-embedding Qwen3). The step forwards then run
with gradient enabled (the writer stays frozen; only the adapter receives gradient, through the tapped
states the reader consumes). No token is discretised, so `step_token_ids` is unused and
`last_step_tokens` stays -1.

Dynamic step alignment (tier 2, 2026-10-29, `step_stop_id` set): the bridged value is an entity name of 1-T
tokens, right-aligned on the span end like tier 1's digits, but its length is the writer's to decide. After the
write, the span token at offset o from the end reads the state in which the writer decided name token
j = L - o + 1, where L is the number of tokens the writer emitted before `step_stop_id` (eos) within its T
steps: j = 1 is the span's last prompt token, j >= 2 the state after step j - 1; o > L reads its own position
(the leading class). One key per prompt. The static `step_index` from the collate is then ignored.

Specialists are held outside the module tree, so `state_dict()` is the bridge alone.
"""
from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

import torch
from torch import nn

from callosum.bridge.bus import Bus
from callosum.models.specialists import TapHooks

Inputs = Mapping[str, torch.Tensor]  # input_ids, attention_mask


class ComposedModel(nn.Module):
    def __init__(self, specialists: Mapping[str, nn.Module], taps: Mapping[str, Sequence[int]],
                 bus: Bus, writer_steps: int = 0, step_token_ids: Sequence[int] | None = None,
                 step_stop_id: int | None = None):
        super().__init__()
        self.step_stop_id = step_stop_id  # set: dynamic step alignment (tier 2; see the module docstring)
        # training-free pipeline landmark (tier 2): token id -> reader class; when set, the codebook write uses the
        # writer's own step tokens as the class at each aligned span token (leading elsewhere on the span)
        self.writer_token_classes: dict[int, int] | None = None
        self.writer_steps = int(writer_steps)
        self.step_token_ids = None if step_token_ids is None else torch.tensor(list(step_token_ids))
        if list(specialists) != bus.cfg.names:
            raise ValueError(f"specialists {list(specialists)} != bus names {bus.cfg.names}")
        for name, t in taps.items():
            if len(t) != bus.cfg.n_slots:
                raise ValueError(f"{name}: {len(t)} taps for {bus.cfg.n_slots} slots")
        self._specialists = dict(specialists)  # plain dict: not registered as submodules
        self.taps = {k: list(v) for k, v in taps.items()}
        self.bus = bus
        self.step_kv_cache = True  # token steps reuse the prompt pass's KV cache (one 1-token forward per step);
                                   # False = the reference path that re-runs the whole prefix every step
        self._embed_norm: dict[str, torch.Tensor] = {}  # continuous steps: mean input-embedding norm per writer
        self.last_step_feed_norm: float | None = None   # diagnostics: norm of the last vector fed as a thought

    @property
    def specialists(self) -> dict[str, nn.Module]:
        return self._specialists

    def write_all(self, writer_inputs: Mapping[str, Inputs]) -> list[dict]:
        """Pass 1: bus[slot][writer] = (latents, mask) from each writer's prompt-only forward, extended
        by its step states when `writer_steps` > 0 and the inputs carry `key_ends`."""
        bus: list[dict] = [{} for _ in range(self.bus.cfg.n_slots)]
        cont = self.bus.step_adapter is not None
        dec = self._decision_states
        for name, inp in writer_inputs.items():
            model = self._specialists[name]
            use_cache = self.writer_steps > 0 and self.step_kv_cache and inp.get("key_ends") is not None
            with torch.no_grad(), TapHooks(model, self.taps[name], final_norm=dec) as hooks:
                out = model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"],
                            output_hidden_states=cont, use_cache=use_cache)
            states = [hooks.captured[s].detach() for s in range(self.bus.cfg.n_slots + dec)]
            mask = inp["attention_mask"]
            if self.writer_steps > 0 and inp.get("key_ends") is not None:
                last = out.hidden_states[-1].detach() if cont else None  # post-norm (HF: the last entry)
                step_states, step_mask = self._step_states(model, name, inp, out.logits, last,
                                                           out.past_key_values if use_cache else None)
                states = [torch.cat([h, st.to(h.dtype)], 1) for h, st in zip(states, step_states)]
                mask = torch.cat([mask, step_mask.to(mask.dtype)], 1)
            for slot in range(self.bus.cfg.n_slots):  # head a_unembed: every slot reads the decision states
                bus[slot][name] = (states[-1], mask.bool()) if dec else self.bus.write(slot, name, states[slot], mask)
        return bus

    @property
    def _decision_states(self) -> bool:
        """head a_unembed: the writers' post-norm last-layer states (prompt ++ steps) go on the bus unprojected."""
        return getattr(self.bus.cfg, "head", "learned") == "a_unembed"

    def _step_states(self, model: nn.Module, name: str, inp: Inputs, prompt_logits: torch.Tensor,
                     prompt_last: torch.Tensor | None = None,
                     prompt_cache=None) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Per slot (B, K * T, d): the tapped states AFTER each of T greedy steps following each of K keys
        (position ki * T + t - 1 holds the state of the t-th fed token of key ki); and (B, K * T) bool,
        False where a row lacks key ki. The first step token is the writer's decision at the key's last
        token, read off the prompt pass (`prompt_logits`, (B, n, V); causal, so equal to a prefix-only
        forward); each step then runs the prefix (the row's prompt up to key_ends[:, ki]) plus the tokens fed
        so far, captures the state at the last position and decides the next token. Rows without key ki
        run a one-token dummy and are masked out. Continuous mode (`prompt_last` given, (B, n, d) post-norm
        states of the prompt pass): the fed item is adapter(h) instead of a token, h = the post-norm state at
        the key's last token for step 1 and at the previous step for step t > 1; the step forwards keep the
        graph so the adapter trains through the reader's loss."""
        cont = prompt_last is not None
        if cont:
            return self._continuous_step_states(model, name, inp, prompt_last, prompt_cache)
        with torch.no_grad():
            if prompt_cache is not None:
                return self._cached_token_step_states(model, name, inp, prompt_logits, prompt_cache)
            return self._token_step_states(model, name, inp, prompt_logits)

    def _cached_token_step_states(self, model: nn.Module, name: str, inp: Inputs, prompt_logits: torch.Tensor,
                                  cache) -> tuple[list[torch.Tensor], torch.Tensor]:
        """`_token_step_states` without re-running the prefix (2026-10-28, tier 2 has T = 4). The prompt pass's
        cache already holds every prefix (causal): for key ki the step token is appended after the whole
        prompt, attends only to [start, key_end] of it (the 2D mask zeroes the later prompt positions and the
        padding) and carries position id key_end + t, so every relative RoPE distance equals the reference
        path's. The cache is cropped back to the prompt after each key. Same outputs as the reference up to
        floating-point order (test_cached_token_steps_match_reference)."""
        ids, mask, key_ends = inp["input_ids"], inp["attention_mask"].bool(), inp["key_ends"]
        B, n, K, T = ids.shape[0], ids.shape[1], key_ends.shape[1], self.writer_steps
        taps = self.taps[name]
        device = ids.device
        allowed = None if self.step_token_ids is None else self.step_token_ids.to(device)

        def decide(logits: torch.Tensor) -> torch.Tensor:
            return logits.argmax(-1) if allowed is None else allowed[logits[:, allowed].argmax(-1)]

        dec = self._decision_states
        out = [torch.zeros(B, K * T, model.config.hidden_size, device=device, dtype=torch.float32)
               for _ in range(len(taps) + dec)]
        valid = torch.zeros(B, K * T, dtype=torch.bool, device=device)
        self.last_step_tokens = torch.full((B, K * T), -1, dtype=torch.long)
        ar = torch.arange(B, device=device)
        idx = torch.arange(n, device=device)
        starts = mask.int().argmax(1)
        for ki in range(K):
            ends = key_ends[:, ki]
            has = ends >= 0
            e = torch.where(has, ends, starts)  # rows without key ki: attend to one real token, masked out below
            prefix = (mask & (idx[None] <= e[:, None])).long()  # (B, n)
            tok = decide(prompt_logits[ar, e].float())
            for t in range(1, T + 1):
                am = torch.cat([prefix, torch.ones(B, t, dtype=torch.long, device=device)], 1)
                pos = (e + t)[:, None]
                with TapHooks(model, taps, final_norm=dec) as hooks:
                    o = model(input_ids=tok[:, None], attention_mask=am, position_ids=pos,
                              past_key_values=cache, use_cache=True)
                col = ki * T + t - 1
                for s in range(len(out)):
                    out[s][:, col] = hooks.captured[s][:, -1].float()
                valid[:, col] = has
                self.last_step_tokens[:, col] = tok.cpu()
                if t < T:
                    tok = decide(o.logits[:, -1].float())
            cache.crop(-T)  # transformers 5.x: a negative count removes that many trailing positions
        return out, valid

    def _token_step_states(self, model: nn.Module, name: str, inp: Inputs,
                           prompt_logits: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        ids, mask, key_ends = inp["input_ids"], inp["attention_mask"].bool(), inp["key_ends"]
        B, K, T = ids.shape[0], key_ends.shape[1], self.writer_steps
        taps = self.taps[name]
        device = ids.device
        starts = mask.int().argmax(1)  # first real token (left or right padding)
        pad_id = 0  # masked out: any id serves
        allowed = None if self.step_token_ids is None else self.step_token_ids.to(device)

        def decide(logits: torch.Tensor) -> torch.Tensor:  # (B, V) -> (B,)
            return logits.argmax(-1) if allowed is None else allowed[logits[:, allowed].argmax(-1)]

        dec = self._decision_states
        out = [torch.zeros(B, K * T, model.config.hidden_size, device=device, dtype=torch.float32)
               for _ in range(len(taps) + dec)]
        valid = torch.zeros(B, K * T, dtype=torch.bool, device=device)
        self.last_step_tokens = torch.full((B, K * T), -1, dtype=torch.long)  # diagnostics: the fed tokens
        ar = torch.arange(B, device=device)
        for ki in range(K):
            ends = key_ends[:, ki]
            has = ends >= 0
            first = decide(prompt_logits[ar, ends.clamp_min(0)].float())
            seqs = [ids[b, int(starts[b]):int(ends[b]) + 1].tolist() + [int(first[b])] if bool(has[b])
                    else [int(ids[b, int(starts[b])]), int(first[b])] for b in range(B)]
            for t in range(1, T + 1):
                n = max(len(q) for q in seqs)
                pids = torch.full((B, n), pad_id, dtype=torch.long, device=device)
                pmask = torch.zeros((B, n), dtype=torch.long, device=device)
                for b, q in enumerate(seqs):
                    pids[b, n - len(q):] = torch.tensor(q, device=device)
                    pmask[b, n - len(q):] = 1
                pos = (pmask.cumsum(-1) - 1).clamp(min=0)
                with TapHooks(model, taps, final_norm=dec) as hooks:
                    logits = model(input_ids=pids, attention_mask=pmask, position_ids=pos,
                                   logits_to_keep=1).logits[:, -1]
                col = ki * T + t - 1
                for s in range(len(out)):
                    out[s][:, col] = hooks.captured[s][:, -1].float()
                valid[:, col] = has
                self.last_step_tokens[:, col] = torch.tensor([q[-1] for q in seqs])
                if t < T:
                    nxt = decide(logits.float())
                    seqs = [q + [int(x)] for q, x in zip(seqs, nxt.tolist())]
        return out, valid

    def _continuous_step_states(self, model: nn.Module, name: str, inp: Inputs, prompt_last: torch.Tensor,
                                prompt_cache=None) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Coconut-style steps: prefix token embeddings ++ adapter(h_prev) as `inputs_embeds`; same layout and
        masking as the token steps. Gradient flows from the tapped step states into the adapter only.
        `step_feed_norm: embed` rescales h_prev to the writer's mean input-embedding norm first (LatentMAS's norm
        rescale): on Qwen3 the post-norm state is ~100x an embedding, and fed raw it dominates the residual stream
        (the step state is then the prompt state again) and overflows fp16 once the adapter moves (c3ctf s42).
        With `prompt_cache` (2026-10-29) each step is one fed embedding on top of the prompt pass's cache, masked to
        [start, key_end] with position id key_end + t, as `_cached_token_step_states`; the prompt keys carry no
        graph, the step keys do, so the adapter's gradient is the reference path's."""
        ids, mask, key_ends = inp["input_ids"], inp["attention_mask"].bool(), inp["key_ends"]
        B, K, T = ids.shape[0], key_ends.shape[1], self.writer_steps
        taps = self.taps[name]
        device = ids.device
        adapter = self.bus.step_adapter[name]
        embed = model.get_input_embeddings()
        rescale = self.bus.cfg.step_feed_norm == "embed"
        if rescale and name not in self._embed_norm:
            with torch.no_grad():
                self._embed_norm[name] = embed.weight.float().norm(dim=1).mean()
        target = self._embed_norm.get(name)

        def feed(h: torch.Tensor) -> torch.Tensor:
            x = h.float()
            if rescale:
                x = x * (target / x.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            self.last_step_feed_norm = float(x.norm(dim=-1).mean().detach())
            return adapter(x.to(adapter.weight.dtype))

        starts = mask.int().argmax(1)
        dec = self._decision_states
        out = [torch.zeros(B, K * T, model.config.hidden_size, device=device, dtype=torch.float32)
               for _ in range(len(taps) + dec)]
        valid = torch.zeros(B, K * T, dtype=torch.bool, device=device)
        self.last_step_tokens = torch.full((B, K * T), -1, dtype=torch.long)
        ar = torch.arange(B, device=device)
        # head a_unembed: the implicit token at each decision (A's head over the step vocabulary on the post-norm
        # state) gives the emitted length, so the alignment is the token path's dynamic one, not the fixed T
        allowed = None if (not dec or self.step_token_ids is None) else self.step_token_ids.to(device)
        lm_head = model.get_output_embeddings()

        def implicit(h: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                lg = lm_head(h.to(lm_head.weight.dtype))[:, allowed].float()
            return allowed[lg.argmax(-1)].cpu()

        if prompt_cache is not None:
            idx = torch.arange(ids.shape[1], device=device)
            for ki in range(K):
                ends = key_ends[:, ki]
                has = ends >= 0
                e = torch.where(has, ends, starts)
                prefix = (mask & (idx[None] <= e[:, None])).long()
                h_prev = prompt_last[ar, e]
                for t in range(1, T + 1):
                    if allowed is not None:  # token t is decided at h_prev (the key end for t = 1)
                        self.last_step_tokens[:, ki * T + t - 1] = implicit(h_prev)
                    am = torch.cat([prefix, torch.ones(B, t, dtype=torch.long, device=device)], 1)
                    with TapHooks(model, taps, final_norm=dec) as hooks:
                        o = model(inputs_embeds=feed(h_prev)[:, None].to(embed.weight.dtype), attention_mask=am,
                                  position_ids=(e + t)[:, None], past_key_values=prompt_cache, use_cache=True,
                                  output_hidden_states=True, logits_to_keep=1)
                    col = ki * T + t - 1
                    for s in range(len(out)):
                        out[s][:, col] = hooks.captured[s][:, -1].float()
                    valid[:, col] = has
                    h_prev = o.hidden_states[-1][:, -1]
                prompt_cache.crop(-T)
            return out, valid
        for ki in range(K):
            ends = key_ends[:, ki]
            has = ends >= 0
            prefixes = [ids[b, int(starts[b]):int(ends[b]) + 1] if bool(has[b]) else ids[b, int(starts[b]):int(starts[b]) + 1]
                        for b in range(B)]
            h_prev = prompt_last[ar, ends.clamp_min(0)]                  # (B, d), detached prompt state
            fed: list[torch.Tensor] = []                                  # the continuous thoughts so far, (B, d) each
            for t in range(1, T + 1):
                if allowed is not None:
                    self.last_step_tokens[:, ki * T + t - 1] = implicit(h_prev)
                fed.append(feed(h_prev))
                lens = [len(q) + t for q in prefixes]
                n = max(lens)
                d = embed.weight.shape[1]
                emb = torch.zeros((B, n, d), dtype=embed.weight.dtype, device=device)
                pmask = torch.zeros((B, n), dtype=torch.long, device=device)
                steps_emb = torch.stack(fed, 1).to(emb.dtype)             # (B, t, d)
                for b, q in enumerate(prefixes):
                    L = len(q) + t
                    emb[b, n - L:n - t] = embed(q)
                    emb[b, n - t:] = steps_emb[b]
                    pmask[b, n - L:] = 1
                pos = (pmask.cumsum(-1) - 1).clamp(min=0)
                with TapHooks(model, taps, final_norm=dec) as hooks:
                    o = model(inputs_embeds=emb, attention_mask=pmask, position_ids=pos,
                              output_hidden_states=True, logits_to_keep=1)
                col = ki * T + t - 1
                for s in range(len(out)):
                    out[s][:, col] = hooks.captured[s][:, -1].float()
                valid[:, col] = has
                h_prev = o.hidden_states[-1][:, -1]                         # keeps the graph for step t + 1
        return out, valid

    def _dynamic_step_index(self, slot_ids: torch.Tensor, key_ends: torch.Tensor, n_writer: int) -> torch.Tensor:
        """(B, n_reader) writer position each reader span token reads (module docstring), -1 = its own."""
        T = self.writer_steps
        toks = self.last_step_tokens[:, :T].to(slot_ids.device)
        stop = toks == self.step_stop_id
        n_emitted = torch.where(stop.any(1), stop.int().argmax(1), torch.full_like(stop[:, 0], T, dtype=torch.long))
        o = slot_ids % 11
        j = n_emitted.unsqueeze(1) - o + 1
        ok = (slot_ids >= 0) & (o >= 1) & (j >= 1) & (key_ends[:, :1] >= 0)
        idx = torch.where(j == 1, key_ends[:, :1].expand_as(j), n_writer + j - 2)
        return torch.where(ok, idx, torch.full_like(idx, -1))

    def _step_index(self, reader: str, reader_inputs: Inputs, writer_inputs: Mapping[str, Inputs]) -> torch.Tensor | None:
        if self.step_stop_id is None or self.writer_steps <= 0:
            return reader_inputs.get("step_index")
        (w,) = [v for v in writer_inputs.values()]
        if w.get("key_ends") is None or reader_inputs.get("slot_ids") is None:
            return None
        idx = self._dynamic_step_index(reader_inputs["slot_ids"], w["key_ends"], w["input_ids"].shape[1])
        if self.writer_token_classes is not None:
            self.bus.set_teacher_digits(reader, self._writer_token_targets(reader_inputs["slot_ids"], idx))
        return idx

    def _writer_token_targets(self, slot_ids: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """(B, n_reader) class per span token from the writer's own step tokens (token j = column j - 1 of
        last_step_tokens; offset o reads token L - o + 1, as `_dynamic_step_index`), leading where unaligned."""
        T = self.writer_steps
        toks = self.last_step_tokens[:, :T].to(slot_ids.device)
        leading = max(self.writer_token_classes.values()) + 1
        lut = torch.full((int(toks.max()) + 1 if toks.numel() else 1,), leading, dtype=torch.long, device=slot_ids.device)
        for t, c in self.writer_token_classes.items():
            if t < lut.numel():
                lut[t] = c
        stop = toks == self.step_stop_id
        n_emitted = torch.where(stop.any(1), stop.int().argmax(1), torch.full_like(stop[:, 0], T, dtype=torch.long))
        j = (n_emitted.unsqueeze(1) - slot_ids % 11 + 1).clamp(1, T)
        cls = lut[toks.gather(1, j - 1)]
        out = torch.where(idx >= 0, cls, torch.full_like(cls, leading))
        return torch.where(slot_ids >= 0, out, torch.full_like(out, -1))

    def _reading(self, reader: str, bus: list[dict], write_mask: torch.Tensor | None,
                 slot_ids: torch.Tensor | None = None, step_index: torch.Tensor | None = None) -> TapHooks:
        """Hooks that replace each tapped block's output by the bus read. `write_mask` (B, T) marks
        the reader positions a `write: interp` bus may rewrite; decode steps (T = 1 with a KV cache)
        get an all-False mask, since generated tokens are never inside a key."""
        if self.bus.cfg.write in ("interp", "codebook") and write_mask is None:
            raise ValueError("write interp needs reader_inputs['write_mask'] (collate_* provide it)")

        def read(slot: int, h: torch.Tensor) -> torch.Tensor:
            m, sid, si = write_mask, slot_ids, step_index
            if m is not None and m.shape[1] != h.shape[1]:
                m = torch.zeros(h.shape[:2], dtype=torch.bool, device=h.device)
                sid = None if sid is None else torch.full(h.shape[:2], -1, dtype=torch.long, device=h.device)
                si = None
            return self.bus.read(slot, reader, h, bus[slot], m, sid, si)

        hooks = TapHooks(self._specialists[reader], self.taps[reader], fn=read)
        if getattr(self.bus.cfg, "hide", "none") == "none":
            return hooks
        return _Both(hooks, HideBias(self._specialists[reader], lambda: self.bus.hide_bias(reader),
                                     lambda: self.bus.hide_shift(reader)))

    def forward(self, reader: str, reader_inputs: Inputs, writer_inputs: Mapping[str, Inputs]):
        """Logits of `reader` with the bus written from `writer_inputs` (other models' prompts)."""
        writers = {k: v for k, v in writer_inputs.items() if k != reader}
        bus = self.write_all(writers)
        model = self._specialists[reader]
        with self._reading(reader, bus, reader_inputs.get("write_mask"), reader_inputs.get("slot_ids"),
                           self._step_index(reader, reader_inputs, writers)):
            return model(input_ids=reader_inputs["input_ids"],
                         attention_mask=reader_inputs["attention_mask"]).logits

    @torch.no_grad()
    def generate(self, reader: str, reader_inputs: Inputs, writer_inputs: Mapping[str, Inputs],
                 **gen_kwargs) -> torch.Tensor:
        """Greedy decoding by default; the bus is written once and read at every step."""
        writers = {k: v for k, v in writer_inputs.items() if k != reader}
        bus = self.write_all(writers)
        model = self._specialists[reader]
        gen_kwargs.setdefault("do_sample", False)
        with self._reading(reader, bus, reader_inputs.get("write_mask"), reader_inputs.get("slot_ids"),
                           self._step_index(reader, reader_inputs, writers)):
            return model.generate(input_ids=reader_inputs["input_ids"],
                                  attention_mask=reader_inputs["attention_mask"], **gen_kwargs)


class _Both:
    def __init__(self, *cms):
        self.cms = cms

    def __enter__(self):
        for c in self.cms:
            c.__enter__()
        return self

    def __exit__(self, *exc):
        for c in reversed(self.cms):
            c.__exit__(*exc)


class HideBias:
    """Adds an additive key bias (B, T0) (the hide gate's log(1 - g), `Bus.hide_bias`) to every self-attention of
    `model`: a forward pre-hook rewrites the layer's attention_mask as a float mask (causal + padding as given, or
    causal when the model passed none) plus the bias on the first T0 key positions (later keys, the generated tokens,
    get 0). The bias is read when each attention runs, so the hide gate computed at the embedding tap of the same
    forward applies to it; a None bias leaves the mask untouched. With `shift_fn`, the rotary positions close up
    by the hidden mass: position p becomes p - sum of g over the prompt keys up to p (decode steps: the whole
    prompt's), so g = 1 is the ladder's "drop" (the tokens gone, no RoPE gap) and g = 0 the identity."""

    def __init__(self, model: nn.Module, bias_fn, shift_fn=None):
        self.model, self.bias_fn, self.shift_fn = model, bias_fn, shift_fn
        self._handles: list = []

    def _pos_hook(self, module, args, kwargs):
        shift = self.shift_fn()
        if shift is None:
            return None
        x, pos = args[0], (args[1] if len(args) > 1 else kwargs["position_ids"])
        sh = shift.to(pos.device) if pos.shape[-1] == shift.shape[1] else shift[:, -1:].to(pos.device)
        pos = pos.float() - sh.float()
        return ((x, pos) + tuple(args[2:]), {k: v for k, v in kwargs.items() if k != "position_ids"})

    def _hook(self, module, args, kwargs):
        bias = self.bias_fn()
        if bias is None:
            return None
        q = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        cache = kwargs.get("past_key_values")
        tq = q.shape[1]
        past = cache.get_seq_length(module.layer_idx) if cache is not None else 0
        tk = past + tq
        dtype, dev = q.dtype, q.device
        neg = torch.finfo(dtype).min
        m = kwargs.get("attention_mask")
        if m is None:
            qi = torch.arange(past, tk, device=dev)[:, None]
            allow = (torch.arange(tk, device=dev)[None, :] <= qi)[None, None].expand(q.shape[0], 1, tq, tk)
            m = torch.where(allow, 0.0, neg).to(dtype)
        elif m.dtype == torch.bool:
            m = torch.where(m, 0.0, neg).to(dtype)
        b = torch.zeros(q.shape[0], m.shape[-1], dtype=torch.float32, device=dev)
        n = min(bias.shape[1], b.shape[1])
        b[:, :n] = bias[:, :n].float()
        kwargs["attention_mask"] = (m.float() + b[:, None, None, :]).clamp_min(neg).to(dtype)
        if bias.requires_grad and not q.requires_grad:
            # torch's mem-efficient SDPA backward fails ("LSE is not correctly aligned") when only the mask needs
            # grad (C5: write held, so layer 0's input carries none); a grad-requiring copy of q avoids that path.
            q = q.detach().requires_grad_(True)
            if "hidden_states" in kwargs:
                kwargs["hidden_states"] = q
            else:
                args = (q,) + tuple(args[1:])
        return args, kwargs

    def __enter__(self):
        for layer in self.model.model.layers:
            self._handles.append(layer.self_attn.register_forward_pre_hook(self._hook, with_kwargs=True))
        if self.shift_fn is not None:
            self._handles.append(self.model.model.rotary_emb.register_forward_pre_hook(self._pos_hook,
                                                                                       with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def derange_writer(inputs: Inputs, rng: random.Random) -> tuple[dict, dict]:
    """Shuffled-bridge control: give the writer another row's prompt (a derangement of the batch).

    Returns the permuted inputs and a counter {replaced, total}. Batch 1 cannot be deranged
    (phase 0's `batch` shuffle at micro-batch 1 was the identity), so it is refused.
    """
    b = inputs["input_ids"].shape[0]
    if b < 2:
        raise ValueError("derange_writer needs batch >= 2 (batch 1 would be the identity)")
    perm = list(range(b))
    while any(i == p for i, p in enumerate(perm)):
        rng.shuffle(perm)
    idx = torch.tensor(perm, device=inputs["input_ids"].device)
    out = {k: v.index_select(0, idx) for k, v in inputs.items()}
    return out, {"replaced": b, "total": b}
