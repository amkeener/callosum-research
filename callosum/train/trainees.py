"""What trains in each condition: the bridge (C3/C4/C5, shuffled), a LoRA (C7) or a full model
(C1 and the specialists' own fine-tunes). Each exposes the same small surface to the loop."""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch import nn

from callosum.bridge.bus import Bus, BusConfig
from callosum.bridge.composed import ComposedModel, derange_writer
from callosum.models.specialists import TapHooks, decoder_layers, freeze, relative_taps
from callosum.train.config import BusSpec, RunConfig
from callosum.train.data import answer_loss, entity_vocab
from callosum.train.lora_match import QWEN3_TARGETS, match_rank


def _load_lm(path: str, dtype: torch.dtype, device):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device)


def load_tokenizer(path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def build_bus(models: dict[str, nn.Module], spec: BusSpec, n_classes: int | None = None,
              n_slot_ids: int | None = None) -> tuple[Bus, dict[str, list[int]]]:
    names = list(models)
    extra = {k: v for k, v in (("n_classes", n_classes), ("n_slot_ids", n_slot_ids)) if v is not None}
    cfg = BusConfig(d_models=[m.config.hidden_size for m in models.values()], n_slots=len(
        spec.tap_fracs), k=spec.k, d_bus=spec.d_bus, n_heads=spec.n_heads, mode=spec.mode,
        write=spec.write, corr_cap=spec.corr_cap, read=spec.read, names=names,
        gate_bias_init=spec.gate_bias_init, gate=spec.gate, step_mode=spec.step_mode,
        step_feed_norm=spec.step_feed_norm, head=spec.head, head_write=spec.head_write, head_temp=spec.head_temp,
        gate_ctx=spec.gate_ctx, hide=spec.hide, **extra)
    taps = {}
    for n, m in models.items():
        n_layers = len(decoder_layers(m))
        if spec.taps and n in spec.taps:
            t = [int(i) for i in spec.taps[n]]
            if len(t) != len(spec.tap_fracs) or not all(-1 <= i < n_layers for i in t):
                raise ValueError(f"bus.taps[{n}] = {t}: need {len(spec.tap_fracs)} blocks in [-1, {n_layers}) "
                                 "(-1 = the input embeddings)")
            taps[n] = t
        else:
            taps[n] = relative_taps(n_layers, spec.tap_fracs)
    return Bus(cfg), taps


def bridge_param_count(model: nn.Module, spec: BusSpec, n_classes: int | None = None) -> int:
    """C3's trainable count in the reader's loss path for two copies of `model`'s shape (`n_classes`: the
    reader's head size for a tier 2 names-vocabulary bridge)."""
    extra = {} if n_classes is None else {"n_classes": n_classes, "n_slot_ids": 11}
    with torch.device("meta"):
        bus = Bus(BusConfig(d_models=[model.config.hidden_size] * 2, n_slots=len(spec.tap_fracs),
                            k=spec.k, d_bus=spec.d_bus, n_heads=spec.n_heads, mode=spec.mode,
                            write=spec.write, corr_cap=spec.corr_cap, read=spec.read, gate=spec.gate,
                            head=spec.head, head_write=spec.head_write, gate_ctx=spec.gate_ctx, hide=spec.hide,
                            names=["writer", "reader"], **extra))
    return bus.param_count(reader="reader")


class Trainee:
    """Interface: params(), loss(batch), generate(batch, n) -> ids, save(dir), load(dir), info."""

    info: dict

    def params(self) -> list[nn.Parameter]:
        raise NotImplementedError

    def loss(self, batch: dict) -> torch.Tensor:
        raise NotImplementedError

    def generate(self, batch: dict, max_new_tokens: int) -> torch.Tensor:
        raise NotImplementedError

    def save(self, out: Path) -> None:
        raise NotImplementedError

    def trainable_state(self) -> dict:
        raise NotImplementedError

    def load_trainable_state(self, sd: dict) -> None:
        raise NotImplementedError

    def train_mode(self, on: bool) -> None:
        pass


class BridgeTrainee(Trainee):
    def __init__(self, cfg: RunConfig, device, dtype, seed: int):
        specs = {n: freeze(_load_lm(p, dtype, device)) for n, p in cfg.models.items()}
        self.writer_steps = int(cfg.bus.writer_steps)
        step_ids = stop_id = None
        # tier 2 (step_vocab names): classes = entity-name tokens + leading, one key per prompt (11 slot ids);
        # the writer steps over those tokens + eos and the reader aligns to its emitted length (2026-10-29)
        self.vocab: list[int] | None = None
        n_classes = n_slot_ids = None
        if cfg.bus.step_vocab == "names":
            tok = load_tokenizer(cfg.tokenizer or cfg.models[cfg.reader])
            self.vocab = entity_vocab(tok, cfg.data_dir)
            n_classes, n_slot_ids = len(self.vocab) + 1, 11
            stop_id = tok.eos_token_id
            # continuous steps feed no token; with head a_unembed the step vocabulary still names A's implicit token
            # per decision (its emitted length = the dynamic alignment)
            step_ids = self.vocab + [stop_id] if cfg.bus.step_mode == "token" or cfg.bus.head == "a_unembed" else None
        elif self.writer_steps > 0 and cfg.bus.step_mode == "token" and cfg.bus.step_vocab == "digits":
            tok = load_tokenizer(cfg.tokenizer or cfg.models[cfg.reader])
            step_ids = tok.convert_tokens_to_ids([str(i) for i in range(10)])
            if len(set(step_ids)) != 10 or tok.unk_token_id in step_ids:
                raise ValueError(f"step_vocab digits: digits are not single tokens ({step_ids})")
        bus, taps = build_bus(specs, cfg.bus, n_classes, n_slot_ids)
        self.n_classes = bus.cfg.n_classes
        self.cm = ComposedModel(specs, taps, bus.to(device), self.writer_steps, step_ids,
                                stop_id if self.writer_steps > 0 else None)
        if cfg.bus.force_gate is not None:
            self.cm.bus.set_force_gate(float(cfg.bus.force_gate))
        if cfg.bus.force_hide is not None:
            self.cm.bus.set_hide(float(cfg.bus.force_hide))
        if cfg.bus.head == "a_unembed":  # the writers' projections are bypassed: frozen, not counted
            for p in self.cm.bus.writers.parameters():
                p.requires_grad_(False)
        if not cfg.bus.head_train:  # frozen head (A's own, untrained); not counted as trainable
            for readers in self.cm.bus.readers:
                for mod in readers.values():
                    for p in getattr(mod, "digit_head", nn.ModuleDict()).parameters():
                        p.requires_grad_(False)
        self.codebook_kind = cfg.bus.codebook
        if self.codebook_kind == "embed" and (self.vocab is None or -1 not in taps[cfg.reader]):
            raise ValueError("codebook embed needs step_vocab names and the reader tapped at -1 (the embeddings)")
        if cfg.bus.head == "a_unembed":  # the reader head starts as the writer's own LM head over the class tokens
            if self.vocab is None:
                raise ValueError("head a_unembed needs step_vocab names (the class tokens)")
            for w in (n for n in specs if n != cfg.reader):
                rows = torch.tensor(self.vocab + [stop_id], device=device)
                self.cm.bus.init_head(cfg.reader, w, specs[w].get_output_embeddings().weight[rows].float())
        self.reader = cfg.reader
        self.writers = [n for n in specs if n != cfg.reader]
        self.shuffle = cfg.shuffle_writer
        self.rng = random.Random(f"{seed}:derange")
        self.shuffle_counter = {"replaced": 0, "total": 0}
        self.pad = None
        self.aux = cfg.aux if cfg.aux.kind else None
        self.aux_scale = 1.0  # the trainer sets 0 after cfg.aux.epochs (two-stage arm)
        self.ce_scale = 1.0   # the trainer sets 0 before cfg.aux.ce_from_epoch (digit target alone first)
        self.teacher_force = False  # the trainer sets True before cfg.aux.teacher_force_epochs (codebook write)
        self.last_losses: dict[str, float] = {}
        if self.aux and cfg.bus.write == "add":
            raise ValueError("aux targets need bus.write interp or codebook (the write is a state)")
        if self.aux and self.aux.kind == "digit_ce" and cfg.bus.write != "codebook":
            raise ValueError("aux digit_ce needs bus.write codebook (the reader predicts digits)")
        self.codebook: torch.Tensor | None = None  # (n_slots, N_CLASSES, d) class means, aux.kind codebook
        self.info = {"trainable_params": bus.param_count(),
                     "trainable_params_reader_path": bus.param_count(reader=cfg.reader),
                     "taps": taps, "bus": cfg.bus.__dict__, "writer_steps": self.writer_steps,
                     "step_mode": cfg.bus.step_mode}

    def params(self):
        return [p for p in self.cm.bus.parameters() if p.requires_grad]

    def _writer_inputs(self, batch, train: bool):
        w = batch["writer"]
        if self.shuffle and train:
            w, c = derange_writer(w, self.rng)
            for k in c:
                self.shuffle_counter[k] += c[k]
        return {n: w for n in self.writers}

    def loss(self, batch):
        r = batch["reader"]
        tf = self.teacher_force and "aux" in batch and self.cm.bus.cfg.write == "codebook"
        if tf:
            rows, kpos, _ = batch["aux"]["idx"]
            td = torch.full(r["input_ids"].shape, -1, dtype=torch.long, device=r["input_ids"].device)
            td[rows, kpos] = batch["aux"]["cls"] % self.n_classes
            self.cm.bus.set_teacher_digits(self.reader, td)
        try:
            logits = self.cm(self.reader, {"input_ids": r["input_ids"],
                                           "attention_mask": r["attention_mask"],
                                           "write_mask": r.get("write_mask"),
                                           "slot_ids": r.get("slot_ids"),
                                           "step_index": r.get("step_index")},
                             self._writer_inputs(batch, train=True))
        finally:
            if tf:
                self.cm.bus.set_teacher_digits(self.reader, None)
        ce = answer_loss(logits, r["labels"])
        if self.aux is None or "aux" not in batch:
            return ce
        aux = self.aux_loss(batch["aux"])
        self.last_losses = {"ce": ce.item(), "aux": aux.item(), "aux_scale": self.aux_scale, "ce_scale": self.ce_scale,
                            "teacher_force": bool(tf)}
        if getattr(self, "_lit_mse", None) is not None:
            self.last_losses["lit_mse"] = self._lit_mse
        return self.aux.ce_weight * self.ce_scale * ce + self.aux.weight * self.aux_scale * aux

    def aux_loss(self, aux: dict) -> torch.Tensor:
        """Dense channel target (plan deviations 6 and 10): per-dim MSE, in the reader's standardised
        units, between each slot's write at the key-span positions and the target state there:
        literal_state = the reader's own state on the literal prompt at the aligned position (one no-grad
        reader forward per step); codebook = the class mean of those states over training items
        (`set_codebook`), a fixed vector per (key index, offset, digit)."""
        taps = self.cm.taps[self.reader]
        rows, kpos, lpos = aux["idx"]
        if self.aux.kind == "digit_ce":  # write codebook: classify the digit at every span token
            digit = aux["cls"] % self.n_classes
            total = torch.zeros((), device=rows.device)
            n = 0
            for s in range(len(taps)):
                for logits in self.cm.bus.readers[s][self.reader].last_logits.values():
                    total = total + torch.nn.functional.cross_entropy(logits[rows, kpos].float(), digit)
                    n += 1
            ce = total / max(n, 1)
            if self.aux.literal_weight <= 0:
                return ce
            # H2 wide arm: the corrected write is also regressed on the literal state (dense target)
            mse = self._write_mse(self._literal_targets(aux, taps), rows, kpos, taps)
            self._lit_mse = mse.item()  # loss() copies it into last_losses after rebuilding them
            return ce + self.aux.literal_weight * mse
        if self.aux.kind == "codebook":
            if self.codebook is None:
                raise RuntimeError("aux codebook: set_codebook() was not called")
            targets = [self.codebook[s][aux["cls"]] for s in range(len(taps))]
        else:
            targets = self._literal_targets(aux, taps)
        return self._write_mse(targets, rows, kpos, taps)

    def _literal_targets(self, aux: dict, taps) -> list[torch.Tensor]:
        """The reader's own states on the literal prompt at the aligned positions, one per slot (no grad)."""
        rows, _, lpos = aux["idx"]
        model = self.cm.specialists[self.reader]
        with torch.no_grad(), TapHooks(model, taps) as hooks:
            model(input_ids=aux["lit_ids"], attention_mask=aux["lit_mask"])
        return [hooks.captured[s][rows, lpos] for s in range(len(taps))]

    def _write_mse(self, targets: list[torch.Tensor], rows, kpos, taps) -> torch.Tensor:
        total = torch.zeros((), device=rows.device)
        n = 0
        for s in range(len(taps)):
            reader = self.cm.bus.readers[s][self.reader]
            z = reader.std(targets[s])
            for c in reader.last_write.values():
                total = total + (c[rows, kpos] - z).pow(2).mean()
                n += 1
        return total / max(n, 1)

    @torch.no_grad()
    def build_codebook(self, batches) -> torch.Tensor:
        """Class means of the reader's literal-prompt states at its taps over `batches` (collate_train
        batches with aux): (n_slots, N_CLASSES, d) in raw units; classes never seen keep the slot mean."""
        N_CLASSES = self.cm.bus.cfg.n_slot_ids * self.n_classes  # tier 1: 33 x 11 = data.N_CLASSES
        model = self.cm.specialists[self.reader]
        taps = self.cm.taps[self.reader]
        d = model.config.hidden_size
        device = next(model.parameters()).device
        sums = torch.zeros(len(taps), N_CLASSES, d, device=device)
        counts = torch.zeros(N_CLASSES, device=device)
        for batch in batches:
            aux = batch["aux"]
            with TapHooks(model, taps) as hooks:
                model(input_ids=aux["lit_ids"], attention_mask=aux["lit_mask"])
            rows, _, lpos = aux["idx"]
            cls = aux["cls"]
            for s in range(len(taps)):
                sums[s].index_add_(0, cls, hooks.captured[s][rows, lpos].float())
            counts.index_add_(0, cls, torch.ones_like(cls, dtype=torch.float))
        seen = counts > 0
        means = sums / counts.clamp_min(1).unsqueeze(-1)
        fallback = sums.sum(1) / counts.sum()
        means[:, ~seen] = fallback.unsqueeze(1)
        if self.codebook_kind == "embed":  # name classes at the embedding tap = the reader's own token embeddings
            emb = model.get_input_embeddings().weight.float()
            rows = emb[torch.tensor(self.vocab, device=emb.device)]
            for s, tap in enumerate(taps):
                if tap == -1:
                    m = means[s].view(self.cm.bus.cfg.n_slot_ids, self.n_classes, d)
                    m[:, :len(self.vocab)] = rows.to(m.device).unsqueeze(0)
        self.set_codebook(means)
        self.info["codebook_classes"] = int(seen.sum())
        return means

    def set_codebook(self, cb: torch.Tensor) -> None:
        self.codebook = cb
        if self.cm.bus.cfg.write == "codebook":
            self.cm.bus.set_codebook(self.reader, cb.to(next(self.cm.bus.parameters()).device))

    def generate(self, batch, max_new_tokens, eval_shuffle: bool = False):
        w = batch["writer"]
        if eval_shuffle:
            w, _ = derange_writer(w, self.rng)
        return self.cm.generate(self.reader, batch["reader"], {n: w for n in self.writers},
                                max_new_tokens=max_new_tokens, pad_token_id=self.pad)

    def trainable_state(self):
        return self.cm.bus.state_dict()

    def load_trainable_state(self, sd):
        if self.cm.bus.load_bridge_state(sd):
            self.info["standardize"] = False  # a bridge trained before 2026-10-25: raw path kept

    def save(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.cm.bus.state_dict(), out / "bus.pt")
        (out / "bus_config.json").write_text(json.dumps(
            {**self.cm.bus.cfg.__dict__, "taps": self.cm.taps, "reader": self.reader}, indent=2))

    def gate_stats(self):
        return self.cm.bus.gate_stats()


class LoraTrainee(Trainee):
    def __init__(self, cfg: RunConfig, device, dtype, seed: int):
        from peft import LoraConfig, get_peft_model

        base = freeze(_load_lm(next(iter(cfg.models.values())), dtype, device))
        rank = cfg.lora.rank
        target = None
        if rank == "match":
            n_cls = None
            if cfg.lora.match_bus.step_vocab == "names":  # tier 2: the bridge's head spans the entity tokens
                n_cls = len(entity_vocab(load_tokenizer(cfg.tokenizer or next(iter(cfg.models.values()))),
                                         cfg.data_dir)) + 1
            target = bridge_param_count(base, cfg.lora.match_bus, n_cls)
            rank, _ = match_rank(base, target, tolerance=cfg.lora.match_tolerance)
        # tier 4 (4B generalist): recompute block activations; the frozen base's embeddings output requires grad so
        # the checkpointed blocks have a graph to backpropagate the adapters' gradients through
        self.grad_ckpt = bool(cfg.train.grad_checkpointing)
        if self.grad_ckpt:
            base.enable_input_require_grads()
            base.gradient_checkpointing_enable()
            base.config.use_cache = False
        lcfg = LoraConfig(r=int(rank), lora_alpha=cfg.lora.alpha_ratio * int(rank),
                          lora_dropout=0.0, target_modules=list(QWEN3_TARGETS))
        self.model = get_peft_model(base, lcfg)
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()  # fp32 adapters over the fp16 base
        # HF checkpoints only in training mode (Qwen3 and the adapters have no dropout here); without checkpointing
        # the model is in eval mode, set explicitly (transformers 5 / peft 0.21 no longer leave it there)
        self.model.train(self.grad_ckpt)
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.pad = None
        self.info = {"trainable_params": n_train, "lora_rank": int(rank),
                     "matched_to_bridge_params": target}
        if self.grad_ckpt:
            self.info["grad_checkpointing"] = True

    def params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def loss(self, batch):
        r = batch["reader"]
        logits = self.model(input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits
        return answer_loss(logits, r["labels"])

    @torch.no_grad()
    def generate(self, batch, max_new_tokens, eval_shuffle: bool = False):
        r = batch["reader"]
        kw = {"use_cache": True} if self.grad_ckpt else {}  # the checkpointed base runs with use_cache off
        return self.model.generate(input_ids=r["input_ids"], attention_mask=r["attention_mask"],
                                   max_new_tokens=max_new_tokens, do_sample=False,
                                   pad_token_id=self.pad, **kw)

    def train_mode(self, on: bool) -> None:
        if self.grad_ckpt:  # without checkpointing the model stays in eval mode, as before tier 4
            self.model.train(on)

    def trainable_state(self):
        return {n: p.detach() for n, p in self.model.named_parameters() if p.requires_grad}

    def load_trainable_state(self, sd):
        params = dict(self.model.named_parameters())
        with torch.no_grad():
            for n, v in sd.items():
                params[n].copy_(v)

    def save(self, out: Path):
        self.model.save_pretrained(out)


class FullTrainee(Trainee):
    """Full fine-tune with fp32 master weights (fp16 autocast on CUDA)."""

    def __init__(self, cfg: RunConfig, device, dtype, seed: int):
        self.model = _load_lm(next(iter(cfg.models.values())), torch.float32, device)
        if cfg.train.grad_checkpointing:
            self.model.gradient_checkpointing_enable()
            self.model.config.use_cache = False
        self.model.train()
        self.pad = None
        self.info = {"trainable_params": sum(p.numel() for p in self.model.parameters())}

    def params(self):
        return list(self.model.parameters())

    def loss(self, batch):
        r = batch["reader"]
        logits = self.model(input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits
        return answer_loss(logits, r["labels"])

    @torch.no_grad()
    def generate(self, batch, max_new_tokens, eval_shuffle: bool = False):
        r = batch["reader"]
        use = self.model.config.use_cache
        self.model.config.use_cache = True
        try:
            return self.model.generate(input_ids=r["input_ids"],
                                       attention_mask=r["attention_mask"],
                                       max_new_tokens=max_new_tokens, do_sample=False,
                                       pad_token_id=self.pad)
        finally:
            self.model.config.use_cache = use

    def train_mode(self, on: bool) -> None:
        self.model.train(on)

    def trainable_state(self):
        return self.model.state_dict()

    def load_trainable_state(self, sd):
        self.model.load_state_dict(sd)

    def save(self, out: Path):
        self.model.save_pretrained(out)


class RouterTrainee(Trainee):
    """C8 (plan deviation 8): BTX merge of the two specialists; only the per-layer routers train.
    `cfg.reader` names the specialist whose structure the merge keeps (expert 1); the other is expert 0."""

    def __init__(self, cfg: RunConfig, device, dtype, seed: int):
        from callosum.models.btx import build_btx, router_state

        other = next(n for n in cfg.models if n != cfg.reader)
        a = freeze(_load_lm(cfg.models[other], dtype, device))
        b = freeze(_load_lm(cfg.models[cfg.reader], dtype, device))
        self.model = build_btx(a, b, cfg.btx_shared)
        del a, b
        for p in self.params():
            p.data = p.data.float()
        self.pad = None
        self.info = {"trainable_params": sum(p.numel() for p in self.params()),
                     "btx_shared": cfg.btx_shared, "experts": [other, cfg.reader],
                     "n_routers": len(router_state(self.model)) // 2}

    def params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def loss(self, batch):
        r = batch["reader"]
        logits = self.model(input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits
        return answer_loss(logits, r["labels"])

    @torch.no_grad()
    def generate(self, batch, max_new_tokens, eval_shuffle: bool = False):
        r = batch["reader"]
        return self.model.generate(input_ids=r["input_ids"], attention_mask=r["attention_mask"],
                                   max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.pad)

    def gate_stats(self):
        from callosum.models.btx import router_stats
        return router_stats(self.model)

    def trainable_state(self):
        from callosum.models.btx import router_state
        return router_state(self.model)

    def load_trainable_state(self, sd):
        from callosum.models.btx import load_router_state
        load_router_state(self.model, sd)

    def save(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.trainable_state(), out / "router.pt")

    def train_mode(self, on: bool):
        self.model.train(on)


def _vision_trainee(cfg: RunConfig, device, dtype, seed: int) -> Trainee:
    from callosum.train.vision import VisionTrainee  # tier 3; imported lazily (it subclasses Trainee)
    return VisionTrainee(cfg, device, dtype, seed)


TRAINEES = {"bridge": BridgeTrainee, "lora": LoraTrainee, "full": FullTrainee, "router": RouterTrainee,
            "vision": _vision_trainee}


def build_trainee(cfg: RunConfig, device, seed: int) -> Trainee:
    cuda = torch.device(device).type == "cuda"
    dtype = torch.float16 if cuda and cfg.train.fp16 else torch.float32
    return TRAINEES[cfg.target](cfg, device, dtype, seed)
