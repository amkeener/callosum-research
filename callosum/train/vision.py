"""Tier 3 stage 1 trainee (RunConfig target `vision`): C3, C3-shuf, C5, C8-LLaVA, C8-BLIP2.

The hub (models[reader], B3) is frozen, fp16 on CUDA; the projector and gates (`callosum.bridge.vision.VisionHub`)
are fp32 and are all that trains, under the loop's GradScaler. Rows are the plain text format of
`callosum.train.data` (prompt "<question>\\nAnswer:", loss on the answer); each batch's row ids name their image
through `callosum.data.tier3.feature_key`, and its pass-1 features come from the cache (`vision.features`) or a live
SigLIP (`vision.live`). `shuffle_writer` (C3-shuf) gives every row another row's image (a derangement of the batch;
the counter is the loop's preflight check). The gates read the prompt tokens only (labels == IGNORE), never the answer.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import torch

from callosum.bridge.vision import VisionBridgeConfig, VisionHub, derangement
from callosum.models.specialists import freeze
from callosum.train.config import RunConfig
from callosum.train.data import IGNORE, answer_loss
from callosum.train.trainees import Trainee, _load_lm, load_tokenizer


def open_features(cfg: RunConfig, device):
    from callosum.models.encoders import CachedFeatures, LiveFeatures, load_siglip_vision
    v = cfg.vision
    if not v.live:
        return CachedFeatures(v.features_dir())
    from callosum.data.tier3 import collect_feature_specs
    if not v.clevr_root:
        raise ValueError("vision.live needs vision.clevr_root")
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    return LiveFeatures(load_siglip_vision(v.encoder, dtype, device), v.clevr_root,
                        collect_feature_specs(cfg.data_dir), device, dtype)


def projector_path(template: str, seed: int) -> Path:
    """`vision.init_projector` -> a path: env vars expanded, then `{seed}` (str.format would read `${VAR}` as a field)."""
    return Path(os.path.expandvars(template).replace("{seed}", str(seed)))


class VisionTrainee(Trainee):
    def __init__(self, cfg: RunConfig, device, dtype, seed: int, hub=None, features=None, slot_token_id=None):
        """`hub`, `features`, `slot_token_id` are injected by CPU tests; otherwise loaded from the config."""
        from callosum.data.tier3 import row_feature_keys
        v = cfg.vision
        if hub is None:
            hub = freeze(_load_lm(cfg.models[cfg.reader], dtype, device))
        if slot_token_id is None:
            tok = load_tokenizer(cfg.tokenizer or cfg.models[cfg.reader])
            slot_token_id = tok.convert_tokens_to_ids(v.slot_token)
            if slot_token_id is None or slot_token_id == tok.unk_token_id:
                raise ValueError(f"vision.slot_token {v.slot_token!r} is not a single token of the hub's tokenizer")
        self.vh = VisionHub(hub, VisionBridgeConfig(kind=v.kind, d_in=v.d_in, force_write=v.force_write,
                                                    force_hide=v.force_hide, qformer=dict(v.qformer),
                                                    blank=v.blank is not None, hide_bias_init=v.hide_bias_init),
                            slot_token_id).to(device)
        if v.init_projector:  # C3 from C8 (Ender 2026-10-31): the same seed's trained projector
            src = projector_path(v.init_projector, seed)
            sd = torch.load(src, map_location=device)
            proj = {k[len("projector."):]: t for k, t in sd.items() if k.startswith("projector.")}
            if not proj:
                raise ValueError(f"vision.init_projector {src} holds no projector.* weights")
            self.vh.projector.load_state_dict(proj)
        if v.blank == "learn":  # the blank alone trains; m = g = 0 keep the image out
            if v.force_write != 0 or v.force_hide != 0:
                raise ValueError("vision.blank learn needs force_write 0 and force_hide 0")
            for n, q in self.vh.named_parameters():
                q.requires_grad_(n == "blank")
        elif v.blank is not None:  # a trained blank, frozen: part of the step-0 reference, not of the bridge
            sd = torch.load(Path(os.path.expandvars(v.blank)), map_location=device)
            with torch.no_grad():
                self.vh.blank.copy_(sd["blank"])
            self.vh.blank.requires_grad_(False)
        self.device = device
        self.features = features if features is not None else open_features(cfg, device)
        self.keys = row_feature_keys(cfg.data_dir)
        self.shuffle = cfg.shuffle_writer
        self.rng = random.Random(f"{seed}:derange")
        self.shuffle_counter = {"replaced": 0, "total": 0}
        self.pad = None
        self.info = {"trainable_params": self.vh.param_count(), "vision_kind": v.kind,
                     "slots": self.vh.n_slots(196), "slot_token_id": int(slot_token_id),
                     "features": "live" if v.live else str(v.features_dir()), "force_write": v.force_write,
                     "force_hide": v.force_hide, "blank": v.blank,
                     "hide_bias_init": v.hide_bias_init,
                     "init_projector": str(projector_path(v.init_projector, seed)) if v.init_projector else None}

    # ------------------------------------------------------------ features

    def feats(self, ids: list[str], shuffle: bool) -> torch.Tensor:
        keys = [self.keys.get(i) for i in ids]
        if any(k is None for k in keys):
            raise ValueError("a row without an image reached a vision arm (blind rows are for C2 / C7)")
        f = self.features.get(keys).to(self.device)
        if shuffle:
            perm = derangement(len(ids), self.rng)
            f = f[torch.tensor(perm, device=f.device)]
            self.shuffle_counter["replaced"] += len(ids)
        self.shuffle_counter["total"] += len(ids)
        return f

    # ------------------------------------------------------------ Trainee surface

    def params(self):
        return [p for p in self.vh.parameters() if p.requires_grad]

    def loss(self, batch: dict) -> torch.Tensor:
        r = batch["reader"]
        qmask = r["attention_mask"].bool() & (r["labels"] == IGNORE)
        logits = self.vh(r["input_ids"], r["attention_mask"], self.feats(batch["ids"], self.shuffle), qmask)
        return answer_loss(logits, r["labels"])

    @torch.no_grad()
    def generate(self, batch: dict, max_new_tokens: int, eval_shuffle: bool = False) -> torch.Tensor:
        r = batch["reader"]
        f = self.feats(batch["ids"], eval_shuffle)
        return self.vh.generate(r["input_ids"], r["attention_mask"], f, max_new_tokens=max_new_tokens,
                                pad_token_id=self.pad)

    def set_force(self, write: float | None = None, hide: float | None = None) -> None:
        """Eval overrides (tier1_eval --force-gate / --force-hide); None keeps the configured value."""
        if (write is not None or hide is not None) and not self.vh.gated:
            raise ValueError("forcing a gate needs vision.kind gated")
        if write is not None:
            self.vh.cfg.force_write = float(write)
        if hide is not None:
            self.vh.cfg.force_hide = float(hide)

    def gate_stats(self):
        return self.vh.gate_stats()

    def train_mode(self, on: bool) -> None:
        self.vh.train(on)

    def trainable_state(self):
        return self.vh.state_dict()

    def load_trainable_state(self, sd):
        self.vh.load_state_dict(sd)

    def save(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.vh.state_dict(), out / "vision.pt")
        (out / "vision_config.json").write_text(json.dumps({**self.info, "kind": self.vh.cfg.kind}, indent=2))
