"""Run config for every tier 1 condition (one YAML per condition x tier x k; seed on the CLI)."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

TARGETS = ("bridge", "lora", "full", "router", "vision")


@dataclass
class BusSpec:
    k: int = 16
    d_bus: int = 512
    n_heads: int = 8
    mode: str = "narrow"
    write: str = "add"                 # "interp": span-masked interpolating write (2026-10-25, deviations 4-5)
    corr_cap: float = 4.0              # "codebook": correction bound in sd per dim; 0 = pure lookup (deviation 11)
    read: str = "attn"                 # "aligned": linear digit head on the writer's latent at the same position (deviation 12)
    writer_steps: int = 0              # phase 1b: greedy token steps the writer takes after each key; their states join its sequence
    step_vocab: str = "digits"         # "digits": step argmax over the ten digit tokens; "free": unconstrained;
                                       # "names" (tier 2): entity-name tokens + eos, reader classes = those tokens
                                       # + leading, alignment to the writer's emitted length (2026-10-29)
    step_mode: str = "token"           # "token" (scaffolded: the argmax token is fed back) | "continuous" (the post-norm
                                       # state through a trainable d x d adapter; plan step 13 (b), 2026-10-28)
    step_feed_norm: str = "embed"      # continuous: the state is rescaled to the writer's mean input-embedding norm before
                                       # the adapter (LatentMAS's norm rescale). "none" = the raw state (Qwen3's post-norm
                                       # state is ~100x an embedding; c3ctf s42 went non-finite that way, 2026-10-28)
    gate: str = "clamp"                # "signed": m = tanh(s) in [-1, 1], no dead zone (tier 2 C3, plan step 7)
    force_gate: float | None = None    # C5 (H3, 2026-10-29): m held at this value on the span in training and eval (no
                                       # suppression; the bridge must make its writes harmless through content alone)
    head: str = "learned"              # "a_unembed" (tier 2 fix arm, 2026-10-29): the reader head is the writer's own LM head
                                       # over the class tokens (eos = leading) on its post-norm decision states (BusConfig.head)
    head_write: str = "soft"           # "soft" = codebook under the head's softmax; "argmax" = its top class (BusConfig)
    head_temp: float = 1.0             # a_unembed: logits / head_temp (chosen on val people)
    gate_ctx: bool = False             # gates also read the writer's latent at the position (BusConfig)
    head_train: bool = True            # False: the reader head (a_unembed: A's own head) stays frozen; its CE still
                                       # reaches the step adapter (continuous) through the decision states
    force_hide: float | None = None    # hide gate held at this value (training-free arm: 1 = the pre-name tokens removed)
    hide: str = "none"                 # "lead": gated attention bias log(1 - g) on the pre-name span tokens (BusConfig)
    codebook: str = "class_mean"       # "embed" (tap -1 = the reader's embeddings): name classes = the reader's own
                                       # input embedding of the token (exact, nothing averaged; 2026-10-29 patch ladder)
    gate_bias_init: float = 0.0        # interp / codebook gate bias at init; != 0 gives up the exact step-0 identity (fallback arm)
    tap_fracs: list[float] = field(default_factory=lambda: [0.25, 0.5, 0.75])
    # explicit block indices per model, overriding tap_fracs for that model (2026-10-25: A exposes
    # values only in its late blocks, B must read early; the two-pass design allows the asymmetry)
    taps: dict[str, list[int]] | None = None


@dataclass
class AuxSpec:
    """Dense channel target (Andrew, 2026-10-25, plan deviation 6): the reader's own states on the
    literal prompt (keys replaced by their values) at the key span, as a regression target for the
    bridge's standardised write. Training time only; held-out keys never have a target."""
    kind: str | None = None            # None (off) | "literal_state" | "codebook"
    weight: float = 1.0                # lambda on the per-dim MSE in standardised units
    ce_weight: float = 1.0             # 0 = aux-only transport check
    epochs: float | None = None        # two-stage arm: the target is on only before this epoch
    ce_from_epoch: float | None = None # answer CE is off before this epoch (digit target alone first; deviation 12)
    codebook_rows: int = 800           # "codebook": joint_train rows the class means are taken from
    literal_weight: float = 0.0        # digit_ce + wide arm (H2, 2026-10-27): adds this x per-dim MSE between the corrected
                                       # write and the reader's literal state at the span (the dense target on top of the
                                       # codebook; needs bus.corr_cap > 0 to have anything to fit)
    teacher_force_epochs: float | None = None  # codebook write: the TRUE digit selects the codebook entry before this
                                       # epoch (the digit head still trains on its CE), predicted digits after; the gate
                                       # then opens on correct content from step 1 (2026-10-27, seed bimodality)


@dataclass
class LoraSpec:
    rank: int | str = "match"          # int, or "match" = C3's bridge count in B's loss path
    alpha_ratio: float = 2.0           # alpha = ratio * rank
    match_bus: BusSpec = field(default_factory=BusSpec)
    match_tolerance: float = 0.05


@dataclass
class VisionSpec:
    """Tier 3 stage 1 (target vision; callosum.bridge.vision): an image projector into the hub's input embeddings."""
    kind: str = "gated"                # gated (C3, C3-shuf, C5) | llava (C8-LLaVA) | qformer (C8-BLIP2)
    features: str = "tier3/features"   # cached pass-1 features: absolute, or relative to $CALLOSUM_SCRATCH
    live: bool = False                 # run the encoder on the images instead of the cache (needs clevr_root)
    clevr_root: str | None = None
    encoder: str = "google/siglip-base-patch16-224"
    d_in: int = 768
    slot_token: str = "<|image_pad|>"  # placeholder held by the reserved slots until written
    force_write: float | None = None   # C5: the write gate held at +1
    force_hide: float | None = None    # eval landmark: 1 = slots removed (the plain hub)
    qformer: dict = field(default_factory=dict)
    hide_bias_init: float = 0.0        # gated: hide gate bias at init (2.6467: 99 % hidden; Ender 2026-10-31)
    init_projector: str | None = None  # a vision.pt whose projector.* initialises this one ({seed} = this run's seed)
    blank: str | None = None           # gated: "learn" = train only a learned blank placeholder (set force_write 0,
                                       # force_hide 0); a path = that run's vision.pt, its blank loaded and frozen

    def features_dir(self) -> Path:
        p = Path(os.path.expandvars(self.features))
        return p if p.is_absolute() else Path(os.environ.get("CALLOSUM_SCRATCH", "./scratch")) / p


@dataclass
class TrainSpec:
    epochs: float = 3.0
    batch: int = 64
    lr: float = 1e-4
    warmup_frac: float = 0.03
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    max_len: int = 128
    save_steps: int = 500
    log_steps: int = 20
    eval_steps: int = 500
    eval_rows: int = 256
    eval_batch: int = 128              # tier1_eval batch for this run's final eval (greedy, left-padded); 128 keeps every
                                       # tier 1 number as it was; tier 2 configs raise it (2026-10-28: evals ran at ~26 %
                                       # utilisation and 2.7 GB on the 24 GB card)
    max_steps: int | None = None
    select_file: str | None = None     # keep the trainable state with the best quick-eval accuracy on this file and save
                                       # it as final/ (tier 2: joint_val_key, the only split selection may use)
    budget_gpu_hours: float | None = None
    optim_8bit: bool = False
    grad_checkpointing: bool = False   # full and (tier 4, 2026-10-31) lora targets: recompute block activations
    fp16: bool = True                  # ignored on CPU
    # tier 4 trainer additions (plan-adw-phase4-tier4 step 2); each default leaves tier 1-3 runs unchanged
    grad_accum: int = 1                # micro-batches per optimiser step: `batch` stays the effective batch, split into
                                       # grad_accum row slices whose losses are weighted by their target-token share
    keep: str | None = None            # "best+final": adapter-only final/ (the select_file choice, as without keep) and
                                       # last/ (the last step); the choice is staged in selected/ while running, and the
                                       # resumable checkpoint-<step>/ is kept (latest only) while running, removed at the end
    save_at_gpu_hours: float | None = None  # one extra adapter save (gpuh-<x>/) + quick eval when cumulative GPU-h
                                       # crosses x (the 4B's matched-budget checkpoint, D2)
    # constant-epoch generalists (Ender 2026-11-01): both default off
    row_limit: dict | None = None      # {train file: n}: keep n rows of that file, a seeded sample stratified over the
                                       # rows' `owners[:2]` (a tier 4 chain's first handoff pair) when present
    select_gate: dict | None = None    # early_stop's shape ({"file", "accuracy"} or {"all": [...]}): a checkpoint that
                                       # meets every bar ranks above any that does not, select_file breaks ties; when
                                       # none meets it, the largest minimum margin to the bars wins, then select_file

    def __post_init__(self):
        # YAML 1.1 reads "2e-5" as a string (needs "2.0e-5"); a string lr crashed a chain's preflight (2026-10-27)
        for f in ("lr", "weight_decay", "warmup_frac", "grad_clip", "epochs"):
            setattr(self, f, float(getattr(self, f)))
        if self.save_at_gpu_hours is not None:
            self.save_at_gpu_hours = float(self.save_at_gpu_hours)
        self.grad_accum = int(self.grad_accum)
        if self.grad_accum < 1 or self.batch % self.grad_accum:
            raise ValueError(f"train.grad_accum {self.grad_accum} must be >= 1 and divide train.batch {self.batch}")
        if self.keep not in KEEP_MODES:
            raise ValueError(f"train.keep {self.keep!r} not in {KEEP_MODES}")


KEEP_MODES = (None, "best+final")
GLOB_CHARS = frozenset("*?[")


def expand_files(data_dir: str | Path, names: list[str]) -> list[str]:
    """File stems with glob patterns (`d*_id_test`, `d?_train`) expanded against `data_dir`/*.jsonl, sorted, first
    occurrence kept; a list without glob characters is returned as it is (every tier 1-3 config)."""
    if not any(GLOB_CHARS & set(n) for n in names):
        return list(names)
    out: list[str] = []
    for n in names:
        hits = [n]
        if GLOB_CHARS & set(n):
            hits = sorted(p.name[:-len(".jsonl")] for p in Path(data_dir).glob(f"{n}.jsonl"))
            if not hits:
                raise ValueError(f"file pattern {n!r} matches nothing in {data_dir}")
        out += [h for h in hits if h not in out]
    return out


@dataclass
class RunConfig:
    run: str                           # condition-tier-k, e.g. c3-tier1-k16; seed is appended
    condition: str
    target: str                        # bridge | lora | full | router (C8 BTX merge: only the routers train)
    models: dict[str, str]             # name -> HF id or checkpoint dir ($VARS expanded)
    reader: str = "b"
    train_files: list[str] = field(default_factory=lambda: ["joint_train"])
    eval_files: list[str] = field(default_factory=lambda: ["joint_id_test"])
    data_dir: str = "data/tier1"
    bus: BusSpec = field(default_factory=BusSpec)
    lora: LoraSpec = field(default_factory=LoraSpec)
    btx_shared: str = "avg"            # router: non-MLP weights averaged (BTX) or B's ("b")
    train: TrainSpec = field(default_factory=TrainSpec)
    aux: AuxSpec = field(default_factory=AuxSpec)
    vision: VisionSpec = field(default_factory=VisionSpec)  # target vision only (tier 3)
    cot: bool = False                  # C1-CoT (tier 2): two-hop rows train on "<r1>: <bridge>. <r2>: <answer>" and are
                                       # scored on the text after the last ": " (callosum.eval.scoring.cot_target)
    shuffle_writer: bool = False       # shuffled-bridge control: writer sees another row's prompt (tier 3: images
                                       # deranged within the batch, C3-shuf)
    early_stop: dict | None = None     # {"file": a_id_test, "accuracy": 0.95}, or {"all": [...]} (every bar)
    tokenizer: str | None = None       # default: the reader's (or the full model's) path

    def __post_init__(self):
        if self.target not in TARGETS:
            raise ValueError(f"target {self.target!r} not in {TARGETS}")
        if self.target in ("bridge", "router", "vision") and self.reader not in self.models:
            raise ValueError(f"reader {self.reader!r} not in models {list(self.models)}")
        if self.target == "router" and len(self.models) != 2:
            raise ValueError("router (C8) needs exactly two models: the experts")
        if self.target not in ("bridge", "router") and len(self.models) != 1:
            raise ValueError(f"{self.target} trains one model; got {list(self.models)}")

    @classmethod
    def from_dict(cls, d: dict) -> RunConfig:
        d = dict(d)
        bus = BusSpec(**d.pop("bus", {}))
        lo = dict(d.pop("lora", {}))
        lora = LoraSpec(match_bus=BusSpec(**lo.pop("match_bus", {})), **lo)
        train = TrainSpec(**d.pop("train", {}))
        aux = AuxSpec(**d.pop("aux", {}))
        vision = VisionSpec(**d.pop("vision", {}))
        models = {k: os.path.expandvars(v) for k, v in d.pop("models").items()}
        return cls(models=models, bus=bus, lora=lora, train=train, aux=aux, vision=vision, **d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))

    def to_dict(self) -> dict:
        return asdict(self)

    def run_name(self, seed: int) -> str:
        return f"{self.run}-s{seed}"
