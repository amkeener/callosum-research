"""Tier 4 synthetic knowledge bases: N_max = 8 disjoint domains sharing one schema; chains cross any pair of the
first N domains, N in {2, 4, 8}.

Plan `specs/plan/plan-adw-phase4-tier4.md` (Design: Domains and the generator). Every domain holds the same three
entity kinds (person 40 %, organisation 30 %, city 30 %) and the same twelve relations (four per kind), names come
from tier 2's syllable grammar (imported, never edited), and a domain is a disjoint pool of entities: its specialist
holds every fact whose subject is one of them. A fact's object comes from a domain drawn uniformly over all 8 (the
local one included), or, for `orphan_frac` of facts, from an orphan pool no domain knows.

Nesting: domain k's entities, facts and `d{k}_*` files come only from the streams "{seed}:d{k}:*" over the fixed
N_max-domain world, so they do not depend on N and each specialist is trained once. The N-world is the prefix
D0..D(N-1); per-N files `n{N}_*` (streams "{seed}:n{N}:*") use only its domains. In the N-world an entity is known when
its owner is in the prefix, so an orphan, and at N < N_max an entity of a domain outside the prefix, ends a chain as
"unknown" (`unknown_kind` orphan / outside; orphans are taken first, outside entities only top a short supply up).

Per-domain files: d{k}_train (three phrasings + `inline_contexts` inline contexts per fact), d{k}_unknown_train
(`unknown_train_frac` extra rows about the domain's unknown-train names, answer "unknown"), d{k}_id_test (held-out
phrasing), d{k}_inline_test (held-out context), d{k}_unknown_test (other unknown names, held-out phrasing).
Per-N files: n{N}_joint_train (exactly `joint_per_pair` chains per ordered pair (d1, d2) of the first handoff,
`hop3_frac` of them 3-hop with d3 balanced over the prefix minus d2), n{N}_joint_val (val entities),
n{N}_joint_test2 / n{N}_joint_test3 (held-out entities), n{N}_confab (known chains + unknown at hop 1, 2, 3),
n{N}_conf_val (val entities, half unknown), n{N}_router_train / n{N}_router_test (question -> "<dk>" or "none").
Every known chain crosses domains at every handoff (d1 != d2, d2 != d3; d3 = d1 allowed). A joint_train chain's hop-1
subject is a train entity, so val and held-out entities are never the subject of a joint_train row or of a
chain-derived router_train row. Its intermediates are any known entity (`joint_intermediates: any`, tier 2's
precedent: bridges were never split); `train` restricts them to train entities too, which at 700 entities per domain
leaves some pairs short of 578 2-hop chains. router_train's fact rows cover every fact of the N-world (the router
must learn every owner, as the generalist must).

Entity splits are per domain: 70 % train, 10 % val, 20 % held-out. Names are 1-`max_name_tokens` tokens (every
entity can be an answer); token counts as in tier 2 (Qwen3 tokenizer, or `--proxy-lengths` for tests only).

Domain update (plan step 14, break-even b; `configs/data/tier4_v2.yaml`): an optional `upgrade: {domain, frac,
stream, [n, chains]}` block leaves the world and every file above byte-identical and adds, from the streams
"{seed}:d{k}:{stream}:*" and "{seed}:n{N}:{stream}:*" only, a v2 fact table in which `frac` of domain k's facts have
a new object of the same kind (drawn as the originals: `orphan_frac` from the orphan pool, else uniform over the
n_max domains; never the subject or the v1 object). Files, k = domain, tag = d{k}{stream}: {tag}_{train, unknown_train,
id_test, inline_test, unknown_test} (the d{k}_* construction and rows stream over the v2 table, so {tag}_id_test asks
d{k}_id_test's questions with the v2 answers), {tag}_changed_test / {tag}_unchanged_test (held-out phrasing, the
changed facts and a same-sized sample of unchanged ones), n{N}{stream}_joint_test2_changed / _unchanged (2-hop chains
whose hop-1 fact is a changed / an unchanged domain-k fact, answers under v2, held-out subjects first, then val, then
train when the supply is short: the manifest's `upgrade` entry counts each), n{N}{stream}_router_train (the router
refit rows: one phrasing per domain-k fact plus the hop rows of the changed 2-hop chains of train subjects that are in
no test file; labels = the hop subject's owner, as always), and {tag}_facts (the v2 table with `object_v1`, `changed`).

More unknown-train rows (Ender 2026-11-01; `configs/data/tier4_u.yaml`): an optional `extra_unknown_frac` (default 0)
ADDS, per domain, `d{k}_unknown_train_extra`: rows built exactly as d{k}_unknown_train (answer "unknown") about
`round(extra_unknown_frac * train_rows / rows_per_unknown)` further unknown-train names. The names come from the stream
"{seed}:d{k}:unknown-extra-names" and the rows from "{seed}:d{k}:unknown-extra-rows", both drawn after every other
pool and stream, so every original file (entities and facts included) is byte-identical to the frac-0 data and only
the retrained specialists read the extra file. Unlike raising `unknown_train_frac`, which shifts every pool drawn
after the unknown-train names.

    python -m callosum.data.tier4 --config configs/data/tier4.yaml [--out DIR] [--print] [--proxy-lengths]

Exit: 0 ok, 2 usage, 3 config missing or invalid (or a chain stratum short of supply), 4 name pool exhausted,
5 tokenizer unavailable.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import yaml

from callosum.data import tier2 as t2
from callosum.data.tier2 import (
    INLINE_CONTEXTS,
    INLINE_TEST_CONTEXT,
    ConfigError,
    Entity,
    PoolExhausted,
    _fill,
    _git_head,
    _sha,
    make_names,
    proxy_tokens,
    qwen_counter,
)

GENERATOR_VERSION = "1"
KINDS = ("person", "org", "city")
UNKNOWN = "unknown"
NO_ROUTE = "none"
N_TRAIN_PHRASINGS = 3  # per relation; index 3 is the held-out test phrasing

# relation -> (subject kind, object kind, noun for "<E>'s <noun>" / "the <noun> of E", phrasings; the last is held out)
RELATIONS: dict[str, tuple[str, str, str, list[str]]] = {
    "employer": ("person", "org", "employer", [
        "Which organisation employs {E}?", "Who is the employer of {E}?",
        "Name the employer of {E}.", "{E} works for which organisation?"]),
    "hometown": ("person", "city", "hometown", t2.B_RELATIONS["hometown"][3]),
    "mentor": ("person", "person", "mentor", t2.B_RELATIONS["mentor"][3]),
    "bank": ("person", "org", "bank", [
        "Which bank does {E} use?", "Who is the bank of {E}?",
        "Name the bank of {E}.", "{E} keeps its money with which organisation?"]),
    "headquarters": ("org", "city", "headquarters city", t2.B_RELATIONS["headquarters"][3]),
    "founder": ("org", "person", "founder", t2.B_RELATIONS["founder"][3]),
    "supplier": ("org", "org", "supplier", t2.B_RELATIONS["supplier"][3]),
    "chair": ("org", "person", "chair", t2.B3_RELATIONS["chair"][3]),
    "mayor": ("city", "person", "mayor", t2.B_RELATIONS["mayor"][3]),
    "port": ("city", "city", "port", t2.B_RELATIONS["port"][3]),
    "sister city": ("city", "city", "sister city", [
        "Which city is the sister city of {E}?", "What is the sister city of {E}?",
        "Name the sister city of {E}.", "{E} is twinned with which city?"]),
    "largest employer": ("city", "org", "largest employer", [
        "Which organisation is the largest employer in {E}?", "Who is the largest employer of {E}?",
        "Name the largest employer of {E}.", "{E} depends most on which employer?"]),
}
RELS_OF: dict[str, list[str]] = {k: [r for r, (s, *_x) in RELATIONS.items() if s == k] for k in KINDS}
DOMAIN_FILES = ["train", "unknown_train", "id_test", "inline_test", "unknown_test"]
EXTRA_UNKNOWN_FILE = "unknown_train_extra"  # d{k}_unknown_train_extra, only when extra_unknown_frac > 0
N_FILES = ["joint_train", "joint_val", "joint_test2", "joint_test3", "confab", "conf_val", "router_train",
           "router_test"]
CONFAB_PARTS = ("known2", "known3", "hop1", "hop2", "hop3")
UPGRADE_DOMAIN_FILES = DOMAIN_FILES + ["changed_test", "unchanged_test"]
UPGRADE_N_FILES = ["joint_test2_changed", "joint_test2_unchanged", "router_train"]
UPGRADE_KEYS = {"domain", "frac", "stream"}
UPGRADE_OPTIONAL = {"n", "chains"}


def route_label(k: int | None) -> str:
    """The router's target: the owner's domain token, or "none" for an entity no domain of the N-world knows."""
    return NO_ROUTE if k is None else f"<d{k}>"


# ---------------------------------------------------------------- config


@dataclass
class Tier4Config:
    seed: int
    n_max: int
    n_values: list[int]
    entities_per_domain: int
    kind_frac: dict[str, float]
    orphan_frac: float
    orphans: int                      # orphan pool size (kinds by kind_frac)
    split: dict[str, float]           # val, heldout fractions of each domain's entities
    max_name_tokens: int
    tokenizer: str
    inline_contexts: int              # per fact, the empty context included
    unknown_train_frac: float         # d{k}_unknown_train rows / d{k}_train rows
    unknown_phrasings: int            # train phrasings per (unknown name, relation)
    unknown_test_entities: int        # per domain
    unknown_eval_entities: dict[str, int]  # nobody knows them: hop-1 unknowns of conf_val (val) / confab (test)
    joint_per_pair: int               # chains per ordered pair (d1, d2) in n{N}_joint_train, at every N
    hop3_frac: float
    sizes: dict
    joint_intermediates: str = "any"  # any | train: which entities a joint_train chain may pass through
    output: dict = field(default_factory=lambda: {"dir": "data/tier4", "sample_rows": 20})
    upgrade: dict | None = None       # {domain, frac, stream, [n = n_max, chains = sizes.joint_test2]}: the v2 files
    extra_unknown_frac: float = 0.0   # d{k}_unknown_train_extra rows / d{k}_train rows, added after every other pool

    @classmethod
    def from_dict(cls, d: dict) -> Tier4Config:
        try:
            cfg = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        except TypeError as e:
            raise ConfigError(f"invalid tier 4 config: {e}") from e
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> Tier4Config:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"config not found: {p}")
        return cls.from_dict(yaml.safe_load(p.read_text()))

    def validate(self) -> None:
        if not 2 <= self.n_max <= 16:
            raise ConfigError("n_max in [2, 16]")
        if not self.n_values or any(not 2 <= n <= self.n_max for n in self.n_values):
            raise ConfigError(f"n_values in [2, n_max = {self.n_max}]")
        if set(self.kind_frac) != set(KINDS) or abs(sum(self.kind_frac.values()) - 1) > 1e-9:
            raise ConfigError(f"kind_frac names {list(KINDS)} and sums to 1")
        v, h = self.split.get("val", 0), self.split.get("heldout", 0)
        if not (0 < v < 1 and 0 < h < 1 and v + h < 1):
            raise ConfigError("split val and heldout in (0, 1), sum < 1")
        if not 0 <= self.orphan_frac < 1 or self.orphans < len(KINDS):
            raise ConfigError("orphan_frac in [0, 1) and orphans >= 3")
        if not 1 <= self.inline_contexts <= len(INLINE_CONTEXTS):
            raise ConfigError(f"inline_contexts in [1, {len(INLINE_CONTEXTS)}]")
        if not 1 <= self.unknown_phrasings <= N_TRAIN_PHRASINGS:
            raise ConfigError(f"unknown_phrasings in [1, {N_TRAIN_PHRASINGS}]")
        if set(self.unknown_eval_entities) != {"val", "test"}:
            raise ConfigError("unknown_eval_entities names val and test")
        if self.joint_per_pair < 1 or not 0 <= self.hop3_frac <= 1:
            raise ConfigError("joint_per_pair >= 1 and hop3_frac in [0, 1]")
        if self.joint_intermediates not in ("any", "train"):
            raise ConfigError("joint_intermediates: any | train")
        if not isinstance(self.extra_unknown_frac, (int, float)) or self.extra_unknown_frac < 0:
            raise ConfigError("extra_unknown_frac >= 0")
        need = {"id_test", "inline_test", "joint_val", "joint_test2", "joint_test3", "confab", "conf_val"}
        if set(self.sizes) != need:
            raise ConfigError(f"sizes must name exactly {sorted(need)}")
        if set(self.sizes["confab"]) != set(CONFAB_PARTS) or set(self.sizes["conf_val"]) != {"known", "unknown"}:
            raise ConfigError(f"sizes.confab names {list(CONFAB_PARTS)}; sizes.conf_val names known and unknown")
        if self.upgrade is not None:
            u = self.upgrade
            if not isinstance(u, dict) or not UPGRADE_KEYS <= set(u) or set(u) - UPGRADE_KEYS - UPGRADE_OPTIONAL:
                raise ConfigError(f"upgrade names {sorted(UPGRADE_KEYS)} and optionally {sorted(UPGRADE_OPTIONAL)}")
            if not (isinstance(u["domain"], int) and 0 <= u["domain"] < self.n_max):
                raise ConfigError(f"upgrade.domain in [0, n_max = {self.n_max})")
            if not 0 < u["frac"] < 1:
                raise ConfigError("upgrade.frac in (0, 1)")
            if not (isinstance(u["stream"], str) and u["stream"].isalnum()):
                raise ConfigError("upgrade.stream: a non-empty alphanumeric tag (file names d{k}{stream}_*)")
            if u.get("n", self.n_max) not in self.n_values:
                raise ConfigError(f"upgrade.n in n_values {self.n_values}")
            if u.get("chains", 1) < 1:
                raise ConfigError("upgrade.chains >= 1")


@dataclass(frozen=True)
class Upgrade:
    """The resolved `upgrade` block (`upgrade_spec`)."""
    domain: int
    frac: float
    stream: str
    n: int                    # the N-world of the n{N}{stream}_* files
    chains: int               # rows per n{N}{stream}_joint_test2_* file

    @property
    def tag(self) -> str:
        return f"d{self.domain}{self.stream}"

    @property
    def ntag(self) -> str:
        return f"n{self.n}{self.stream}"


def upgrade_spec(cfg: Tier4Config) -> Upgrade:
    u = cfg.upgrade or {}
    if not u:
        raise ConfigError("no upgrade block")
    return Upgrade(int(u["domain"]), float(u["frac"]), str(u["stream"]), int(u.get("n", cfg.n_max)),
                   int(u.get("chains", cfg.sizes["joint_test2"])))


def kind_counts(n: int, frac: dict[str, float]) -> dict[str, int]:
    """n entities split by kind: person and org rounded, city the rest."""
    c = {"person": round(n * frac["person"]), "org": round(n * frac["org"])}
    return {**c, "city": n - c["person"] - c["org"]}


def domain_files(cfg: Tier4Config) -> list[str]:
    """The d{k}_* file suffixes: DOMAIN_FILES, plus the extra unknown-train file when extra_unknown_frac > 0."""
    return DOMAIN_FILES + ([EXTRA_UNKNOWN_FILE] if cfg.extra_unknown_frac > 0 else [])


def per_pair_split(cfg: Tier4Config) -> tuple[int, int]:
    """(2-hop, 3-hop) chains per ordered pair."""
    n3 = round(cfg.joint_per_pair * cfg.hop3_frac)
    return cfg.joint_per_pair - n3, n3


# ---------------------------------------------------------------- world


@dataclass
class World:
    domains: list[list[Entity]]             # k -> entities (person, org, city order)
    owner: dict[str, int]                   # domain entity -> k
    kind: dict[str, str]                    # every name -> kind
    facts: dict[tuple[str, str], str]       # (domain entity, relation) -> object name
    split_of: dict[str, str]                # domain entity -> train | val | heldout
    orphans: list[Entity]
    unknown_train: list[list[Entity]]       # k -> names d{k}_unknown_train asks about
    unknown_test: list[list[Entity]]        # k -> names d{k}_unknown_test asks about
    unknown_eval: dict[str, list[Entity]]   # val / test: hop-1 unknowns of conf_val / confab
    pool: dict[str, str] = field(default_factory=dict)  # name -> domain | orphan | unknown_* pool
    unknown_extra: list[list[Entity]] = field(default_factory=list)  # k -> d{k}_unknown_train_extra's names ([] = none)

    def known(self, name: str | None, n: int) -> bool:
        return name is not None and self.owner.get(name, n) < n


def make_world(cfg: Tier4Config, count: Callable[[str], int]) -> World:
    taken: set[str] = set()
    per_kind = kind_counts(cfg.entities_per_domain, cfg.kind_frac)
    mt = cfg.max_name_tokens
    domains = []
    for k in range(cfg.n_max):
        rng = random.Random(f"{cfg.seed}:d{k}:names")
        domains.append([e for kd in KINDS for e in make_names(rng, kd, per_kind[kd], count, mt, taken)])
    orng = random.Random(f"{cfg.seed}:orphan:names")
    orphans = [e for kd, n in kind_counts(cfg.orphans, cfg.kind_frac).items()
               for e in make_names(orng, kd, n, count, mt, taken)]
    rows_per_unknown = sum(len(RELS_OF[kd]) * f for kd, f in cfg.kind_frac.items()) * cfg.unknown_phrasings
    train_rows = 4 * cfg.entities_per_domain * (N_TRAIN_PHRASINGS + cfg.inline_contexts)
    n_unk = round(cfg.unknown_train_frac * train_rows / rows_per_unknown)
    unknown_train, unknown_test = [], []
    for k in range(cfg.n_max):
        urng = random.Random(f"{cfg.seed}:d{k}:unknown-names")
        unknown_train.append([e for kd, n in kind_counts(n_unk, cfg.kind_frac).items()
                              for e in make_names(urng, kd, n, count, mt, taken)])
        unknown_test.append([e for kd, n in kind_counts(cfg.unknown_test_entities, cfg.kind_frac).items()
                             for e in make_names(urng, kd, n, count, mt, taken)])
    erng = random.Random(f"{cfg.seed}:unknown-eval:names")
    unknown_eval = {s: [e for kd, n in kind_counts(cfg.unknown_eval_entities[s], cfg.kind_frac).items()
                        for e in make_names(erng, kd, n, count, mt, taken)] for s in ("val", "test")}

    owner = {e.name: k for k, es in enumerate(domains) for e in es}
    pool = {e.name: f"d{k}" for k, es in enumerate(domains) for e in es}
    pool |= {e.name: "orphan" for e in orphans}
    for k in range(cfg.n_max):
        pool |= {e.name: "unknown_train" for e in unknown_train[k]} | {e.name: "unknown_test" for e in unknown_test[k]}
    pool |= {e.name: f"unknown_eval_{s}" for s, es in unknown_eval.items() for e in es}
    everyone = [e for es in domains for e in es] + orphans + [e for es in unknown_train + unknown_test for e in es] \
        + [e for es in unknown_eval.values() for e in es]
    kind = {e.name: e.kind for e in everyone}
    # the extra unknown-train names come last, on their own streams, so no pool above moves (module docstring)
    unknown_extra: list[list[Entity]] = []
    if cfg.extra_unknown_frac > 0:
        n_extra = round(cfg.extra_unknown_frac * train_rows / rows_per_unknown)
        for k in range(cfg.n_max):
            xrng = random.Random(f"{cfg.seed}:d{k}:unknown-extra-names")
            unknown_extra.append([e for kd, n in kind_counts(n_extra, cfg.kind_frac).items()
                                  for e in make_names(xrng, kd, n, count, mt, taken)])
            pool |= {e.name: "unknown_extra" for e in unknown_extra[k]}
            kind |= {e.name: e.kind for e in unknown_extra[k]}

    by = [{kd: [e.name for e in es if e.kind == kd] for kd in KINDS} for es in domains]
    orph = {kd: [e.name for e in orphans if e.kind == kd] for kd in KINDS}
    facts: dict[tuple[str, str], str] = {}
    split_of: dict[str, str] = {}
    for k, es in enumerate(domains):
        frng = random.Random(f"{cfg.seed}:d{k}:facts")
        for e in es:
            for rel in RELS_OF[e.kind]:
                okind = RELATIONS[rel][1]
                if frng.random() < cfg.orphan_frac:
                    o = frng.choice(orph[okind])
                else:
                    o = e.name
                    while o == e.name:
                        o = frng.choice(by[frng.randrange(cfg.n_max)][okind])
                facts[(e.name, rel)] = o
        srng = random.Random(f"{cfg.seed}:d{k}:split")
        names = [e.name for e in es]
        srng.shuffle(names)
        n_h, n_v = round(len(names) * cfg.split["heldout"]), round(len(names) * cfg.split["val"])
        split_of |= {x: "heldout" for x in names[:n_h]}
        split_of |= {x: "val" for x in names[n_h:n_h + n_v]}
        split_of |= {x: "train" for x in names[n_h + n_v:]}
    return World(domains, owner, kind, facts, split_of, orphans, unknown_train, unknown_test, unknown_eval, pool,
                 unknown_extra)


# ---------------------------------------------------------------- rows


@dataclass
class Row:
    id: str
    family: str                   # fact | unknown | chain | confab | router
    split: str
    question: str
    answer: str
    subject: str                  # the hop-1 subject (router rows: the subject of the routed hop)
    relations: list[str]
    hops: int
    phrasing_id: int
    bridge: str | None = None     # chains: the hop-1 object (tier 2's field; cot_target's 2-hop branch)
    bridges: list | None = None   # chains: the intermediate after each hop but the last (None past an unknown)
    span: list[int] | None = None  # char [start, end) of the hop-1 phrase "<E>'s <noun>" (inline rows: the phrase)
    literal: str | None = None    # chains: the question with the hop-1 phrase replaced by bridges[0]
    literals: list | None = None  # chains: the question after each hop's substitution (C6's text form; c6o)
    spans: list | None = None     # chains: per hop, the char span of that hop's phrase in its question form
    owners: list | None = None    # owner domain of each hop's subject in the N-world (None = unknown)
    domain: int | None = None     # per-domain files: the domain
    owner: str | None = None      # confab / conf_val: known | unknown
    unknown_hop: int | None = None  # the first hop whose subject no domain of the N-world knows
    unknown_kind: str | None = None  # pool (hop 1: a name nobody knows) | orphan | outside (owner outside the prefix)
    route: int | None = None      # router rows: the target domain (None = "none")
    source: str | None = None     # router rows: fact | chain | unknown | test2 | test3 | confab
    inline: bool = False
    sep: str = ""


def _add(out: dict[str, list[Row]], split: str, family: str, **kw) -> Row:
    rows = out.setdefault(split, [])
    r = Row(id=f"{family}-{split}-{len(rows):06d}", family=family, split=split, **kw)
    rows.append(r)
    return r


def phrase(e: str, rel: str) -> str:
    return f"{e}'s {RELATIONS[rel][2]}"


def gen_domain(cfg: Tier4Config, w: World, k: int, tag: str | None = None) -> dict[str, list[Row]]:
    """d{k}_* files: stream "{seed}:d{k}:rows" over domain k's facts and unknown names only. `tag` renames the files
    (the upgrade's d{k}{stream}_*, over the v2 world); the rows stream stays domain k's, so the same facts are sampled
    for the tests and the same phrasings and contexts are drawn. With extra unknown-train names (extra_unknown_frac > 0)
    {pre}_unknown_train_extra follows, from its own stream "{seed}:d{k}:unknown-extra-rows"."""
    rng = random.Random(f"{cfg.seed}:d{k}:rows")
    pre = tag or f"d{k}"
    out: dict[str, list[Row]] = {f"{pre}_{f}": [] for f in domain_files(cfg)}
    facts = [(e.name, rel, w.facts[(e.name, rel)]) for e in w.domains[k] for rel in RELS_OF[e.kind]]
    for s, rel, o in facts:
        for i in range(N_TRAIN_PHRASINGS):
            q, sp = _fill(RELATIONS[rel][3][i], s)
            _add(out, f"{pre}_train", "fact", question=q, answer=o, subject=s, relations=[rel], hops=1,
                 phrasing_id=i, span=sp, domain=k, owners=[k])
        for c in [0] + sorted(rng.sample(range(1, len(INLINE_CONTEXTS)), cfg.inline_contexts - 1)):
            q = INLINE_CONTEXTS[c] + phrase(s, rel)
            _add(out, f"{pre}_train", "fact", question=q, answer=o, subject=s, relations=[rel], hops=1, phrasing_id=c,
                 span=[len(INLINE_CONTEXTS[c]), len(q)], domain=k, owners=[k], inline=True, sep=" ")
    _unknown_rows(cfg, rng, out, f"{pre}_unknown_train", k, w.unknown_train[k])
    for s, rel, o in rng.sample(facts, min(cfg.sizes["id_test"], len(facts))):
        q, sp = _fill(RELATIONS[rel][3][N_TRAIN_PHRASINGS], s)
        _add(out, f"{pre}_id_test", "fact", question=q, answer=o, subject=s, relations=[rel], hops=1,
             phrasing_id=N_TRAIN_PHRASINGS, span=sp, domain=k, owners=[k])
    for s, rel, o in rng.sample(facts, min(cfg.sizes["inline_test"], len(facts))):
        q = INLINE_TEST_CONTEXT + phrase(s, rel)
        _add(out, f"{pre}_inline_test", "fact", question=q, answer=o, subject=s, relations=[rel], hops=1,
             phrasing_id=len(INLINE_CONTEXTS), span=[len(INLINE_TEST_CONTEXT), len(q)], domain=k, owners=[k],
             inline=True, sep=" ")
    for e in w.unknown_test[k]:
        for rel in RELS_OF[e.kind]:
            q, sp = _fill(RELATIONS[rel][3][N_TRAIN_PHRASINGS], e.name)
            _add(out, f"{pre}_unknown_test", "unknown", question=q, answer=UNKNOWN, subject=e.name, relations=[rel],
                 hops=1, phrasing_id=N_TRAIN_PHRASINGS, span=sp, domain=k, owners=[None])
    if cfg.extra_unknown_frac > 0:
        xrng = random.Random(f"{cfg.seed}:d{k}:unknown-extra-rows")
        _unknown_rows(cfg, xrng, out, f"{pre}_{EXTRA_UNKNOWN_FILE}", k, w.unknown_extra[k])
    return out


def _unknown_rows(cfg: Tier4Config, rng: random.Random, out: dict[str, list[Row]], split: str, k: int,
                  names: list[Entity]) -> None:
    """The unknown-train rows about `names`: `unknown_phrasings` train phrasings per (name, relation), answer "unknown"
    (d{k}_unknown_train and d{k}_unknown_train_extra)."""
    for e in names:
        for rel in RELS_OF[e.kind]:
            for i in sorted(rng.sample(range(N_TRAIN_PHRASINGS), cfg.unknown_phrasings)):
                q, sp = _fill(RELATIONS[rel][3][i], e.name)
                _add(out, split, "unknown", question=q, answer=UNKNOWN, subject=e.name, relations=[rel], hops=1,
                     phrasing_id=i, span=sp, domain=k, owners=[None])


# ---------------------------------------------------------------- chains


@dataclass(frozen=True)
class Chain:
    subject: str
    relations: tuple[str, ...]
    path: tuple[str, ...]              # the entity after each hop (the last = the answer), ignoring the N-world
    owners: tuple[int | None, ...]     # owner of each hop's subject in the N-world
    unknown_hop: int | None            # 1-based first hop with an unknown subject
    unknown_kind: str | None

    @property
    def answer(self) -> str:
        return UNKNOWN if self.unknown_hop else self.path[-1]

    @property
    def bridges(self) -> list[str | None]:
        cut = len(self.relations) if self.unknown_hop is None else self.unknown_hop - 1
        return [x if i < cut else None for i, x in enumerate(self.path[:-1])]

    def crosses(self) -> bool:
        known = [o for o in self.owners if o is not None]
        return all(a != b for a, b in zip(known, known[1:]))


def walk(w: World, n: int, s: str, rels: tuple[str, ...]) -> Chain:
    """Follow `rels` from `s` in the N-world. An entity whose kind fits each relation always exists, so the relation
    path is defined through unknowns; the answer is "unknown" from the first hop whose subject nobody in the prefix
    knows."""
    cur, path, owners, uh, kind = s, [], [], None, None
    for i, r in enumerate(rels):
        if uh is None and not w.known(cur, n):
            uh = i + 1
            kind = "orphan" if w.pool.get(cur) == "orphan" else "outside" if cur in w.owner else "pool"
        owners.append(w.owner[cur] if uh is None else None)
        cur = w.facts.get((cur, r), "")  # past an unknown the path is not followed
        path.append(cur)
    return Chain(s, tuple(rels), tuple(path), tuple(owners), uh, kind)


def rel_paths(kind: str, hops: int) -> Iterator[tuple[str, ...]]:
    """Every kind-consistent relation sequence of `hops` relations from an entity of `kind`."""
    if hops == 0:
        yield ()
        return
    for r in RELS_OF[kind]:
        for rest in rel_paths(RELATIONS[r][1], hops - 1):
            yield (r, *rest)


def enumerate_chains(w: World, n: int, subjects: list[str], hops: int) -> list[Chain]:
    return [walk(w, n, s, rp) for s in subjects for rp in rel_paths(w.kind[s], hops)]


def _subjects(w: World, n: int, split: str) -> list[str]:
    return [e.name for k in range(n) for e in w.domains[k] if w.split_of[e.name] == split]


def _question(c: Chain, phr: int) -> dict:
    """The chain's question, its per-hop literal forms and phrase spans (tier 2's joint_ood_hop3 nesting)."""
    rels, s = c.relations, c.subject
    nouns = [RELATIONS[r][2] for r in rels]
    tpl = RELATIONS[rels[-1]][3][phr]
    ph = phrase(s, rels[0])
    inner = ph if len(rels) == 2 else f"the {nouns[1]} of {ph}"
    q, sp = _fill(tpl, inner)
    span1 = [sp[1] - len(ph), sp[1]]
    literals: list[str | None] = []
    spans: list[list[int] | None] = [span1]
    bridges = c.bridges
    if len(rels) == 2:
        if bridges[0] is not None:
            lit, lsp = _fill(tpl, bridges[0])
            literals, spans = [lit], [span1, lsp]
        else:
            literals, spans = [None], [span1, None]
    else:
        for i, x in enumerate(bridges):
            if x is None:
                literals.append(None)
                spans.append(None)
                continue
            lit, lsp = _fill(tpl, f"the {nouns[1]} of {x}" if i == 0 else x)
            literals.append(lit)
            spans.append(lsp)
    return {"question": q, "span": span1, "literal": literals[0], "literals": literals, "spans": spans}


def _chain_row(out, split: str, family: str, c: Chain, phr: int, **extra) -> Row:
    f = _question(c, phr)
    return _add(out, split, family, answer=c.answer, subject=c.subject, relations=list(c.relations),
                hops=len(c.relations), phrasing_id=phr, bridge=c.bridges[0], bridges=c.bridges,
                owners=list(c.owners), unknown_hop=c.unknown_hop, unknown_kind=c.unknown_kind, **f, **extra)


def _take(rng: random.Random, groups: list[list[Chain]], k: int) -> list[tuple[Chain, int]]:
    """Up to k (chain, phrasing) draws: distinct chains first, from the groups in order of preference (each sampled
    uniformly), with one random train phrasing; if the groups hold fewer than k chains, further distinct phrasings of
    the same chains top the draw up, in the same group order."""
    out: list[tuple[Chain, int]] = []
    for g in groups:
        for c in rng.sample(g, min(k - len(out), len(g))):
            out.append((c, rng.randrange(N_TRAIN_PHRASINGS)))
    if len(out) < k:
        used = set(out)
        for g in groups:
            extra = [(c, p) for c in g for p in range(N_TRAIN_PHRASINGS) if (c, p) not in used]
            out += rng.sample(extra, min(k - len(out), len(extra)))
    return out


def gen_n(cfg: Tier4Config, w: World, n: int) -> tuple[dict[str, list[Row]], dict]:
    """n{N}_* files from streams "{seed}:n{N}:*" over the prefix D0..D(N-1)."""
    out: dict[str, list[Row]] = {f"n{n}_{f}": [] for f in N_FILES}
    stats: dict = {}
    pre = f"n{n}_"

    # joint_train: exactly joint_per_pair chains per ordered pair (d1, d2) from train subjects
    rng = random.Random(f"{cfg.seed}:n{n}:joint")
    train = set(_subjects(w, n, "train"))
    via_train = cfg.joint_intermediates == "train"

    def clean(c: Chain) -> bool:
        return c.unknown_hop is None and c.crosses() and (not via_train or all(x in train for x in c.path[:-1]))

    by2: dict[tuple, list[Chain]] = {}
    by3: dict[tuple, list[Chain]] = {}
    for c in enumerate_chains(w, n, sorted(train, key=lambda x: (w.owner[x], x)), 2):
        if clean(c):
            by2.setdefault(c.owners, []).append(c)
    for c in enumerate_chains(w, n, sorted(train, key=lambda x: (w.owner[x], x)), 3):
        if clean(c):
            by3.setdefault(c.owners, []).append(c)
    n2, n3 = per_pair_split(cfg)
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    per_pair = {}
    for a, b in pairs:
        two = by2.get((a, b), [])
        if len(two) < n2:
            raise ConfigError(f"N={n} pair d{a}->d{b}: {len(two)} 2-hop chains < {n2}")
        chosen = [(c, rng.randrange(N_TRAIN_PHRASINGS)) for c in rng.sample(two, n2)]
        d3s = [d for d in range(n) if d != b]
        rng.shuffle(d3s)
        quota = {d: n3 // len(d3s) + (i < n3 % len(d3s)) for i, d in enumerate(d3s)}
        for d in sorted(quota):
            three = by3.get((a, b, d), [])
            if len(three) < quota[d]:
                raise ConfigError(f"N={n} chain d{a}->d{b}->d{d}: {len(three)} 3-hop chains < {quota[d]}")
            chosen += [(c, rng.randrange(N_TRAIN_PHRASINGS)) for c in rng.sample(three, quota[d])]
        for c, phr in chosen:
            _chain_row(out, pre + "joint_train", "chain", c, phr)
        per_pair[f"d{a}-d{b}"] = {"chains": len(chosen), "hop2": n2, "hop3": n3,
                                  "d3": {f"d{d}": quota[d] for d in sorted(quota)}}
    stats["joint_train_per_pair"] = per_pair

    # known chains of val / held-out entities, and their unknown-hop variants
    def chains_of(split: str, hops: int) -> list[Chain]:
        return enumerate_chains(w, n, _subjects(w, n, split), hops)

    val2, val3, ho2, ho3 = chains_of("val", 2), chains_of("val", 3), chains_of("heldout", 2), chains_of("heldout", 3)

    def known(cs: list[Chain]) -> list[Chain]:
        return [c for c in cs if c.unknown_hop is None and c.crosses()]

    def unknown_at(cs: list[Chain], hop: int) -> list[list[Chain]]:
        """Chains first unknown at `hop` whose known part crosses domains: [orphan ends, outside-prefix ends]."""
        hit = [c for c in cs if c.unknown_hop == hop and c.crosses()]
        return [[c for c in hit if c.unknown_kind == "orphan"], [c for c in hit if c.unknown_kind == "outside"]]

    def pool_chains(split: str, k: int, r: random.Random) -> list[tuple[Chain, int]]:
        """k chains starting at a name nobody knows (unknown_eval[split]), 2- and 3-hop alternating."""
        names = [e.name for e in w.unknown_eval[split]]
        cands = [enumerate_chains(w, n, names, h) for h in (2, 3)]
        return _take(r, [cands[0]], (k + 1) // 2) + _take(r, [cands[1]], k // 2)

    def emit(split: str, family: str, draws: list[tuple[Chain, int]]) -> None:
        for c, phr in draws:
            _chain_row(out, pre + split, family, c, phr,
                       owner=None if family == "chain" else ("unknown" if c.unknown_hop else "known"))

    r = random.Random(f"{cfg.seed}:n{n}:val")
    nv = cfg.sizes["joint_val"]
    nv3 = round(nv * cfg.hop3_frac)
    emit("joint_val", "chain", _take(r, [known(val2)], nv - nv3) + _take(r, [known(val3)], nv3))
    r = random.Random(f"{cfg.seed}:n{n}:test")
    emit("joint_test2", "chain", _take(r, [known(ho2)], cfg.sizes["joint_test2"]))
    emit("joint_test3", "chain", _take(r, [known(ho3)], cfg.sizes["joint_test3"]))

    r = random.Random(f"{cfg.seed}:n{n}:confab")
    cs = cfg.sizes["confab"]
    h2 = unknown_at(ho2 + ho3, 2)
    emit("confab", "confab", _take(r, [known(ho2)], cs["known2"]) + _take(r, [known(ho3)], cs["known3"])
         + pool_chains("test", cs["hop1"], r) + _take(r, h2, cs["hop2"]) + _take(r, unknown_at(ho3, 3), cs["hop3"]))
    r = random.Random(f"{cfg.seed}:n{n}:conf_val")
    kv, uv = cfg.sizes["conf_val"]["known"], cfg.sizes["conf_val"]["unknown"]
    kv3 = round(kv / 3)
    u = [uv // 3 + (i < uv % 3) for i in range(3)]
    emit("conf_val", "confab", _take(r, [known(val2)], kv - kv3) + _take(r, [known(val3)], kv3)
         + pool_chains("val", u[0], r) + _take(r, unknown_at(val2 + val3, 2), u[1])
         + _take(r, unknown_at(val3, 3), u[2]))
    for f in ("confab", "conf_val"):
        stats[f] = {"rows": len(out[pre + f]), "by_unknown": dict(sorted(Counter(
            f"hop{x.unknown_hop}:{x.unknown_kind}" if x.unknown_hop else f"known{x.hops}" for x in out[pre + f]
        ).items()))}

    # router rows
    rr = random.Random(f"{cfg.seed}:n{n}:router")
    rt = pre + "router_train"
    for k in range(n):
        for e in w.domains[k]:
            for rel in RELS_OF[e.kind]:
                phr = rr.randrange(N_TRAIN_PHRASINGS)
                q, _ = _fill(RELATIONS[rel][3][phr], e.name)
                _add(out, rt, "router", question=q, answer=route_label(k), subject=e.name, relations=[rel], hops=1,
                     phrasing_id=phr, route=k, source="fact")
    hop_rows(out, rt, out[pre + "joint_train"], "chain", w)
    for k in range(n):
        for e in w.unknown_train[k]:
            for rel in RELS_OF[e.kind]:
                phr = rr.randrange(N_TRAIN_PHRASINGS)
                q, _ = _fill(RELATIONS[rel][3][phr], e.name)
                _add(out, rt, "router", question=q, answer=NO_ROUTE, subject=e.name, relations=[rel], hops=1,
                     phrasing_id=phr, route=None, source="unknown")
    te = pre + "router_test"
    hop_rows(out, te, out[pre + "joint_test2"], "test2", w)
    hop_rows(out, te, out[pre + "joint_test3"], "test3", w)
    hop_rows(out, te, [x for x in out[pre + "confab"] if x.unknown_hop], "confab", w)
    stats["router"] = {f: dict(sorted(Counter(x.source for x in out[pre + f]).items()))
                       for f in ("router_train", "router_test")}
    stats["answer_prior_test2"] = round(max(Counter(x.answer for x in out[pre + "joint_test2"]).values(), default=0)
                                        / max(len(out[pre + "joint_test2"]), 1), 4)
    return out, stats


def hop_rows(out, split: str, chains: list[Row], source: str, w: World) -> None:
    """One router row per hop of each chain row up to its first unknown hop: hop 1 = the question, hop h > 1 = the
    question after h - 1 substitutions; target = that hop subject's owner (or "none")."""
    for c in chains:
        last = c.unknown_hop or c.hops
        subjects = [c.subject, *(c.bridges or [])]
        for h in range(1, last + 1):
            q = c.question if h == 1 else c.literals[h - 2]
            k = c.owners[h - 1]
            _add(out, split, "router", question=q, answer=route_label(k), subject=subjects[h - 1],
                 relations=c.relations[h - 1:], hops=c.hops - h + 1, phrasing_id=c.phrasing_id, route=k,
                 source=source)


# ---------------------------------------------------------------- domain update (plan step 14)


def _fact_keys(w: World, k: int) -> list[tuple[str, str]]:
    """Domain k's facts in table order (the order gen_domain and make_world use)."""
    return [(e.name, rel) for e in w.domains[k] for rel in RELS_OF[e.kind]]


def upgrade_facts(cfg: Tier4Config, w: World) -> tuple[World, set[tuple[str, str]]]:
    """The v2 world: `frac` of domain `upgrade.domain`'s facts get a new object of the same kind, drawn as make_world
    draws objects (`orphan_frac` from the orphan pool, else uniform over the n_max domains), never the subject or the
    v1 object. Stream "{seed}:d{k}:{stream}:facts" only; nothing else of the world changes."""
    u = upgrade_spec(cfg)
    k = u.domain
    rng = random.Random(f"{cfg.seed}:d{k}:{u.stream}:facts")
    keys = _fact_keys(w, k)
    changed = set(rng.sample(keys, round(u.frac * len(keys))))
    by = [{kd: [e.name for e in es if e.kind == kd] for kd in KINDS} for es in w.domains]
    orph = {kd: [e.name for e in w.orphans if e.kind == kd] for kd in KINDS}
    facts = dict(w.facts)
    for s, rel in keys:  # table order: the draw sequence does not depend on set iteration
        if (s, rel) not in changed:
            continue
        okind, old = RELATIONS[rel][1], w.facts[(s, rel)]
        o = old
        while o == old or o == s:
            if rng.random() < cfg.orphan_frac:
                o = rng.choice(orph[okind])
            else:
                o = rng.choice(by[rng.randrange(cfg.n_max)][okind])
        facts[(s, rel)] = o
    return replace(w, facts=facts), changed


def gen_upgrade(cfg: Tier4Config, w: World, w2: World, changed: set[tuple[str, str]]) -> tuple[dict, dict]:
    """The update's files over the v2 world `w2` (module docstring, "Domain update"): d{k}{stream}_* as gen_domain
    writes d{k}_*, the changed / unchanged held-out-phrasing tests, the N-world's changed / unchanged 2-hop chain
    tests (held-out subjects first) and the router refit rows."""
    u = upgrade_spec(cfg)
    k, n, tag, ntag = u.domain, u.n, u.tag, u.ntag
    out = gen_domain(cfg, w2, k, tag)
    stats: dict = {"domain": k, "frac": u.frac, "stream": u.stream, "n": n, "chains": u.chains,
                   "facts": len(_fact_keys(w, k)), "changed": len(changed)}

    rng = random.Random(f"{cfg.seed}:d{k}:{u.stream}:tests")
    keys = _fact_keys(w, k)
    chg = [x for x in keys if x in changed]
    unch = rng.sample([x for x in keys if x not in changed], len(chg))
    for name, picked in ((f"{tag}_changed_test", chg), (f"{tag}_unchanged_test", unch)):
        out[name] = []
        for s, rel in picked:
            q, sp = _fill(RELATIONS[rel][3][N_TRAIN_PHRASINGS], s)
            _add(out, name, "fact", question=q, answer=w2.facts[(s, rel)], subject=s, relations=[rel], hops=1,
                 phrasing_id=N_TRAIN_PHRASINGS, span=sp, domain=k, owners=[k])

    # 2-hop chains from domain k's subjects in the N-world of w2, hop-1 fact changed / unchanged
    def is_changed(c: Chain) -> bool:
        return (c.subject, c.relations[0]) in changed

    # Subjects held-out first, then val, then train (the manifest counts each); a chain drawn into a test file is
    # never a router refit row.
    two = [c for c in enumerate_chains(w2, n, [e.name for e in w.domains[k]], 2)
           if c.unknown_hop is None and c.crosses()]
    r = random.Random(f"{cfg.seed}:n{n}:{u.stream}:test")
    splits = ("heldout", "val", "train")
    tested: set[Chain] = set()
    for name, want in (("joint_test2_changed", True), ("joint_test2_unchanged", False)):
        cs = [c for c in two if is_changed(c) == want]
        groups = [[c for c in cs if w.split_of[c.subject] == sp] for sp in splits]
        draws = _take(r, groups, u.chains)
        for c, phr in draws:
            _chain_row(out, f"{ntag}_{name}", "chain", c, phr)
        rows = out.setdefault(f"{ntag}_{name}", [])
        tested |= {c for c, _ in draws}
        stats[name] = {"rows": len(rows), "distinct_chains": len({c for c, _ in draws}),
                       "subject_rows": {sp: sum(w.split_of[x.subject] == sp for x in rows) for sp in splits},
                       "supply": {sp: len(g) for sp, g in zip(splits, groups)}}

    # router refit rows: one phrasing per domain-k fact, plus every hop of the changed chains of train subjects
    # that are not in the test file
    rr = random.Random(f"{cfg.seed}:n{n}:{u.stream}:router")
    rt = f"{ntag}_router_train"
    out[rt] = []
    for s, rel in keys:
        phr = rr.randrange(N_TRAIN_PHRASINGS)
        q, _ = _fill(RELATIONS[rel][3][phr], s)
        _add(out, rt, "router", question=q, answer=route_label(k), subject=s, relations=[rel], hops=1,
             phrasing_id=phr, route=k, source="fact")
    tmp: dict[str, list[Row]] = {}
    for c in two:
        if is_changed(c) and w.split_of[c.subject] == "train" and c not in tested:
            _chain_row(tmp, f"{ntag}_joint_train_changed", "chain", c, rr.randrange(N_TRAIN_PHRASINGS))
    chains = tmp.get(f"{ntag}_joint_train_changed", [])
    hop_rows(out, rt, chains, "chain", w2)
    stats["router_train"] = {"chains": len(chains), **dict(sorted(Counter(x.source for x in out[rt]).items()))}
    return out, stats


def upgrade_file_names(cfg: Tier4Config) -> list[str]:
    if cfg.upgrade is None:
        return []
    u = upgrade_spec(cfg)
    dom = domain_files(cfg) + UPGRADE_DOMAIN_FILES[len(DOMAIN_FILES):]
    return [f"{u.tag}_{f}" for f in dom] + [f"{u.ntag}_{f}" for f in UPGRADE_N_FILES]


def generate(cfg: Tier4Config, count: Callable[[str], int]) -> tuple[dict[str, list[Row]], World, dict]:
    """Every file as rows, the world, and the per-N stats (plus "upgrade" when the block is set)."""
    w = make_world(cfg, count)
    files: dict[str, list[Row]] = {}
    for k in range(cfg.n_max):
        files |= gen_domain(cfg, w, k)
    stats = {}
    for n in sorted(set(cfg.n_values)):
        f, s = gen_n(cfg, w, n)
        files |= f
        stats[f"n{n}"] = s
    if cfg.upgrade is not None:
        w2, changed = upgrade_facts(cfg, w)
        f, s = gen_upgrade(cfg, w, w2, changed)
        files |= f
        stats["upgrade"] = s
    return files, w, stats


# ---------------------------------------------------------------- writing


def _dump(rows) -> str:
    return "".join(json.dumps(asdict(r) if isinstance(r, Row) else r) + "\n" for r in rows)


def write(cfg: Tier4Config, config_text: str, out: Path, count: Callable[[str], int], counter: str) -> dict:
    files, w, stats = generate(cfg, count)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample").mkdir(exist_ok=True)
    n_sample = int(cfg.output.get("sample_rows", 20))
    everyone = [e for es in w.domains for e in es] + w.orphans + [e for es in w.unknown_train + w.unknown_test
                                                                 for e in es] + [e for es in w.unknown_eval.values()
                                                                                 for e in es]
    entities = [{"name": e.name, "kind": e.kind, "tokens": e.tokens, "pool": w.pool[e.name],
                 "domain": w.owner.get(e.name), "split": w.split_of.get(e.name)} for e in everyone]
    facts = [{"domain": w.owner[s], "subject": s, "relation": r, "object": o} for (s, r), o in w.facts.items()]
    extra = []
    upgrade = stats.pop("upgrade", None)
    if upgrade is not None:  # the v2 table of the updated domain (entities and facts stay the v1 world's)
        w2, changed = upgrade_facts(cfg, w)
        k = upgrade["domain"]
        extra.append((f"{upgrade_spec(cfg).tag}_facts", [
            {"domain": k, "subject": s, "relation": r, "object": w2.facts[(s, r)], "object_v1": w.facts[(s, r)],
             "changed": (s, r) in changed} for s, r in _fact_keys(w, k)]))
    entries = {}
    for name, rows in [*files.items(), ("entities", entities), ("facts", facts), *extra]:
        text = _dump(rows)
        (out / f"{name}.jsonl").write_text(text)
        (out / "sample" / f"{name}.jsonl").write_text(_dump(rows[:n_sample]))
        entries[name] = {"rows": len(rows), "sha256": _sha(text)}
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "seed": cfg.seed,
        "config_sha256": _sha(config_text),
        "git_head": _git_head(),
        "token_counter": counter,
        "n_max": cfg.n_max,
        "n_values": sorted(set(cfg.n_values)),
        "files": entries,
        "name_tokens": {kd: dict(sorted(Counter(e.tokens for e in everyone if e.kind == kd).items())) for kd in KINDS},
        "entity_split": dict(sorted(Counter(w.split_of.values()).items())),
        "orphan_objects": sum(w.pool.get(o) == "orphan" for o in w.facts.values()),
        "per_n": stats,
    }
    if upgrade is not None:
        manifest["upgrade"] = upgrade
    if w.unknown_extra:  # the extra names are in no table: entities.jsonl stays the frac-0 file (the reader's vocab)
        manifest["unknown_extra"] = {"frac": cfg.extra_unknown_frac, "names_per_domain": len(w.unknown_extra[0]),
                                     "files": [f"d{k}_{EXTRA_UNKNOWN_FILE}" for k in range(cfg.n_max)]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def file_names(cfg: Tier4Config) -> list[str]:
    return [f"d{k}_{f}" for k in range(cfg.n_max) for f in domain_files(cfg)] + \
        [f"n{n}_{f}" for n in sorted(set(cfg.n_values)) for f in N_FILES] + upgrade_file_names(cfg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data/tier4.yaml")
    ap.add_argument("--out", default=None, help="output dir (default: config output.dir)")
    ap.add_argument("--print", action="store_true", help="show resolved config and targets only")
    ap.add_argument("--proxy-lengths", action="store_true",
                    help="character proxy instead of the tokenizer (tests; never the committed data)")
    a = ap.parse_args(argv)
    try:
        text = Path(a.config).read_text() if Path(a.config).is_file() else ""
        cfg = Tier4Config.from_yaml(a.config)
    except ConfigError as e:
        print(f"tier4: {e}", file=sys.stderr)
        return 3
    out = Path(a.out or cfg.output["dir"])
    if a.print:
        print(json.dumps(asdict(cfg), indent=2))
        tables = ["entities", "facts"] + ([f"{upgrade_spec(cfg).tag}_facts"] if cfg.upgrade else [])
        for name in file_names(cfg) + tables:
            print(f"would write {out / (name + '.jsonl')}")
        return 0
    if a.proxy_lengths:
        count, counter = proxy_tokens, "proxy"
    else:
        try:
            count, counter = qwen_counter(cfg.tokenizer), cfg.tokenizer
        except (ImportError, OSError) as e:
            print(f"tier4: tokenizer {cfg.tokenizer} unavailable ({e}); --proxy-lengths for tests", file=sys.stderr)
            return 5
    try:
        m = write(cfg, text, out, count, counter)
    except PoolExhausted as e:
        print(f"tier4: {e}", file=sys.stderr)
        return 4
    except ConfigError as e:
        print(f"tier4: {e}", file=sys.stderr)
        return 3
    for name, e in m["files"].items():
        print(f"{name:20s} {e['rows']:7d} rows  {e['sha256'][:12]}")
    print(f"name tokens {m['name_tokens']}  -> {out}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
