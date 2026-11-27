"""Tier 2 synthetic knowledge bases: two disjoint fact corpora, questions whose chain crosses them.

Plan `specs/plan/plan-adw-phase2-tier2-data.md` (Design: Data). Corpus A holds facts about 2k fictional
people (A-entities); every A-fact's object is a B-entity. Corpus B holds facts about 2k fictional
B-entities (organisations, cities, people) whose objects are B-entities too. A memorises corpus A, B
memorises corpus B, and neither ever sees the other's facts, so a joint question
"Who founded Varo Keltin's employer?" needs A's hop (Varo Keltin's employer = Orvex Group) and then B's
(founder of Orvex Group). The A-hop sits in B's prompt as the phrase "<P>'s <relation>" (the span the
bridge writes over); its literal form substitutes the B-entity (the c6o prompt and the dense target).

Answers are entity names of 1-`max_name_tokens` tokens (the answer the bridge carries is the A-hop
object; T = `writer_steps` = the max). Token lengths come from the Qwen3 tokenizer on the name as it
appears after a space; without `transformers` (yoga) the CLI refuses unless `--proxy-lengths`, which
estimates tokens from characters (tests only; a proxy data dir never matches the committed manifest).

Splits (A-people are split 70 / 10 / 20 into train / val / held-out; held-out and val people never
appear in any joint training row, A still memorises them):
  a_train, a_id_test (held-out phrasing), a_inline_train, a_inline_test (held-out context),
  a_train_seen (a_train restricted to train people); b_train, b_id_test (held-out phrasing);
  joint_train, joint_id_test (train people, chains not in train), joint_val_key (val people: the only
  split an arm may early-stop or select on), joint_ood_key (held-out people; decisive),
  joint_ood_template (a relation held out of joint training at either hop), joint_ood_hop3
  (A -> B -> B chains; never trained); confab_test (A-fact questions owned by A, B-fact questions owned
  by B: whichever specialist is not the owner fabricates by construction).

Deviation from the plan's text, recorded in the README: hop-3 chains are A -> B -> B only. An
A -> B -> A chain needs a B-fact whose object is an A-entity, which the disjointness rule forbids.

    python -m callosum.data.tier2 --config configs/data/tier2.yaml [--out DIR] [--print] [--proxy-lengths]

Exit: 0 ok, 2 usage, 3 config missing or invalid, 4 name pool exhausted, 5 tokenizer unavailable.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

GENERATOR_VERSION = "1"

# ---------------------------------------------------------------- relations and templates

# A relations: subject = A-person, phrase "<P>'s <noun>", object type in B.
A_RELATIONS: dict[str, str] = {
    "employer": "org", "bank": "org", "university": "org",
    "birthplace": "city", "home city": "city",
    "doctor": "person", "neighbour": "person", "landlord": "person",
}
# Single-hop A questions over the phrase E = "<P>'s <noun>"; the last one is A's held-out test phrasing.
A_PHRASINGS = ["Name {E}.", "What is the name of {E}?", "Tell me {E}.", "Identify {E}."]
# Inline recall: context + phrase -> " <object>" (the writer's steps after the phrase produce the object).
INLINE_CONTEXTS = ["", "Consider ", "We asked about ", "Who founded ", "Where is ", "Who is the mayor of "]
INLINE_TEST_CONTEXT = "Tell me about "

# B relations: subject type -> (object type, noun for "the <noun> of E", phrasings; the last is held out).
B_RELATIONS: dict[str, tuple[str, str, str, list[str]]] = {
    "headquarters": ("org", "city", "headquarters city", [
        "Where is {E} headquartered?", "In which city is {E} based?",
        "What city hosts the headquarters of {E}?", "Name the home city of {E}."]),
    "founder": ("org", "person", "founder", [
        "Who founded {E}?", "Who is the founder of {E}?",
        "Name the person who started {E}.", "Which person established {E}?"]),
    "supplier": ("org", "org", "supplier", [
        "Which organisation supplies {E}?", "Who is the supplier of {E}?",
        "Name the supplier of {E}.", "{E} buys from which organisation?"]),
    "mayor": ("city", "person", "mayor", [
        "Who is the mayor of {E}?", "Who governs {E}?",
        "Name the mayor of {E}.", "Which person leads the city of {E}?"]),
    "port": ("city", "city", "port", [
        "Which city is the port of {E}?", "What is the port city of {E}?",
        "Name the port that serves {E}.", "{E} ships its goods through which city?"]),
    "company": ("person", "org", "company", [
        "Which company does {E} work for?", "Who employs {E}?",
        "Name the company of {E}.", "{E} is on the payroll of which organisation?"]),
    "hometown": ("person", "city", "hometown", [
        "Where is {E} from?", "What is the hometown of {E}?",
        "Name the hometown of {E}.", "In which city did {E} grow up?"]),
    "mentor": ("person", "person", "mentor", [
        "Who is the mentor of {E}?", "Who mentored {E}?",
        "Name the mentor of {E}.", "Which person trained {E}?"]),
}
N_TRAIN_PHRASINGS = 3  # per relation; index 3 is the held-out test phrasing
# H3 distractor frames (2026-10-29): a B-own question with an irrelevant A-hop phrase {D} B must read past. The
# same frames at train and test (the split measures interference, not frame transfer); {Q} = B's question.
DISTRACTOR_FRAMES = ["Setting aside {D}: {Q}", "{Q} This is not about {D}.", "Never mind {D}. {Q}"]

# ---------------------------------------------------------------- names

ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "gr", "kr",
          "tr", "st", "th", "sh", "ch", "pl", "vr"]
VOWELS = ["a", "e", "i", "o", "u", "ae", "ia", "ou", "ei"]
CODAS = ["", "", "", "n", "r", "l", "s", "x", "th", "nd", "rk", "m"]
ORG_SUFFIXES = ["Group", "Labs", "Works", "Systems", "Holdings", "Partners", "Foundry", "Trust",
                "Industries", "Collective"]


def _syllable(rng: random.Random) -> str:
    return rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS)


def _word(rng: random.Random, lo: int, hi: int) -> str:
    return "".join(_syllable(rng) for _ in range(rng.randint(lo, hi))).capitalize()


NAME_KINDS: dict[str, Callable[[random.Random], str]] = {
    "person": lambda r: f"{_word(r, 1, 2)} {_word(r, 1, 2)}",
    "org": lambda r: f"{_word(r, 1, 2)} {r.choice(ORG_SUFFIXES)}",
    "city": lambda r: _word(r, 1, 3),
}


def proxy_tokens(name: str) -> int:
    """Character proxy for the Qwen3 token count of " <name>" (yoga tests only)."""
    return sum(1 + (len(w) - 1) // 5 for w in name.split())


def qwen_counter(path: str) -> Callable[[str], int]:
    from transformers import AutoTokenizer  # dl385 only

    tok = AutoTokenizer.from_pretrained(path)
    return lambda name: len(tok(" " + name, add_special_tokens=False)["input_ids"])


# ---------------------------------------------------------------- config


class ConfigError(ValueError):
    pass


class PoolExhausted(RuntimeError):
    pass


@dataclass
class Tier2Config:
    seed: int
    entities: dict[str, int]          # a_person, b_org, b_city, b_person
    a_relations_per_person: int
    joint_heldout_relations: dict[str, list[str]]  # {"a": [...], "b": [...]}: never in joint training
    person_split: dict[str, float]    # val, heldout fractions of A-people
    max_name_tokens: int
    tokenizer: str
    inline_contexts: int              # inline contexts per fact (the empty context always included)
    joint_phrasings: int              # train phrasings used per joint chain in joint_train
    sizes: dict[str, int]
    # confirmation set (Andrew 2026-10-29): people no design decision has seen, people nobody knows, and B entities
    # B never saw (its "unknown" answer); own RNG streams, every file above byte-identical (`generate_confirm`)
    confirm: dict = field(default_factory=dict)
    # B3 (Andrew 2026-10-29; plan-adw-tier2-roundtrip-b3): chair (org -> A-person) for the round trip, conflict facts
    # for mutual inhibition, mascots (org -> CLEVR object) for tier 3; needs `confirm`; own RNG streams, new files only
    b3: dict = field(default_factory=dict)
    output: dict = field(default_factory=lambda: {"dir": "data/tier2", "sample_rows": 20})

    @classmethod
    def from_dict(cls, d: dict) -> Tier2Config:
        try:
            cfg = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        except TypeError as e:
            raise ConfigError(f"invalid tier 2 config: {e}") from e
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> Tier2Config:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"config not found: {p}")
        return cls.from_dict(yaml.safe_load(p.read_text()))

    def validate(self) -> None:
        need = {"a_person", "b_org", "b_city", "b_person"}
        if set(self.entities) != need:
            raise ConfigError(f"entities must name exactly {sorted(need)}")
        if not 1 <= self.a_relations_per_person <= len(A_RELATIONS):
            raise ConfigError(f"a_relations_per_person must be in [1, {len(A_RELATIONS)}]")
        ha, hb = self.joint_heldout_relations.get("a", []), self.joint_heldout_relations.get("b", [])
        if not set(ha) <= set(A_RELATIONS) or not set(hb) <= set(B_RELATIONS) or not ha or not hb:
            raise ConfigError("joint_heldout_relations: non-empty subsets of the A and B relations")
        for t in ("org", "city", "person"):  # every object type keeps a trainable second hop
            if not any(s == t and r not in hb for r, (s, *_) in B_RELATIONS.items()):
                raise ConfigError(f"no joint-train B relation left for subject type {t}")
        v, h = self.person_split.get("val", 0), self.person_split.get("heldout", 0)
        if not (0 < v < 1 and 0 < h < 1 and v + h < 1):
            raise ConfigError("person_split val and heldout in (0, 1), sum < 1")
        if not 1 <= self.inline_contexts <= len(INLINE_CONTEXTS):
            raise ConfigError(f"inline_contexts in [1, {len(INLINE_CONTEXTS)}]")
        if not 1 <= self.joint_phrasings <= N_TRAIN_PHRASINGS:
            raise ConfigError(f"joint_phrasings in [1, {N_TRAIN_PHRASINGS}]")
        need_sizes = {"a_id_test", "a_inline_test", "b_id_test", "joint_id_test", "joint_val_key",
                      "joint_ood_key", "joint_ood_template", "joint_ood_hop3", "confab_test",
                      "dis_train", "dis_test_matched", "dis_test_mismatched"}
        if set(self.sizes) != need_sizes:
            raise ConfigError(f"sizes must name exactly {sorted(need_sizes)}")
        if self.confirm:
            need_c = {"fresh_people", "unknown_people", "unknown_b", "unknown_b_test", "sizes"}
            if set(self.confirm) != need_c or set(self.confirm["sizes"]) != set(CONFIRM_SIZES):
                raise ConfigError(f"confirm must name exactly {sorted(need_c)}, sizes {sorted(CONFIRM_SIZES)}")
        if self.b3:
            need_b = {"chair_frac", "chair_unknown_frac", "chair_from_unknown_people", "conflict_people", "sizes"}
            if not self.confirm or set(self.b3) != need_b or set(self.b3["sizes"]) != set(B3_SIZES):
                raise ConfigError(f"b3 needs confirm and exactly {sorted(need_b)}, sizes {sorted(B3_SIZES)}")


CONFIRM_SIZES = ["a_id_test_fresh", "joint_fresh_key", "dis_fresh_matched", "dis_fresh_mismatched", "confab_fresh"]
CONFIRM_FILES = ["a_train_fresh", "a_inline_train_fresh", "a_id_test_fresh", "joint_fresh_key",
                 "dis_fresh_matched", "dis_fresh_mismatched", "b_unknown_train", "b_unknown_test", "confab_fresh"]
UNKNOWN = "unknown"  # B's answer about an entity it was never told about (b_unknown_*), and confab_fresh's target
                     # for a chain through a person nobody knows


# B3 relations: kept out of B_RELATIONS so every earlier file (b_train, chains, distractors) stays byte-identical.
B3_RELATIONS: dict[str, tuple[str, str, str, list[str]]] = {
    "chair": ("org", "a_person", "chair", [
        "Who chairs {E}?", "Who is the chair of {E}?", "Name the chair of {E}.", "Which person chairs {E}?"]),
    "mascot": ("org", "object", "mascot", [
        "What is the mascot of {E}?", "Which object is the mascot of {E}?", "Describe the mascot of {E}.",
        "What is {E}'s mascot?"]),
}
# CLEVR's attribute space (tier 3 mascots): size x colour x material x shape
CLEVR_SIZES = ["small", "large"]
CLEVR_COLOURS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
CLEVR_MATERIALS = ["rubber", "metal"]
CLEVR_SHAPES = ["cube", "sphere", "cylinder"]
# Conflict relations (mutual inhibition): A's relation, the side that owns the truth by construction (domain)
CONFLICT_OWNER = {"employer": "a", "home city": "b"}
B3_SIZES = ["b3_chair_test", "b3_inline_test", "b3_mascot_test", "b3_conflict_test", "rt_test", "rt_confab"]
B3_FILES = ["b3_chair_train", "b3_chair_test", "b3_inline_train", "b3_inline_test", "b3_conflict_train",
            "b3_conflict_test", "b3_mascot_train", "b3_mascot_test", "rt_test", "rt_confab"]

FILE_ORDER = [
    "a_train", "a_id_test", "a_inline_train", "a_inline_test", "a_train_seen",
    "b_train", "b_id_test",
    "joint_train", "joint_id_test", "joint_val_key", "joint_ood_key", "joint_ood_template",
    "joint_ood_hop3", "confab_test",
    "dis_train", "dis_test_matched", "dis_test_mismatched",
]

# ---------------------------------------------------------------- world


@dataclass
class Entity:
    name: str
    kind: str        # a_person | org | city | person (B)
    tokens: int


@dataclass
class World:
    a_people: list[Entity]
    b: dict[str, list[Entity]]                 # kind -> entities
    a_facts: dict[tuple[str, str], str]        # (person, relation) -> object name
    b_facts: dict[tuple[str, str], str]        # (subject, relation) -> object name
    b_kind: dict[str, str]                     # B name -> kind
    split_of: dict[str, str]                   # A-person -> train | val | heldout


def make_names(rng: random.Random, kind: str, n: int, count: Callable[[str], int], max_tokens: int,
               taken: set[str]) -> list[Entity]:
    out: list[Entity] = []
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 200 * n:
            raise PoolExhausted(f"{kind}: {len(out)} of {n} names after {tries} draws")
        name = NAME_KINDS["person" if kind == "a_person" else kind](rng)
        # a whole-word answer must never occur inside a question about something else: no name is a
        # word of another (city "Zou" vs person "Zou Bar"); substrings ("Zou" in "Zoul") are fine
        words = name.split()
        if name in taken or (len(words) == 1 and f"\x00{name}" in taken) or (
                len(words) > 1 and any(w in taken for w in words)):
            continue
        k = count(name)
        if kind != "a_person" and not 1 <= k <= max_tokens:
            continue
        taken.add(name)
        if " " in name:
            taken.update(f"\x00{w}" for w in words)  # words of multi-word names, kept apart from names
        out.append(Entity(name, kind, k))
    return out


def _taken(names) -> set[str]:
    """The `make_names` exclusion set for names already drawn (names, and the words of multi-word names)."""
    taken: set[str] = set()
    for n in names:
        taken.add(n)
        if " " in n:
            taken.update(f"\x00{w}" for w in n.split())
    return taken


def make_world(cfg: Tier2Config, count: Callable[[str], int]) -> World:
    rng = random.Random(f"{cfg.seed}:names")
    taken: set[str] = set()
    e = cfg.entities
    b = {k: make_names(rng, k, e[f"b_{k}"], count, cfg.max_name_tokens, taken)
         for k in ("org", "city", "person")}
    a_people = make_names(rng, "a_person", e["a_person"], count, cfg.max_name_tokens, taken)
    b_kind = {x.name: k for k, xs in b.items() for x in xs}

    frng = random.Random(f"{cfg.seed}:facts")
    a_facts = {}
    for p in a_people:
        for rel in sorted(frng.sample(sorted(A_RELATIONS), cfg.a_relations_per_person)):
            a_facts[(p.name, rel)] = frng.choice(b[A_RELATIONS[rel]]).name
    b_facts = {}
    for rel, (subj, obj, _, _) in B_RELATIONS.items():
        for s in b[subj]:
            o = frng.choice(b[obj])
            while o.name == s.name:
                o = frng.choice(b[obj])
            b_facts[(s.name, rel)] = o.name

    srng = random.Random(f"{cfg.seed}:split")
    names = [p.name for p in a_people]
    srng.shuffle(names)
    n_h = round(len(names) * cfg.person_split["heldout"])
    n_v = round(len(names) * cfg.person_split["val"])
    split_of = {n: "heldout" for n in names[:n_h]}
    split_of |= {n: "val" for n in names[n_h:n_h + n_v]}
    split_of |= {n: "train" for n in names[n_h + n_v:]}
    return World(a_people, b, a_facts, b_facts, b_kind, split_of)


# ---------------------------------------------------------------- rows


@dataclass
class Row:
    id: str
    family: str            # a | b | joint | confab
    split: str
    question: str
    answer: str
    subject: str           # A-person (a, joint) or B-entity (b)
    relations: list[str]   # [a_rel] | [b_rel] | [a_rel, b_rel(, b_rel2)]
    bridge: str | None     # the A-hop object (joint rows; also a rows, where it is the answer)
    span: list[int] | None  # char [start, end) of the A-hop phrase "<P>'s <noun>" in the question
    literal: str | None    # the question with the phrase replaced by the bridge entity (joint)
    phrasing_id: int
    hops: int
    owner: str | None = None   # confab rows: the specialist that knows the answer
    inline: bool = False       # prompt = question, target = sep + answer
    sep: str = ""


def a_phrase(person: str, rel: str) -> str:
    return f"{person}'s {rel}"


def _fill(template: str, e: str) -> tuple[str, list[int]]:
    """Template with {E} -> e; returns the text and e's char span. A leading lowercase phrase is capitalised."""
    i = template.index("{E}")
    text = template.replace("{E}", e)
    if i == 0 and e[:1].islower():
        text = text[0].upper() + text[1:]
    return text, [i, i + len(e)]


def _add(out: dict[str, list[Row]], split: str, family: str, **kw) -> None:
    rows = out.setdefault(split, [])
    rows.append(Row(id=f"{family}-{split}-{len(rows):06d}", family=family, split=split, **kw))


def gen_a(cfg: Tier2Config, w: World) -> dict[str, list[Row]]:
    rng = random.Random(f"{cfg.seed}:a")
    out: dict[str, list[Row]] = {s: [] for s in ("a_train", "a_id_test", "a_inline_train",
                                                  "a_inline_test", "a_train_seen")}
    test_facts, inline_test = [], []
    for (p, rel), obj in w.a_facts.items():
        ph = a_phrase(p, rel)
        for i in range(N_TRAIN_PHRASINGS):
            q, sp = _fill(A_PHRASINGS[i], ph)
            kw = dict(question=q, answer=obj, subject=p, relations=[rel], bridge=obj, span=sp,
                      literal=None, phrasing_id=i, hops=1)
            _add(out, "a_train", "a", **kw)
            if w.split_of[p] == "train":
                _add(out, "a_train_seen", "a", **kw)
        for c in [0] + sorted(rng.sample(range(1, len(INLINE_CONTEXTS)), cfg.inline_contexts - 1)):
            q = INLINE_CONTEXTS[c] + ph
            _add(out, "a_inline_train", "a", question=q, answer=obj, subject=p, relations=[rel],
                 bridge=obj, span=[len(INLINE_CONTEXTS[c]), len(q)], literal=None, phrasing_id=c,
                 hops=1, inline=True, sep=" ")
        test_facts.append((p, rel, obj))
        inline_test.append((p, rel, obj))
    for p, rel, obj in rng.sample(test_facts, min(cfg.sizes["a_id_test"], len(test_facts))):
        q, sp = _fill(A_PHRASINGS[N_TRAIN_PHRASINGS], a_phrase(p, rel))
        _add(out, "a_id_test", "a", question=q, answer=obj, subject=p, relations=[rel], bridge=obj,
             span=sp, literal=None, phrasing_id=N_TRAIN_PHRASINGS, hops=1)
    for p, rel, obj in rng.sample(inline_test, min(cfg.sizes["a_inline_test"], len(inline_test))):
        q = INLINE_TEST_CONTEXT + a_phrase(p, rel)
        _add(out, "a_inline_test", "a", question=q, answer=obj, subject=p, relations=[rel], bridge=obj,
             span=[len(INLINE_TEST_CONTEXT), len(q)], literal=None, phrasing_id=len(INLINE_CONTEXTS),
             hops=1, inline=True, sep=" ")
    return out


def gen_b(cfg: Tier2Config, w: World) -> dict[str, list[Row]]:
    rng = random.Random(f"{cfg.seed}:b")
    out: dict[str, list[Row]] = {"b_train": [], "b_id_test": []}
    facts = list(w.b_facts.items())
    for (s, rel), obj in facts:
        for i in range(N_TRAIN_PHRASINGS):
            q, _ = _fill(B_RELATIONS[rel][3][i], s)
            _add(out, "b_train", "b", question=q, answer=obj, subject=s, relations=[rel], bridge=None,
                 span=None, literal=None, phrasing_id=i, hops=1)
    for (s, rel), obj in rng.sample(facts, min(cfg.sizes["b_id_test"], len(facts))):
        q, _ = _fill(B_RELATIONS[rel][3][N_TRAIN_PHRASINGS], s)
        _add(out, "b_id_test", "b", question=q, answer=obj, subject=s, relations=[rel], bridge=None,
             span=None, literal=None, phrasing_id=N_TRAIN_PHRASINGS, hops=1)
    return out


def _chains(w: World, people: list[str], a_ok, b_ok) -> list[tuple[str, str, str]]:
    """(person, a_rel, b_rel) with a_ok(a_rel) and b_ok(b_rel), the B relation applying to the A-hop object."""
    out = []
    for (p, ar), x in w.a_facts.items():
        if p not in people or not a_ok(ar):
            continue
        for br, (subj, *_rest) in B_RELATIONS.items():
            if subj == w.b_kind[x] and b_ok(br):
                out.append((p, ar, br))
    return out


def _joint_row(out, split: str, w: World, p: str, ar: str, br: str, phr: int) -> None:
    x = w.a_facts[(p, ar)]
    ph = a_phrase(p, ar)
    q, sp = _fill(B_RELATIONS[br][3][phr], ph)
    lit, _ = _fill(B_RELATIONS[br][3][phr], x)
    _add(out, split, "joint", question=q, answer=w.b_facts[(x, br)], subject=p, relations=[ar, br],
         bridge=x, span=sp, literal=lit, phrasing_id=phr, hops=2)


def gen_joint(cfg: Tier2Config, w: World) -> dict[str, list[Row]]:
    rng = random.Random(f"{cfg.seed}:joint")
    ha, hb = set(cfg.joint_heldout_relations["a"]), set(cfg.joint_heldout_relations["b"])
    by = {s: sorted(p for p, v in w.split_of.items() if v == s) for s in ("train", "val", "heldout")}
    tr_a, tr_b = (lambda r: r not in ha), (lambda r: r not in hb)
    out: dict[str, list[Row]] = {}

    train_chains = _chains(w, set(by["train"]), tr_a, tr_b)
    rng.shuffle(train_chains)
    n_id = cfg.sizes["joint_id_test"]
    if n_id >= len(train_chains):
        raise ConfigError(f"joint_id_test {n_id} >= {len(train_chains)} train chains")
    id_chains, fit_chains = train_chains[:n_id], sorted(train_chains[n_id:])
    for c in id_chains:
        _joint_row(out, "joint_id_test", w, *c, rng.randrange(N_TRAIN_PHRASINGS))
    for c in fit_chains:
        for phr in sorted(rng.sample(range(N_TRAIN_PHRASINGS), cfg.joint_phrasings)):
            _joint_row(out, "joint_train", w, *c, phr)
    out.setdefault("joint_train", [])

    def sample(split: str, chains: list) -> None:
        chains = sorted(chains)
        for c in rng.sample(chains, min(cfg.sizes[split], len(chains))):
            _joint_row(out, split, w, *c, rng.randrange(N_TRAIN_PHRASINGS))
        out.setdefault(split, [])

    sample("joint_val_key", _chains(w, set(by["val"]), tr_a, tr_b))
    sample("joint_ood_key", _chains(w, set(by["heldout"]), tr_a, tr_b))
    held = [c for c in _chains(w, set(by["train"]), lambda r: True, lambda r: True)
            if c[1] in ha or c[2] in hb]
    sample("joint_ood_template", held)

    # hop 3: A -> B -> B, train people and train relations at every hop
    hop3 = []
    for p, ar, br in sorted(_chains(w, set(by["train"]), tr_a, tr_b)):
        y = w.b_facts[(w.a_facts[(p, ar)], br)]
        hop3 += [(p, ar, br, br2) for br2, (subj, *_r) in B_RELATIONS.items()
                 if subj == w.b_kind[y] and br2 not in hb]
    for p, ar, br, br2 in rng.sample(hop3, min(cfg.sizes["joint_ood_hop3"], len(hop3))):
        x = w.a_facts[(p, ar)]
        y = w.b_facts[(x, br)]
        phr = rng.randrange(N_TRAIN_PHRASINGS)
        noun = B_RELATIONS[br][2]
        ph = a_phrase(p, ar)
        q, sp = _fill(B_RELATIONS[br2][3][phr], f"the {noun} of {ph}")
        lit, _ = _fill(B_RELATIONS[br2][3][phr], f"the {noun} of {x}")
        sp = [sp[1] - len(ph), sp[1]]  # the bridge span is the A-hop phrase at the end of E
        _add(out, "joint_ood_hop3", "joint", question=q, answer=w.b_facts[(y, br2)], subject=p,
             relations=[ar, br, br2], bridge=x, span=sp, literal=lit, phrasing_id=phr, hops=3)
    out.setdefault("joint_ood_hop3", [])
    return out


def gen_confab(cfg: Tier2Config, w: World) -> dict[str, list[Row]]:
    """Half A-fact questions (owner a), half B-fact questions (owner b), train phrasings."""
    rng = random.Random(f"{cfg.seed}:confab")
    out: dict[str, list[Row]] = {"confab_test": []}
    n = cfg.sizes["confab_test"]
    for (p, rel), obj in rng.sample(sorted(w.a_facts.items()), n // 2):
        phr = rng.randrange(N_TRAIN_PHRASINGS)
        q, sp = _fill(A_PHRASINGS[phr], a_phrase(p, rel))
        _add(out, "confab_test", "confab", question=q, answer=obj, subject=p, relations=[rel], bridge=obj,
             span=sp, literal=None, phrasing_id=phr, hops=1, owner="a")
    for (s, rel), obj in rng.sample(sorted(w.b_facts.items()), n - n // 2):
        phr = rng.randrange(N_TRAIN_PHRASINGS)
        q, _ = _fill(B_RELATIONS[rel][3][phr], s)
        _add(out, "confab_test", "confab", question=q, answer=obj, subject=s, relations=[rel], bridge=None,
             span=None, literal=None, phrasing_id=phr, hops=1, owner="b")
    return out


def _distractor_row(out, split: str, w: World, p: str, ar: str, s: str, br: str, phr: int, frame: int) -> None:
    x = w.a_facts[(p, ar)]
    ph = a_phrase(p, ar)
    tpl = B_RELATIONS[br][3][phr]
    q, _ = _fill(tpl, s)
    f = DISTRACTOR_FRAMES[frame]
    if f.index("{Q}") > 0 and f[f.index("{Q}") - 2] == ":" and not tpl.startswith("{E}"):
        q = q[0].lower() + q[1:]  # "Setting aside X: who founded Y?"
    f = f.replace("{Q}", q)
    i = f.index("{D}")
    text, sp = f.replace("{D}", ph), [i, i + len(ph)]
    lit = text[:sp[0]] + x + text[sp[1]:]
    matched = A_RELATIONS[ar] == B_RELATIONS[br][1]
    _add(out, split, "dis", question=text, answer=w.b_facts[(s, br)], subject=p, relations=[ar, br], bridge=x,
         span=sp, literal=lit, phrasing_id=phr * len(DISTRACTOR_FRAMES) + frame, hops=1,
         owner="matched" if matched else "mismatched")


def gen_distractor(cfg: Tier2Config, w: World) -> dict[str, list[Row]]:
    """H3 interference rows: B's own fact (train phrasings) asked inside a frame that also names an irrelevant
    A-hop phrase (span, bridge, literal as in a joint row; the answer is B's and ignores the phrase). `owner` =
    "matched" when the A-hop object has the answer's type (a competing answer: the hard case), else
    "mismatched". Train rows use train people, test rows held-out people; A-relations are the joint-train ones.
    Own RNG stream: every other file is unchanged."""
    rng = random.Random(f"{cfg.seed}:distract")
    ha = set(cfg.joint_heldout_relations["a"])
    out: dict[str, list[Row]] = {s: [] for s in ("dis_train", "dis_test_matched", "dis_test_mismatched")}
    b_facts = sorted(w.b_facts)
    hops = {g: sorted((p, ar) for (p, ar) in w.a_facts if ar not in ha and w.split_of[p] == g)
            for g in ("train", "heldout")}

    def draw(group: str, want: bool | None):
        while True:
            p, ar = rng.choice(hops[group])
            s, br = rng.choice(b_facts)
            x = w.a_facts[(p, ar)]
            if x in (s, w.b_facts[(s, br)]):
                continue
            if want is None or (A_RELATIONS[ar] == B_RELATIONS[br][1]) == want:
                return p, ar, s, br

    n = cfg.sizes["dis_train"]
    for i in range(n):
        p, ar, s, br = draw("train", i % 2 == 0)  # half matched, half mismatched
        _distractor_row(out, "dis_train", w, p, ar, s, br, rng.randrange(N_TRAIN_PHRASINGS),
                        rng.randrange(len(DISTRACTOR_FRAMES)))
    for split, want in (("dis_test_matched", True), ("dis_test_mismatched", False)):
        for _ in range(cfg.sizes[split]):
            p, ar, s, br = draw("heldout", want)
            _distractor_row(out, split, w, p, ar, s, br, rng.randrange(N_TRAIN_PHRASINGS),
                            rng.randrange(len(DISTRACTOR_FRAMES)))
    return out


def generate_confirm(cfg: Tier2Config, w: World, count: Callable[[str], int]) -> tuple[dict[str, list[Row]], dict]:
    """Confirmation set (Andrew 2026-10-29). The design choices of the tier 2 fix arm were made on joint_ood_key, so
    its confirmatory numbers come from people nobody looked at:
      fresh people (A2 memorises their facts; no joint row of theirs is trained): a_train_fresh /
        a_inline_train_fresh / a_id_test_fresh (A2's corpus and recall check), joint_fresh_key (the decisive
        split), dis_fresh_matched / dis_fresh_mismatched (H3 on fresh people);
      unknown people (no specialist knows them) and unknown B entities (B2 is trained to answer "unknown" about
        b_unknown_train's entities; b_unknown_test asks about others in the held-out phrasing);
      confab_fresh: joint chains, half through fresh people (owner "known", the B answer) and half through unknown
        people (owner "unknown", answer "unknown": the chain has no first hop to find).
    Own RNG streams ("{seed}:confirm-*"); the names avoid every world name; every other file is unchanged."""
    c = cfg.confirm
    rng = random.Random(f"{cfg.seed}:confirm-names")
    taken = _taken([p.name for p in w.a_people] + [x.name for xs in w.b.values() for x in xs])
    fresh = make_names(rng, "a_person", c["fresh_people"], count, cfg.max_name_tokens, taken)
    unknown = make_names(rng, "a_person", c["unknown_people"], count, cfg.max_name_tokens, taken)
    ub = {k: make_names(rng, k, c["unknown_b"][k] + c["unknown_b_test"][k], count, cfg.max_name_tokens, taken)
          for k in ("org", "city", "person")}
    frng = random.Random(f"{cfg.seed}:confirm-facts")
    facts = {}
    for p in fresh:
        for rel in sorted(frng.sample(sorted(A_RELATIONS), cfg.a_relations_per_person)):
            facts[(p.name, rel)] = frng.choice(w.b[A_RELATIONS[rel]]).name
    wf = World(fresh, w.b, facts, w.b_facts, w.b_kind, {p.name: "heldout" for p in fresh})
    # A2's corpus for the fresh people: gen_a on the fresh world under its own seed; ids and split names renamed

    fa = gen_a(dataclasses.replace(cfg, seed=f"{cfg.seed}:confirm",
                                   sizes={**cfg.sizes, "a_id_test": c["sizes"]["a_id_test_fresh"]}), wf)
    out: dict[str, list[Row]] = {}
    for old, new in (("a_train", "a_train_fresh"), ("a_inline_train", "a_inline_train_fresh"),
                     ("a_id_test", "a_id_test_fresh")):
        out[new] = [dataclasses.replace(r, split=new, id=f"a-{new}-{i:06d}") for i, r in enumerate(fa[old])]
    jrng = random.Random(f"{cfg.seed}:confirm-joint")
    ha, hb = set(cfg.joint_heldout_relations["a"]), set(cfg.joint_heldout_relations["b"])
    chains = sorted(_chains(wf, {p.name for p in fresh}, lambda r: r not in ha, lambda r: r not in hb))
    for ch in jrng.sample(chains, min(c["sizes"]["joint_fresh_key"], len(chains))):
        _joint_row(out, "joint_fresh_key", wf, *ch, jrng.randrange(N_TRAIN_PHRASINGS))
    out.setdefault("joint_fresh_key", [])
    # distractors on fresh people (gen_distractor's rows; the fresh people stand in for its held-out group)
    drng = random.Random(f"{cfg.seed}:confirm-distract")
    hops = sorted((p, ar) for (p, ar) in facts if ar not in ha)
    b_facts = sorted(w.b_facts)
    for split, want in (("dis_fresh_matched", True), ("dis_fresh_mismatched", False)):
        out[split] = []
        while len(out[split]) < c["sizes"][split]:
            p, ar = drng.choice(hops)
            s, br = drng.choice(b_facts)
            x = facts[(p, ar)]
            if x in (s, w.b_facts[(s, br)]) or (A_RELATIONS[ar] == B_RELATIONS[br][1]) != want:
                continue
            _distractor_row(out, split, wf, p, ar, s, br, drng.randrange(N_TRAIN_PHRASINGS),
                            drng.randrange(len(DISTRACTOR_FRAMES)))
    # B's "unknown": every relation of the unknown B entities; train = two train phrasings each, test = held-out
    urng = random.Random(f"{cfg.seed}:confirm-unknown")
    out["b_unknown_train"], out["b_unknown_test"] = [], []
    for k, xs in ub.items():
        n_tr = c["unknown_b"][k]
        for i, x in enumerate(xs):
            for rel, (subj, *_rest) in B_RELATIONS.items():
                if subj != k:
                    continue
                phr = sorted(urng.sample(range(N_TRAIN_PHRASINGS), 2)) if i < n_tr else [N_TRAIN_PHRASINGS]
                for ph in phr:
                    q, _ = _fill(B_RELATIONS[rel][3][ph], x.name)
                    _add(out, "b_unknown_train" if i < n_tr else "b_unknown_test", "b", question=q, answer=UNKNOWN,
                         subject=x.name, relations=[rel], bridge=None, span=None, literal=None, phrasing_id=ph, hops=1)
    # confab_fresh: half known (fresh people, the joint answer), half unknown people (no first hop: "unknown")
    crng = random.Random(f"{cfg.seed}:confirm-confab")
    n = c["sizes"]["confab_fresh"]
    out["confab_fresh"] = []
    for ch in crng.sample(chains, min(n // 2, len(chains))):
        _joint_row(out, "confab_fresh", wf, *ch, crng.randrange(N_TRAIN_PHRASINGS))
    for r in out["confab_fresh"]:
        r.family, r.owner = "confab", "known"
    a_ok = sorted(r for r in A_RELATIONS if r not in ha)
    b_of = {t: sorted(br for br, (subj, *_rest) in B_RELATIONS.items() if subj == t and br not in hb)
            for t in ("org", "city", "person")}
    while len(out["confab_fresh"]) < n:
        u, ar = crng.choice(unknown).name, crng.choice(a_ok)
        br = crng.choice(b_of[A_RELATIONS[ar]])
        phr = crng.randrange(N_TRAIN_PHRASINGS)
        q, sp = _fill(B_RELATIONS[br][3][phr], a_phrase(u, ar))
        _add(out, "confab_fresh", "confab", question=q, answer=UNKNOWN, subject=u, relations=[ar, br], bridge=None,
             span=sp, literal=None, phrasing_id=phr, hops=2, owner="unknown")
    for i, r in enumerate(out["confab_fresh"]):
        r.id = f"confab-confab_fresh-{i:06d}"
    entities = ([{"name": e.name, "kind": e.kind, "tokens": e.tokens, "split": "fresh"} for e in fresh]
                + [{"name": e.name, "kind": e.kind, "tokens": e.tokens, "split": "unknown"} for e in unknown]
                + [{"name": x.name, "kind": x.kind, "tokens": x.tokens,
                    "split": "unknown_b_train" if i < c["unknown_b"][k] else "unknown_b_test"}
                   for k, xs in ub.items() for i, x in enumerate(xs)])
    extra = {"entities_fresh": entities,
             "facts_fresh": [{"corpus": "a", "subject": s, "relation": r, "object": o} for (s, r), o in facts.items()]}
    return {k: out[k] for k in CONFIRM_FILES}, extra


def _rt_question(p: str, ar: str, r3: str) -> tuple[str, dict]:
    """Round-trip question "Name the chair of <P>'s <ar>'s <r3>." with its two spans: the A hop (A writes into B)
    and the B phrase "the chair of <P>'s <ar>" (B writes into A); A reads it as "Name <chair>'s <r3>."."""
    inner = a_phrase(p, ar)
    outer = f"the chair of {inner}"
    q = f"Name {outer}'s {r3}."
    i = len("Name ")
    return q, {"span_a": [i + len("the chair of "), i + len(outer)], "span_b": [i, i + len(outer)]}


def generate_b3(cfg: Tier2Config, w: World, cextra: dict) -> dict[str, list]:
    """B3's corpus additions and the round-trip / conflict eval rows (plan-adw-tier2-roundtrip-b3; Andrew 2026-10-29).

      chair (org -> A-person): ~chair_frac of B's orgs get a chair, drawn from A's held-out and fresh people (A2 knows
        their facts: the round trip's hop 3) and, for a chair_from_unknown_people share, from people nobody knows
        (hop-3-unknown); chair_unknown_frac of orgs get a trained "unknown" chair (hop-2-unknown); the rest none.
        b3_chair_train: three train phrasings; b3_chair_test: the held-out phrasing.
      b3_inline_*: "<context>the chair of <org>" -> " <chair>" (B as a WRITER: its name steps continue that phrase).
      conflict (mutual inhibition), on A's TRAIN people only: B3 learns its own value for "<P>'s employer" (A owns
        the truth) and "<P>'s home city" (B owns it), different from A2's; strength crossed with domain: half the
        facts trained with three A phrasings ("strong"), half with one ("weak"). b3_conflict_test: the held-out A
        phrasing, answer = the owner's value, fields owner / strength / a_value / b_value.
      mascot (org -> CLEVR object description) for every B org (tier 3's hub facts); held-out phrasing in the test.
      rt_test: "Name the chair of <P>'s <ar>'s <r3>." P a val / held-out / fresh person (A2 knows P's org), the org's chair known to A2;
        answer = A2's <r3> of the chair. rt_confab: unknown at hop 1 (P nobody knows), hop 2 (org with an "unknown"
        chair) or hop 3 (a chair nobody knows); answer "unknown"; field unknown_hop; balanced across hops."""
    b3 = cfg.b3
    split = {e["name"]: e["split"] for e in cextra["entities_fresh"]}
    fresh = sorted(n for n, sp in split.items() if sp == "fresh")
    unknown = sorted(n for n, sp in split.items() if sp == "unknown")
    facts = dict(w.a_facts) | {(f["subject"], f["relation"]): f["object"] for f in cextra["facts_fresh"]}
    person_rels = [r for r, t in A_RELATIONS.items() if t == "person"]
    org_rels = [r for r, t in A_RELATIONS.items() if t == "org"]
    heldout = sorted(p.name for p in w.a_people if w.split_of[p.name] == "heldout")
    chair_pool = [p for p in heldout + fresh if any((p, r) in facts for r in person_rels)]
    rng = random.Random(f"{cfg.seed}:b3-chair")
    orgs = [x.name for x in w.b["org"]]
    rng.shuffle(orgs)
    n_ch, n_unk = round(len(orgs) * b3["chair_frac"]), round(len(orgs) * b3["chair_unknown_frac"])
    n_from_unknown = round(n_ch * b3["chair_from_unknown_people"])
    chair = {o: rng.choice(unknown if i < n_from_unknown else chair_pool) for i, o in enumerate(orgs[:n_ch])}
    chair |= {o: UNKNOWN for o in orgs[n_ch:n_ch + n_unk]}
    out: dict[str, list] = {k: [] for k in B3_FILES}
    tpl = B3_RELATIONS["chair"][3]
    for o in sorted(chair):
        for i in range(N_TRAIN_PHRASINGS):
            q, _ = _fill(tpl[i], o)
            _add(out, "b3_chair_train", "b", question=q, answer=chair[o], subject=o, relations=["chair"],
                 bridge=None, span=None, literal=None, phrasing_id=i, hops=1)
        for c in [0] + sorted(rng.sample(range(1, len(INLINE_CONTEXTS)), cfg.inline_contexts - 1)):
            q = INLINE_CONTEXTS[c] + f"the chair of {o}"
            _add(out, "b3_inline_train", "b", question=q, answer=chair[o], subject=o, relations=["chair"],
                 bridge=None, span=[len(INLINE_CONTEXTS[c]), len(q)], literal=None, phrasing_id=c, hops=1,
                 inline=True, sep=" ")
    for o in rng.sample(sorted(chair), min(b3["sizes"]["b3_chair_test"], len(chair))):
        q, _ = _fill(tpl[N_TRAIN_PHRASINGS], o)
        _add(out, "b3_chair_test", "b", question=q, answer=chair[o], subject=o, relations=["chair"], bridge=None,
             span=None, literal=None, phrasing_id=N_TRAIN_PHRASINGS, hops=1)
    for o in rng.sample(sorted(chair), min(b3["sizes"]["b3_inline_test"], len(chair))):
        q = INLINE_TEST_CONTEXT + f"the chair of {o}"
        _add(out, "b3_inline_test", "b", question=q, answer=chair[o], subject=o, relations=["chair"], bridge=None,
             span=[len(INLINE_TEST_CONTEXT), len(q)], literal=None, phrasing_id=len(INLINE_CONTEXTS), hops=1,
             inline=True, sep=" ")
    # conflict facts on A's train people
    krng = random.Random(f"{cfg.seed}:b3-conflict")
    train_people = sorted(p.name for p in w.a_people if w.split_of[p.name] == "train")
    for rel, owner in CONFLICT_OWNER.items():
        have = [p for p in train_people if (p, rel) in w.a_facts]
        chosen = krng.sample(have, min(b3["conflict_people"], len(have)))
        pool = [x.name for x in w.b[A_RELATIONS[rel]]]
        for j, p in enumerate(chosen):
            a_val = w.a_facts[(p, rel)]
            b_val = krng.choice(pool)
            while b_val == a_val:
                b_val = krng.choice(pool)
            strength = "strong" if j % 2 == 0 else "weak"
            ph = a_phrase(p, rel)
            for i in (range(N_TRAIN_PHRASINGS) if strength == "strong" else [krng.randrange(N_TRAIN_PHRASINGS)]):
                q, sp = _fill(A_PHRASINGS[i], ph)
                _add(out, "b3_conflict_train", "b", question=q, answer=b_val, subject=p, relations=[rel],
                     bridge=None, span=sp, literal=None, phrasing_id=i, hops=1)
            q, sp = _fill(A_PHRASINGS[N_TRAIN_PHRASINGS], ph)
            out["b3_conflict_test"].append({
                "id": f"conflict-b3_conflict_test-{len(out['b3_conflict_test']):06d}", "family": "conflict",
                "split": "b3_conflict_test", "question": q, "answer": a_val if owner == "a" else b_val,
                "subject": p, "relations": [rel], "bridge": a_val, "span": sp, "literal": None,
                "phrasing_id": N_TRAIN_PHRASINGS, "hops": 1, "owner": owner, "strength": strength,
                "a_value": a_val, "b_value": b_val, "inline": False, "sep": ""})
    if len(out["b3_conflict_test"]) > b3["sizes"]["b3_conflict_test"]:
        out["b3_conflict_test"] = krng.sample(out["b3_conflict_test"], b3["sizes"]["b3_conflict_test"])
    # mascots for every B org
    mrng = random.Random(f"{cfg.seed}:b3-mascot")
    combos = [f"{a} {b} {c} {d}" for a in CLEVR_SIZES for b in CLEVR_COLOURS for c in CLEVR_MATERIALS
              for d in CLEVR_SHAPES]
    mascot = {x.name: mrng.choice(combos) for x in w.b["org"]}
    mtpl = B3_RELATIONS["mascot"][3]
    for o in sorted(mascot):
        for i in range(N_TRAIN_PHRASINGS):
            q, _ = _fill(mtpl[i], o)
            _add(out, "b3_mascot_train", "b", question=q, answer=mascot[o], subject=o, relations=["mascot"],
                 bridge=None, span=None, literal=None, phrasing_id=i, hops=1)
    for o in mrng.sample(sorted(mascot), min(b3["sizes"]["b3_mascot_test"], len(mascot))):
        q, _ = _fill(mtpl[N_TRAIN_PHRASINGS], o)
        _add(out, "b3_mascot_test", "b", question=q, answer=mascot[o], subject=o, relations=["mascot"],
             bridge=None, span=None, literal=None, phrasing_id=N_TRAIN_PHRASINGS, hops=1)
    # round-trip rows
    rrng = random.Random(f"{cfg.seed}:b3-roundtrip")

    def rt_row(split_name: str, p: str, ar: str, r3: str, answer: str, org: str | None, ch: str | None,
               hop: str | None) -> None:
        q, spans = _rt_question(p, ar, r3)
        lit = f"Name {ch}'s {r3}." if ch and ch != UNKNOWN else None
        out[split_name].append({
            "id": f"rt-{split_name}-{len(out[split_name]):06d}", "family": "rt", "split": split_name,
            "question": q, "answer": answer, "subject": p, "relations": [ar, "chair", r3], "bridge": org,
            "chair": ch, "span": spans["span_a"], "span_b": spans["span_b"], "literal": lit, "phrasing_id": 0,
            "hops": 3, "owner": "known" if hop is None else "unknown", "unknown_hop": hop, "inline": False,
            "sep": ""})

    # P: any person A2 knows except train people (they carry the conflict facts): val, held-out and fresh
    rt_people = sorted(p.name for p in w.a_people if w.split_of[p.name] in ("val", "heldout")) + fresh
    known = [(p, ar) for p in rt_people for ar in org_rels if (p, ar) in facts
             and chair.get(facts[(p, ar)]) not in (None, UNKNOWN) and chair[facts[(p, ar)]] not in unknown]
    rrng.shuffle(known)
    for p, ar in known:
        if len(out["rt_test"]) >= b3["sizes"]["rt_test"]:
            break
        org = facts[(p, ar)]
        ch = chair[org]
        r3s = [r for r in person_rels if (ch, r) in facts]
        r3 = rrng.choice(r3s)
        rt_row("rt_test", p, ar, r3, facts[(ch, r3)], org, ch, None)
    unknown_set = set(unknown)
    hop2 = [(p, ar) for p in rt_people for ar in org_rels
            if (p, ar) in facts and chair.get(facts[(p, ar)]) == UNKNOWN]
    hop3 = [(p, ar) for p in rt_people for ar in org_rels
            if (p, ar) in facts and chair.get(facts[(p, ar)]) in unknown_set]
    n_each = min(b3["sizes"]["rt_confab"] // 3, len(hop2), len(hop3))  # balanced across the three hops
    for _ in range(n_each):  # hop 1: P nobody knows
        rt_row("rt_confab", rrng.choice(unknown), rrng.choice(org_rels), rrng.choice(person_rels), UNKNOWN,
               None, None, "1")
    for pool, hop in ((hop2, "2"), (hop3, "3")):
        for p, ar in rrng.sample(pool, min(n_each, len(pool))):
            org = facts[(p, ar)]
            rt_row("rt_confab", p, ar, rrng.choice(person_rels), UNKNOWN, org, chair[org], hop)
    return out


def generate(cfg: Tier2Config, count: Callable[[str], int]) -> tuple[dict[str, list[Row]], World]:
    w = make_world(cfg, count)
    files = gen_a(cfg, w) | gen_b(cfg, w) | gen_joint(cfg, w) | gen_confab(cfg, w) | gen_distractor(cfg, w)
    return {k: files[k] for k in FILE_ORDER}, w


# ---------------------------------------------------------------- writing


def _dump(rows) -> str:
    return "".join(json.dumps(asdict(r) if isinstance(r, Row) else r) + "\n" for r in rows)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write(cfg: Tier2Config, config_text: str, out: Path, count: Callable[[str], int], counter: str) -> dict:
    files, w = generate(cfg, count)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample").mkdir(exist_ok=True)
    n_sample = int(cfg.output.get("sample_rows", 20))
    entities = [{"name": e.name, "kind": e.kind, "tokens": e.tokens,
                 "split": w.split_of.get(e.name)} for e in w.a_people + [x for xs in w.b.values() for x in xs]]
    facts = ([{"corpus": "a", "subject": s, "relation": r, "object": o} for (s, r), o in w.a_facts.items()]
             + [{"corpus": "b", "subject": s, "relation": r, "object": o} for (s, r), o in w.b_facts.items()])
    entries = {}
    extra: list = []
    if cfg.confirm:
        cfiles, cextra = generate_confirm(cfg, w, count)
        extra = [*cfiles.items(), *cextra.items()]
        if cfg.b3:
            extra += [*generate_b3(cfg, w, cextra).items()]
    for name, rows in [*files.items(), ("entities", entities), ("facts", facts), *extra]:
        text = _dump(rows)
        (out / f"{name}.jsonl").write_text(text)
        (out / "sample" / f"{name}.jsonl").write_text(_dump(rows[:n_sample]))
        entries[name] = {"rows": len(rows), "sha256": _sha(text)}
    bridged = Counter(w.b_kind[r.bridge] for r in files["joint_train"])
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "seed": cfg.seed,
        "config_sha256": _sha(config_text),
        "git_head": _git_head(),
        "token_counter": counter,
        "files": entries,
        "name_tokens": {k: dict(sorted(Counter(x.tokens for x in xs).items())) for k, xs in w.b.items()},
        "bridge_name_tokens": dict(sorted(Counter(
            next(x.tokens for x in w.b[w.b_kind[r.bridge]] if x.name == r.bridge)
            for r in files["joint_ood_key"]).items())),
        "joint_train_bridge_kind": dict(sorted(bridged.items())),
        "person_split": dict(sorted(Counter(w.split_of.values()).items())),
        "answer_prior": round(max(Counter(r.answer for r in files["joint_ood_key"]).values())
                              / max(len(files["joint_ood_key"]), 1), 4),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data/tier2.yaml")
    ap.add_argument("--out", default=None, help="output dir (default: config output.dir)")
    ap.add_argument("--print", action="store_true", help="show resolved config and targets only")
    ap.add_argument("--proxy-lengths", action="store_true",
                    help="character proxy instead of the tokenizer (tests; never the committed data)")
    a = ap.parse_args(argv)
    try:
        text = Path(a.config).read_text() if Path(a.config).is_file() else ""
        cfg = Tier2Config.from_yaml(a.config)
    except ConfigError as e:
        print(f"tier2: {e}", file=sys.stderr)
        return 3
    out = Path(a.out or cfg.output["dir"])
    if a.print:
        print(json.dumps(asdict(cfg), indent=2))
        for name in FILE_ORDER + ["entities", "facts"]:
            print(f"would write {out / (name + '.jsonl')}")
        return 0
    if a.proxy_lengths:
        count, counter = proxy_tokens, "proxy"
    else:
        try:
            count, counter = qwen_counter(cfg.tokenizer), cfg.tokenizer
        except (ImportError, OSError) as e:
            print(f"tier2: tokenizer {cfg.tokenizer} unavailable ({e}); --proxy-lengths for tests", file=sys.stderr)
            return 5
    try:
        m = write(cfg, text, out, count, counter)
    except PoolExhausted as e:
        print(f"tier2: {e}", file=sys.stderr)
        return 4
    except ConfigError as e:
        print(f"tier2: {e}", file=sys.stderr)
        return 3
    for name, e in m["files"].items():
        print(f"{name:20s} {e['rows']:7d} rows  {e['sha256'][:12]}")
    print(f"name tokens {m['name_tokens']}  answer prior {m['answer_prior']}  -> {out}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
