"""Tier 1 synthetic key arithmetic: specialist A (key recall), B (literal arithmetic), joint A+B.

CALM's key-value arithmetic (arXiv 2401.02412 §4.1) scaled to Qwen3-0.6B specialists. Deviations
(plan-03): 10k keys with non-unique values in [0, 999]; joint rows are key expression -> number
(KV-MATH), never value-substituted; 20 % of keys are held out of every joint training row and are
the only keys in the `ood_key` / `ood_both` splits. A memorises all keys. (4, added 2026-10-24)
with `reject_degenerate`, a node whose value is 0 or 1 or equals one of its operands is rejected
(`a % b` with a < b, `a // b` with a < b, `x * 0`, `x - x`, ...): without it 21 % of OOD-template
answers were "0" and a majority baseline scored 0.21 on those splits; with operands in [0, 99]
(deviation 6) `a // b` = 1 was 9-11 % of OOD-template answers, so 1 is rejected too. With
`mul_max_ops` (deviation 7) an expression containing `*` may have at most that many operators:
specialist B scored 0.83 on single `*` but 0.16 / 0.08 on 2- / 3-op expressions containing one.

Arithmetic follows Python semantics. `//` and `%` need a left operand >= 0 and a right operand > 0
(no floor-division sign ambiguity), and any node whose |value| exceeds `max_abs_intermediate` is
rejected; rejected draws are resampled.

    python -m callosum.data.tier1 --config configs/data/tier1.yaml [--out DIR] [--print]

Exit: 0 ok, 2 usage, 3 config missing or invalid, 4 rejection rate above 95 % (config error).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

GENERATOR_VERSION = "7"  # 2026-10-25: single-digit values (plan-03 deviation 9)
MAX_REJECT_RATE = 0.95
MIN_ATTEMPTS_FOR_ABORT = 2000

A_PHRASINGS = [
    "What is the value of {k}?",
    "{k} =",
    "Recall the number stored under {k}.",
    "Key {k} maps to which integer?",
    "Tell me {k}.",  # held out: A's test phrasing
]
B_PHRASINGS = ["Compute: {e}", "What is {e}?", "Evaluate {e} and give the integer."]
JOINT_PHRASINGS = B_PHRASINGS
# Inline recall (deviation 8, 2026-10-25): prompt = context + key, target = the value with no
# separator, so A retrieves the value AT the key's last token, where a bridge tapping A's prompt
# states can read it. A probe showed the QA-trained A retrieves only at the answer position, layers
# 22-28 (experiments/tier1/README.md). `{o}` is another key; the test context is held out.
INLINE_CONTEXTS = ["", "{o} + ", "{o} - ", "{o} * ", "({o} + ", "Compute: ", "What is "]
INLINE_TEST_CONTEXT = "Evaluate "


class ConfigError(ValueError):
    pass


class Reject(Exception):
    pass


class RejectionAbort(RuntimeError):
    pass


# ---------------------------------------------------------------- config


@dataclass
class KeySpec:
    n: int
    format: str
    value_min: int
    value_max: int
    heldout_fraction: float


@dataclass
class ArithSpec:
    ops_train: list[str]
    ops_b_extra: list[str]
    n_ops_train: list[int]
    n_ops_ood: list[int]
    literal_min: int
    literal_max: int
    max_abs_intermediate: int
    joint_literal_leaf_prob: float
    reject_degenerate: bool = False
    mul_max_ops: int | None = None


@dataclass
class Tier1Config:
    seed: int
    keys: KeySpec
    arithmetic: ArithSpec
    phrasings: dict[str, int]
    sizes: dict[str, dict[str, int]]
    output: dict = field(default_factory=lambda: {"dir": "data/tier1", "sample_rows": 20})

    @classmethod
    def from_dict(cls, d: dict) -> Tier1Config:
        try:
            cfg = cls(
                seed=int(d["seed"]),
                keys=KeySpec(**d["keys"]),
                arithmetic=ArithSpec(**d["arithmetic"]),
                phrasings=dict(d["phrasings"]),
                sizes={k: dict(v) for k, v in d["sizes"].items()},
                output=dict(d.get("output", {"dir": "data/tier1", "sample_rows": 20})),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ConfigError(f"invalid tier 1 config: {e!r}") from e
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> Tier1Config:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"config not found: {p}")
        return cls.from_dict(yaml.safe_load(p.read_text()))

    def validate(self) -> None:
        ar, ks, ph = self.arithmetic, self.keys, self.phrasings
        known = {"+", "-", "*", "//", "%"}
        if not set(ar.ops_train) | set(ar.ops_b_extra) <= known:
            raise ConfigError(f"unknown operator in {ar.ops_train + ar.ops_b_extra}")
        if set(ar.ops_train) & set(ar.ops_b_extra):
            raise ConfigError("ops_train and ops_b_extra overlap")
        if set(ar.n_ops_train) & set(ar.n_ops_ood) or min(ar.n_ops_train + ar.n_ops_ood) < 1:
            raise ConfigError("n_ops_train and n_ops_ood must be disjoint and >= 1")
        if not 0 < ks.heldout_fraction < 1:
            raise ConfigError("heldout_fraction must be in (0, 1)")
        if ph["a_train"] + ph["a_test"] > len(A_PHRASINGS) or ph["a_test"] != 1:
            raise ConfigError("a_train + a_test exceeds the A phrasing list (a_test must be 1)")
        if ph["b"] > len(B_PHRASINGS) or ph["joint"] > len(JOINT_PHRASINGS):
            raise ConfigError("more phrasings requested than defined")
        a = self.sizes["a"]
        n_inl = ph.get("a_inline", 0)
        if not 1 <= n_inl <= len(INLINE_CONTEXTS):
            raise ConfigError(f"a_inline must be in [1, {len(INLINE_CONTEXTS)}]")
        n_seen = ks.n - round(ks.n * ks.heldout_fraction)
        if (a["train"] != ks.n * ph["a_train"] or a["id_test"] != ks.n
                or a.get("inline_train") != ks.n * n_inl or a.get("inline_test") != ks.n
                or a.get("train_seen") != n_seen * ph["a_train"]):
            raise ConfigError(
                f"sizes.a must be train={ks.n * ph['a_train']} id_test={ks.n} "
                f"inline_train={ks.n * n_inl} inline_test={ks.n} train_seen={n_seen * ph['a_train']} "
                "(every key x every phrasing; train_seen = joint-train keys only)"
            )
        for fam, splits in (("b", B_SPLITS), ("joint", JOINT_SPLITS)):
            if set(self.sizes[fam]) != set(splits):
                raise ConfigError(f"sizes.{fam} must name exactly {splits}")


A_SPLITS = ("train", "id_test", "inline_train", "inline_test", "train_seen")
B_SPLITS = ("id_test", "ood_template", "train")  # generation order: tests first
JOINT_SPLITS = ("id_test", "ood_template", "ood_key", "ood_both", "train")
FILE_ORDER = [
    "a_train", "a_id_test", "a_inline_train", "a_inline_test", "a_train_seen",
    "b_train", "b_id_test", "b_ood_template", "joint_train",
    "joint_id_test", "joint_ood_template", "joint_ood_key", "joint_ood_both",
]


# ---------------------------------------------------------------- expressions


@dataclass(frozen=True)
class Leaf:
    value: str | int  # key name or integer literal


@dataclass(frozen=True)
class Bin:
    op: str
    left: Leaf | Bin
    right: Leaf | Bin


Node = Leaf | Bin


def render(node: Node, root: bool = True, leaf=None) -> str:
    """Fully parenthesise every binary node except the root."""
    if isinstance(node, Leaf):
        return str(node.value) if leaf is None else leaf
    sep = " " if leaf is None else ""
    s = f"{render(node.left, False, leaf)}{sep}{node.op}{sep}{render(node.right, False, leaf)}"
    return s if root else f"({s})"


def shape(node: Node) -> str:
    return render(node, leaf="_")


def evaluate(node: Node, kv: dict[str, int], max_abs: int, steps: list[int] | None = None,
             reject_degenerate: bool = False) -> int:
    if isinstance(node, Leaf):
        return kv[node.value] if isinstance(node.value, str) else node.value
    a = evaluate(node.left, kv, max_abs, steps, reject_degenerate)
    b = evaluate(node.right, kv, max_abs, steps, reject_degenerate)
    if node.op == "+":
        v = a + b
    elif node.op == "-":
        v = a - b
    elif node.op == "*":
        v = a * b
    else:
        if a < 0 or b <= 0:
            raise Reject(f"{node.op} needs left >= 0 and right > 0, got {a} {node.op} {b}")
        v = a // b if node.op == "//" else a % b
    if abs(v) > max_abs:
        raise Reject(f"|{v}| > {max_abs}")
    if reject_degenerate and (v in (0, 1) or v == a or v == b):
        raise Reject(f"degenerate {a} {node.op} {b} = {v}")
    if steps is not None:
        steps.append(v)
    return v


def ops_of(node: Node) -> list[str]:
    if isinstance(node, Leaf):
        return []
    return ops_of(node.left) + [node.op] + ops_of(node.right)


def leaves(node: Node) -> list[str | int]:
    if isinstance(node, Leaf):
        return [node.value]
    return leaves(node.left) + leaves(node.right)


def random_tree(rng: random.Random, n_ops: int, ops: list[str], leaf_fn) -> Node:
    if n_ops == 0:
        return Leaf(leaf_fn())
    n_left = rng.randint(0, n_ops - 1)
    op = rng.choice(ops)
    return Bin(op, random_tree(rng, n_left, ops, leaf_fn),
               random_tree(rng, n_ops - 1 - n_left, ops, leaf_fn))


# ---------------------------------------------------------------- generation


@dataclass
class Row:
    id: str
    family: str
    split: str
    question: str
    answer: str
    expr: str
    n_ops: int
    ops: list[str]
    keys: list[str]
    template: str
    phrasing_id: int
    steps: list[int]
    inline: bool = False  # prompt is the question itself, target the bare answer (A inline recall)


@dataclass
class Keys:
    values: dict[str, int]
    train: list[str]
    heldout: list[str]


def make_keys(cfg: Tier1Config) -> Keys:
    rng = random.Random(f"{cfg.seed}:keys")
    ks = cfg.keys
    names = [ks.format.format(i) for i in range(ks.n)]
    values = {k: rng.randint(ks.value_min, ks.value_max) for k in names}
    n_held = round(ks.n * ks.heldout_fraction)
    held = set(rng.sample(names, n_held))
    return Keys(values, [k for k in names if k not in held], [k for k in names if k in held])


def gen_a(cfg: Tier1Config, keys: Keys) -> dict[str, list[Row]]:
    n_train, n_inline = cfg.phrasings["a_train"], cfg.phrasings["a_inline"]
    rng = random.Random(f"{cfg.seed}:a_inline")  # its own stream: B and joint files stay byte-identical
    names = list(keys.values)
    out: dict[str, list[Row]] = {s: [] for s in A_SPLITS}

    def add(split: str, question: str, k: str, v: int, p: int, inline: bool = False) -> None:
        out[split].append(Row(
            id=f"a-{split}-{len(out[split]):06d}", family="a", split=split, question=question,
            answer=str(v), expr=k, n_ops=0, ops=[], keys=[k], template="_", phrasing_id=p,
            steps=[], inline=inline,
        ))

    seen = set(keys.train)
    for k, v in keys.values.items():
        for p in range(n_train + 1):
            add("train" if p < n_train else "id_test", A_PHRASINGS[p].format(k=k), k, v, p)
            if p < n_train and k in seen:  # a_train restricted to the joint-train keys: bridge
                add("train_seen", A_PHRASINGS[p].format(k=k), k, v, p)  # transport practice that
        for c in [0] + sorted(rng.sample(range(1, len(INLINE_CONTEXTS)), n_inline - 1)):  # never shows a held-out key
            add("inline_train", INLINE_CONTEXTS[c].format(o=rng.choice(names)) + k, k, v, c, True)
        add("inline_test", INLINE_TEST_CONTEXT + k, k, v, len(INLINE_CONTEXTS), True)
    return out


class _Sampler:
    """Rejection-samples unique expressions for one family; tracks the rejection rate."""

    def __init__(self, cfg: Tier1Config, family: str, kv: dict[str, int]):
        self.cfg, self.family, self.kv = cfg, family, kv
        self.rng = random.Random(f"{cfg.seed}:{family}")
        self.seen: set[str] = set()
        self.attempts = 0
        self.rejected = 0

    def draw(self, split: str, n: int, n_ops_choices, ops, leaf_fn, accept=lambda t: True):
        ar = self.cfg.arithmetic
        rows: list[Row] = []
        n_phr = self.cfg.phrasings["joint" if self.family == "joint" else "b"]
        phr = JOINT_PHRASINGS if self.family == "joint" else B_PHRASINGS
        while len(rows) < n:
            self.attempts += 1
            if (self.attempts >= MIN_ATTEMPTS_FOR_ABORT
                    and self.rejected / self.attempts > MAX_REJECT_RATE):
                raise RejectionAbort(
                    f"{self.family}/{split}: rejection rate {self.rejected / self.attempts:.3f} "
                    f"after {self.attempts} draws"
                )
            tree = random_tree(self.rng, self.rng.choice(n_ops_choices), ops, leaf_fn)
            expr = render(tree)
            steps: list[int] = []
            try:
                if expr in self.seen or not accept(tree):
                    raise Reject("duplicate or outside split")
                if ar.mul_max_ops is not None and "*" in (o := ops_of(tree)) and len(o) > ar.mul_max_ops:
                    raise Reject("* in a deeper expression than mul_max_ops")
                value = evaluate(tree, self.kv, ar.max_abs_intermediate, steps, ar.reject_degenerate)
            except Reject:
                self.rejected += 1
                continue
            self.seen.add(expr)
            p = self.rng.randrange(n_phr)
            lv = leaves(tree)
            rows.append(Row(
                id=f"{self.family}-{split}-{len(rows):06d}", family=self.family, split=split,
                question=phr[p].format(e=expr), answer=str(value), expr=expr,
                n_ops=len(ops_of(tree)), ops=sorted(set(ops_of(tree))),
                keys=[x for x in lv if isinstance(x, str)], template=shape(tree),
                phrasing_id=p, steps=steps,
            ))
        return rows

    @property
    def rejection_rate(self) -> float:
        return self.rejected / self.attempts if self.attempts else 0.0


def is_ood_template(tree: Node, cfg: Tier1Config) -> bool:
    ops = ops_of(tree)
    return len(ops) in cfg.arithmetic.n_ops_ood or bool(set(ops) & set(cfg.arithmetic.ops_b_extra))


def gen_b(cfg: Tier1Config) -> tuple[dict[str, list[Row]], float]:
    ar = cfg.arithmetic
    s = _Sampler(cfg, "b", {})

    def lit():
        return s.rng.randint(ar.literal_min, ar.literal_max)

    all_ops = ar.ops_train + ar.ops_b_extra
    out = {}
    for split in B_SPLITS:
        n_ops = ar.n_ops_ood if split == "ood_template" else ar.n_ops_train
        out[split] = s.draw(split, cfg.sizes["b"][split], n_ops, all_ops, lit)
    return out, s.rejection_rate


def gen_joint(cfg: Tier1Config, keys: Keys) -> tuple[dict[str, list[Row]], float]:
    ar = cfg.arithmetic
    s = _Sampler(cfg, "joint", keys.values)

    def leaf_from(pool):
        def f():
            if ar.joint_literal_leaf_prob and s.rng.random() < ar.joint_literal_leaf_prob:
                return s.rng.randint(ar.literal_min, ar.literal_max)
            return s.rng.choice(pool)
        return f

    all_ops = ar.ops_train + ar.ops_b_extra
    every_n = ar.n_ops_train + ar.n_ops_ood
    ood = lambda t: is_ood_template(t, cfg)  # noqa: E731
    plan = {
        "id_test": (keys.train, ar.n_ops_train, ar.ops_train, lambda t: True),
        "ood_template": (keys.train, every_n, all_ops, ood),
        "ood_key": (keys.heldout, ar.n_ops_train, ar.ops_train, lambda t: True),
        "ood_both": (keys.heldout, every_n, all_ops, ood),
        "train": (keys.train, ar.n_ops_train, ar.ops_train, lambda t: True),
    }
    out = {}
    for split in JOINT_SPLITS:
        pool, n_ops, ops, accept = plan[split]
        out[split] = s.draw(split, cfg.sizes["joint"][split], n_ops, ops, leaf_from(pool), accept)
    return out, s.rejection_rate


# ---------------------------------------------------------------- writing


def _row_dict(r: Row) -> dict:
    d = asdict(r)
    if not d["inline"]:
        d.pop("inline")  # B and joint files stay byte-identical to generator v4
    return d


def _dump(rows) -> str:
    return "".join(json.dumps(_row_dict(r) if isinstance(r, Row) else r) + "\n" for r in rows)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _magnitude_hist(rows: list[Row]) -> dict[str, int]:
    def bucket(a: int) -> str:
        a = abs(a)
        return "0-9" if a < 10 else "10-99" if a < 100 else "100-999" if a < 1000 else (
            "1e3-1e4" if a < 10_000 else "1e4-1e5" if a < 100_000 else ">=1e5")
    c = Counter(bucket(int(r.answer)) for r in rows)
    return dict(sorted(c.items()))


def generate(cfg: Tier1Config) -> tuple[dict[str, list[Row]], Keys, dict[str, float]]:
    keys = make_keys(cfg)
    a = gen_a(cfg, keys)
    b, b_rej = gen_b(cfg)
    joint, j_rej = gen_joint(cfg, keys)
    files = {f"a_{k}": v for k, v in a.items()}
    files |= {f"b_{k}": v for k, v in b.items()}
    files |= {f"joint_{k}": v for k, v in joint.items()}
    return {k: files[k] for k in FILE_ORDER}, keys, {"b": b_rej, "joint": j_rej}


def write(cfg: Tier1Config, config_text: str, out: Path) -> dict:
    files, keys, rej = generate(cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample").mkdir(exist_ok=True)
    n_sample = int(cfg.output.get("sample_rows", 20))
    entries = {}
    held = set(keys.heldout)
    key_rows = [{"key": k, "value": v, "heldout": k in held} for k, v in keys.values.items()]
    for name, rows in [*files.items(), ("keys", key_rows)]:
        text = _dump(rows)
        (out / f"{name}.jsonl").write_text(text)
        (out / "sample" / f"{name}.jsonl").write_text(_dump(rows[:n_sample]))
        entries[name] = {"rows": len(rows), "sha256": _sha(text)}
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "seed": cfg.seed,
        "config_sha256": _sha(config_text),
        "git_head": _git_head(),
        "files": entries,
        "rejection_rate": {k: round(v, 4) for k, v in rej.items()},
        "answer_magnitude": {
            fam: _magnitude_hist([r for n, rs in files.items() if n.startswith(fam + "_")
                                  for r in rs])
            for fam in ("a", "b", "joint")
        },
        "heldout_keys": len(keys.heldout),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data/tier1.yaml")
    ap.add_argument("--out", default=None, help="output dir (default: config output.dir)")
    ap.add_argument("--print", action="store_true", help="show resolved config and targets only")
    a = ap.parse_args(argv)
    try:
        text = Path(a.config).read_text() if Path(a.config).is_file() else None
        cfg = Tier1Config.from_yaml(a.config)
    except ConfigError as e:
        print(f"tier1: {e}", file=sys.stderr)
        return 3
    out = Path(a.out or cfg.output["dir"])
    if a.print:
        print(json.dumps(asdict(cfg), indent=2))
        for name in FILE_ORDER + ["keys"]:
            print(f"would write {out / (name + '.jsonl')}")
        print(f"would write {out / 'manifest.json'} and {out / 'sample'}/")
        return 0
    try:
        m = write(cfg, text, out)
    except RejectionAbort as e:
        print(f"tier1: {e}", file=sys.stderr)
        return 4
    for name, e in m["files"].items():
        print(f"{name:20s} {e['rows']:7d} rows  {e['sha256'][:12]}")
    print(f"rejection rate {m['rejection_rate']}  -> {out}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
