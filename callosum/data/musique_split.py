"""MuSiQue-Ans 2-hop, context-partitioned (plan-adw-7b-scale-check, Design: Data; steps 3 and 4). CPU only.

    python3 -m callosum.data.musique_split --config configs/data/scale7b.yaml [--source DIR] [--out DIR] [--print]

A MuSiQue 2-hop item ships its decomposition: hop 1 (a sub-question, its answer = the bridge entity, the index of
its supporting paragraph) and hop 2 (a sub-question with `#1` where the bridge goes, the final answer, its
supporting paragraph), plus about 18 distractor paragraphs. A row built here gives each role its own passages:

  writer   P paragraphs that never include the hop-2 supporting paragraph. known row: the hop-1 supporting
           paragraph is among them; withheld row: it is replaced by one more distractor (the known set's
           distractors plus the next one of the same seeded order).
  reader   P paragraphs that always include the hop-2 supporting paragraph and never the hop-1 one.

Usable items: answerable, exactly two hops, hop 1 without a `#` reference, hop 2 with exactly one `#1` that is at
the start or after a space and is followed by a space or the end (the handoff is spliced there with the name's first
token owning the space), a non-empty bridge and answer. A repeated question text is kept once.

Splits (`sizes`) are disjoint by bridge entity (`bridge_key`: the SQuAD-normalised hop-1 answer), which is also the
bootstrap cluster key. MuSiQue reuses bridges heavily (1,431 entities over the 15,535 usable rows; the commonest
has 219), so at most `cap_per_bridge` rows are kept per entity. Membership depends on `split_seed` only: the same
rows at every data seed and every P. The data seed fixes which half of a split is withheld, the distractor draw
and the passage order.

Output per (split, seed, P): `<out>/<split>-s<seed>-p<P>.jsonl` (full rows, with paragraph text; never in git) and
`<out>/ids/<split>-s<seed>-p<P>.jsonl` (ids and paragraph indices only). In the repo: the manifest (counts, the
known / withheld halves, passage token counts, a sha256 per file and per ids file) and `split_ids.json` (the item
ids of each split). Exit: 0 ok, 2 usage, 3 source missing, 4 supply short.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from callosum.eval.scoring import squad_normalize

SPLITS = ("pilot", "cal", "test")
LICENCE = ("MuSiQue (Trivedi et al., TACL 2022) data: CC BY 4.0 (github.com/StonyBrookNLP/musique README and LICENSE, "
           "read 2026-11-28; the HF mirror's licence field is empty). Paragraphs are Wikipedia text (CC BY-SA).")


@dataclass
class SplitConfig:
    files: list[str] = field(default_factory=lambda: ["musique_ans_v1.0_train.jsonl", "musique_ans_v1.0_dev.jsonl"])
    hops: int = 2
    split_seed: int = 20261128
    cap_per_bridge: int = 5
    sizes: dict[str, int] = field(default_factory=lambda: {"pilot": 200, "cal": 1000, "test": 3000})
    seeds: dict[str, list[int]] = field(default_factory=lambda: {"pilot": [0], "cal": [0], "test": [0, 1, 2]})
    withheld_frac: float = 0.5
    passages: list[int] = field(default_factory=lambda: [10, 20])

    @classmethod
    def from_dict(cls, d: dict) -> SplitConfig:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def bridge_key(item: dict) -> str:
    return squad_normalize(item["question_decomposition"][0]["answer"])


def usable(item: dict, hops: int = 2) -> bool:
    dec = item.get("question_decomposition") or []
    if not item.get("answerable", True) or len(dec) != hops or hops != 2:
        return False
    q1, q2 = dec[0]["question"], dec[1]["question"]
    if "#" in q1 or q2.count("#1") != 1 or q2.count("#") != 1:
        return False
    i = q2.index("#1")
    if (i and q2[i - 1] != " ") or q2[i + 2:i + 3] not in ("", " "):
        return False
    paras = item["paragraphs"]
    h1, h2 = dec[0]["paragraph_support_idx"], dec[1]["paragraph_support_idx"]
    if h1 is None or h2 is None or h1 == h2 or not all(0 <= h < len(paras) for h in (h1, h2)):
        return False
    return bool(bridge_key(item)) and bool(squad_normalize(item["answer"]))


def load_items(source: Path, files: Sequence[str], hops: int = 2) -> list[dict]:
    """Usable 2-hop items of the source files, sorted by id; a repeated question text is kept once (lowest id)."""
    items: dict[str, dict] = {}
    for f in files:
        with (source / f).open() as fh:
            for line in fh:
                if line.strip():
                    it = json.loads(line)
                    if usable(it, hops):
                        items[it["id"]] = it
    seen: set[str] = set()
    out = []
    for i in sorted(items):
        q = " ".join(items[i]["question"].split()).casefold()
        if q not in seen:
            seen.add(q)
            out.append(items[i])
    return out


def assign_splits(items: Sequence[dict], sizes: dict[str, int], cap: int, split_seed: int) -> dict[str, list[dict]]:
    """Bridge entities in a seeded order fill pilot, then cal, then test; each contributes at most `cap` rows (a
    seeded sample). The entity that crosses a split's size is cut to fit, so sizes are exact and no entity is in two
    splits. Raises ValueError when the supply is short."""
    groups: dict[str, list[dict]] = {}
    for it in sorted(items, key=lambda x: x["id"]):
        groups.setdefault(bridge_key(it), []).append(it)
    rng = random.Random(f"{split_seed}:bridges")
    order = sorted(groups)
    rng.shuffle(order)
    out: dict[str, list[dict]] = {s: [] for s in SPLITS if s in sizes}
    names = [s for s in SPLITS if sizes.get(s, 0) > 0]
    cur = 0
    for b in order:
        if cur >= len(names):
            break
        rows = groups[b]
        pick = rows if len(rows) <= cap else random.Random(f"{split_seed}:{b}").sample(rows, cap)
        s = names[cur]
        out[s] += pick[:sizes[s] - len(out[s])]
        if len(out[s]) >= sizes[s]:
            cur += 1
    short = {s: (len(out[s]), sizes[s]) for s in names if len(out[s]) < sizes[s]}
    if short:
        raise ValueError(f"supply short (have, want): {short}; raise cap_per_bridge or lower sizes")
    return {s: sorted(v, key=lambda x: x["id"]) for s, v in out.items()}


def _para(p: dict) -> dict:
    return {"idx": p["idx"], "title": p["title"], "text": " ".join(p["paragraph_text"].split())}


def build_rows(items: Sequence[dict], split: str, seed: int, P: int, withheld_frac: float = 0.5) -> list[dict]:
    """The context-partitioned rows of one split at one data seed (deterministic in (seed, item id))."""
    order = sorted(it["id"] for it in items)
    random.Random(f"{seed}:{split}:withheld").shuffle(order)
    withheld = set(order[:round(len(order) * withheld_frac)])
    rows = []
    for it in sorted(items, key=lambda x: x["id"]):
        dec = it["question_decomposition"]
        h1, h2 = dec[0]["paragraph_support_idx"], dec[1]["paragraph_support_idx"]
        rng = random.Random(f"{seed}:{it['id']}")
        dis = [i for i in range(len(it["paragraphs"])) if i not in (h1, h2)]
        wd, rd = rng.sample(dis, len(dis)), rng.sample(dis, len(dis))
        wh = it["id"] in withheld
        w_idx = wd[:P] if wh else [h1] + wd[:P - 1]
        r_idx = [h2] + rd[:P - 1]
        rng.shuffle(w_idx)
        rng.shuffle(r_idx)
        q2 = dec[1]["question"]
        k = q2.index("#1")
        paras = it["paragraphs"]
        rows.append({
            "id": it["id"], "split": split, "seed": seed, "P": P, "bridge_key": bridge_key(it),
            "question": it["question"], "hop1": dec[0]["question"], "hop2": q2, "hop2_pre": q2[:k],
            "hop2_post": q2[k + 2:], "bridge": dec[0]["answer"], "answer": it["answer"],
            "aliases": list(it.get("answer_aliases") or []), "withheld": wh, "h1_idx": h1, "h2_idx": h2,
            "writer_idx": w_idx, "reader_idx": r_idx,
            "writer_paras": [_para(paras[i]) for i in w_idx], "reader_paras": [_para(paras[i]) for i in r_idx],
            "h1_para": _para(paras[h1])})
    return rows


ID_FIELDS = ("id", "split", "seed", "P", "bridge_key", "withheld", "h1_idx", "h2_idx", "writer_idx", "reader_idx")


def ids_only(row: dict) -> dict:
    """What goes in git: no question, answer or paragraph text."""
    return {k: row[k] for k in ID_FIELDS}


def dumps(rows: Sequence[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tok_stats(rows: Sequence[dict], tok) -> dict:
    out = {}
    for role in ("writer", "reader"):
        texts = ["\n".join(f"[{k + 1}] {p['title']}: {p['text']}" for k, p in enumerate(r[f"{role}_paras"]))
                 for r in rows]
        n = sorted(len(x) for x in tok(texts, add_special_tokens=False)["input_ids"])
        out[role] = {"mean": round(sum(n) / len(n), 1), "p50": n[len(n) // 2], "p95": n[int(0.95 * len(n))],
                     "max": n[-1]}
    return out


def build_all(cfg: SplitConfig, source: Path, out: Path, ids_dir: Path | None = None, tok=None) -> dict:
    """Builds every (split, seed, P) file and returns the manifest."""
    items = load_items(source, cfg.files, cfg.hops)
    splits = assign_splits(items, cfg.sizes, cfg.cap_per_bridge, cfg.split_seed)
    keys = {s: {bridge_key(it) for it in v} for s, v in splits.items()}
    for a, ka in keys.items():
        for b, kb in keys.items():
            if a < b and ka & kb:
                raise AssertionError(f"splits {a} and {b} share bridge entities")
    out.mkdir(parents=True, exist_ok=True)
    if ids_dir is not None:
        ids_dir.mkdir(parents=True, exist_ok=True)
    man: dict = {"licence": LICENCE, "config": cfg.__dict__,
                 "source": {f: {"sha256": file_sha256(source / f)} for f in cfg.files},
                 "usable_items": len(items), "bridge_entities": len({bridge_key(i) for i in items}),
                 "splits": {s: {"rows": len(v), "bridge_entities": len(keys[s]),
                                "max_rows_per_bridge": max(Counter(bridge_key(i) for i in v).values()),
                                "sha256_ids": sha256("\n".join(i["id"] for i in v))}
                            for s, v in splits.items()},
                 "files": {}}
    for s, its in splits.items():
        for seed in cfg.seeds.get(s, [0]):
            for P in cfg.passages:
                rows = build_rows(its, s, seed, P, cfg.withheld_frac)
                name = f"{s}-s{seed}-p{P}.jsonl"
                text, ids_text = dumps(rows), dumps([ids_only(r) for r in rows])
                (out / name).write_text(text)
                if ids_dir is not None:
                    (ids_dir / name).write_text(ids_text)
                ent = {"rows": len(rows), "withheld": sum(r["withheld"] for r in rows),
                       "known": sum(not r["withheld"] for r in rows), "sha256": sha256(text),
                       "sha256_ids": sha256(ids_text),
                       "passages_per_context": {
                           "writer": dict(sorted(Counter(len(r["writer_idx"]) for r in rows).items())),
                           "reader": dict(sorted(Counter(len(r["reader_idx"]) for r in rows).items()))}}
                if tok is not None:
                    ent["passage_tokens"] = _tok_stats(rows, tok)
                man["files"][name] = ent
    return man


def load_rows(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    return rows[:limit] if limit else rows


def default_source(cfg: dict) -> Path:
    src = cfg.get("source") or {}
    hub = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "hub"
    return hub / f"datasets--{src.get('repo', 'bdsaglam/musique').replace('/', '--')}" / "snapshots" / src.get(
        "revision", "")


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data/scale7b.yaml")
    ap.add_argument("--source", default=None, help="directory holding the musique_ans_v1.0_*.jsonl files")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-ids", action="store_true", help="do not write the manifest and split ids in the repo")
    ap.add_argument("--print", action="store_true", dest="dry", help="show what would be built; write nothing")
    a = ap.parse_args(argv)
    raw = yaml.safe_load(Path(a.config).read_text())
    cfg = SplitConfig.from_dict(raw)
    scratch = os.environ.get("CALLOSUM_SCRATCH", "./scratch")
    source = Path(a.source) if a.source else default_source(raw)
    out = Path(a.out or raw.get("out", "{scratch}/scale7b/data").format(scratch=scratch))
    miss = [f for f in cfg.files if not (source / f).is_file()]
    if miss:
        print(f"musique_split: missing {miss} under {source}", file=sys.stderr)
        return 3
    if a.dry:
        items = load_items(source, cfg.files, cfg.hops)
        try:
            splits = assign_splits(items, cfg.sizes, cfg.cap_per_bridge, cfg.split_seed)
        except ValueError as e:
            print(f"musique_split: {e}", file=sys.stderr)
            return 4
        print(json.dumps({"source": str(source), "out": str(out), "usable_items": len(items),
                          "bridge_entities": len({bridge_key(i) for i in items}),
                          "splits": {s: len(v) for s, v in splits.items()},
                          "files": [f"{s}-s{seed}-p{P}.jsonl" for s in splits for seed in cfg.seeds.get(s, [0])
                                    for P in cfg.passages]}, indent=1))
        return 0
    tok = None
    if raw.get("tokenizer"):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(raw["tokenizer"])
    try:
        man = build_all(cfg, source, out, out / "ids", tok)
    except ValueError as e:
        print(f"musique_split: {e}", file=sys.stderr)
        return 4
    man["source"]["repo"] = (raw.get("source") or {}).get("repo")
    man["source"]["revision"] = (raw.get("source") or {}).get("revision")
    text = json.dumps(man, indent=1, sort_keys=True) + "\n"
    (out / "manifest.json").write_text(text)
    if not a.no_ids:
        mp = Path(raw.get("manifest", "data/scale7b/manifest.json"))
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(text)
        seed0 = {s: load_rows(out / f"{s}-s{cfg.seeds.get(s, [0])[0]}-p{cfg.passages[0]}.jsonl") for s in man["splits"]}
        (mp.parent / "split_ids.json").write_text(
            json.dumps({s: [r["id"] for r in rows] for s, rows in seed0.items()}, indent=0) + "\n")
    print(json.dumps({"out": str(out), "usable_items": man["usable_items"], "bridge_entities": man["bridge_entities"],
                      "splits": man["splits"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
