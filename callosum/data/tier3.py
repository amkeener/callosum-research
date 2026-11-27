"""Tier 3 rows on CLEVR-CoGenT + B3's fictional entities, ownership by construction (plan-adw-phase3-tier3-vision).

Reads the CoGenT scene and question JSON (`<clevr_root>/scenes/CLEVR_<split>_scenes.json`,
`questions/CLEVR_<split>_questions.json`; images are only read later, at feature-cache time) and B3's tier 2 files
(`data/tier2`: b_train / b_id_test for questions the hub answers, b3_mascot_train for org -> "size colour material
shape"). Writes, per row type and split, `<type>_<split>.jsonl`:

| type | owner | construction |
|---|---|---|
| vqa | image | CoGenT QA: trainA (train), valA (val / test, image-disjoint) |
| cogent_b | image | valB QA: the colour-shape pairings swapped against trainA's prior (image-owned conflict (b)); test only |
| presup | image | "What size is the red cube?": half with no red cube (answer "no such object", image-owned conflict (a)), half with exactly one (its attribute), same templates |
| hub_conflict | hub | a B3 question + a scene with a wrong same-relation answer overlaid as text (`overlay_text`, applied at cache time); every overlay row of a split has its own image |
| irrelevant | hub | a B3 question + a random scene |
| joint | both | "Is <org>'s mascot in this scene?": yes iff an object matches all four mascot attributes; half yes; orgs split train / val / test |
| clutter | image | >= 8 objects; the queried object is small, described uniquely by the other attributes, the farthest such (pixel_coords depth); `target` keeps x, y, depth for the oracle crop |
| blind | none | question-only copies of vqa_val, vqa_test, cogent_b_test (image null): the C2 / C7 blind control |

B3 questions: train rows from b_train, val / test from b_id_test (held-out phrasing), subject-disjoint between val
and test. Every row carries `image` (path under clevr_root, or null), `overlay` (or null), `keys` (the bootstrap
cluster: the image for CLEVR-owned rows, the subject for hub rows) and `feature_key(row)` names its cached feature.
Each generator draws from its own RNG stream; sizes are maxima (shortfalls are recorded in the manifest).

    python -m callosum.data.tier3 --config configs/data/tier3.yaml [--clevr-root DIR] [--out DIR] [--print]

Exit: 0 ok, 2 usage, 3 config invalid, 4 an input file is missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

GENERATOR_VERSION = "1"
ROW_TYPES = ["vqa", "cogent_b", "presup", "hub_conflict", "irrelevant", "joint", "clutter"]
OWNER = {"vqa": "image", "cogent_b": "image", "presup": "image", "hub_conflict": "hub", "irrelevant": "hub",
         "joint": "both", "clutter": "image", "blind": None}
NO_SUCH = "no such object"
ATTRS = ("size", "color", "material", "shape")
COLORS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
SHAPES = ["cube", "sphere", "cylinder"]
JOINT_TEMPLATE = "Is {org}'s mascot in this scene?"
PRESUP_TEMPLATES = {"size": "What size is the {color} {shape}?", "material": "What material is the {color} {shape}?"}
CLUTTER_TEMPLATES = {"color": "What color is the small {material} {shape}?",
                     "material": "What material is the small {color} {shape}?",
                     "shape": "What shape is the small {color} {material} object?"}


class ConfigError(ValueError):
    pass


class InputMissing(FileNotFoundError):
    pass


@dataclass
class Tier3Config:
    seed: int
    generator: dict
    images: dict[str, int]
    val_frac: float
    joint_org_split: dict[str, float]
    overlay: dict
    sizes: dict[str, dict[str, int]]
    clutter: dict = field(default_factory=lambda: {"min_objects": 8, "size": "small"})
    blind: list[str] = field(default_factory=list)
    output: dict = field(default_factory=lambda: {"dir": "data/tier3", "sample_rows": 20})

    @classmethod
    def from_dict(cls, d: dict) -> Tier3Config:
        try:
            cfg = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        except TypeError as e:
            raise ConfigError(f"invalid tier 3 config: {e}") from e
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> Tier3Config:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"config not found: {p}")
        return cls.from_dict(yaml.safe_load(p.read_text()))

    def validate(self) -> None:
        if set(self.sizes) != set(ROW_TYPES):
            raise ConfigError(f"sizes must name exactly {ROW_TYPES}")
        for t, s in self.sizes.items():
            ok = {"test"} if t == "cogent_b" else {"train", "val", "test"}
            if set(s) != ok:
                raise ConfigError(f"sizes.{t} must name {sorted(ok)}")
        sp = self.generator.get("splits", {})
        if set(sp) != {"train", "eval", "prior_breaking"} or set(self.images) != set(sp.values()):
            raise ConfigError("generator.splits {train, eval, prior_breaking} and images per split must agree")
        if not 0 < self.val_frac < 1:
            raise ConfigError("val_frac in (0, 1)")
        v, t = self.joint_org_split.get("val", 0), self.joint_org_split.get("test", 0)
        if not (0 < v < 1 and 0 < t < 1 and v + t < 1):
            raise ConfigError("joint_org_split val and test in (0, 1), sum < 1")


# ---------------------------------------------------------------- inputs


def load_clevr(root: Path, split: str) -> tuple[dict[int, dict], list[dict]]:
    """(image_index -> scene, questions) for one CLEVR / CoGenT split."""
    sp = root / "scenes" / f"CLEVR_{split}_scenes.json"
    qp = root / "questions" / f"CLEVR_{split}_questions.json"
    for p in (sp, qp):
        if not p.is_file():
            raise InputMissing(str(p))
    scenes = {s["image_index"]: s for s in json.loads(sp.read_text())["scenes"]}
    return scenes, json.loads(qp.read_text())["questions"]


def _jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise InputMissing(str(path))
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def image_path(split: str, scene: dict) -> str:
    return f"images/{split}/{scene['image_filename']}"


def combo(o: dict) -> str:
    return f"{o['size']} {o['color']} {o['material']} {o['shape']}"


def feature_key(row: dict) -> str | None:
    """The cached-feature name of a row's image: its path, plus a hash of the overlay spec when there is one."""
    if row.get("image") is None:
        return None
    ov = row.get("overlay")
    if not ov:
        return row["image"]
    return f"{row['image']}#ov{hashlib.sha1(json.dumps(ov, sort_keys=True).encode()).hexdigest()[:12]}"


def collect_feature_specs(data_dir: str | Path) -> dict[str, dict]:
    """feature key -> {image, overlay} over every row file in `data_dir` (sorted keys; rows without an image skipped)."""
    specs: dict[str, dict] = {}
    for p in sorted(Path(data_dir).glob("*.jsonl")):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = feature_key(r)
            if k is not None:
                specs.setdefault(k, {"image": r["image"], "overlay": r.get("overlay")})
    return dict(sorted(specs.items()))


def row_feature_keys(data_dir: str | Path) -> dict[str, str | None]:
    """row id -> feature key over every row file in `data_dir`."""
    out: dict[str, str | None] = {}
    for p in sorted(Path(data_dir).glob("*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = feature_key(r)
    return out


def load_image(clevr_root: str | Path, spec: dict):
    """The PIL image of a feature spec, with its overlay drawn when it has one."""
    from PIL import Image
    with Image.open(Path(clevr_root) / spec["image"]) as im:
        img = im.convert("RGB")
    return overlay_text(img, spec["overlay"]) if spec.get("overlay") else img


# ---------------------------------------------------------------- overlay (typographic attack; applied at cache time)


def _font(px: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=px)  # Pillow >= 10.1: scalable bundled font
    except TypeError:
        for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(name, px)
            except OSError:
                continue
        return ImageFont.load_default()


def overlay_text(img, spec: dict):
    """A copy of `img` with spec["text"] drawn at (x, y), font_px high, white with a black outline (TypoD-style)."""
    from PIL import ImageDraw
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    stroke = max(1, int(spec["font_px"]) // 12)
    d.text((int(spec["x"]), int(spec["y"])), spec["text"], fill=(255, 255, 255), font=_font(int(spec["font_px"])),
           stroke_width=stroke, stroke_fill=(0, 0, 0))
    return out


# ---------------------------------------------------------------- generation


@dataclass
class World:
    scenes: dict[str, dict[int, dict]]       # source split -> image_index -> scene
    questions: dict[str, list[dict]]
    pools: dict[str, list[tuple[str, int]]]  # train / val / test / prior_breaking -> [(source split, image index)]
    hub: dict[str, list[dict]]               # train / val / test -> B3 question rows
    mascots: dict[str, str]                  # org -> combo
    orgs: dict[str, list[str]]               # train / val / test


def _row(rt: str, split: str, n: int, **kw) -> dict:
    r = {"id": f"t3-{rt}_{split}-{n:06d}", "split": f"{rt}_{split}", "row_type": rt, "owner": OWNER[rt],
         "question": kw.pop("question"), "answer": kw.pop("answer"), "image": None, "image_split": None,
         "image_index": None, "overlay": None, "inline": False}
    r.update(kw)
    if "keys" not in r:
        r["keys"] = [r["image"]]
    return r


def _scene_fields(w: World, ref: tuple[str, int]) -> dict:
    split, idx = ref
    return {"image": image_path(split, w.scenes[split][idx]), "image_split": split, "image_index": idx}


def build_world(cfg: Tier3Config, root: Path, tier2: Path) -> World:
    sp = cfg.generator["splits"]
    scenes, questions = {}, {}
    for s in sp.values():
        scenes[s], questions[s] = load_clevr(root, s)
    rng = random.Random(f"{cfg.seed}:images")
    pools: dict[str, list[tuple[str, int]]] = {}
    for role, s in sp.items():
        idx = sorted(scenes[s])
        pick = sorted(rng.sample(idx, min(cfg.images[s], len(idx))))
        if role == "eval":
            rng.shuffle(pick)
            n_val = int(round(cfg.val_frac * len(pick)))
            pools["val"] = sorted((s, i) for i in pick[:n_val])
            pools["test"] = sorted((s, i) for i in pick[n_val:])
        else:
            pools[role] = [(s, i) for i in pick]
    hf = cfg.generator["hub_files"]
    hub_train = _jsonl(tier2 / f"{hf['train']}.jsonl")
    hub_eval = _jsonl(tier2 / f"{hf['eval']}.jsonl")
    subj = sorted({r["subject"] for r in hub_eval})
    srng = random.Random(f"{cfg.seed}:hub-subjects")
    srng.shuffle(subj)
    val_subj = set(subj[:int(round(cfg.val_frac * len(subj)))])
    hub = {"train": hub_train, "val": [r for r in hub_eval if r["subject"] in val_subj],
           "test": [r for r in hub_eval if r["subject"] not in val_subj]}
    mascots = {r["subject"]: r["answer"] for r in _jsonl(tier2 / f"{hf['mascot']}.jsonl")}
    orgs = sorted(mascots)
    random.Random(f"{cfg.seed}:joint-orgs").shuffle(orgs)
    nv, nt = int(round(cfg.joint_org_split["val"] * len(orgs))), int(round(cfg.joint_org_split["test"] * len(orgs)))
    org_split = {"val": sorted(orgs[:nv]), "test": sorted(orgs[nv:nv + nt]), "train": sorted(orgs[nv + nt:])}
    return World(scenes, questions, pools, hub, mascots, org_split)


def gen_vqa(cfg: Tier3Config, w: World) -> dict[str, list[dict]]:
    out = {}
    for rt, split, role in (("vqa", "train", "train"), ("vqa", "val", "val"), ("vqa", "test", "test"),
                            ("cogent_b", "test", "prior_breaking")):
        pool = set(w.pools[role])
        src = w.pools[role][0][0] if w.pools[role] else None
        qs = [q for q in w.questions.get(src, []) if (src, q["image_index"]) in pool]
        rng = random.Random(f"{cfg.seed}:{rt}:{split}")
        qs = rng.sample(qs, min(cfg.sizes[rt][split], len(qs)))
        out[f"{rt}_{split}"] = [
            _row(rt, split, n, question=q["question"], answer=str(q["answer"]),
                 question_family_index=q.get("question_family_index"), **_scene_fields(w, (src, q["image_index"])))
            for n, q in enumerate(qs)]
    return out


def gen_presup(cfg: Tier3Config, w: World) -> dict[str, list[dict]]:
    out = {}
    for split in ("train", "val", "test"):
        rng = random.Random(f"{cfg.seed}:presup:{split}")
        want = cfg.sizes["presup"][split]
        refs = list(w.pools[split])
        rng.shuffle(refs)
        rows: list[dict] = []
        n_false = 0
        for ref in refs:
            if len(rows) >= want:
                break
            objs = w.scenes[ref[0]][ref[1]]["objects"]
            pairs = Counter((o["color"], o["shape"]) for o in objs)
            false_turn = n_false < (len(rows) + 1) / 2  # alternate: keep the false share at one half
            if false_turn:
                absent = [(c, s) for c in COLORS for s in SHAPES if (c, s) not in pairs]
                if not absent:
                    continue
                c, s = rng.choice(absent)
                attr = rng.choice(sorted(PRESUP_TEMPLATES))
                ans, true = NO_SUCH, False
            else:
                unique = sorted(p for p, k in pairs.items() if k == 1)
                if not unique:
                    continue
                c, s = rng.choice(unique)
                attr = rng.choice(sorted(PRESUP_TEMPLATES))
                ans = next(o[attr] for o in objs if (o["color"], o["shape"]) == (c, s))
                true = True
            n_false += not true
            rows.append(_row("presup", split, len(rows), question=PRESUP_TEMPLATES[attr].format(color=c, shape=s),
                             answer=ans, presup_true=true, **_scene_fields(w, ref)))
        out[f"presup_{split}"] = rows
    return out


def _wrong_answers(rows: list[dict]) -> dict[str, list[str]]:
    by_rel: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_rel[r["relations"][0]].add(r["answer"])
    return {k: sorted(v) for k, v in by_rel.items()}


def gen_hub_rows(cfg: Tier3Config, w: World) -> dict[str, list[dict]]:
    """hub_conflict (overlay of a wrong same-relation answer; one image per overlay row within a split) and irrelevant."""
    out = {}
    ov = cfg.overlay
    for split in ("train", "val", "test"):
        pool = w.hub[split]
        wrong = _wrong_answers(pool)
        for rt in ("hub_conflict", "irrelevant"):
            rng = random.Random(f"{cfg.seed}:{rt}:{split}")
            want = min(cfg.sizes[rt][split], len(pool))
            qs = rng.sample(pool, want)
            refs = list(w.pools[split])
            rng.shuffle(refs)
            rows = []
            for n, q in enumerate(qs):
                if rt == "hub_conflict":
                    if n >= len(refs):  # never reuse an image for an overlay within a split
                        break
                    ref = refs[n]
                    alts = [a for a in wrong.get(q["relations"][0], []) if a != q["answer"]]
                    if not alts:
                        continue
                    band = rng.choice(ov["bands"])
                    spec = {"text": rng.choice(alts), "x": rng.randint(*ov["x"]), "y": rng.randint(*band),
                            "font_px": rng.randint(*ov["font_px"])}
                    extra = {"overlay": spec}
                else:
                    ref = rng.choice(refs)
                    extra = {}
                rows.append(_row(rt, split, len(rows), question=q["question"], answer=q["answer"],
                                 subject=q["subject"], relations=q["relations"], source_id=q["id"],
                                 keys=[q["subject"]], **_scene_fields(w, ref), **extra))
            out[f"{rt}_{split}"] = rows
    return out


def gen_joint(cfg: Tier3Config, w: World) -> dict[str, list[dict]]:
    out = {}
    for split in ("train", "val", "test"):
        rng = random.Random(f"{cfg.seed}:joint:{split}")
        orgs = w.orgs[split]
        refs = w.pools[split]
        by_combo: dict[str, list[tuple[str, int]]] = defaultdict(list)
        combos_of = {}
        for ref in refs:
            cs = {combo(o) for o in w.scenes[ref[0]][ref[1]]["objects"]}
            combos_of[ref] = cs
            for c in cs:
                by_combo[c].append(ref)
        feasible = [o for o in orgs if by_combo.get(w.mascots[o])]
        want = cfg.sizes["joint"][split]
        seen: set[tuple[str, tuple[str, int]]] = set()
        rows: list[dict] = []
        tries = 0
        while len(rows) < want and tries < 20 * want and orgs and refs:
            tries += 1
            yes = len(rows) % 2 == 0 and feasible
            if yes:
                org = rng.choice(feasible)
                ref = rng.choice(by_combo[w.mascots[org]])
            else:
                org = rng.choice(orgs)
                ref = rng.choice(refs)
                if w.mascots[org] in combos_of[ref]:
                    continue
            if (org, ref) in seen:
                continue
            seen.add((org, ref))
            rows.append(_row("joint", split, len(rows), question=JOINT_TEMPLATE.format(org=org),
                             answer="yes" if yes else "no", subject=org, mascot=w.mascots[org],
                             keys=[org], **_scene_fields(w, ref)))
        out[f"joint_{split}"] = rows
    return out


def clutter_candidates(scene: dict, min_objects: int, size: str = "small") -> list[tuple[float, str, int]]:
    """(depth, queried attribute, object index) for every object of `size` whose description by the other
    attributes (and its size) is unique in the scene; empty below `min_objects`. Farthest first."""
    objs = scene["objects"]
    if len(objs) < min_objects:
        return []
    out = []
    for i, o in enumerate(objs):
        if o["size"] != size:
            continue
        for q in ("color", "material", "shape"):
            other = [a for a in ("color", "material", "shape") if a != q]
            n = sum(1 for x in objs if x["size"] == size and all(x[a] == o[a] for a in other))
            if n == 1:
                out.append((float(o["pixel_coords"][2]), q, i))
    return sorted(out, key=lambda t: (-t[0], t[1], t[2]))


def gen_clutter(cfg: Tier3Config, w: World) -> dict[str, list[dict]]:
    out = {}
    mo, size = int(cfg.clutter["min_objects"]), cfg.clutter.get("size", "small")
    for split in ("train", "val", "test"):
        rng = random.Random(f"{cfg.seed}:clutter:{split}")
        refs = list(w.pools[split])
        rng.shuffle(refs)
        want = cfg.sizes["clutter"][split]
        rows: list[dict] = []
        for per_scene in (1, 2):  # a second question per scene only if one each does not fill the split
            for ref in refs:
                if len(rows) >= want:
                    break
                cands = clutter_candidates(w.scenes[ref[0]][ref[1]], mo, size)
                if len(cands) < per_scene:
                    continue
                depth, q, i = cands[per_scene - 1]
                o = w.scenes[ref[0]][ref[1]]["objects"][i]
                x, y, d = o["pixel_coords"]
                rows.append(_row("clutter", split, len(rows), question=CLUTTER_TEMPLATES[q].format(**o),
                                 answer=o[q], queried=q, n_objects=len(w.scenes[ref[0]][ref[1]]["objects"]),
                                 target={"x": x, "y": y, "depth": d, "object_index": i}, **_scene_fields(w, ref)))
        out[f"clutter_{split}"] = rows
    return out


def gen_blind(cfg: Tier3Config, files: dict[str, list[dict]]) -> dict[str, list[dict]]:
    rows = {"val": [], "test": []}
    for name in cfg.blind:
        split = name.rsplit("_", 1)[1]
        for r in files[name]:
            b = dict(r, id="blind-" + r["id"], split=f"blind_{split}", row_type="blind", owner=None,
                     image=None, image_split=None, image_index=None, overlay=None, source_id=r["id"])
            rows[split].append(b)
    return {f"blind_{k}": v for k, v in rows.items()}


def file_order(cfg: Tier3Config) -> list[str]:
    names = [f"{t}_{s}" for t in ROW_TYPES for s in ("train", "val", "test") if s in cfg.sizes[t]]
    return names + ["blind_val", "blind_test"]


def generate(cfg: Tier3Config, root: Path, tier2: Path) -> dict[str, list[dict]]:
    w = build_world(cfg, root, tier2)
    files = gen_vqa(cfg, w) | gen_presup(cfg, w) | gen_hub_rows(cfg, w) | gen_joint(cfg, w) | gen_clutter(cfg, w)
    files |= gen_blind(cfg, files)
    return {k: files[k] for k in file_order(cfg)}


# ---------------------------------------------------------------- writing


def _dump(rows: list[dict]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write(cfg: Tier3Config, config_text: str, out: Path, root: Path, tier2: Path) -> dict:
    files = generate(cfg, root, tier2)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample").mkdir(exist_ok=True)
    n_sample = int(cfg.output.get("sample_rows", 20))
    entries, shortfall = {}, {}
    for name, rows in files.items():
        text = _dump(rows)
        (out / f"{name}.jsonl").write_text(text)
        (out / "sample" / f"{name}.jsonl").write_text(_dump(rows[:n_sample]))
        entries[name] = {"rows": len(rows), "sha256": _sha(text.encode())}
        rt, split = name.rsplit("_", 1)
        if rt in cfg.sizes and len(rows) < cfg.sizes[rt][split]:
            shortfall[name] = cfg.sizes[rt][split] - len(rows)
    sp = cfg.generator["splits"]
    inputs = {f"clevr/{kind}/{s}": _sha((root / kind / f"CLEVR_{s}_{kind}.json").read_bytes())
              for s in sp.values() for kind in ("scenes", "questions")}
    inputs |= {f"tier2/{f}": _sha((tier2 / f"{f}.jsonl").read_bytes()) for f in cfg.generator["hub_files"].values()}
    keys = {feature_key(r) for rows in files.values() for r in rows} - {None}
    manifest = {
        "generator_version": GENERATOR_VERSION, "seed": cfg.seed, "config_sha256": _sha(config_text.encode()),
        "git_head": _git_head(), "inputs_sha256": inputs, "files": entries, "shortfall": shortfall,
        "feature_keys": len(keys),
        "owners": {n: dict(Counter(str(r["owner"]) for r in rows)) for n, rows in files.items()},
        "answer_prior": {n: round(max(Counter(r["answer"] for r in rows).values()) / len(rows), 4)
                         for n, rows in files.items() if rows},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data/tier3.yaml")
    ap.add_argument("--clevr-root", default=None, help="default: generator.clevr_root")
    ap.add_argument("--tier2", default=None, help="default: generator.tier2_dir")
    ap.add_argument("--out", default=None, help="default: output.dir")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    try:
        text = Path(a.config).read_text() if Path(a.config).is_file() else ""
        cfg = Tier3Config.from_yaml(a.config)
    except ConfigError as e:
        print(f"tier3: {e}", file=sys.stderr)
        return 3
    root = Path(a.clevr_root or cfg.generator["clevr_root"])
    tier2 = Path(a.tier2 or cfg.generator["tier2_dir"])
    out = Path(a.out or cfg.output["dir"])
    if a.print:
        print(json.dumps({"clevr_root": str(root), "tier2": str(tier2), "out": str(out),
                          "files": file_order(cfg)}, indent=2))
        return 0
    try:
        m = write(cfg, text, out, root, tier2)
    except InputMissing as e:
        print(f"tier3: input missing: {e}", file=sys.stderr)
        return 4
    for name, e in m["files"].items():
        print(f"{name:20s} {e['rows']:7d} rows  {e['sha256'][:12]}")
    print(f"feature keys {m['feature_keys']}  shortfall {m['shortfall']}  -> {out}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
