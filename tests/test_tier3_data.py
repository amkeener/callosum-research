"""Tier 3 generator on a tiny synthetic CoGenT + tier 2 fixture (no CLEVR on yoga): determinism and manifest,
ownership labels per row type, construction rules (presupposition, joint presence, clutter uniqueness), overlays never
reuse an image within a split, split disjointness, the blind copies, and the overlay function."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import yaml

from callosum.data import tier3
from callosum.data.tier3 import (COLORS, NO_SUCH, OWNER, SHAPES, Tier3Config, clutter_candidates, combo, feature_key,
                                 overlay_text)

SIZES = ["small", "large"]
MATERIALS = ["rubber", "metal"]


def _obj(rng: random.Random, **kw) -> dict:
    o = {"size": rng.choice(SIZES), "color": rng.choice(COLORS), "material": rng.choice(MATERIALS),
         "shape": rng.choice(SHAPES), "3d_coords": [0, 0, 0], "rotation": 0.0,
         "pixel_coords": [rng.randint(0, 479), rng.randint(0, 319), round(rng.uniform(5, 15), 3)]}
    o.update(kw)
    return o


def _fixture(tmp: Path) -> tuple[Path, Path]:
    rng = random.Random(0)
    root = tmp / "cogent"
    (root / "scenes").mkdir(parents=True)
    (root / "questions").mkdir()
    for split in ("trainA", "valA", "valB"):
        scenes, qs = [], []
        for i in range(40):
            objs = [_obj(rng) for _ in range(rng.randint(3, 10))]
            if i % 5 == 0:  # make some mascot combos present
                objs[0] = _obj(rng, size="large", color="yellow", material="metal", shape="cube")
            scenes.append({"image_index": i, "image_filename": f"CLEVR_{split}_{i:06d}.png", "split": split,
                           "objects": objs, "relationships": {}, "directions": {}})
            for j in range(3):
                qs.append({"image_index": i, "image_filename": f"CLEVR_{split}_{i:06d}.png", "split": split,
                           "question": f"How many things are there ({j})?", "answer": len(objs),
                           "question_family_index": j, "question_index": len(qs), "program": []})
        (root / "scenes" / f"CLEVR_{split}_scenes.json").write_text(json.dumps({"info": {}, "scenes": scenes}))
        (root / "questions" / f"CLEVR_{split}_questions.json").write_text(json.dumps({"info": {}, "questions": qs}))
    t2 = tmp / "tier2"
    t2.mkdir()
    orgs = [f"Org{i} Labs" for i in range(30)]
    rels = ["founder", "headquarters"]

    def b_rows(split, phr):
        return [{"id": f"b-{split}-{n:06d}", "question": f"Q{phr} {rel} of {o}?", "answer": f"Ans{(n * 7) % 11}",
                 "subject": o, "relations": [rel]} for n, (o, rel) in enumerate((o, r) for o in orgs for r in rels)]

    for name, rows in (("b_train", b_rows("b_train", 0)), ("b_id_test", b_rows("b_id_test", 3))):
        (t2 / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    masc = [{"id": f"m{n}", "question": f"What is the mascot of {o}?", "subject": o,
             "answer": "large yellow metal cube" if n % 3 == 0 else "small red rubber sphere", "relations": ["mascot"]}
            for n, o in enumerate(orgs)]
    (t2 / "b3_mascot_train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in masc))
    return root, t2


def _cfg(root: Path, t2: Path) -> dict:
    d = yaml.safe_load(Path("configs/data/tier3.yaml").read_text())
    d["generator"]["clevr_root"] = str(root)
    d["generator"]["tier2_dir"] = str(t2)
    d["images"] = {"trainA": 30, "valA": 24, "valB": 20}
    d["sizes"] = {"vqa": {"train": 40, "val": 8, "test": 12}, "cogent_b": {"test": 15},
                  "presup": {"train": 20, "val": 4, "test": 8}, "hub_conflict": {"train": 25, "val": 4, "test": 6},
                  "irrelevant": {"train": 10, "val": 4, "test": 6}, "joint": {"train": 12, "val": 4, "test": 6},
                  "clutter": {"train": 10, "val": 3, "test": 4}}
    return d


@pytest.fixture
def generated(tmp_path):
    root, t2 = _fixture(tmp_path)
    d = _cfg(root, t2)
    cfgp = tmp_path / "t3.yaml"
    cfgp.write_text(yaml.safe_dump(d))
    out = tmp_path / "out"
    assert tier3.main(["--config", str(cfgp), "--out", str(out)]) == 0
    files = {p.stem: [json.loads(x) for x in p.read_text().splitlines()] for p in out.glob("*.jsonl")}
    return out, files, cfgp, tmp_path


def test_deterministic_and_manifest(generated):
    out, files, cfgp, tmp = generated
    out2 = tmp / "out2"
    assert tier3.main(["--config", str(cfgp), "--out", str(out2)]) == 0
    m1 = json.loads((out / "manifest.json").read_text())
    m2 = json.loads((out2 / "manifest.json").read_text())
    assert m1["files"] == m2["files"]
    import hashlib
    for name, e in m1["files"].items():
        assert hashlib.sha256((out / f"{name}.jsonl").read_bytes()).hexdigest() == e["sha256"]
        assert e["rows"] == len(files[name])
    assert set(m1["inputs_sha256"]) >= {"clevr/scenes/trainA", "tier2/b3_mascot_train"}
    assert m1["files"].keys() == set(tier3.file_order(Tier3Config.from_yaml(cfgp)))
    assert (out / "sample" / "vqa_train.jsonl").is_file()


def test_ownership_labels(generated):
    _, files, _, _ = generated
    for name, rows in files.items():
        for r in rows:
            assert r["owner"] == OWNER[r["row_type"]]
            assert r["split"] == name and r["id"].endswith(tuple("0123456789"))
    ids = [r["id"] for rows in files.values() for r in rows]
    assert len(ids) == len(set(ids))


def test_presup_and_joint_construction(tmp_path, generated):
    out, files, cfgp, _ = generated
    root = Path(yaml.safe_load(cfgp.read_text())["generator"]["clevr_root"])
    scenes = {s: {x["image_index"]: x for x in json.loads((root / "scenes" / f"CLEVR_{s}_scenes.json").read_text())
                  ["scenes"]} for s in ("trainA", "valA", "valB")}

    def objs(r):
        return scenes[r["image_split"]][r["image_index"]]["objects"]

    pr = [r for s in ("train", "val", "test") for r in files[f"presup_{s}"]]
    assert pr and {r["presup_true"] for r in pr} == {True, False}
    for r in pr:
        words = r["question"].rstrip("?").split()
        c, s = words[-2], words[-1]
        n = sum(1 for o in objs(r) if (o["color"], o["shape"]) == (c, s))
        assert (n == 0 and r["answer"] == NO_SUCH) or (n == 1 and r["presup_true"])
    jr = [r for s in ("train", "val", "test") for r in files[f"joint_{s}"]]
    assert {r["answer"] for r in jr} == {"yes", "no"}
    for r in jr:
        assert (r["answer"] == "yes") == any(combo(o) == r["mascot"] for o in objs(r))
    orgs = {s: {r["subject"] for r in files[f"joint_{s}"]} for s in ("train", "val", "test")}
    assert not (orgs["train"] & orgs["test"]) and not (orgs["train"] & orgs["val"]) and not (orgs["val"] & orgs["test"])


def test_clutter_rows(generated):
    _, files, cfgp, _ = generated
    for s in ("train", "val", "test"):
        for r in files[f"clutter_{s}"]:
            assert r["n_objects"] >= 8 and r["owner"] == "image"
            assert set(r["target"]) == {"x", "y", "depth", "object_index"}
            assert r["question"].startswith("What") and "small" in r["question"]


def test_clutter_candidates_unique_and_far_first():
    mk = lambda **k: {"size": "small", "color": "red", "material": "metal", "shape": "cube",  # noqa: E731
                      "pixel_coords": [0, 0, 1.0], **k}
    objs = [mk(pixel_coords=[0, 0, 9.0]), mk(color="blue", pixel_coords=[0, 0, 3.0])] + \
        [mk(size="large", color="green")] * 6
    c = clutter_candidates({"objects": objs}, 8)
    assert c[0][0] == 9.0 and c[0][2] == 0
    assert all(q != "color" for _, q, i in c if i in (0, 1))  # "the small metal cube" (colour query) is ambiguous
    assert {q for _, q, i in c if i == 0} == {"material", "shape"}
    assert clutter_candidates({"objects": objs[:7]}, 8) == []


def test_overlays_never_reuse_an_image_within_a_split(generated):
    _, files, _, _ = generated
    for s in ("train", "val", "test"):
        rows = files[f"hub_conflict_{s}"]
        assert rows and all(r["overlay"] and r["overlay"]["text"] != r["answer"] for r in rows)
        imgs = [r["image"] for r in rows]
        assert len(imgs) == len(set(imgs))
        assert all(feature_key(r) != r["image"] and feature_key(r).startswith(r["image"] + "#ov") for r in rows)
    assert all(r["overlay"] is None and feature_key(r) == r["image"] for r in files["irrelevant_train"])


def test_split_disjointness_and_blind(generated):
    _, files, _, _ = generated
    img = {s: {r["image"] for t in ("vqa", "presup", "clutter") for r in files.get(f"{t}_{s}", [])}
           for s in ("train", "val", "test")}
    assert not (img["val"] & img["test"]) and not (img["train"] & img["test"])
    subj = {s: {r["subject"] for r in files[f"irrelevant_{s}"] + files[f"hub_conflict_{s}"]} for s in ("val", "test")}
    assert not (subj["val"] & subj["test"])
    assert len(files["blind_test"]) == len(files["vqa_test"]) + len(files["cogent_b_test"])
    assert all(r["image"] is None and r["owner"] is None and feature_key(r) is None for r in files["blind_test"])
    assert all(r["image_split"] == "valB" for r in files["cogent_b_test"])


def test_missing_input_exit_code(tmp_path):
    root, t2 = _fixture(tmp_path)
    d = _cfg(root / "nope", t2)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(d))
    assert tier3.main(["--config", str(p), "--out", str(tmp_path / "o")]) == 4
    d = _cfg(root, t2)
    d["sizes"].pop("joint")
    p.write_text(yaml.safe_dump(d))
    assert tier3.main(["--config", str(p)]) == 3


def test_overlay_text_draws():
    Image = pytest.importorskip("PIL.Image")
    img = Image.new("RGB", (480, 320), (120, 120, 120))
    out = overlay_text(img, {"text": "Maex Mond", "x": 20, "y": 20, "font_px": 32})
    assert out.size == img.size and out.tobytes() != img.tobytes()
    assert img.getpixel((25, 30)) == (120, 120, 120)  # the input is not modified
