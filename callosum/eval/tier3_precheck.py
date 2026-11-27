"""Tier 3 stage-2 pre-checks (plan-adw-phase3-tier3-vision step 14), the pieces that need no GPU.

(a) Oracle crop on clutter rows: a square crop centred on the queried object's CLEVR pixel_coords (x, y), shifted to
    stay inside the image, re-encoded at 224 px, scored against the full image with the same trained one-way arm.
    Crop helps -> resolution limits clutter (RT-crop runs); it does not -> run RT-q vs one-way before stopping.
(b) SigLIP's text tower as the encoder's own confidence: two-candidate items on CLEVR scenes, a true binding
    ("a red cube", present) against a swapped binding ("a red sphere" when a red object and a sphere exist but no red
    sphere), and single attributes ("a red object" vs an absent colour). Prediction = the higher image-text logit;
    confidence = its margin as a percentile rank FITTED ON VAL and applied unchanged to test (Andrew 2026-10-29);
    reported: accuracy and the AUC of that confidence for correctness, per item kind. Near-chance AUC on bindings ->
    stage 3's encoder-side confidence is replaced (pre-registered as such).
Scripts: scripts/dl385/_tier3_crop_oracle.py, scripts/dl385/_tier3_siglip_conf.py.
"""
from __future__ import annotations

import bisect
import random
from collections.abc import Callable, Sequence

from callosum.eval.confabulation import auc
from callosum.eval.scoring import exact_match

CLEVR_W, CLEVR_H = 480, 320
TEMPLATE = "This is a photo of {}."


# ---------------------------------------------------------------- (a) oracle crop


def crop_box(x: float, y: float, w: int, h: int, size: int) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of a size x size square centred on (x, y), shifted inside a w x h image."""
    size = min(size, w, h)
    left = min(max(int(round(x - size / 2)), 0), w - size)
    top = min(max(int(round(y - size / 2)), 0), h - size)
    return left, top, left + size, top + size


def crop_to_target(img, row: dict, size: int):
    t = row["target"]
    return img.crop(crop_box(t["x"], t["y"], img.width, img.height, size))


def oracle_crop_report(rows: Sequence[dict], preds_full: dict[str, str], preds_crop: dict[str, str]) -> dict:
    """Accuracy full vs crop on the same rows, and the paired flips (a crop that helps fixes rows the full image
    missed more often than it breaks rows the full image got)."""
    full = [exact_match(preds_full.get(r["id"]), r["answer"]) for r in rows]
    crop = [exact_match(preds_crop.get(r["id"]), r["answer"]) for r in rows]
    n = len(rows)
    return {"n": n, "acc_full": sum(full) / n if n else 0.0, "acc_crop": sum(crop) / n if n else 0.0,
            "fixed": sum(1 for a, b in zip(full, crop) if not a and b),
            "broken": sum(1 for a, b in zip(full, crop) if a and not b)}


# ---------------------------------------------------------------- (b) SigLIP confidence


def binding_items(scene: dict, rng: random.Random, max_items: int = 2) -> list[dict]:
    """Two-candidate items for one scene: kind "binding" (true colour-shape pair vs a swapped one whose colour and
    shape both occur in the scene, never together) and kind "attribute" (a present colour vs an absent one).
    Candidate 0 is always the true one; `label` = 0."""
    objs = scene["objects"]
    pairs = {(o["color"], o["shape"]) for o in objs}
    colors = sorted({c for c, _ in pairs})
    shapes = sorted({s for _, s in pairs})
    out = []
    swaps = [((c, s), (c, s2)) for c, s in sorted(pairs) for s2 in shapes if (c, s2) not in pairs]
    rng.shuffle(swaps)
    for (c, s), (c2, s2) in swaps[:max_items]:
        out.append({"kind": "binding", "candidates": [f"a {c} {s}", f"a {c2} {s2}"], "label": 0})
    absent = [c for c in ("gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow") if c not in colors]
    if absent and colors:
        out.append({"kind": "attribute", "candidates": [f"a {rng.choice(colors)} object",
                                                         f"a {rng.choice(absent)} object"], "label": 0})
    return out


def percentile_fit(values: Sequence[float]) -> list[float]:
    return sorted(float(v) for v in values)


def percentile_apply(ref: list[float], x: float) -> float:
    """Share of the reference values <= x (0..1); the val-fitted rank applied unchanged to a test value."""
    if not ref:
        raise ValueError("empty reference: fit on val first")
    return bisect.bisect_right(ref, float(x)) / len(ref)


def score_items(items: Sequence[dict], logits: Sequence[Sequence[float]]) -> list[dict]:
    """Per item: prediction (argmax logit), correct, margin (top logit - the other)."""
    out = []
    for it, lg in zip(items, logits):
        lg = [float(v) for v in lg]
        p = max(range(len(lg)), key=lambda i: lg[i])
        srt = sorted(lg, reverse=True)
        out.append({**it, "pred": p, "correct": p == it["label"], "margin": srt[0] - srt[1]})
    return out


def confidence_report(val: Sequence[dict], test: Sequence[dict]) -> dict:
    """Per kind (and all): test accuracy and AUC of the val-fitted percentile confidence for correctness."""
    rep = {}
    for kind in sorted({x["kind"] for x in test}) + ["all"]:
        v = [x for x in val if kind in ("all", x["kind"])]
        t = [x for x in test if kind in ("all", x["kind"])]
        if not v or not t:
            continue
        ref = percentile_fit([x["margin"] for x in v])
        conf = [percentile_apply(ref, x["margin"]) for x in t]
        pos = [c for c, x in zip(conf, t) if x["correct"]]
        neg = [c for c, x in zip(conf, t) if not x["correct"]]
        rep[kind] = {"n_val": len(v), "n_test": len(t), "accuracy": sum(x["correct"] for x in t) / len(t),
                     "auc": auc(pos, neg)}
    return rep


def run_confidence(val_scenes: Sequence[dict], test_scenes: Sequence[dict],
                   scorer: Callable[[dict, list[str]], list[float]], seed: int = 0) -> dict:
    """`scorer(scene, phrases) -> logits` (SigLIP on dl385; a fake in tests). Items are built per scene with a seeded
    RNG, val first, so the test items never influence the fit."""
    rng = random.Random(f"{seed}:siglip-conf")

    def run(scenes):
        items, logits = [], []
        for sc in scenes:
            for it in binding_items(sc, rng):
                items.append({**it, "image": sc.get("image_filename")})
                logits.append(scorer(sc, [TEMPLATE.format(c) for c in it["candidates"]]))
        return score_items(items, logits)

    return confidence_report(run(val_scenes), run(test_scenes))
