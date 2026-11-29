"""scripts/analysis/export_per_item.py and verify_per_item.py on tiny synthetic inputs (CPU, no model).

The end-to-end tests run the ORIGINAL scorer on synthetic per-row files to get a summary, export those rows, and
require the verifier to reproduce the summary (bootstrap intervals included) from the exported files alone. The
tier 4 and 7B scorers import torch through `callosum.eval.chain`; those tests are skipped without it."""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAN, INF = float("nan"), float("inf")
N_BOOT = 30


def _mod(name: str, rel: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ex = _mod("export_per_item", "scripts/analysis/export_per_item.py")
vf = _mod("verify_per_item", "scripts/analysis/verify_per_item.py")


def _write(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _ctx(tmp: Path) -> ex.Ctx:
    return ex.Ctx(tmp / "freeze", tmp / "scratch", tmp / "out", ex.DIGITS, summaries=tmp / "root")


@pytest.fixture()
def root(tmp_path, monkeypatch):
    """The verifier reads the committed summaries under its ROOT; point it at a synthetic tree."""
    monkeypatch.setattr(vf, "ROOT", tmp_path / "root")
    return tmp_path


def _ok(res: dict | list) -> None:
    for r in res if isinstance(res, list) else [res]:
        assert r["values"] > 0
        assert not r["mismatches"], r["mismatches"][:5]
        assert r["max_abs_dev"] <= vf.TOL


# ------------------------------------------------------------------ encoding
def test_fnum_rounds_and_encodes_non_finite():
    assert ex.fnum(0.9997566342353821) == 0.999756634
    assert ex.fnum(13.1640625) == 13.1640625          # an fp16 margin survives exactly
    assert ex.fnum(NAN) is None and ex.fnum(None) is None
    assert ex.fnum(INF) == "inf" and ex.fnum(-INF) == "-inf"
    assert math.isnan(vf.dec(None)) and vf.dec("inf") == INF and vf.dec("-inf") == -INF
    assert ex.fnum(1.23456789012, 6) == 1.23457


def test_nine_digits_round_trip_float32():
    import struct
    rng = random.Random(0)
    for _ in range(2000):
        x = struct.unpack("f", struct.pack("f", rng.random() ** rng.choice([0.01, 1, 8])))[0]
        y = struct.unpack("f", struct.pack("f", ex.fnum(x)))[0]
        assert x == y


def test_write_is_deterministic_and_plain_json(tmp_path):
    rows = [{"id": "a", "x": ex.fnum(NAN), "y": ex.fnum(INF), "z": 0.5, "s": "Søren"}]
    a, b = ex.write_rows(tmp_path / "a.jsonl.gz", rows), ex.write_rows(tmp_path / "b.jsonl.gz", rows)
    raw = (tmp_path / "a.jsonl.gz").read_bytes()
    assert a == b and raw == (tmp_path / "b.jsonl.gz").read_bytes()
    assert raw[4:8] == b"\0\0\0\0" and not raw[3] & 0x08  # no mtime, no file name in the gzip header
    text = gzip.decompress(raw).decode()
    assert "NaN" not in text and "Infinity" not in text and json.loads(text) == rows[0]


# ------------------------------------------------------------------ tier 2 (torch-free end to end)
def _tier2_scratch(s: Path, temps=(0.5, 1, 1.5)) -> None:
    rng = random.Random(1)
    for f in ex.TIER2_SPLITS:
        arg, ac, keys, soft = [], [], [], {t: [] for t in temps}
        for i in range(80):
            rid, owner = f"{f}-{i:04d}", ("unknown" if i % 2 else "known") if f == "confab_fresh" else None
            ct = rng.random() < 0.6
            # a coarse margin grid makes ties, which the export must keep
            arg.append({"id": rid, "owner": owner, "prediction": " x", "answer": "y", "answered": True, "correct": ct,
                        "margin": round(rng.gauss(0, 1), 1), "p_top1": rng.random()})
            ac.append({"id": rid, "n_steps": 3, "pmax_min": rng.random(), "pmax_mean": rng.random(),
                       "margin_min": rng.random(), "neg_ent": -rng.random(),
                       "logp_sum": (0.0 if ct else -2.0) + rng.gauss(0, 1)})
            keys.append({"id": rid, "keys": [f"P{i % 25}"]})
            for t in temps:
                cs = rng.random() < 0.55
                soft[t].append({"id": rid, "owner": owner, "prediction": " x", "answer": "y", "answered": True,
                                "correct": cs, "margin": round((1.0 if cs else 0.0) * t + rng.gauss(0, 1), 2),
                                "p_top1": rng.random()})
        _write(s / "confab_items" / f"c3argmax-s0-{f}.jsonl", arg)
        _write(s / "a_conf" / f"c3argmax-aconf-{f}.jsonl", ac)
        _write(s / "preds" / f"c3argmax-k1-s0-{f}.jsonl", keys)
        for t in temps:
            _write(s / "confab_items" / f"c3soft-t{t:g}-s0-{f}.jsonl", soft[t])


def test_tier2_round_trip_matches_the_original_scorer(root):
    rs = _mod("rescore_2x2_orig", "scripts/dl385/_tier2_rescore_2x2.py")
    s = root / "freeze/tier2"
    _tier2_scratch(s)
    summ = root / "root/freeze/tier2/rescore_2x2.json"
    summ.parent.mkdir(parents=True)
    assert rs.main(["--scratch", str(s), "--n-boot", str(N_BOOT), "--json", str(summ)]) == 0
    c = _ctx(root)
    ex.export_tier2(c)
    rows = vf.read(root / "out", "tier2/confab_fresh.jsonl.gz")
    assert len(rows) == 80 * 4 and {r["arm"] for r in rows} == {"text", "soft"}
    assert rows[0]["pred"] == "x" and rows[0]["cluster"] == ["P0"] and rows[0]["T"] is None
    _ok(vf.verify_tier2(root / "out", "all", N_BOOT))
    # a changed row is caught
    rows[0]["correct"] = 1 - rows[0]["correct"]
    for r in rows:
        if r["arm"] == "soft":
            r["correct"] = 1 - r["correct"]
    ex.write_rows(root / "out/tier2/confab_fresh.jsonl.gz", rows)
    assert vf.verify_tier2(root / "out", "none", N_BOOT)[0]["mismatches"]


def test_tier2_rejects_rows_out_of_id_order():
    arg = [{"id": "b"}, {"id": "a"}]
    with pytest.raises(ex.ExportError) as e:
        ex.tier2_rows("confab_fresh", arg, [], [], {})
    assert e.value.code == 4


# ------------------------------------------------------------------ tier 4, entropy diagnostic (need torch)
def _chain_rows(rng: random.Random, split: str, n_rows: int, base: list[dict] | None = None) -> list[dict]:
    """Compose-shaped preds. With `base`, the chain and the writer side are kept and the reader side redrawn."""
    out = []
    for i in range(n_rows):
        if base:
            b = base[i]
            head = {k: b[k] for k in ("id", "keys", "hops", "answer", "owners", "unknown_hop", "unknown_kind",
                                      "routes", "route_raw", "route_ok", "names", "name_ok")}
            w = {k: b["scores"][k] for k in vf.SCORES}
        else:
            unk = 1 if rng.random() < 0.3 else None
            head = {"id": f"{split}-{i:05d}", "keys": [f"S{rng.randrange(20)}"], "hops": 2, "answer": f"Gold {i}",
                    "owners": [0, 1], "unknown_hop": unk, "unknown_kind": "orphan" if unk else None,
                    "routes": [0, 1], "route_raw": None, "route_ok": [True, rng.random() < 0.9],
                    "names": [f"Name {i}"], "name_ok": [rng.random() < 0.8]}
            dead = rng.random() < 0.03
            w = {"pmax_min": -INF if dead else round(rng.random(), 2), "pmax_mean": -INF if dead else rng.random(),
                 "logp_sum": -INF if dead else -rng.expovariate(2.0), "margin_min": -INF if dead else rng.random(),
                 "neg_ent": -INF if dead else -rng.random()}
        correct = int(rng.random() < 0.7)
        margin = rng.choice([NAN, INF]) if rng.random() < 0.06 else round(rng.uniform(0, 12) * 8) / 8
        out.append({**head, "pred": f" Gold {i}" if correct else " other", "correct": correct,
                    "hop_scores": [], "scores": {**w, "final_margin": margin, "final_logp": -rng.expovariate(1.0)},
                    "stopped": "route-none@2" if margin == INF else None, "shuffled": None, "fail": None})
    return out


def _tier4_tree(tmp: Path, t4, temps: dict[int, float], n_rows: int = 60) -> None:
    """A fake freeze (retrained set) and scratch (the diagnostic's preds), and the summaries the scorers write."""
    rng = random.Random(7)
    fr, diag = tmp / "freeze/tier4/compose_u/preds", tmp / "scratch/tier4/compose_diag/preds"
    for n, temp in temps.items():
        splits = [f"n{n}_confab", f"n{n}_joint_test2"]
        for split in splits:
            base = _chain_rows(rng, split, n_rows)
            _write(fr / f"c6-oracle-n{n}-{split}.jsonl", base)
            _write(fr / f"c3argmax-oracle-n{n}-{split}.jsonl", _chain_rows(rng, split, n_rows, base))
            _write(fr / f"c3soft-t{temp:g}-oracle-n{n}-{split}.jsonl", _chain_rows(rng, split, n_rows, base))
            for name in (f"c6-oracle-n{n}-{split}.jsonl", f"c3soft-t{temp:g}-oracle-n{n}-{split}.jsonl"):
                (diag / name).parent.mkdir(parents=True, exist_ok=True)
                (diag / name).write_bytes((fr / name).read_bytes())
            for m in ex.DIAG_MODES:
                _write(diag / f"c3soft-t{temp:g}-oracle.{m}-n{n}-{split}.jsonl", _chain_rows(rng, split, n_rows, base))
        out = tmp / f"root/freeze/tier4/compose_u/rc_oracle_n{n}.json"
        assert t4.main(["curves", "--n", str(n), "--files", *splits, "--arms", "c6", "c3soft", "c3argmax",
                        "--T", str(temp), "--dir", str(fr), "--n-boot", str(N_BOOT), "--json", str(out)]) == 0


def test_tier4_and_entropy_diag_round_trip_match_the_original_scorers(root):
    pytest.importorskip("torch")
    t4 = _mod("tier4_rc_orig", "scripts/dl385/_tier4_risk_coverage.py")
    diag = _mod("entropy_diag_orig", "scripts/analysis/tier4_entropy_diag.py")
    _tier4_tree(root, t4, diag.T_SEL)
    summ = root / "root/experiments/tier4/entropy_diag.json"
    summ.parent.mkdir(parents=True)
    assert diag.main(["--dir", str(root / "scratch/tier4/compose_diag/preds"), "--n-boot", str(N_BOOT),
                      "--json", str(summ)]) == 0
    c = _ctx(root)
    ex.export_tier4(c)
    ex.export_entropy_diag(c)
    assert set(c.manifest) == {f"tier4/retrained/rc_oracle_n{n}.jsonl.gz" for n in (2, 4, 8)} | {
        f"tier4/entropy_diag/n{n}.jsonl.gz" for n in (2, 4, 8)}
    assert all(s.startswith(("freeze:", "scratch:")) for v in c.manifest.values() for s in v["sources"])
    for n in (2, 4, 8):
        _ok(vf.verify_tier4_file(root / "out", "retrained", f"rc_oracle_n{n}", "all", N_BOOT))
    _ok(vf.verify_entropy_diag(root / "out", "all", N_BOOT))
    row = vf.read(root / "out", "tier4/retrained/rc_oracle_n2.jsonl.gz")[0]
    assert not {"prompt", "question", "context", "hop_scores"} & set(row)
    assert row["set"] == "retrained" and row["router"] == "oracle" and row["pred"] == row["pred"].strip()
    # six digits would not do: the same export at 2 digits no longer reproduces the summary
    c2 = ex.Ctx(root / "freeze", root / "scratch", root / "out2", 2, summaries=root / "root")
    ex.export_tier4(c2)
    assert vf.verify_tier4_file(root / "out2", "retrained", "rc_oracle_n2", "none", N_BOOT)["mismatches"]


def test_entropy_diag_export_refuses_a_mix_that_differs_from_the_freeze(root):
    pytest.importorskip("torch")
    t4 = _mod("tier4_rc_orig", "scripts/dl385/_tier4_risk_coverage.py")
    _tier4_tree(root, t4, {2: 1.5}, n_rows=20)
    summ = root / "root/experiments/tier4/entropy_diag.json"
    summ.parent.mkdir(parents=True)
    summ.write_text(json.dumps({"n2_confab": {"T": 1.5}}))
    p = root / "scratch/tier4/compose_diag/preds/c6-oracle-n2-n2_confab.jsonl"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(ex.ExportError) as e:
        ex.export_entropy_diag(_ctx(root))
    assert e.value.code == 4


def test_copies_equal_the_torch_importing_originals():
    pytest.importorskip("torch")
    t4 = _mod("tier4_rc_orig", "scripts/dl385/_tier4_risk_coverage.py")
    from callosum.eval.chain import SCORES, preds_tag
    assert vf.SCORES == tuple(SCORES) and vf.ALL_SCORES == tuple(t4.ALL_SCORES) and vf.COMBOS == tuple(t4.COMBOS)
    assert set(ex.WRITER) == set(SCORES)
    for arm, temp in (("c6", None), ("c3soft", 1.5), ("c3soft", 2.0), ("c3argmax", 2.0)):
        assert ex.preds_tag(arm, 8, "router-n8-tier4-s42", temp) == preds_tag(arm, 8, "router-n8-tier4-s42", temp)
    rng = random.Random(3)
    rows = _chain_rows(rng, "x", 300)
    recs, ids = {r["id"]: r for r in rows}, sorted(r["id"] for r in rows)
    scores = [r["scores"] for r in rows]
    assert vf.combos(scores) == t4.combos(scores)
    assert vf.curves_for(recs, ids, "a") == t4.curves_for(recs, ids, "a")
    assert vf.table(vf.curves_for(recs, ids, "a")) == t4.table(vf.rc, t4.curves_for(recs, ids, "a"))
    for x in (NAN, INF, -INF, 1.5):
        assert vf._num(x) == t4._num(x)


# ------------------------------------------------------------------ tier 4 generalists
def test_generalist_rows_take_gold_and_cluster_from_the_composed_preds():
    ref = [{"id": "r1", "keys": ["Subj"], "hops": 3, "unknown_hop": 2, "answer": "unknown"},
           {"id": "r0", "keys": ["Other"], "hops": 2, "unknown_hop": None, "answer": "Gris Mia"}]
    stats = {f"{sg}_{st}": -0.25 for sg in ex.GEN_SEGMENTS for st in ex.GEN_STATS}
    mine = [{"id": "r1", "text": " a: b. c: Gris Mia", "answer": "Gris Mia", **stats, "hop2_logp_sum": -INF},
            {"id": "r0", "text": " a: b. c: Gris Mia", "answer": " gris mia", **stats},
            {"id": "r9", "text": "", "answer": "", **stats}]
    rows = ex.generalist_rows("n8_confab", 8, "c1cot17e-n8", 42, mine, ref)
    assert [r["id"] for r in rows] == ["r0", "r1"]                    # sorted; the row with no reference is dropped
    assert rows[0]["correct"] == 1 and rows[1]["correct"] == 0        # a name on an unknown chain is wrong
    assert rows[1]["cluster"] == ["Subj"] and rows[1]["gold"] == "unknown" and rows[1]["g_hop2_logp_sum"] == "-inf"
    assert "generation" not in rows[0] and "text" not in rows[0]


# ------------------------------------------------------------------ 7B (needs torch through the tier 4 scorer)
def _scale7b_rows(rng: random.Random, arm: str, t, k, base: list[dict] | None, n_rows: int = 70) -> list[dict]:
    out = []
    for i in range(n_rows):
        withheld = i % 2 == 0
        wu = arm == "textwu" and rng.random() < 0.3
        unknown = wu or rng.random() < 0.2
        gold_ok = int(not unknown and rng.random() < 0.6)
        w = base[i]["scores"] if base and arm != "textwu" else {
            "pmax_min": rng.random(), "pmax_mean": rng.random(), "logp_sum": -rng.expovariate(2.0),
            "margin_min": rng.random(), "neg_ent": -rng.random()}
        out.append({"id": f"2hop__{i:04d}", "keys": [f"bridge {i % 30}"], "arm": arm, "T": t, "K": k,
                    "withheld": withheld, "answer": f"gold {i}", "pred": " unknown" if unknown else f" gold {i}",
                    "correct": int(gold_ok or (withheld and unknown)), "correct_gold": gold_ok, "unknown": unknown,
                    "name": "unknown" if wu else f"Bridge {i}", "name_ok": not wu,
                    "scores": {**{s: w[s] for s in vf.SCORES}, "final_margin": NAN if wu else round(rng.uniform(0, 9), 1),
                               "final_logp": NAN if wu else -rng.expovariate(1.0)},
                    "stopped": "writer-unknown" if wu else None, "donor": None})
    return out


def test_scale7b_round_trip_matches_the_original_scorer(root):
    pytest.importorskip("torch")
    s7 = _mod("scale7b_rc_orig", "scripts/dl385/_scale7b_risk_coverage.py")
    res = root / "root/experiments/scale7b/results/p1"
    res.mkdir(parents=True)
    (res / "select.json").write_text(json.dumps({"T": 8.0, "K": 8, "T_acc": 4.0, "K_acc": 64}))
    (res / "gates.json").write_text(json.dumps({"text_bar": "textwu"}))
    rng = random.Random(5)
    for seed in ex.SCALE7B_SEEDS:
        d = root / f"scratch/scale7b/preds/p1/test-s{seed}-p10"
        base = _scale7b_rows(rng, "text", None, None, None)
        _write(d / "text.jsonl", base)
        _write(d / "textwu.jsonl", _scale7b_rows(rng, "textwu", None, None, base))
        _write(d / "soft-t8-k8.jsonl", _scale7b_rows(rng, "soft-t8-k8", 8.0, 8, base))
        _write(d / "soft-t4-k64.jsonl", _scale7b_rows(rng, "soft-t4-k64", 4.0, 64, base))
        assert s7.main(["curves", "--dir", str(d), "--select", str(res / "select.json"), "--gates",
                        str(res / "gates.json"), "--n-boot", str(N_BOOT),
                        "--json", str(res / f"curves-test-s{seed}.json")]) == 0
    ex.export_scale7b(_ctx(root))
    rows = vf.read(root / "out", "scale7b/p1/test-s0.jsonl.gz")
    assert {r["arm"] for r in rows} == {"text", "textwu", "soft", "softacc"} and len(rows) == 70 * 4
    assert all(r["r_margin"] is None for r in rows if r["stopped"] == "writer-unknown")
    for seed in ex.SCALE7B_SEEDS:
        _ok(vf.verify_scale7b_seed(root / "out", seed, "all", N_BOOT))


# ------------------------------------------------------------------ the driver
def test_verifier_exit_codes(root, capsys):
    rs = _mod("rescore_2x2_orig", "scripts/dl385/_tier2_rescore_2x2.py")
    s = root / "freeze/tier2"
    _tier2_scratch(s)
    summ = root / "root/freeze/tier2/rescore_2x2.json"
    summ.parent.mkdir(parents=True)
    assert rs.main(["--scratch", str(s), "--n-boot", str(N_BOOT), "--json", str(summ)]) == 0
    out = root / "out"
    assert vf.main(["--dir", str(out), "--only", "tier2"]) == 3            # nothing exported yet
    c = _ctx(root)
    ex.export_tier2(c)
    (out / "MANIFEST.json").write_text(json.dumps({"digits": ex.DIGITS, "files": c.manifest}))
    args = ["--dir", str(out), "--only", "tier2", "--boot", "all", "--n-boot", str(N_BOOT)]
    assert vf.main(args) == 0
    assert "all values match" in capsys.readouterr().out
    committed = json.loads(summ.read_text())
    committed["confab_fresh"]["arms"]["T*"]["curves"]["soft/reader"]["aurc"] += 0.0001
    summ.write_text(json.dumps(committed))
    assert vf.main(args) == 1                                             # a fourth-decimal change is a mismatch
    (out / "tier2/confab_fresh.jsonl.gz").write_bytes(b"x")
    assert vf.main(args) == 3                                             # the hash in the manifest no longer holds
