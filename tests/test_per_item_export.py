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


# ------------------------------------------------------------------ added 2026-11-30: T selection, 7B cal and ladder
def test_fnum2_keeps_a_double_and_rounds_a_float32():
    import struct
    f32 = struct.unpack("f", struct.pack("f", 0.1))[0]
    assert ex.fnum2(f32) == ex.fnum(f32) and ex.fnum2(0.9999999999123456) == 0.9999999999123456
    assert ex.fnum2(NAN) is None and ex.fnum2(INF) == "inf" and ex.fnum2(None) is None


def test_tier4_tsel_round_trip_matches_select_t(root):
    pytest.importorskip("torch")
    t4 = _mod("tier4_rc_orig", "scripts/dl385/_tier4_risk_coverage.py")
    rng = random.Random(11)
    for spec_set, sub in ex.TIER4_SETS.items():
        d = root / "freeze/tier4" / sub
        for n in ex.TIER4_NS:
            split = f"n{n}_conf_val"
            base = _chain_rows(rng, split, 50)
            for t in ex.TSEL_TEMPS:
                _write(d / "preds" / f"c3soft-t{t:g}-oracle-n{n}-{split}.jsonl", _chain_rows(rng, split, 50, base))
            assert t4.main(["select-t", "--n", str(n), "--dir", str(d / "preds"), "--out-t", str(d / f"T_n{n}.json")]) == 0
            if spec_set == "original":
                for t in ex.TSEL_EXT:
                    _write(d / "tsweep/preds" / f"c3soft-t{t:g}-oracle-n{n}-{split}.jsonl", _chain_rows(rng, split, 50, base))
                assert t4.main(["select-t", "--n", str(n), "--dir", str(d / "tsweep/preds"), "--T", "3", "4",
                                "--out-t", str(d / f"tsweep/T34_n{n}.json")]) == 0
            best = json.loads((d / f"T_n{n}.json").read_text())["T"]
            summ = root / "root/freeze/tier4" / sub / f"rc_oracle_n{n}.json"
            summ.parent.mkdir(parents=True, exist_ok=True)
            summ.write_text(json.dumps({f"n{n}_confab": {"T": best}}))
    c = _ctx(root)
    ex.export_tier4_tsel(c)
    assert "tier4/tsel.json" in c.tables and len(c.manifest) == 6
    rows = vf.read(root / "out", "tier4/original/tsel_n8.jsonl.gz")
    assert sorted({r["T"] for r in rows}) == [0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0] and len(rows) == 50 * 7
    _ok(vf.verify_tier4_tsel(root / "out", "all", N_BOOT))
    summ = root / "root/freeze/tier4/compose_u/rc_oracle_n8.json"
    summ.write_text(json.dumps({"n8_confab": {"T": 9.0}}))
    assert vf.verify_tier4_tsel(root / "out", "all", N_BOOT)[0]["mismatches"]     # a different committed T is seen


def _scale7b_pair(root: Path, s7, pair: str, rng: random.Random, grid, sel_arm: str, test: bool) -> None:
    """One pair's cal split (the grid, the precondition arms, the writer's records), its select.json and gates.json
    from the original scorer, and optionally its three test seeds."""
    res = root / "root/experiments/scale7b/results" / pair
    res.mkdir(parents=True, exist_ok=True)
    d = root / f"scratch/scale7b/preds/{pair}/cal-s0-p10"
    base = _scale7b_rows(rng, "text", None, None, None)
    _write(d / "text.jsonl", base)
    wu = _scale7b_rows(rng, "textwu", None, None, base)
    _write(d / "textwu.jsonl", wu)
    for a in ("argmax", "c6o", "c2", "cb", "shuftext", "c1ctx"):
        _write(d / f"{a}.jsonl", _scale7b_rows(rng, a, None, None, base))
    for t, k in grid:
        for kind in ("soft", "shufsoft"):
            _write(d / f"{kind}-t{t:g}-k{k}.jsonl", _scale7b_rows(rng, f"{kind}-t{t:g}-k{k}", float(t), k, base))
    w = root / f"scratch/scale7b/writer/{pair}/cal-s0-p10"
    _write(Path(f"{w}.plain.jsonl"), [{"id": r["id"], "name_ok": r["name_ok"], "withheld": r["withheld"]} for r in base])
    _write(Path(f"{w}.wu.jsonl"), [{"id": r["id"], "unknown": r["stopped"] == "writer-unknown", "withheld": r["withheld"]}
                                   for r in wu])
    assert s7.main(["select-t", "--dir", str(d), "--out", str(res / "select.json")]) == 0
    assert s7.main(["gates", "--dir", str(d), "--writer", str(w), "--select", str(res / "select.json"),
                    "--out", str(res / "gates.json")]) in (0, 4)
    sel = json.loads((res / "select.json").read_text())
    for seed in ex.SCALE7B_SEEDS if test else ():
        dt = root / f"scratch/scale7b/preds/{pair}/test-s{seed}-p10"
        tb = _scale7b_rows(rng, "text", None, None, None)
        _write(dt / "text.jsonl", tb)
        _write(dt / "textwu.jsonl", _scale7b_rows(rng, "textwu", None, None, tb))
        for t, k in {(sel["T"], sel["K"]), (sel["T_acc"], sel["K_acc"])}:
            _write(dt / f"soft-t{t:g}-k{k}.jsonl", _scale7b_rows(rng, f"soft-t{t:g}-k{k}", t, k, tb))
        assert s7.main(["curves", "--dir", str(dt), "--select", str(res / "select.json"), "--gates",
                        str(res / "gates.json"), "--n-boot", str(N_BOOT),
                        "--json", str(res / f"curves-test-s{seed}.json")]) == 0


def test_scale7b_cal_and_ladder_round_trip_match_the_original_scorer(root):
    pytest.importorskip("torch")
    s7 = _mod("scale7b_rc_orig", "scripts/dl385/_scale7b_risk_coverage.py")
    rng = random.Random(13)
    grid = [(0.5, 8), (0.5, 64), (6, 8), (6, 64)]
    for pair in ex.SCALE7B_CAL:
        _scale7b_pair(root, s7, pair, rng, grid, "soft", test=pair in ex.SCALE7B_LADDER)
    c = _ctx(root)
    ex.export_scale7b_cal(c)
    ex.export_scale7b_ladder(c)
    rows = vf.read(root / "out", "scale7b/r06/cal-s0.jsonl.gz")
    assert len(rows) == 70 * (len(ex.SCALE7B_CAL_ARMS) + len(grid) + 1) and {r["split"] for r in rows} == {"cal"}
    assert len([r for r in rows if r["arm"] == "shufsoft"]) == 70 and not [r for r in rows if r["arm"] == "c1ctx"]
    assert not any("/" in str(v) for v in c.manifest["scale7b/r06/cal-s0.jsonl.gz"]["sources"] if str(v).startswith("/"))
    for pair in ex.SCALE7B_CAL:
        _ok(vf.verify_scale7b_cal(root / "out", pair, "all", N_BOOT))
    for pair in ex.SCALE7B_LADDER:
        for seed in ex.SCALE7B_SEEDS:
            res = vf.verify_scale7b_seed(root / "out", seed, "all", N_BOOT, pair)
            assert res["name"] == "scale7b ladder"
            _ok(res)
    g = root / "root/experiments/scale7b/results/r4/gates.json"
    want = json.loads(g.read_text())
    want["gates"]["P-a"]["value"] = round(want["gates"]["P-a"]["value"] + 0.001, 4)
    g.write_text(json.dumps(want))
    assert vf.verify_scale7b_cal(root / "out", "r4", "all", N_BOOT)["mismatches"]


# ------------------------------------------------------------------ two-way inhibition (the original needs torch)
def _inh_tree(d: Path, rng: random.Random, n: int = 80) -> None:
    people = [f"Person {i}" for i in range(n // 2)]

    def head(split: str, i: int, kind: str) -> dict:
        return {"id": f"{split}-{i:05d}", "keys": [people[i % len(people)]], "kind": kind, "answer": f"Gold {i}"}

    def ans(i: int, p: float) -> dict:
        ok = int(rng.random() < p)
        return {"pred": f" Gold {i}" if ok else rng.choice([" other", " unknown"]), "correct": ok,
                "margin": rng.choice([round(rng.uniform(0, 12) * 4) / 4, rng.uniform(0, 12)])}

    arms = ["R0", "R1", "R2", "R3", "R-pick", "R-hard", "R-hide", "R-oracle", "R3-emb", "R3-signed",
            *(f"R-shuf-s{k}" for k in vf.INH_SHUF)]
    for split in ex.INH_R_SPLITS:
        kinds = ["known", "unknown"] if split == "confab_fresh" else [split.split("_")[0]]
        heads = [head(split, i, kinds[i % len(kinds)]) for i in range(n)]
        conf = [{"logp_sum": -rng.expovariate(2.0), "pmax_min": rng.random()} for _ in range(n)]
        for a in arms:
            _write(d / "preds" / f"{a}-{split}.jsonl",
                   [{**h, **ans(i, 0.5 + 0.03 * arms.index(a)), "w": rng.random(), "src": "write", "forced": False,
                     "g_a": rng.random(), "g_b": rng.random(), **conf[i]} for i, h in enumerate(heads)])
        _write(d / "text" / f"{split}.jsonl", [{**h, **ans(i, 0.6), "a_text": f"Name {i}"} for i, h in enumerate(heads)])
        if split != "confab_fresh":
            r0 = [json.loads(x) for x in (d / "preds" / f"R0-{split}.jsonl").read_text().splitlines()]
            _write(d / "landmarks" / f"{split}-t0.5.jsonl",
                   [{**h, "T": 0.5, "write": {"pred": r["pred"], "correct": r["correct"]}, "hide": None, "c_a": {}}
                    for h, r in zip(heads, r0)])
    for split, kind in (("joint_val_key", "joint"), ("dis_train", "dis")):
        heads = [head(split, i, kind) for i in range(n)]
        hide = [{**ans(i, 0.9 if kind == "dis" else 0.1), "logp": -rng.random()} for i in range(n)]
        for t in ex.INH_SEL_T:
            _write(d / "signals" / f"{split}-t{t:g}.jsonl",
                   [{**h, "T": t, "write": {**ans(i, 0.9 if kind == "joint" else 0.4), "logp": -rng.random()},
                     "hide": hide[i], "c_a": {"name": f"Name {i}", "name_ok": 1, **{s: rng.random() for s in ex.WRITER}}}
                    for i, h in enumerate(heads)])
    for sub, splits in (("", ("a_id_test", "b_id_test", "confab_test")), ("tier4-orig/", ("d0_id_test", "d1_id_test")),
                        ("tier4-u/", ("d0_id_test", "d1_id_test"))):
        for split in splits:
            heads = [{**head(split, i, "joint"), "owner": "ab"[i % 2]} for i in range(n)]
            for j, a in enumerate(["P0", "P-self", "P2", "P-wta", "P-oracle", "A-alone", *(f"P-shuf-s{k}" for k in vf.INH_SHUF)]):
                _write(d / sub / "peer/preds" / f"{a}-{split}.jsonl",
                       [{**{k: v for k, v in h.items() if k != "kind"}, **ans(i, 0.5 + 0.04 * j), "logp": -rng.random(),
                         "wa": 0.5, "wb": 0.5} for i, h in enumerate(heads)])
    for sub, (_, splits) in zip(("", "tier4-orig/", "tier4-u/"), ex.INH_SEL_PEER.values()):
        for split in splits:
            _write(d / sub / "alone" / f"{split}.jsonl",
                   [{**head(split, i, "joint"), "owner": "ab"[i % 2],
                     "a": {**ans(i, 0.5), "logp": -rng.random()}, "b": {**ans(i, 0.5), "logp": -rng.random()}}
                    for i in range(n)])


def test_inhibition_round_trip_matches_the_original_analysis(root):
    pytest.importorskip("torch")
    an = _mod("tier2_inhibition_orig", "scripts/analysis/tier2_inhibition.py")
    from callosum.eval import inhibition as inh
    rng = random.Random(17)
    xs, ys = [rng.choice([NAN, 1.0, 2.0, rng.random()]) for _ in range(60)], [rng.choice([1.0, rng.random()]) for _ in range(40)]
    assert abs(vf.inh_auc(xs, ys) - inh.auc(xs, ys)) < 1e-12 and vf.inh_auc([], ys) is None
    assert vf.inh_derangement(50, 2) == inh.derangement(50, 2) and vf.INH_SHUF == tuple(inh.SHUF_SEEDS)
    assert vf.INH_LANDMARKS == an.LANDMARKS and vf.INH_POSITIVE == an.POSITIVE
    d, res = root / "scratch/tier2/inhibition", root / "root/experiments/tier2/inhibition"
    _inh_tree(d, rng)
    assert an.main(["qgates", "--dir", str(d), "--out", str(d / "qgates.json")]) in (0, 4, 5, 6)
    res.mkdir(parents=True)
    (res / "qgates.json").write_text((d / "qgates.json").read_text())
    sig = {t: {s: [json.loads(x) for x in (d / "signals" / f"{s}-t{t:g}.jsonl").read_text().splitlines()]
               for s in ex.INH_SEL_SPLITS} for t in ex.INH_SEL_T}
    jt = {f"{t:g}": round(sum(sum(r["write"]["correct"] for r in rows) / len(rows) for rows in v.values()) / 2, 4)
          for t, v in sig.items()}
    best = max(sorted(jt, key=float), key=lambda t: jt[t])
    (res / "select.json").write_text(json.dumps({"chain": {"T": float(best), "T_scores_J_sel_R0": jt,
                                                           "n": {s: 80 for s in ex.INH_SEL_SPLITS}}}))
    assert an.main(["report", "--dir", str(d), "--select", str(res / "select.json"), "--n-boot", str(N_BOOT),
                    "--out", str(res / "summary.json")]) == 0
    for s in ("orig", "u"):
        assert an.main(["peer", "--dir", str(d / f"tier4-{s}"), "--pool", "d0_id_test", "d1_id_test", "--sel",
                        "d0_inline_test", "d1_inline_test", "--n-boot", str(N_BOOT),
                        "--out", str(res / f"tier4_p_{s}.json")]) == 0
    assert "part_p" in json.loads((res / "summary.json").read_text())
    ex.export_inhibition(_ctx(root))
    rows = vf.read(root / "out", "tier2/inhibition/part_r.jsonl.gz")
    assert {"text", "R0", "R3"} <= {r["arm"] for r in rows} and not any("a_text" in r for r in rows)
    if json.loads((res / "qgates.json").read_text())["T"] != float(best):   # the report reads the gates at --T 0.5
        (res / "select.json").write_text(json.dumps({"chain": {"T": 0.5, "T_scores_J_sel_R0": jt,
                                                               "n": {s: 80 for s in ex.INH_SEL_SPLITS}}}))
    for part in ("r", "p", "tier4_orig", "tier4_u"):
        for mode in ("all", "none"):
            res_ = vf.verify_inhibition(root / "out", part, mode, N_BOOT)
            bad = [m for m in res_["mismatches"] if not m.startswith("select.T:")]
            assert res_["values"] > 0 and not bad, bad[:5]
    want = json.loads((res / "summary.json").read_text())
    want["stats"]["J:R3-R0"]["lo"] += 0.0001
    (res / "summary.json").write_text(json.dumps(want))
    assert vf.verify_inhibition(root / "out", "r", "all", N_BOOT)["mismatches"]
    assert not [m for m in vf.verify_inhibition(root / "out", "r", "none", N_BOOT)["mismatches"]
                if not m.startswith("select.T:")]


def test_inhibition_export_refuses_rows_out_of_id_order():
    rows = [{"id": "b", "keys": ["p"], "answer": "x", "pred": "x", "correct": 1, "margin": 1.0},
            {"id": "a", "keys": ["p"], "answer": "x", "pred": "x", "correct": 1, "margin": 1.0}]
    with pytest.raises(ex.ExportError):
        ex.inhibition_r_rows("s", {"R0": rows})


# ------------------------------------------------------------------ N-best (tier4_nbest.py is torch-free; the
# tier 4 summary the composed arms are exported from is not)
def test_nbest_round_trip_matches_the_original_analysis(root):
    pytest.importorskip("torch")
    t4 = _mod("tier4_rc_orig", "scripts/dl385/_tier4_risk_coverage.py")
    an = _mod("tier4_nbest_orig", "scripts/analysis/tier4_nbest.py")
    assert ex.NBEST_T == an.T_SEL and ex.NBEST_KS == tuple(an.KS) and ex.NBEST_SEEDS == tuple(an.SEEDS)
    rng = random.Random(19)
    fr, nd = root / "freeze/tier4/compose_u/preds", root / "scratch/tier4/compose_nbest/preds"

    def nbest(base: list[dict], k: int, alt) -> list[dict]:
        out = _chain_rows(rng, "x", len(base), base)
        for i, r in enumerate(out):
            rank = rng.choice([0, 0, 0, 1, 2, None])
            cands = [f"Cand {i}-{j}" for j in range(3)]
            w = rng.choice([1 - 1e-12 * rng.random(), rng.random()])
            r["scores"]["nbest_w1"] = 1.0 if k == 1 else w
            r["nbest"] = None if i % 23 == 0 else {
                "k": k, "cands": [{"name": c, "logp": -float(j) - rng.random(), "n_tokens": 2} for j, c in enumerate(cands)],
                "used": cands[:1] + [f"Alt {rng.randrange(9)}" for _ in range(k - 1)] if alt is not None else cands[:k],
                "w": [w], "gold": None if i % 11 == 0 else f"Bridge {i}", "gold_rank": None if i % 11 == 0 else rank,
                "shuffled": None if alt is None else True, "post": None}
        return out

    for n, temp in ex.NBEST_T.items():
        splits = [f"n{n}_confab", f"n{n}_joint_test2", f"n{n}_joint_test3"]
        for split in splits:
            base = _chain_rows(rng, split, 60)
            for stem, rows in ((f"c6-oracle-n{n}", base), (f"c3argmax-oracle-n{n}", _chain_rows(rng, split, 60, base)),
                               (f"c3soft-t{temp:g}-oracle-n{n}", _chain_rows(rng, split, 60, base))):
                _write(fr / f"{stem}-{split}.jsonl", rows)
                _write(nd / f"{stem}-{split}.jsonl", rows)
            for k in ex.NBEST_KS:
                for m in ex.NBEST_MODES:
                    _write(nd / f"nbest-{m}-k{k}-oracle-n{n}-{split}.jsonl", nbest(base, k, None))
                    for s in ex.NBEST_SEEDS if split.endswith("_confab") else ():
                        _write(nd / f"nbest-{m}-k{k}-shufalt{s}-oracle-n{n}-{split}.jsonl", nbest(base, k, s))
            if split.endswith("_confab"):
                _write(nd / f"nbest-k1-oracle-n{n}-{split}.jsonl", nbest(base, 1, None))
        for suffix in ex.NBEST_PRE:
            _write(nd / f"nbest-k1-oracle-n{n}-n{n}_{suffix}.jsonl", nbest(_chain_rows(rng, f"n{n}_{suffix}", 60), 1, None))
        out = root / f"root/freeze/tier4/compose_u/rc_oracle_n{n}.json"
        assert t4.main(["curves", "--n", str(n), "--files", *splits, "--arms", "c6", "c3soft", "c3argmax",
                        "--T", str(temp), "--dir", str(fr), "--n-boot", "2", "--json", str(out)]) == 0
    res = root / "root/experiments/tier4"
    assert an.main(["pre", "--dir", str(nd), "--json", str(res / "nbest_pre.json")]) in (0, 4)
    assert an.main(["main", "--dir", str(nd), "--pre-json", str(res / "nbest_pre.json"), "--n-boot", str(N_BOOT),
                    "--json", str(res / "nbest.json")]) == 0
    c = _ctx(root)
    ex.export_tier4(c)
    ex.export_nbest(c)
    rows = vf.read(root / "out", "tier4/nbest/oracle_n8.jsonl.gz")
    assert {r["arm"] for r in rows} == {"nbest-k1", "nbest-marginal", "nbest-embed", "nbest-text"}
    assert all(("cands" in r) == (r["arm"] == "nbest-k1") for r in rows) and "T" not in rows[0]
    for k in ex.NBEST_KS:
        for mode in ("all", "none"):
            _ok(vf.verify_nbest(root / "out", k, mode, N_BOOT))
    want = json.loads((res / "nbest.json").read_text())
    want["oracle"]["3"]["8"]["diff"]["marginal - c3soft"]["point"] += 0.00001
    (res / "nbest.json").write_text(json.dumps(want))
    assert vf.verify_nbest(root / "out", 3, "none", N_BOOT)["mismatches"]
    (nd / "c6-oracle-n2-n2_confab.jsonl").write_text("{}\n")           # no longer the freeze's rows
    with pytest.raises(ex.ExportError):
        ex.export_nbest(_ctx(root))
