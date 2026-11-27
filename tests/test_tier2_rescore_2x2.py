"""scripts/dl385/_tier2_rescore_2x2.py on synthetic tier 2 rows (CPU): the 2x2 at every T, the cross-fit T*, the
combined gates, the report shape and the exit codes. No model is loaded; the inputs are the JSONL files the dl385
pipeline writes under $CALLOSUM_SCRATCH/tier2 (confab_items, a_conf, preds)."""
from __future__ import annotations

import importlib.util
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rescore", ROOT / "scripts/dl385/_tier2_rescore_2x2.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)

N_PERSONS, PER = 30, 2


def _write(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_scratch(s: Path, files=("confab_fresh", "joint_fresh_key"), temps=(0.5, 1, 1.5)) -> None:
    """Text answers right half the time with an uninformative reader margin; A2's logp_sum tracks text correctness.
    Soft rows: at T = 1 and 1.5 the margin tracks correctness (1.5 a little less), at T = 0.5 it is noise."""
    rng = random.Random(1)
    for f in files:
        arg, ac, keys, soft = [], [], [], {t: [] for t in temps}
        for p in range(N_PERSONS):
            for j in range(PER):
                rid, owner = f"{f}-{p}-{j}", "unknown" if p % 2 and f == "confab_fresh" else "known"
                ct = rng.random() < 0.5
                arg.append({"id": rid, "owner": owner, "prediction": "x", "answer": "y", "answered": True,
                            "correct": ct, "margin": rng.gauss(0, 1), "p_top1": rng.random()})
                ac.append({"id": rid, "n_steps": 3, "pmax_min": 0.5, "pmax_mean": 0.6, "margin_min": 0.1,
                           "neg_ent": -1.0, "logp_sum": (0.0 if ct else -3.0) + rng.gauss(0, 0.5)})
                keys.append({"id": rid, "keys": [f"P{p}"]})
                for t in temps:
                    cs = rng.random() < 0.6
                    sig = {0.5: 0.0, 1: 3.0, 1.5: 2.0}[t]
                    soft[t].append({"id": rid, "owner": owner, "prediction": "x", "answer": "y", "answered": True,
                                    "correct": cs, "margin": (sig if cs else 0.0) + rng.gauss(0, 1),
                                    "p_top1": rng.random()})
        _write(s / "confab_items" / f"c3argmax-s0-{f}.jsonl", arg)
        _write(s / "a_conf" / f"c3argmax-aconf-{f}.jsonl", ac)
        _write(s / "preds" / f"c3argmax-k1-s0-{f}.jsonl", keys)
        for t in temps:
            _write(s / "confab_items" / f"c3soft-t{t:g}-s0-{f}.jsonl", soft[t])


def test_end_to_end_report(tmp_path):
    make_scratch(tmp_path)
    out = tmp_path / "r.json"
    assert rs.main(["--scratch", str(tmp_path), "--n-boot", "50", "--json", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert set(rep) == {"confab_fresh", "joint_fresh_key"}
    cf = rep["confab_fresh"]
    assert cf["n"] == N_PERSONS * PER and cf["temps"] == [0.5, 1, 1.5]
    assert set(cf["sweep"]) == {"0.5", "1", "1.5"} and set(cf["arms"]) == {"T*", "0.5", "1", "1.5"}
    for arm in cf["arms"].values():
        assert set(arm["curves"]) == set(rs.ARMS)
        for n in rs.ARMS:
            lo, hi = arm["aurc_ci"][n]
            assert lo <= hi and set(arm["curves"][n]["sel_acc"]) == {str(c) for c in rs.rc.COVERAGES}
        for a_, b_ in arm["pairs"]:
            assert f"{a_} - {b_}" in arm["aurc_ci"]
    # confab_fresh: T* cross-fit per fold; both folds see T = 1 as the best-calibrated soft channel
    assert cf["t_star"]["folds"] == [1, 1]
    # joint_fresh_key: T* chosen on confab_fresh, a disjoint file
    assert rep["joint_fresh_key"]["t_star"]["t"] == 1 and "confab_fresh" in rep["joint_fresh_key"]["t_star"]["method"]


def test_gates_order_as_built(tmp_path):
    make_scratch(tmp_path, files=("confab_fresh",))
    d = rs.load(tmp_path, "confab_fresh")
    cv = rs.summarise(rs.curves_at(d, d["ids"], d["soft"][1]))
    assert cv["text/writer"]["aurc"] < cv["text/reader"]["aurc"]  # A2's confidence is informative, B2's margin is not
    assert cv["soft/reader"]["aurc"] < cv["soft/writer"]["aurc"]  # soft correctness is independent of A2 here
    noise = rs.summarise(rs.curves_at(d, d["ids"], d["soft"][0.5]))
    assert cv["soft/reader"]["aurc"] < noise["soft/reader"]["aurc"]
    for n in rs.ARMS:
        assert cv[n]["acc"] == cv[n]["sel_acc"]["1.0"]


def test_cross_fit_partitions_by_person(tmp_path):
    make_scratch(tmp_path, files=("confab_fresh",))
    d = rs.load(tmp_path, "confab_fresh")
    rows, ts = rs.cross_fit(d, d["ids"])
    assert set(rows) == set(d["ids"]) and all(t in d["soft"] for t in ts)
    for i in d["ids"]:
        assert rows[i] is d["soft"][ts[0]][i] or rows[i] is d["soft"][ts[1]][i]


def test_combo_logp_clamps_p_top1(tmp_path):
    make_scratch(tmp_path, files=("confab_fresh",))
    d = rs.load(tmp_path, "confab_fresh")
    i0 = d["ids"][0]
    d["arg"][i0]["p_top1"] = 0.0
    s, _ = rs.curves_at(d, d["ids"], d["soft"][1])["text/combo_logp"]
    assert math.isclose(s[0], d["ac"][i0]["logp_sum"] + math.log(1e-12))
    s1, _ = rs.curves_at(d, d["ids"], d["soft"][1])["soft/combo_logp"]
    assert math.isclose(s1[1], d["ac"][d["ids"][1]]["logp_sum"] + math.log(d["soft"][1][d["ids"][1]]["p_top1"]))


def test_missing_inputs_exit_3(tmp_path):
    assert rs.main(["--scratch", str(tmp_path), "--n-boot", "5"]) == 3
    make_scratch(tmp_path)
    (tmp_path / "a_conf" / "c3argmax-aconf-joint_fresh_key.jsonl").unlink()
    assert rs.main(["--scratch", str(tmp_path), "--n-boot", "5"]) == 3
    assert rs.main(["--scratch", str(tmp_path), "--files", "confab_fresh", "--n-boot", "5"]) == 0
    assert (tmp_path / "rescore_2x2.json").is_file()  # the default --json path
