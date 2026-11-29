"""E1's runner plan and analysis decision logic on hand-built predictions (no model, CPU): the unit plan and the
resume check of `scripts/dl385/_tier4_nbest.py`; the precondition's threshold, H-N2's eligible rows and the four
verdicts of `scripts/analysis/tier4_nbest.py`; its AURC and bootstrap against `_tier2_risk_coverage`; an end-to-end
run over preds files written by hand."""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod   # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def run():
    return _mod("t4nbest_run", "scripts/dl385/_tier4_nbest.py")


@pytest.fixture(scope="module")
def an():
    return _mod("t4nbest_an", "scripts/analysis/tier4_nbest.py")


@pytest.fixture(scope="module")
def rc2():
    return _mod("rc2_ref", "scripts/dl385/_tier2_risk_coverage.py")


def rec(i, correct=1, margin=1.0, logp=-0.1, unknown_hop=None, gold_rank=0, subject=None, name_ok=None, w1=0.9,
        shuffled=None, k=3):
    names = [f"cand{j}" for j in range(3)]
    return {"id": f"row{i:04d}", "keys": [subject or f"S{i}"], "hops": 2, "answer": "A", "pred": "A" if correct else "B",
            "correct": int(correct), "unknown_hop": unknown_hop, "names": [names[0]],
            "name_ok": [gold_rank == 0] if name_ok is None else name_ok,
            "scores": {"final_margin": margin, "logp_sum": logp, "final_logp": -0.2, "nbest_w1": w1},
            "nbest": {"k": k, "cands": [{"name": x, "logp": -j, "n_tokens": 1} for j, x in enumerate(names)],
                      "used": names[:k], "w": [w1, 1 - w1][:k], "gold": "G", "gold_rank": gold_rank,
                      "shuffled": shuffled, "post": None}}


# ---------------------------------------------------------------- the runner's plan


def test_plan_units_main_and_pre(run):
    u = run.plan_units(8, "main", ["oracle", "router-n8-tier4-s42"], ["n8_confab", "n8_joint_test3"], [2, 3],
                       [0, 1, 2], ["confab", "joint_test2"], ["c6", "c3argmax", "c3soft"], 2.0)
    assert len(u) == 2 * 2 * 4
    first = u[:4]
    assert [x.kind for x in first] == ["ref", "ref", "ref", "nbest"]
    assert [x.stems for x in first[:3]] == [["c6-oracle-n8"], ["c3argmax-oracle-n8"], ["c3soft-t2-oracle-n8"]]
    assert len(first[3].stems) == 25 and "nbest-marginal-k3-shufalt2-oracle-n8" in first[3].stems
    assert first[3].stems[0] == "nbest-k1-oracle-n8"
    by = {(x.router, x.file): x for x in u if x.kind == "nbest"}
    assert len(by["oracle", "n8_joint_test3"].stems) == 7                 # not a shuffle file
    assert len(by["router-n8-tier4-s42", "n8_confab"].stems) == 7         # shuffles under oracle routing only
    assert not any("shufalt" in s for s in by["router-n8-tier4-s42", "n8_confab"].stems)
    pre = run.plan_units(4, "pre", ["oracle"], ["n4_conf_val", "n4_joint_val"], [2, 3], [0, 1, 2], ["confab"],
                         ["c6"], None)
    assert [(x.kind, x.stems) for x in pre] == [("nbest", ["nbest-k1-oracle-n4"])] * 2


def test_done_needs_every_file_complete(run, tmp_path):
    u = run.plan_units(2, "pre", ["oracle"], ["f"], [2, 3], [], [], [], None)[0]
    assert not run.done(u, tmp_path, 3)
    p = u.paths(tmp_path)[0]
    p.write_text("{}\n{}\n")
    assert not run.done(u, tmp_path, 3)       # a partial file is redone
    p.write_text("{}\n{}\n{}\n")
    assert run.done(u, tmp_path, 3)


def test_print_needs_no_gpu_and_lists_missing(run, capsys, tmp_path):
    rc = run.main(["--n", "2", "--print", "--data", str(tmp_path), "--specs", str(tmp_path / "s{k}"), "--T", "1.5",
                   "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out
    assert rc == 0 and "MISSING" in out and "device=cuda:0" in out and "12 units" in out
    assert run.main(["--n", "2", "--data", str(tmp_path), "--specs", str(tmp_path / "s{k}"), "--T", "1.5",
                     "--out", str(tmp_path / "o")]) == 3
    with pytest.raises(SystemExit):
        run.main(["--n", "2", "--mode", "pre", "--routers", "router-n2-tier4-s42", "--print"])


# ---------------------------------------------------------------- precondition


def _pre_recs(wrong, hits_rank1=0, hits_rank2=0, right=50):
    recs = [rec(i) for i in range(right)]
    recs += [rec(1000 + i, gold_rank=None) for i in range(wrong - hits_rank1 - hits_rank2)]
    recs += [rec(2000 + i, gold_rank=1) for i in range(hits_rank1)]
    recs += [rec(3000 + i, gold_rank=2) for i in range(hits_rank2)]
    return recs


def test_precondition_threshold(an):
    ok = an.precondition({2: _pre_recs(100, 2, 1), 4: [], 8: []}, 3)
    assert ok["wrong"] == 100 and ok["hit"] == 3 and ok["rate"] == 0.03 and ok["ok"]
    assert ok["rows"] == 150
    low = an.precondition({2: _pre_recs(100, 2, 0)}, 3)
    assert low["rate"] == 0.02 and not low["ok"]
    # k = 2 counts candidate 2 only
    k2 = an.precondition({2: _pre_recs(100, 2, 1)}, 2)
    assert k2["hit"] == 2 and not k2["ok"]
    # pooled over N: 1/40 + 3/60 = 4/100
    pooled = an.precondition({2: _pre_recs(40, 1), 8: _pre_recs(60, 3)}, 3)
    assert pooled["rate"] == 0.04 and pooled["ok"] and pooled["per_n"]["2"]["rate"] == 0.025
    # no row with a wrong top candidate: not met
    none = an.precondition({2: _pre_recs(0)}, 3)
    assert none["rate"] is None and not none["ok"]


def test_precondition_skips_rows_without_a_true_bridge(an):
    recs = _pre_recs(10, 1)
    stopped = rec(9000)
    stopped["nbest"] = None
    nogold = rec(9001, gold_rank=None)
    nogold["nbest"]["gold"] = None
    out = an.precondition({2: [*recs, stopped, nogold]}, 3)
    assert out["rows"] == 60 and out["wrong"] == 10 and out["hit"] == 1
    # the descriptive variant: rows whose earlier handoffs were right
    three = rec(9002, gold_rank=None, name_ok=[False, False])
    out = an.precondition({2: [*recs, three]}, 3)
    assert out["wrong"] == 11 and out["wrong_prior_ok"] == 10 and out["rate_prior_handoffs_right"] == 0.1


# ---------------------------------------------------------------- H-N2


def test_recovery_rows_and_rate(an):
    rows = [rec(0, correct=1, gold_rank=1), rec(1, correct=0, gold_rank=1), rec(2, correct=1, gold_rank=2),
            rec(3, correct=1, gold_rank=0),                      # the top candidate is right: not eligible
            rec(4, correct=0, gold_rank=None),                   # the true bridge is not a candidate
            rec(5, correct=1, gold_rank=1, unknown_hop=2)]       # not a known chain
    others = {"c3argmax": {r["id"]: {**r, "correct": 0} for r in rows}}
    r3 = an.recovery(rows, 3, others)
    assert r3["eligible"] == 3 and r3["recovered"] == 2 and r3["rate"] == pytest.approx(2 / 3)
    assert r3["acc_c3argmax"] == 0.0
    r2 = an.recovery(rows, 2)
    assert r2["eligible"] == 2 and r2["recovered"] == 1                   # candidate 3 is outside the top 2
    pooled = an.pool_recovery({2: r3, 8: an.recovery([rec(7, correct=0, gold_rank=1)], 3)}, n_boot=50)
    assert pooled["eligible"] == 4 and pooled["recovered"] == 2 and pooled["rate"] == 0.5
    assert pooled["per_n"]["8"] == {"eligible": 1, "recovered": 0, "rate": 0.0}
    empty = an.pool_recovery({2: an.recovery([rec(3)], 3)}, n_boot=10)
    assert empty["eligible"] == 0 and empty["rate"] is None and empty["ci"] is None


# ---------------------------------------------------------------- verdicts


def _stats(soft=(-0.02, [-0.03, -0.01]), c6=(-0.05, [-0.07, -0.03]), shuf=(-0.02, [-0.03, -0.005]),
           embed=(0.02, [0.01, 0.03])):
    def one():
        return {"diff": {"marginal - c3soft": {"point": soft[0], "ci": list(soft[1])},
                         "marginal - c6tau": {"point": c6[0], "ci": list(c6[1])},
                         "marginal - shuffled": {"point": shuf[0], "ci": list(shuf[1])},
                         "embed - marginal": {"point": embed[0], "ci": list(embed[1])}}}
    return {n: one() for n in (2, 4, 8)}


RECOV = {"eligible": 12, "recovered": 5, "rate": 5 / 12, "ci": [0.2, 0.7]}


def test_verdicts_as_predicted(an):
    v = an.verdicts(_stats(), RECOV)
    assert v["H-N1"]["holds"] and v["H-N2"]["holds"] and v["H-N3"]["holds"] and not v["H-N4"]["holds"]
    assert v["as_predicted"] == {"H-N1": True, "H-N2": True, "H-N3": True, "H-N4": True}
    assert v["H-N1"]["below_c6tau_every_n_strict"]


def test_h_n1_needs_the_interval_off_zero_at_n8_and_c6tau_at_every_n(an):
    s = _stats()
    s[8]["diff"]["marginal - c3soft"] = {"point": -0.02, "ci": [-0.04, 0.001]}
    v = an.verdicts(s, RECOV)
    assert not v["H-N1"]["holds"] and not v["H-N1"]["below_c3soft_at_headline_n"]
    s = _stats()
    s[2]["diff"]["marginal - c3soft"] = {"point": 0.02, "ci": [0.01, 0.03]}     # N = 2 is not in the C3-soft clause
    assert an.verdicts(s, RECOV)["H-N1"]["holds"]
    s[4]["diff"]["marginal - c6tau"] = {"point": 0.001, "ci": [-0.01, 0.02]}    # above C6-tau at one N
    v = an.verdicts(s, RECOV)
    assert not v["H-N1"]["holds"] and not v["H-N1"]["below_c6tau_every_n"]
    s = _stats()
    s[4]["diff"]["marginal - c6tau"] = {"point": -0.001, "ci": [-0.01, 0.02]}   # below, interval astride zero
    v = an.verdicts(s, RECOV)
    assert v["H-N1"]["holds"] and not v["H-N1"]["below_c6tau_every_n_strict"]


def test_h_n2_threshold_is_a_third(an):
    assert an.verdicts(_stats(), {"eligible": 9, "recovered": 3, "rate": 3 / 9, "ci": None})["H-N2"]["holds"]
    assert not an.verdicts(_stats(), {"eligible": 10, "recovered": 3, "rate": 0.3, "ci": None})["H-N2"]["holds"]
    v = an.verdicts(_stats(), {"eligible": 0, "recovered": 0, "rate": None, "ci": None})
    assert v["H-N2"]["holds"] is None and v["as_predicted"]["H-N2"] is False


def test_h_n3_reads_n8_and_h_n4_every_n(an):
    s = _stats()
    s[8]["diff"]["marginal - shuffled"] = {"point": -0.01, "ci": [-0.02, 0.0]}
    v = an.verdicts(s, RECOV)
    assert not v["H-N3"]["holds"] and v["H-N3"]["holds_per_n"] == {"2": True, "4": True, "8": False}
    s = _stats(embed=(0.01, [0.0, 0.02]))
    assert an.verdicts(s, RECOV)["H-N4"]["holds"]                        # within 0.01 at every N
    s[4]["diff"]["embed - marginal"] = {"point": -0.011, "ci": [-0.02, 0.0]}
    v = an.verdicts(s, RECOV)
    assert not v["H-N4"]["holds"] and v["as_predicted"]["H-N4"]


# ---------------------------------------------------------------- AURC and the bootstrap


def test_aurc_and_boot_match_the_tier2_helpers(an, rc2):
    rng = random.Random(3)
    n = 80
    keys = [[f"S{rng.randrange(25)}"] for _ in range(n)]
    curves = {name: ([rng.random() for _ in range(n)], [float(rng.random() < 0.6) for _ in range(n)])
              for name in ("a", "b", "c")}
    for s, c in curves.values():
        order = sorted(range(n), key=lambda i, s=s: -s[i])
        w = [float(rng.randrange(3)) for _ in range(n)]
        assert an.aurc_sorted(order, c) == pytest.approx(rc2.aurc(s, c))
        assert an.aurc_sorted(order, c, w) == pytest.approx(rc2.aurc(s, c, w))
    got = an.boot(curves, keys, {"a - b": [(1, "a"), (-1, "b")], "a - mean": [(1, "a"), (-0.5, "b"), (-0.5, "c")]}, 200)
    ref = rc2.boot(curves, keys, [("a", "b")], 200)
    for name in ("a", "b"):
        assert got["ci"][name] == pytest.approx(ref[name], abs=1e-4)
        assert got["aurc"][name] == pytest.approx(rc2.aurc(*curves[name]), abs=1e-6)
    assert got["diff"]["a - b"]["ci"] == pytest.approx(ref["a - b"], abs=1e-4)
    assert got["diff"]["a - mean"]["point"] == pytest.approx(
        rc2.aurc(*curves["a"]) - (rc2.aurc(*curves["b"]) + rc2.aurc(*curves["c"])) / 2, abs=1e-6)
    lo, hi = got["diff"]["a - mean"]["ci"]
    assert lo <= got["diff"]["a - mean"]["point"] <= hi


# ---------------------------------------------------------------- end to end on hand-built preds


def _write(d: Path, stem: str, n: int, split: str, recs: list[dict]) -> None:
    (d / f"{stem}-oracle-n{n}-n{n}_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def _build(d: Path, an, good_pre: bool = True) -> None:
    """60 confab rows per N. The marginal's margin ranks its 15 errors last (AURC low); c3soft, c6, the shuffled
    controls and the blended span rank them first; 6 known rows have the true bridge as candidate 2 and the
    marginal answers 4 of them."""
    rng = random.Random(0)
    for n in an.NS:
        rows = []
        for i in range(60):
            wrong = i % 4 == 0
            unk = 2 if i % 2 else None
            rank = 1 if i in (0, 4, 8, 12, 16, 20) else (None if wrong else 0)
            rows.append((i, wrong, unk, rank))
        def arm(correct_of, margin_of, rows=rows):
            return [rec(i, correct=correct_of(i, w), margin=margin_of(i, w), logp=margin_of(i, w), unknown_hop=u,
                        gold_rank=r, subject=f"S{i // 2}") for i, w, u, r in rows]
        calibrated = arm(lambda i, w: not w or i in (0, 8, 16, 20), lambda i, w: -5.0 if w and i not in (0, 8, 16, 20)
                         else 5.0 + rng.random())
        inverted = arm(lambda i, w: not w, lambda i, w: 9.0 + rng.random() if w else rng.random())
        t = f"c3soft-t{an.T_SEL[n]:g}"
        for stem, recs in [("nbest-marginal-k3", calibrated), ("nbest-marginal-k2", calibrated), ("nbest-k1", inverted),
                           ("c3argmax", inverted), (t, inverted), ("c6", inverted), ("nbest-embed-k3", inverted),
                           ("nbest-embed-k2", inverted), ("nbest-text-k3", inverted), ("nbest-text-k2", inverted)]:
            _write(d, stem, n, "confab", recs)
            if stem.startswith(("nbest-marginal", "c3argmax", "c3soft")):
                for split in ("joint_test2", "joint_test3"):
                    _write(d, stem, n, split, [rec(i, gold_rank=0, subject=f"J{i}") for i in range(10)])
        for m in ("marginal", "embed", "text"):
            for k in (2, 3):
                for s in an.SEEDS:
                    _write(d, f"nbest-{m}-k{k}-shufalt{s}", n, "confab",
                           [{**r, "nbest": {**r["nbest"], "shuffled": True}} for r in inverted])
        val = _pre_recs(20, 2 if good_pre else 0)
        _write(d, "nbest-k1", n, "conf_val", val[:30])
        _write(d, "nbest-k1", n, "joint_val", val[30:])


def test_end_to_end_on_hand_built_preds(an, tmp_path, capsys):
    _build(tmp_path, an)
    pre, out = tmp_path / "pre.json", tmp_path / "nbest.json"
    assert an.main(["check-pre", "--json", str(pre)]) == 3
    assert an.main(["pre", "--dir", str(tmp_path), "--json", str(pre)]) == 0
    assert an.main(["check-pre", "--json", str(pre)]) == 0
    assert json.loads(pre.read_text())["by_k"]["3"]["rate"] == 0.1
    assert an.main(["main", "--dir", str(tmp_path), "--pre-json", str(pre), "--n-boot", "100", "--json", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert not rep["void"] and rep["primary_k"] == 3
    v = rep["headline"]
    assert v["H-N1"]["holds"] and v["H-N3"]["holds"] and not v["H-N4"]["holds"]
    assert v["H-N2"]["eligible"] == 3 * 6 and v["H-N2"]["recovered"] == 3 * 4 and v["H-N2"]["holds"]
    s = rep["oracle"]["3"]["8"]
    assert s["n"] == 60 and s["aurc"]["marginal"] < s["aurc"]["c3soft"] == s["aurc"]["embed"]
    assert s["diff"]["marginal - shuffled"]["ci"][1] < 0 and s["diff"]["embed - c3soft"]["point"] == 0
    assert s["k1_equals_c3argmax"] == {"pred": 1.0, "final_margin": 1.0}
    assert s["shuffled_frac"] == 1.0
    assert rep["recovery"]["3"]["per_n"]["2"]["acc_c3argmax"] is not None
    capsys.readouterr()


def test_failed_precondition_exits_4_and_marks_void(an, tmp_path):
    _build(tmp_path, an, good_pre=False)
    pre, out = tmp_path / "pre.json", tmp_path / "nbest.json"
    assert an.main(["pre", "--dir", str(tmp_path), "--json", str(pre)]) == 4
    assert an.main(["check-pre", "--json", str(pre)]) == 4
    assert an.main(["main", "--dir", str(tmp_path), "--pre-json", str(pre), "--n-boot", "20", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["void"]


def test_missing_preds_exit_3(an, tmp_path):
    assert an.main(["pre", "--dir", str(tmp_path), "--json", str(tmp_path / "p.json")]) == 3
    assert an.main(["main", "--dir", str(tmp_path), "--json", str(tmp_path / "n.json")]) == 3
