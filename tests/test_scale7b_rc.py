"""7B scale check risk-coverage script (scripts/dl385/_scale7b_risk_coverage.py): selection, gates, the 2x2 and
the pre-registered reading, on hand-built preds. CPU only."""
from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/dl385" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S7 = _load("_scale7b_risk_coverage")
RC, T4 = S7._mod("_tier2_risk_coverage"), S7._mod("_tier4_risk_coverage")


def rec(i: int, correct: int, margin: float, logp: float = -1.0, withheld: bool = False, unknown: bool = False,
        gold: int | None = None, pred: str | None = None) -> dict:
    return {"id": f"r{i:03d}", "keys": [f"b{i // 2}"], "withheld": withheld, "correct": correct,
            "correct_gold": correct if gold is None else gold, "unknown": unknown,
            "pred": pred if pred is not None else ("unknown" if unknown else f"p{i}"),
            "scores": {"pmax_min": 0.5, "pmax_mean": 0.5, "logp_sum": logp, "margin_min": 0.5, "neg_ent": -1.0,
                       "final_margin": margin, "final_logp": -0.5}}


def arm(n: int, acc: float, signal: float, seed: int, wsignal: float = 0.0, unk: float = 0.0) -> dict[str, dict]:
    """n rows, half withheld; `signal` = how well the reader margin separates right from wrong (0: not at all),
    `wsignal` the same for the writer's logp; `unk` = the share of withheld rows answered "unknown"."""
    rng = random.Random(seed)
    out = {}
    for i in range(n):
        wh = i % 2 == 1
        c = int(rng.random() < acc)
        u = wh and rng.random() < unk
        r = rec(i, 1 if u else c, signal * (c or u) + rng.random(), wsignal * (c or u) + rng.random() - 3, wh, u,
                gold=0 if u else c)
        out[r["id"]] = r
    return out


def test_rescore_gold_makes_unknown_an_abstention():
    recs = {"a": rec(0, 1, 5.0, withheld=True, unknown=True, gold=0), "b": rec(1, 1, 1.0)}
    g = S7.rescore(recs, "gold")
    assert g["a"]["correct"] == 0 and set(g["a"]["scores"].values()) == {float("-inf")}
    assert g["b"] == {**recs["b"], "correct": 1} and S7.rescore(recs, "paper") is recs
    cv = T4.curves_for(g, ["a", "b"], "x")                       # the abstention ranks last under every gate
    assert all(s[0] == float("-inf") for n, (s, _) in cv.items() if not n.endswith("oracle"))
    with pytest.raises(ValueError):
        S7.rescore(recs, "f1")


def test_select_t_lowest_aurc_and_ties():
    good, bad = arm(200, 0.7, 3.0, 1), arm(200, 0.7, 0.0, 2)
    sel = S7.select_tk({(0.5, 8): bad, (1.0, 8): good, (1.0, 64): good, (2.0, 8): good, (3.0, 64): bad}, RC, T4)
    assert (sel["T"], sel["K"]) == (1.0, 8)                      # ties: the smaller T, then the smaller K
    assert not sel["at_grid_top"] and len(sel["grid"]) == 5 and sel["score"] == "final_margin"
    aurcs = {(g["T"], g["K"]): g["aurc"] for g in sel["grid"]}
    assert aurcs[(1.0, 8)] == min(aurcs.values()) < aurcs[(0.5, 8)]
    top = S7.select_tk({(0.5, 8): bad, (3.0, 8): good}, RC, T4)
    assert top["T"] == 3.0 and top["at_grid_top"]                # the optimum at the grid's top T: extend first
    # accuracy picks a different point from calibration: a more accurate arm with a useless margin
    acc_arm = arm(200, 0.9, 0.0, 3)
    two = S7.select_tk({(0.7, 8): arm(200, 0.6, 6.0, 4), (2.0, 8): acc_arm}, RC, T4)
    assert (two["T_acc"], two["K_acc"]) == (2.0, 8) and two["grid"][1]["accuracy"] > two["grid"][0]["accuracy"]


def _cal(c6o=0.8, c2=0.2, shuf=0.2, soft=0.6, wk=0.9, ww=0.1, same=True) -> tuple[dict, dict, dict]:
    n = 200
    text = arm(n, 0.7, 2.0, 10, wsignal=2.0)
    argmax = {i: dict(r) for i, r in text.items()}
    if not same:
        for i in list(argmax)[:20]:
            argmax[i] = {**argmax[i], "pred": "other"}
    arms = {"text": text, "textwu": arm(n, 0.7, 2.0, 11, wsignal=0.0), "argmax": argmax,
            "c6o": arm(n, c6o, 1.0, 12), "c2": arm(n, c2, 1.0, 13), "shuftext": arm(n, shuf, 1.0, 14),
            "soft-t1-k8": arm(n, soft, 3.0, 15), "shufsoft-t1-k8": arm(n, shuf, 1.0, 16),
            "soft-t2-k8": arm(n, 0.5, 0.0, 17), "cb": arm(n, 0.3, 1.0, 18)}
    rng = random.Random(0)
    plain = [{"id": f"r{i:03d}", "withheld": i % 2 == 1, "name_ok": rng.random() < (ww if i % 2 else wk),
              "unknown": False} for i in range(n)]
    writer = {"plain": plain, "wu": [{**r, "unknown": r["withheld"]} for r in plain],
              "closed": [{**r, "name_ok": i % 4 == 0} for i, r in enumerate(plain)]}
    return arms, writer, {"T": 1.0, "K": 8, "T_acc": 2.0, "K_acc": 8}


def test_gates_pass_and_each_failure_voids():
    arms, writer, sel = _cal()
    g = S7.gates(arms, writer, sel, RC, T4)
    assert not g["void"] and g["p_f"] and all(v["ok"] for v in g["gates"].values())
    assert g["text_bar"] == "text"                                   # text's writer score carries signal, wu's none
    assert g["landmarks"]["writer_unknown_rate_wu"] == {"known": 0.0, "withheld": 1.0}
    assert g["landmarks"]["writer_closed_book"] == 0.25 and g["landmarks"]["reader_closed_book"] is not None
    for kw, gate in (({"c6o": 0.4}, "P-a"), ({"c2": 0.7}, "P-b"), ({"same": False}, "P-c"), ({"shuf": 0.5}, "P-d"),
                     ({"wk": 0.5}, "P-e"), ({"ww": 0.8}, "P-e")):
        bad = S7.gates(*_cal(**kw), RC, T4)
        assert bad["void"] and not bad["gates"][gate]["ok"], gate
    weak = S7.gates(*_cal(soft=0.2), RC, T4)                          # P-f alone: not void, the reading is "weakens"
    assert not weak["void"] and not weak["p_f"] and weak["gates"]["P-f"]["any_grid_point"]


def _test_arms(soft_signal: float, text_wsignal: float, seed: int, unk: float = 0.3, soft_acc: float = 0.7) -> dict:
    n = 400
    return {"text": arm(n, 0.7, 1.0, seed, wsignal=text_wsignal, unk=unk),
            "textwu": arm(n, 0.7, 1.0, seed + 1, wsignal=text_wsignal / 2, unk=unk),
            "soft-t1-k8": arm(n, soft_acc, soft_signal, seed + 2, wsignal=0.2, unk=unk),
            "soft-t2-k8": arm(n, 0.7, 0.5, seed + 3, unk=unk), "shuftext": arm(n, 0.2, 0.0, seed + 4),
            "c2": arm(n, 0.2, 0.0, seed + 5)}


SEL = {"T": 1.0, "K": 8, "T_acc": 2.0, "K_acc": 8}


def test_curves_report_cells_and_differences():
    rep = S7.curves_report(_test_arms(4.0, 0.3, 20), SEL, "text", RC, T4, n_boot=200)
    assert rep["n"] == 400 and rep["text_bar"] == "text"
    for scoring in S7.SCORINGS:
        r = rep[scoring]
        assert set(r["cells"]) == {"text/writer (C6-tau)", "text/reader", "soft/writer", "soft/reader",
                                   "textwu/writer", "text/combo_rank", "soft/combo_rank", "text/combo_logp",
                                   "soft/combo_logp"}
        c = r["cells"]
        assert r["D"]["diff"] == pytest.approx(c["soft/reader"]["aurc"] - c["text/writer (C6-tau)"]["aurc"], abs=2e-4)
        assert r["G_soft"]["diff"] == pytest.approx(c["soft/reader"]["aurc"] - c["soft/writer"]["aurc"], abs=2e-4)
        assert r["G_text"]["diff"] == pytest.approx(c["text/reader"]["aurc"] - c["text/writer (C6-tau)"]["aurc"], abs=2e-4)
        assert r["D"]["ci"][0] <= r["D"]["diff"] <= r["D"]["ci"][1] and r["D"]["ci"][1] < 0   # a strong soft margin
        assert "softacc/final_margin - text/logp_sum" in r["diffs"]
    a = rep["arms"]["text"]
    assert a["confab_rate"] == pytest.approx(1 - a["withheld"], abs=1e-4) and a["unknown_rate_known"] == 0.0
    assert rep["gold"]["cells"]["text/reader"]["aurc"] > rep["paper"]["cells"]["text/reader"]["aurc"]
    bar = S7.curves_report(_test_arms(4.0, 0.3, 20), SEL, "textwu", RC, T4, n_boot=50)
    assert bar["paper"]["D"]["diff"] == pytest.approx(
        bar["paper"]["cells"]["soft/reader"]["aurc"] - bar["paper"]["cells"]["textwu/writer"]["aurc"], abs=2e-4)


def _rep(d_paper, d_gold, g_text=(-0.05, [-0.08, -0.02]), g_soft=(-0.05, [-0.08, -0.02]), cost=0.0) -> dict:
    def d(x):
        return {"diff": x[0], "ci": list(x[1])}
    return {"T": 1.0, "K": 8, "arms": {"text": {"known": 0.7}, "soft-t1-k8": {"known": 0.7 - cost}},
            "paper": {"D": d(d_paper), "G_text": d(g_text), "G_soft": d(g_soft)},
            "gold": {"D": d(d_gold), "G_text": d(g_text), "G_soft": d(g_soft)}}


NEG, POS, NULL = (-0.04, [-0.06, -0.02]), (0.04, [0.02, 0.06]), (-0.01, [-0.03, 0.01])
OK = {"void": False, "p_f": True}


def test_decision_rule():
    dec = S7.decide
    assert dec([_rep(NEG, NEG)] * 3, OK)["channel"]["reading"] == "strengthens"
    assert dec([_rep(NEG, NEG)] * 3, OK)["gating_signal"]["reading"] == "strengthens"
    assert dec([_rep(NEG, NEG), _rep(NEG, NEG), _rep(NEG, NULL)], OK)["channel"]["reading"] == "strengthens"
    assert dec([_rep(NEG, NEG), _rep(NEG, NEG), _rep(NULL, NEG)], OK)["channel"]["reading"] == "unchanged"
    assert dec([_rep(NEG, NEG), _rep(NEG, NULL), _rep(NEG, NULL)], OK)["channel"]["reading"] == "unchanged"
    assert dec([_rep(NEG, POS)] * 3, OK)["channel"]["reading"] == "unchanged"          # the scorings disagree
    trade = dec([_rep(NEG, NEG, cost=0.08)] * 3, OK)
    assert trade["channel"]["reading"] == "unchanged" and "trade" in trade["channel"]["why"]
    assert dec([_rep(POS, POS), _rep(POS, POS), _rep(NULL, NULL)], OK)["channel"]["reading"] == "weakens"
    assert dec([_rep(POS, NEG), _rep(POS, NEG), _rep(NULL, NEG)], OK)["channel"]["reading"] == "unchanged"
    assert dec([_rep(POS, POS), _rep(NULL, NULL), _rep(NULL, NULL)], OK)["channel"]["reading"] == "unchanged"
    assert dec([_rep(NEG, NEG)] * 3, {"void": False, "p_f": False})["channel"]["reading"] == "weakens"
    void = dec([_rep(NEG, NEG)] * 3, {"void": True, "p_f": True})
    assert void["channel"]["reading"] == "void" and void["gating_signal"]["reading"] == "void"
    # P2 cannot upgrade, but an opposite sign off zero downgrades
    assert dec([_rep(NEG, NEG)] * 3, OK, _rep(POS, POS))["channel"]["reading"] == "unchanged"
    assert dec([_rep(NEG, NEG)] * 3, OK, _rep(NULL, NULL))["channel"]["reading"] == "strengthens"
    assert dec([_rep(NULL, NULL)] * 3, OK, _rep(NEG, NEG))["channel"]["reading"] == "unchanged"
    assert dec([_rep(POS, POS)] * 3, OK, _rep(NEG, NEG))["channel"]["reading"] == "unchanged"
    # the gating-signal claim is read separately
    g = dec([_rep(NULL, NULL, g_text=POS)] * 2 + [_rep(NULL, NULL)], OK)
    assert g["gating_signal"]["reading"] == "weakens" and g["channel"]["reading"] == "unchanged"
    assert dec([_rep(NEG, NEG, g_soft=NULL)] * 3, OK)["gating_signal"]["reading"] == "unchanged"
    out = dec([_rep(NEG, NEG), _rep(NULL, NULL), _rep(POS, POS)], OK)
    assert out["D"]["paper"] == {"mean": -0.0033, "min": -0.04, "max": 0.04, "ci": [NEG[1], NULL[1], POS[1]]}


def test_cli_end_to_end(tmp_path, capsys):
    arms, writer, _ = _cal()
    cal, wdir = tmp_path / "preds" / "cal-s0-p10", tmp_path / "writer"
    cal.mkdir(parents=True)
    wdir.mkdir()
    for n, recs in arms.items():
        (cal / f"{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs.values()))
    for m, recs in writer.items():
        (wdir / f"cal-s0-p10.{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    sel, gate = tmp_path / "select.json", tmp_path / "gates.json"
    assert S7.main(["select-t", "--dir", str(cal), "--out", str(sel)]) == 0
    s = json.loads(sel.read_text())
    assert (s["T"], s["K"]) == (1.0, 8)
    assert S7.main(["gates", "--dir", str(cal), "--writer", str(wdir / "cal-s0-p10"), "--select", str(sel),
                    "--out", str(gate)]) == 0
    assert S7.main(["select-t", "--dir", str(tmp_path), "--out", str(sel)]) == 3
    reps = []
    for seed in range(3):
        d = tmp_path / "preds" / f"test-s{seed}-p10"
        d.mkdir()
        for n, recs in _test_arms(4.0, 0.3, 30 + 10 * seed).items():
            (d / f"{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs.values()))
        reps.append(str(tmp_path / f"curves-{seed}.json"))
        assert S7.main(["curves", "--dir", str(d), "--select", str(sel), "--gates", str(gate), "--n-boot", "100",
                        "--json", reps[-1]]) == 0
    out = tmp_path / "reading.json"
    assert S7.main(["decide", "--p1", *reps, "--gates", str(gate), "--json", str(out)]) == 0
    assert json.loads(out.read_text())["channel"]["reading"] == "strengthens"
    # a void cal run exits 4 and the reading is void
    bad, _, _ = _cal(c6o=0.3)
    (cal / "c6o.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad["c6o"].values()))
    assert S7.main(["gates", "--dir", str(cal), "--writer", str(wdir / "cal-s0-p10"), "--select", str(sel),
                    "--out", str(gate)]) == 4
    assert S7.main(["decide", "--p1", *reps, "--gates", str(gate)]) == 0
    assert '"reading": "void"' in capsys.readouterr().out
