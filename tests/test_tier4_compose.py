"""scripts/dl385/_tier4_compose.py and _tier4_risk_coverage.py end to end on CPU with the tiny LM and word tokenizer
(model and tokenizer loading patched): preds, results and summary files, the P0 gate's exit code and arithmetic,
the C3-argmax = C6 agreement, the routing / handoff split against the oracle's preds, T selection by AURC and the
curves report."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from _tier4_tiny import TinyLM, WordTok, chain_row

from callosum.data import tier4 as t4

V = 200
ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "dl385" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PEOPLE0 = ["Stim Plaex", "Kou Zan", "Dar Holt", "Mira Sol"]
CITIES1 = ["Geth", "Vrim", "Nengriar", "Stouth"]
MAYORS = ["Pu Ponmei", "Bem Tal", "Ana Rook", "Lo Pim"]


def _rows():
    rows = [chain_row(f"c{i}", p, ("hometown", "mayor"), (c, m), (0, 1), phr=i % 3)
            for i, (p, c, m) in enumerate(zip(PEOPLE0, CITIES1, MAYORS))]
    rows += [chain_row("u0", "Qel Var", ("hometown", "mayor"), ("Geth", "Pu Ponmei"), (None, None), unknown_hop=1)]
    return rows


@pytest.fixture()
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    rows = _rows()
    ents = [{"name": x} for x in PEOPLE0 + CITIES1 + MAYORS + ["Qel Var"]]
    idt = {0: [{"id": f"f0-{i}", "question": f"Which city is the hometown of {p}?", "answer": c}
               for i, (p, c) in enumerate(zip(PEOPLE0, CITIES1))],
           1: [{"id": f"f1-{i}", "question": f"Who is the mayor of {c}?", "answer": m}
               for i, (c, m) in enumerate(zip(CITIES1, MAYORS))]}
    for f in ("n2_joint_test2", "n2_conf_val"):
        (data / f"{f}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (data / "entities.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ents))
    for k, rs in idt.items():
        (data / f"d{k}_id_test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    texts = [r["question"] + "\nAnswer:" for r in rows] + [x for r in rows for x in r["literals"] if x]
    texts += [" " + e["name"] for e in ents] + [r["question"] + "\nAnswer:" for rs in idt.values() for r in rs]
    texts += [f"{e['name']}'s {t4.RELATIONS[r][2]}" for e in ents for r in ("hometown", "mayor")]
    texts += [" <d0>", " <d1>", " none"]
    tok = WordTok(texts, V)
    for k in range(2):
        (tmp_path / f"spec{k}").mkdir()
    (tmp_path / "router-n2-tier4-s42" / "final").mkdir(parents=True)
    comp = _script("_tier4_compose")
    seeds = {str(tmp_path / f"spec{k}"): k + 1 for k in range(2)} | {str(tmp_path / "router-n2-tier4-s42" / "final"): 9}
    monkeypatch.setattr(comp, "_load", lambda path, device, dtype: TinyLM(V, seed=seeds[path]))
    import callosum.train.trainees as tr
    monkeypatch.setattr(tr, "load_tokenizer", lambda path: tok)
    base = ["--n", "2", "--data", str(data), "--specs", str(tmp_path / "spec{k}"), "--device", "cpu",
            "--batch", "4", "--out", str(tmp_path / "out")]
    return tmp_path, comp, base


def test_landmarks_gate_and_outputs(env):
    tmp, comp, base = env
    rc = comp.main(base + ["--arm", "c6o", "c2", "shuf", "c6", "c3argmax", "--files", "n2_joint_test2", "--gate",
                           "--json", str(tmp / "land.json")])
    rep = json.loads((tmp / "land.json").read_text())
    g = rep["gate"]
    # random models: c2 and shuf at 0 pass; c6o at 0 against a recall reference of 0 passes too (0 >= 0.9 x 0)
    assert set(g["checks"]) == {"c2<=0.02", "shuf<=0.02", "c6o>=0.9xrecall"}
    assert rc == (0 if g["ok"] else 4)
    assert g["c6o_bar"] == pytest.approx(0.9 * g["recall_ref"], abs=1e-4)
    assert rep["agreement_c3argmax_c6"]["n2_joint_test2"] == 1.0
    for tag in ("c6o-oracle-n2", "c2-oracle-n2", "shuf-oracle-n2", "c6-oracle-n2", "c3argmax-oracle-n2"):
        recs = [json.loads(x) for x in (tmp / "out" / "preds" / f"{tag}-n2_joint_test2.jsonl").read_text().splitlines()]
        assert len(recs) == 5 and {"correct", "scores", "route_ok", "name_ok", "fail", "keys"} <= set(recs[0])
    res = [json.loads(x) for x in (tmp / "out" / "results.jsonl").read_text().splitlines()]
    assert len(res) == 5 and all(r["n_domains"] == 2 and r["n"] == 5 for r in res)


def test_gate_fails_when_c6o_misses(env, monkeypatch):
    tmp, comp, base = env
    monkeypatch.setattr(comp, "specialist_recall", lambda *a, **k: {0: 1.0, 1: 1.0})
    rc = comp.main(base + ["--arm", "c6o", "c2", "shuf", "--files", "n2_joint_test2", "--gate",
                           "--json", str(tmp / "g.json")])
    g = json.loads((tmp / "g.json").read_text())["gate"]
    assert g["recall_ref"] == 1.0 and g["checks"]["c6o>=0.9xrecall"] is False and rc == 4


def test_gate_needs_the_landmark_arms(env):
    _, comp, base = env
    with pytest.raises(SystemExit):
        comp.main(base + ["--arm", "c6", "--gate"])


def test_router_split_and_risk_coverage(env):
    tmp, comp, base = env
    files = ["--files", "n2_joint_test2", "n2_conf_val"]
    assert comp.main(base + ["--arm", "c6", "c3soft", "--T", "0.5", "1"] + files) == 0
    assert comp.main(base + ["--router", str(tmp / "router-n2-tier4-s42"), "--arm", "c6"] + files
                     + ["--json", str(tmp / "r.json")]) == 0
    rep = json.loads((tmp / "r.json").read_text())
    sp = rep["error_split"]["c6-router-n2-tier4-s42-n2|n2_joint_test2"]
    assert sp["n"] == 5 and sp["handoff_error"] == pytest.approx(1 - sp["acc_oracle"], abs=1e-4)
    recs = [json.loads(x) for x in
            (tmp / "out" / "preds" / "c6-router-n2-tier4-s42-n2-n2_joint_test2.jsonl").read_text().splitlines()]
    assert all(r["route_raw"] is not None for r in recs)
    rcv = _script("_tier4_risk_coverage")
    pd = str(tmp / "out" / "preds")
    assert rcv.main(["select-t", "--n", "2", "--dir", pd, "--T", "0.5", "1", "--out-t", str(tmp / "T.json")]) == 0
    t = json.loads((tmp / "T.json").read_text())
    assert t["T"] in (0.5, 1.0)
    assert t["aurc"][str(t["T"])] == min(t["aurc"].values())
    assert comp.main(base + ["--arm", "c3soft", "--T-from", str(tmp / "T.json"), "--files", "n2_joint_test2"]) == 0
    assert rcv.main(["curves", "--n", "2", "--dir", pd, "--files", "n2_joint_test2", "--T-from", str(tmp / "T.json"),
                     "--n-boot", "20", "--json", str(tmp / "rc.json")]) == 0
    rc = json.loads((tmp / "rc.json").read_text())["n2_joint_test2"]
    assert rc["n"] == 5 and "c6/logp_sum" in rc["curves"] and "c3soft/final_margin" in rc["curves"]
    assert any(k.endswith(" - c6/logp_sum") for k in rc["aurc_ci"])
    assert rcv.main(["select-t", "--n", "2", "--dir", pd, "--T", "0.7", "--out-t", str(tmp / "T2.json")]) == 3


def test_print_and_missing_inputs(env, capsys):
    tmp, comp, base = env
    assert comp.main(base + ["--print"]) == 0
    assert "MISSING" in capsys.readouterr().out          # default files include joint_test3 / confab: absent here
    assert comp.main(base + ["--files", "n2_joint_test2", "--router", "nope"]) == 3


def test_spec_override_and_tag(env, tmp_path):
    """--spec-override replaces one specialist (plan step 14: spec-d0 -> spec-d0v2); --tag keeps the preds of the
    pre- and post-update evals apart and the error split reads the oracle preds of the same tag."""
    tmp, comp, base = env
    assert comp.spec_overrides([], 2) == {}
    assert comp.spec_overrides([f"0={tmp / 'spec1'}"], 2) == {0: str(tmp / "spec1")}
    assert comp.spec_overrides(["1=spec-d1v2-tier4-s0"], 2)[1].endswith("/tier4/runs/spec-d1v2-tier4-s0/final")
    for bad in (["2=/x"], ["a=/x"], ["0"], ["=/x"]):
        with pytest.raises(ValueError):
            comp.spec_overrides(bad, 2)
    with pytest.raises(SystemExit):
        comp.main(base + ["--files", "n2_joint_test2", "--spec-override", "5=/x"])
    files = ["--files", "n2_joint_test2"]
    assert comp.main(base + ["--arm", "c6"] + files + ["--tag", "v1", "--json", str(tmp / "pre.json")]) == 0
    assert comp.main(base + ["--arm", "c6"] + files + ["--tag", "v2", "--spec-override", f"0={tmp / 'spec1'}",
                             "--json", str(tmp / "post.json")]) == 0
    assert comp.main(base + ["--router", str(tmp / "router-n2-tier4-s42"), "--arm", "c6"] + files
                     + ["--tag", "v2", "--spec-override", f"0={tmp / 'spec1'}", "--json", str(tmp / "r.json")]) == 0
    pre, post, rt = (json.loads((tmp / f"{x}.json").read_text()) for x in ("pre", "post", "r"))
    assert pre["router"] == "oracle.v1" and pre["spec_override"] == {} and pre["eval_tag"] == "v1"
    assert post["router"] == "oracle.v2" and post["spec_override"] == {"0": str(tmp / "spec1")}
    assert post["specs"] == [str(tmp / "spec1"), str(tmp / "spec1")]
    preds = {p.name for p in (tmp / "out" / "preds").iterdir()}
    assert {"c6-oracle.v1-n2-n2_joint_test2.jsonl", "c6-oracle.v2-n2-n2_joint_test2.jsonl",
            "c6-router-n2-tier4-s42.v2-n2-n2_joint_test2.jsonl"} <= preds
    sp = rt["error_split"]["c6-router-n2-tier4-s42.v2-n2|n2_joint_test2"]
    assert sp["acc_oracle"] == post["runs"]["c6-oracle.v2-n2|n2_joint_test2"]["accuracy"]
    res = [json.loads(x) for x in (tmp / "out" / "results.jsonl").read_text().splitlines()]
    assert [r["eval_tag"] for r in res] == ["v1", "v2", "v2"] and res[1]["spec_override"] == [0]
    assert all(r["data"] == str(tmp / "data") for r in res)


def test_upgrade_b_from_summaries(tmp_path, capsys):
    b = _script("_tier4_upgrade_b")
    runs = tmp_path / "tier4" / "runs"
    for run, hours in (("spec-d0v2-tier4-s0", 0.4123), ("router-n8v2-tier4-s42", 0.0877)):
        (runs / run).mkdir(parents=True)
        (runs / run / "summary.json").write_text(json.dumps({"gpu_hours": hours, "steps_done": 10, "stop_reason": "x",
                                                             "nonfinite": 0, "final_eval": {"f": 0.5}}))
    assert b.main(["--scratch", str(tmp_path), "--print"]) == 0
    assert b.main(["--scratch", str(tmp_path)]) == 0
    rep = json.loads((tmp_path / "tier4" / "b_of_n8.json").read_text())
    assert rep["b"] == 0.5 and rep["parts"] == {"specialist": 0.4123, "router_refit": 0.0877} and rep["n"] == 8
    assert rep["runs"]["specialist"]["run"] == "spec-d0v2-tier4-s0" and rep["runs"]["router_refit"]["stop_reason"] == "x"
    assert "b(N=8) = 0.5" in capsys.readouterr().out
    assert b.main(["--scratch", str(tmp_path), "--router-run", "missing"]) == 3
    (runs / "router-n8v2-tier4-s42" / "summary.json").write_text(json.dumps({"steps_done": 1}))
    assert b.main(["--scratch", str(tmp_path)]) == 3
