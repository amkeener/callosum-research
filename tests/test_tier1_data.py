"""CPU tests for the tier 1 generator (plan-03 step 8), on a 200-key override config."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest
import yaml

from callosum.data import tier1
from callosum.data.adapters import c2c_dataset_config, load_rows, to_c2c_examples

ROOT = Path(__file__).resolve().parents[1]
KEY = re.compile(r"K\d{4}")


def small_config_dict(seed: int = 7) -> dict:
    d = yaml.safe_load((ROOT / "configs/data/tier1.yaml").read_text())
    d = copy.deepcopy(d)
    d["seed"] = seed
    d["keys"]["n"] = 200
    d["sizes"] = {
        "a": {"train": 800, "id_test": 200, "inline_train": 600, "inline_test": 200, "train_seen": 640},
        "b": {"train": 300, "id_test": 300, "ood_template": 300},
        "joint": {"train": 300, "id_test": 300, "ood_template": 300, "ood_key": 300,
                  "ood_both": 150},
    }
    return d


def _gen(tmp: Path, seed: int = 7) -> Path:
    d = small_config_dict(seed)
    text = yaml.safe_dump(d)
    (tmp / "cfg.yaml").write_text(text)
    tier1.write(tier1.Tier1Config.from_dict(d), text, tmp / "out")
    return tmp / "out"


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    return _gen(tmp_path_factory.mktemp("tier1"))


@pytest.fixture(scope="module")
def files(data) -> dict[str, list[dict]]:
    return {n: load_rows(data / f"{n}.jsonl") for n in tier1.FILE_ORDER}


@pytest.fixture(scope="module")
def keys(data) -> dict[str, dict]:
    return {r["key"]: r for r in load_rows(data / "keys.jsonl")}


def test_deterministic(tmp_path, data):
    again = _gen(tmp_path)
    for name in tier1.FILE_ORDER + ["keys"]:
        assert (again / f"{name}.jsonl").read_bytes() == (data / f"{name}.jsonl").read_bytes()
    (tmp_path / "s8").mkdir()
    other = _gen(tmp_path / "s8", seed=8)
    assert (other / "joint_train.jsonl").read_bytes() != (data / "joint_train.jsonl").read_bytes()


def test_sizes(files):
    sizes = small_config_dict()["sizes"]
    for name, rows in files.items():
        fam, split = name.split("_", 1)
        assert len(rows) == sizes[fam][split], name


def test_joint_prompts_never_carry_values(files, keys):
    for name, rows in files.items():
        if not name.startswith("joint"):
            continue
        for r in rows:
            assert KEY.findall(r["question"]), r["question"]
            ints = set(re.findall(r"\d+", KEY.sub("", r["question"])))
            assert not ints, r["question"]  # default config: no integer literals at all
            assert not {str(keys[k]["value"]) for k in r["keys"]} & ints


def test_ood_disjointness(files, keys):
    cfg = small_config_dict()["arithmetic"]
    held = {k for k, r in keys.items() if r["heldout"]}
    train_keys = {k for r in files["joint_train"] for k in r["keys"]}
    assert not train_keys & held
    for split in ("joint_ood_key", "joint_ood_both"):
        assert all(set(r["keys"]) <= held for r in files[split])
    for split in ("joint_train", "joint_id_test", "joint_ood_template"):
        assert all(not set(r["keys"]) & held for r in files[split])
    for split in ("joint_ood_template", "joint_ood_both"):
        for r in files[split]:
            assert r["n_ops"] in cfg["n_ops_ood"] or set(r["ops"]) & set(cfg["ops_b_extra"])
    for split in ("joint_train", "joint_id_test", "joint_ood_key"):
        for r in files[split]:
            assert r["n_ops"] in cfg["n_ops_train"] and set(r["ops"]) <= set(cfg["ops_train"])
    for fam in ("b", "joint"):
        train = {r["expr"] for r in files[f"{fam}_train"]}
        for name, rows in files.items():
            if name.startswith(fam) and not name.endswith("_train"):
                assert not train & {r["expr"] for r in rows}, name


def _independent_value(expr: str, keys: dict[str, dict]) -> int:
    return eval(KEY.sub(lambda m: str(keys[m.group(0)]["value"]), expr), {"__builtins__": {}})


def test_answers_independently_correct(files, keys):
    for name, rows in files.items():
        for r in rows:
            assert str(_independent_value(r["expr"], keys)) == r["answer"], (name, r["expr"])


def test_floor_div_and_mod_operands(files, keys):
    for name, rows in files.items():
        for r in rows:
            tree = _parse(r["expr"])
            _check_div(tree, keys)


def _parse(expr: str):
    import ast
    return ast.parse(expr, mode="eval").body


def _check_div(node, keys):
    import ast
    if isinstance(node, ast.BinOp):
        _check_div(node.left, keys)
        _check_div(node.right, keys)
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
            env = {k: v["value"] for k, v in keys.items()}
            left = eval(compile(ast.Expression(node.left), "<l>", "eval"), {"__builtins__": {}}, env)
            right = eval(compile(ast.Expression(node.right), "<r>", "eval"),
                         {"__builtins__": {}}, env)
            assert left >= 0 and right > 0


def test_a_rows(files, keys):
    assert {r["keys"][0] for r in files["a_id_test"]} == set(keys)
    assert all(r["phrasing_id"] == 4 for r in files["a_id_test"])
    assert all(r["phrasing_id"] < 4 for r in files["a_train"])
    assert not any("inline" in r for r in files["a_train"] + files["b_train"] + files["joint_train"])
    held = {k for k, r in keys.items() if r["heldout"]}
    seen_rows = files["a_train_seen"]
    assert len(seen_rows) == 4 * (len(keys) - len(held)) and not {r["keys"][0] for r in seen_rows} & held
    assert {r["question"] for r in seen_rows} <= {r["question"] for r in files["a_train"]}


def test_a_inline_rows(files, keys):
    """Deviation 8: inline recall rows end with the key, answer with the bare value, and use the
    inline prompt format; the test context is held out of training."""
    from callosum.train.data import prompt_text, target_text
    for split in ("a_inline_train", "a_inline_test"):
        for r in files[split]:
            k = r["keys"][0]
            assert r["inline"] and r["question"].endswith(k) and r["answer"] == str(keys[k]["value"])
            assert prompt_text(r) == r["question"] and target_text(r) == r["answer"]
    assert len(files["a_inline_train"]) == 3 * len(keys) and len(files["a_inline_test"]) == len(keys)
    assert {r["keys"][0] for r in files["a_inline_test"]} == set(keys)
    ctx_train = {r["question"][:-5] for r in files["a_inline_train"]}
    assert "" in ctx_train and tier1.INLINE_TEST_CONTEXT not in ctx_train
    assert any(c.startswith("K") for c in ctx_train)  # other-key contexts, e.g. "K0123 + "
    qa = {r["question"] for r in files["a_train"]}
    assert prompt_text({"question": "What is the value of K0001?", "answer": "5"}) == "What is the value of K0001?\nAnswer:"
    assert not qa & {r["question"] for r in files["a_inline_train"]}


def test_sample_and_manifest(data):
    m = json.loads((data / "manifest.json").read_text())
    import hashlib
    for name, e in m["files"].items():
        text = (data / f"{name}.jsonl").read_bytes()
        assert e["sha256"] == hashlib.sha256(text).hexdigest()
        assert e["rows"] == len(text.splitlines())
        assert len((data / "sample" / f"{name}.jsonl").read_text().splitlines()) == min(20, e["rows"])
    assert m["heldout_keys"] == 40


def test_adapter(files):
    ex = to_c2c_examples(files["joint_id_test"][:3])
    assert ex[0].keys() == {"question", "answer"} and ex[0]["answer"].lstrip("-").isdigit()
    assert c2c_dataset_config("t1", "x.jsonl")["answer_method"] == "exact_match"


def test_config_errors(tmp_path):
    d = small_config_dict()
    d["sizes"]["a"]["train"] = 5
    with pytest.raises(tier1.ConfigError):
        tier1.Tier1Config.from_dict(d)
    assert tier1.main(["--config", str(tmp_path / "missing.yaml")]) == 3


def test_rejection_abort(tmp_path):
    d = small_config_dict()
    d["arithmetic"]["max_abs_intermediate"] = 0  # almost every expression rejected
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(d))
    assert tier1.main(["--config", str(p), "--out", str(tmp_path / "o")]) == 4


def test_no_degenerate_nodes_and_no_dominant_answer(files):
    """reject_degenerate: without it 21 % of OOD-template answers were "0" (majority baseline 0.21)."""
    from collections import Counter
    for name, rows in files.items():
        if name.startswith("a_"):
            continue
        for r in rows:
            assert 0 not in r["steps"], (name, r["expr"])
        if name.startswith("joint") and not name.endswith("_train"):
            top = Counter(r["answer"] for r in rows).most_common(1)[0][1]
            # v7 single-digit values: the deeper template splits concentrate on small answers
            # (committed data: "2" at 0.27 on joint_ood_template); key splits stay under 0.10.
            cap = 0.35 if "ood_template" in name or "ood_both" in name else 0.10
            assert top / len(rows) < cap, name


def test_mul_only_in_shallow_expressions(files):
    """mul_max_ops (deviation 7): B scored 0.16 / 0.08 on 2- / 3-op expressions containing *."""
    cap = small_config_dict()["arithmetic"]["mul_max_ops"]
    for name, rows in files.items():
        for r in rows:
            if "*" in r["ops"]:
                assert r["n_ops"] <= cap, (name, r["expr"])
