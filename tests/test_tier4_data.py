"""Tier 4 generator invariants (character-proxy token counts; the committed data uses the Qwen3 tokenizer)."""
from __future__ import annotations

import json
import re
from collections import Counter

import pytest
import yaml

from callosum.data import tier4 as t4


def small_dict(**over) -> dict:
    d = yaml.safe_load(open("configs/data/tier4.yaml"))
    d.update({"entities_per_domain": 120, "orphans": 60, "orphan_frac": 0.05, "unknown_test_entities": 10,
              "unknown_eval_entities": {"val": 30, "test": 30}, "joint_per_pair": 20,
              "sizes": {"id_test": 100, "inline_test": 100, "joint_val": 60, "joint_test2": 100, "joint_test3": 60,
                        "confab": {"known2": 40, "known3": 20, "hop1": 20, "hop2": 20, "hop3": 20},
                        "conf_val": {"known": 30, "unknown": 30}}})
    d.update(over)
    return d


@pytest.fixture(scope="module")
def small_cfg() -> t4.Tier4Config:
    return t4.Tier4Config.from_dict(small_dict())


@pytest.fixture(scope="module")
def gen(small_cfg):
    return t4.generate(small_cfg, t4.proxy_tokens)


def _known(w, name, n):
    return name in w.owner and w.owner[name] < n


def _walk(w, n, row):
    """Independent re-walk: the subject of each hop, the first unknown hop (1-based) and the answer."""
    subj, cur, uh = [], row["subject"] if isinstance(row, dict) else row.subject, None
    rels = row["relations"] if isinstance(row, dict) else row.relations
    for i, r in enumerate(rels):
        subj.append(cur)
        if not _known(w, cur, n):
            uh = i + 1
            break
        cur = w.facts[(cur, r)]
    return subj, uh, (t4.UNKNOWN if uh else cur)


def test_config_is_valid():
    cfg = t4.Tier4Config.from_yaml("configs/data/tier4.yaml")
    assert cfg.joint_per_pair == 770 and cfg.n_max == 8 and cfg.entities_per_domain == 700
    assert t4.per_pair_split(cfg) == (578, 192)


def test_config_rejects_bad_values():
    with pytest.raises(t4.ConfigError):
        t4.Tier4Config.from_dict(small_dict(n_values=[2, 9]))
    with pytest.raises(t4.ConfigError):
        t4.Tier4Config.from_dict(small_dict(kind_frac={"person": 0.5, "org": 0.3, "city": 0.3}))
    with pytest.raises(t4.ConfigError):
        t4.Tier4Config.from_dict(small_dict(joint_intermediates="some"))


def test_deterministic(small_cfg, gen):
    files, _, _ = gen
    again, _, _ = t4.generate(small_cfg, t4.proxy_tokens)
    assert list(files) == list(again) == t4.file_names(small_cfg)
    for f in ("d3_train", "n4_joint_train", "n8_confab", "n2_router_train"):
        assert t4._dump(files[f]) == t4._dump(again[f])


def test_domain_files_independent_of_n(gen):
    files, w, _ = gen
    for n_values, per_pair in (([8], 12), ([2], 30), ([4, 2], 16)):
        other, w2, _ = t4.generate(t4.Tier4Config.from_dict(small_dict(n_values=n_values, joint_per_pair=per_pair)),
                                   t4.proxy_tokens)
        assert w2.facts == w.facts and w2.split_of == w.split_of
        for k in range(8):
            for f in t4.DOMAIN_FILES:
                assert t4._dump(other[f"d{k}_{f}"]) == t4._dump(files[f"d{k}_{f}"]), (n_values, k, f)
        assert t4._dump(other[f"n{n_values[0]}_joint_train"]) != t4._dump(files[f"n{n_values[0]}_joint_train"])


def test_pools_disjoint(small_cfg, gen):
    _, w, _ = gen
    pools = [{e.name for e in es} for es in w.domains] + [{e.name for e in w.orphans}] \
        + [{e.name for e in es} for es in w.unknown_train] + [{e.name for e in es} for es in w.unknown_test] \
        + [{e.name for e in es} for es in w.unknown_eval.values()]
    assert all(pools)
    assert sum(len(p) for p in pools) == len(set().union(*pools)) == len(w.kind)
    for es in w.domains:
        assert Counter(e.kind for e in es) == t4.kind_counts(small_cfg.entities_per_domain, small_cfg.kind_frac)
    assert {s for s, _ in w.facts} == set(w.owner)
    objects = set(w.facts.values())
    assert objects <= set(w.owner) | {e.name for e in w.orphans}
    assert objects & {e.name for e in w.orphans}  # orphans are reachable (hop-2 / hop-3 unknowns)
    assert len({w.owner[o] for o in objects if o in w.owner}) == 8


def test_every_chain_crosses_domains(small_cfg, gen):
    files, w, _ = gen
    for n in small_cfg.n_values:
        for f in ("joint_train", "joint_val", "joint_test2", "joint_test3", "confab", "conf_val"):
            rows = files[f"n{n}_{f}"]
            assert rows, (n, f)
            for r in rows:
                subj, uh, ans = _walk(w, n, r.__dict__)
                assert r.answer == ans and r.unknown_hop == uh
                owners = [w.owner[s] for s in subj if _known(w, s, n)]
                assert owners == [o for o in r.owners if o is not None]
                assert all(o < n for o in owners) and all(a != b for a, b in zip(owners, owners[1:])), r.id
                if uh is None:
                    assert len(owners) == r.hops and r.bridges == subj[1:]
                    assert r.question.endswith(r.literals[-1][r.spans[-1][1]:])  # same template tail


def test_three_hop_literals(gen):
    files, w, _ = gen
    r = next(x for x in files["n8_joint_train"] if x.hops == 3)
    n2 = t4.RELATIONS[r.relations[1]][2]
    assert r.question[r.span[0]:r.span[1]] == f"{r.subject}'s {t4.RELATIONS[r.relations[0]][2]}"
    assert f"the {n2} of {r.subject}'s" in r.question
    assert r.literals[0][r.spans[1][0]:r.spans[1][1]].lower() == f"the {n2} of {r.bridges[0]}".lower()
    assert r.literals[1][r.spans[2][0]:r.spans[2][1]] == r.bridges[1]
    assert r.literal == r.literals[0] and r.bridge == r.bridges[0]


def test_no_test_subject_in_joint_or_router_train(small_cfg, gen):
    files, w, _ = gen
    for n in small_cfg.n_values:
        held = {s for s, sp in w.split_of.items() if sp in ("val", "heldout") and w.owner[s] < n}
        jt = files[f"n{n}_joint_train"]
        assert all(w.split_of[r.subject] == "train" for r in jt)
        pat = re.compile("|".join(rf"(?<![\w']){re.escape(f'{s}')}'s " for s in sorted(held)))
        assert not any(pat.search(r.question) for r in jt)  # no val / held-out hop-1 phrase
        rt = files[f"n{n}_router_train"]
        chain_q = {r.question: r for r in jt}
        for r in rt:
            if r.source == "chain" and r.question in chain_q:  # the hop-1 router row of a joint_train chain
                assert w.split_of[r.subject] == "train"
        assert {r.source for r in rt} == {"fact", "chain", "unknown"}
        assert {r.subject for r in files[f"n{n}_joint_test2"] + files[f"n{n}_joint_test3"]} <= {
            s for s in held if w.split_of[s] == "heldout"}
        assert {r.subject for r in files[f"n{n}_joint_val"]} <= {s for s in held if w.split_of[s] == "val"}


def test_unknowns_resolve_to_unknown(small_cfg, gen):
    files, w, _ = gen
    for n in small_cfg.n_values:
        for f in ("confab", "conf_val"):
            rows = files[f"n{n}_{f}"]
            hops = Counter(r.unknown_hop for r in rows)
            assert hops[1] and hops[2] and hops[3] and hops[None], (n, f, hops)
            for r in rows:
                subj, uh, ans = _walk(w, n, r.__dict__)
                assert (r.owner == "unknown") == (uh is not None) == (r.answer == t4.UNKNOWN)
                if uh:
                    assert uh == r.unknown_hop and not _known(w, subj[uh - 1], n)
                    assert all(_known(w, s, n) for s in subj[:uh - 1])
                    assert r.bridges[uh - 1:] == [None] * (r.hops - uh)
                    kind = r.unknown_kind
                    x = subj[uh - 1]
                    assert kind == ("pool" if uh == 1 else "orphan" if x not in w.owner else "outside")
        if n == 8:
            assert not any(r.unknown_kind == "outside" for r in files["n8_confab"])  # only orphans at N_max
        test = [r for r in files[f"n{n}_router_test"] if r.source == "confab"]
        assert {r.answer for r in test if r.route is None} == {t4.NO_ROUTE}
        assert sum(r.route is None for r in test) == sum(r.unknown_hop is not None for r in files[f"n{n}_confab"])
    for k in range(8):
        for f in ("unknown_train", "unknown_test"):
            rows = files[f"d{k}_{f}"]
            assert rows and all(r.answer == t4.UNKNOWN and r.subject not in w.owner for r in rows)


def _pair_counts(rows):
    return Counter((r.owners[0], r.owners[1]) for r in rows)


def test_exact_chains_per_ordered_pair(small_cfg, gen):
    files, _, stats = gen
    n2, n3 = t4.per_pair_split(small_cfg)
    for n in small_cfg.n_values:
        rows = files[f"n{n}_joint_train"]
        pairs = {(a, b) for a in range(n) for b in range(n) if a != b}
        assert _pair_counts(rows) == {p: small_cfg.joint_per_pair for p in pairs}
        assert len(rows) == n * (n - 1) * small_cfg.joint_per_pair
        assert len({(r.subject, tuple(r.relations)) for r in rows}) == len(rows)  # distinct chains
        for (a, b) in pairs:
            three = [r for r in rows if r.hops == 3 and tuple(r.owners[:2]) == (a, b)]
            assert len(three) == n3
            d3 = Counter(r.owners[2] for r in three)
            assert set(d3) <= set(range(n)) - {b} and max(d3.values()) - min(d3.values()) <= 1
            if n > 2:
                assert len(d3) == min(n - 1, n3)
        pp = stats[f"n{n}"]["joint_train_per_pair"]
        assert {v["chains"] for v in pp.values()} == {small_cfg.joint_per_pair} and len(pp) == len(pairs)


def test_full_config_holds_770_per_pair_at_every_n():
    cfg = t4.Tier4Config.from_yaml("configs/data/tier4.yaml")
    w = t4.make_world(cfg, t4.proxy_tokens)
    for n in cfg.n_values:
        out, stats = t4.gen_n(cfg, w, n)
        counts = _pair_counts(out[f"n{n}_joint_train"])
        assert set(counts.values()) == {770} and len(counts) == n * (n - 1)
        assert len(out[f"n{n}_joint_train"]) == {2: 1540, 4: 9240, 8: 43120}[n]


def test_names_one_to_four_tokens(gen):
    _, w, _ = gen
    everyone = [e for es in w.domains for e in es] + w.orphans + [e for es in w.unknown_train + w.unknown_test
                                                                 for e in es] + [e for es in w.unknown_eval.values()
                                                                                 for e in es]
    assert everyone and all(1 <= e.tokens <= 4 and e.tokens == t4.proxy_tokens(e.name) for e in everyone)


def test_cot_targets_on_tier4_rows(gen):
    from callosum.eval.scoring import cot_final, cot_target
    files, _, _ = gen
    for r in files["n4_joint_train"][:200]:
        tgt = cot_target(r.__dict__)
        assert tgt.count(": ") == r.hops and cot_final(" " + tgt) == r.answer


def test_cli_proxy_writes_manifest(tmp_path):
    cfg = tmp_path / "t4.yaml"
    cfg.write_text(yaml.safe_dump(small_dict()))
    assert t4.main(["--config", str(cfg), "--out", str(tmp_path / "out"), "--print"]) == 0
    assert t4.main(["--config", str(cfg), "--out", str(tmp_path / "out"), "--proxy-lengths"]) == 0
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert m["token_counter"] == "proxy" and m["n_values"] == [2, 4, 8]
    assert set(m["files"]) == set(t4.file_names(t4.Tier4Config.from_dict(small_dict()))) | {"entities", "facts"}
    assert {v["chains"] for v in m["per_n"]["n8"]["joint_train_per_pair"].values()} == {20}
    rows = [json.loads(x) for x in (tmp_path / "out" / "n2_joint_train.jsonl").read_text().splitlines()]
    assert len(rows) == m["files"]["n2_joint_train"]["rows"] == 40
    assert t4.main(["--config", str(tmp_path / "missing.yaml")]) == 3


# ---------------------------------------------------------------- domain update (plan step 14)

UPGRADE = {"domain": 0, "frac": 0.1, "stream": "v2", "chains": 40}


@pytest.fixture(scope="module")
def up_cfg() -> t4.Tier4Config:
    return t4.Tier4Config.from_dict(small_dict(upgrade=UPGRADE))


@pytest.fixture(scope="module")
def up_gen(up_cfg):
    return t4.generate(up_cfg, t4.proxy_tokens)


def test_upgrade_config_validation():
    for bad in ({"domain": 8, "frac": 0.1, "stream": "v2"}, {"domain": 0, "frac": 1.0, "stream": "v2"},
                {"domain": 0, "frac": 0.1, "stream": "v_2"}, {"domain": 0, "frac": 0.1, "stream": "v2", "n": 3},
                {"domain": 0, "frac": 0.1}, {"domain": 0, "frac": 0.1, "stream": "v2", "extra": 1}):
        with pytest.raises(t4.ConfigError):
            t4.Tier4Config.from_dict(small_dict(upgrade=bad))
    u = t4.upgrade_spec(t4.Tier4Config.from_dict(small_dict(upgrade=UPGRADE)))
    assert (u.n, u.chains, u.tag, u.ntag) == (8, 40, "d0v2", "n8v2")
    with pytest.raises(t4.ConfigError):
        t4.upgrade_spec(t4.Tier4Config.from_dict(small_dict()))


def test_upgrade_keeps_every_original_file_byte_identical(small_cfg, gen, up_cfg, up_gen):
    files, w, _ = gen
    up_files, w_up, _ = up_gen
    assert w_up.facts == w.facts and w_up.split_of == w.split_of  # the v1 world is untouched
    assert list(up_files) == t4.file_names(up_cfg) == t4.file_names(small_cfg) + t4.upgrade_file_names(up_cfg)
    for name, rows in files.items():
        assert t4._sha(t4._dump(up_files[name])) == t4._sha(t4._dump(rows)), name
    assert t4.upgrade_file_names(small_cfg) == []


def test_upgrade_changes_exactly_frac_same_kind_never_equal(up_cfg, up_gen):
    _, w, _ = up_gen
    w2, changed = t4.upgrade_facts(up_cfg, w)
    keys = t4._fact_keys(w, 0)
    assert len(keys) == 4 * up_cfg.entities_per_domain
    assert len(changed) == round(0.1 * len(keys)) == 48 and changed <= set(keys)
    assert set(w2.facts) == set(w.facts)
    orphans = {e.name for e in w.orphans}
    for (s, rel), o in w2.facts.items():
        if (s, rel) in changed:
            assert o != w.facts[(s, rel)] and o != s
            assert w.kind[o] == t4.RELATIONS[rel][1] and (o in w.owner or o in orphans)
        else:
            assert o == w.facts[(s, rel)]
    again, changed2 = t4.upgrade_facts(up_cfg, w)
    assert again.facts == w2.facts and changed2 == changed  # deterministic


def test_upgrade_domain_files_mirror_d0_under_v2(up_cfg, up_gen):
    files, w, _ = up_gen
    w2, changed = t4.upgrade_facts(up_cfg, w)
    for f in t4.DOMAIN_FILES:
        v1, v2 = files[f"d0_{f}"], files[f"d0v2_{f}"]
        assert len(v1) == len(v2)
        for a, b in zip(v1, v2):
            assert (a.question, a.subject, a.relations, a.phrasing_id, a.span) == \
                (b.question, b.subject, b.relations, b.phrasing_id, b.span)
            assert b.answer == (t4.UNKNOWN if b.family == "unknown" else w2.facts[(b.subject, b.relations[0])])
            assert (a.answer != b.answer) == ((b.subject, b.relations[0]) in changed)
            assert b.id.startswith(f"{b.family}-d0v2_{f}-")
    diff = sum(a.answer != b.answer for a, b in zip(files["d0_train"], files["d0v2_train"]))
    assert diff == 48 * (t4.N_TRAIN_PHRASINGS + up_cfg.inline_contexts)
    chg, unch = files["d0v2_changed_test"], files["d0v2_unchanged_test"]
    assert {(r.subject, r.relations[0]) for r in chg} == changed and len(chg) == 48
    assert len(unch) == 48 and not {(r.subject, r.relations[0]) for r in unch} & changed
    for r in chg + unch:
        assert r.phrasing_id == t4.N_TRAIN_PHRASINGS and r.answer == w2.facts[(r.subject, r.relations[0])]
        assert r.domain == 0 and w.owner[r.subject] == 0
    assert all(r.answer == w.facts[(r.subject, r.relations[0])] for r in unch)


def test_upgrade_chains_and_router_rows(up_cfg, up_gen):
    files, w, stats = up_gen
    w2, changed = t4.upgrade_facts(up_cfg, w)
    st = stats["upgrade"]
    assert st["changed"] == 48 and st["facts"] == 480 and st["n"] == 8
    tested = set()
    for name, want in (("n8v2_joint_test2_changed", True), ("n8v2_joint_test2_unchanged", False)):
        rows = files[name]
        assert len(rows) == 40
        s = st[name.split("_", 1)[1]]
        assert s["rows"] == 40 and sum(s["subject_rows"].values()) == 40
        got, left = s["subject_rows"], 40
        for sp in ("heldout", "val", "train"):  # held-out subjects first, then val, then train
            assert got[sp] == min(left, s["supply"][sp]), (name, sp)
            left -= got[sp]
        for r in rows:
            assert r.hops == 2 and w.owner[r.subject] == 0 and r.owners == [0, w.owner[r.bridge]] and r.owners[1] != 0
            assert ((r.subject, r.relations[0]) in changed) is want
            subj, uh, ans = _walk(w2, 8, r.__dict__)
            assert uh is None and r.answer == ans and r.bridge == w2.facts[(r.subject, r.relations[0])]
            if not want:
                assert _walk(w, 8, r.__dict__)[2] == ans  # unchanged chains answer the same under v1
            assert r.phrasing_id < t4.N_TRAIN_PHRASINGS
            tested.add((r.subject, tuple(r.relations)))
    assert st["joint_test2_changed"]["subject_rows"]["val"] > 0  # the small held-out supply is topped up
    rt = files["n8v2_router_train"]
    by = Counter(r.source for r in rt)
    assert by["fact"] == 480 and by["chain"] == 2 * st["router_train"]["chains"] > 0
    assert {(r.subject, r.relations[0]) for r in rt if r.source == "fact"} == set(t4._fact_keys(w, 0))
    assert all(r.answer == "<d0>" and r.route == 0 for r in rt if r.source == "fact")
    hop1 = [r for r in rt if r.source == "chain" and r.hops == 2]
    hop2 = [r for r in rt if r.source == "chain" and r.hops == 1]
    assert len(hop1) == len(hop2) == st["router_train"]["chains"]
    for r in hop1:
        assert w.split_of[r.subject] == "train" and (r.subject, r.relations[0]) in changed
        assert (r.subject, tuple(r.relations)) not in tested  # never a test chain
    for r in hop2:
        assert r.route == w.owner[r.subject] and r.answer == f"<d{w.owner[r.subject]}>" and r.route != 0
        assert w2.facts.get((r.subject, r.relations[0])) is not None


def test_tier4_v2_config_is_tier4_plus_the_upgrade_block():
    base = yaml.safe_load(open("configs/data/tier4.yaml"))
    v2 = yaml.safe_load(open("configs/data/tier4_v2.yaml"))
    assert v2.pop("upgrade") == {"domain": 0, "frac": 0.10, "stream": "v2", "n": 8, "chains": 500}
    assert v2.pop("output") == {"dir": "data/tier4_v2", "sample_rows": 20}
    base.pop("output")
    assert v2 == base  # every other key identical: d0..d7 and n{N} files byte-identical by construction
    cfg = t4.Tier4Config.from_yaml("configs/data/tier4_v2.yaml")
    assert t4.file_names(cfg)[-10:] == [f"d0v2_{f}" for f in t4.UPGRADE_DOMAIN_FILES] + \
        [f"n8v2_{f}" for f in t4.UPGRADE_N_FILES]


def test_cli_proxy_with_upgrade_writes_v2_files(tmp_path):
    cfg = tmp_path / "t4v2.yaml"
    cfg.write_text(yaml.safe_dump(small_dict(upgrade=UPGRADE)))
    assert t4.main(["--config", str(cfg), "--out", str(tmp_path / "out"), "--proxy-lengths"]) == 0
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    names = set(t4.file_names(t4.Tier4Config.from_dict(small_dict(upgrade=UPGRADE))))
    assert set(m["files"]) == names | {"entities", "facts", "d0v2_facts"}
    assert m["upgrade"]["changed"] == 48 and m["upgrade"]["joint_test2_changed"]["rows"] == 40
    assert set(m["per_n"]) == {"n2", "n4", "n8"}
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(small_dict()))
    assert t4.main(["--config", str(base), "--out", str(tmp_path / "base_out"), "--proxy-lengths"]) == 0
    mb = json.loads((tmp_path / "base_out" / "manifest.json").read_text())
    assert "upgrade" not in mb
    for name, e in mb["files"].items():  # every v1 file identical on disk, entities and facts included
        assert m["files"][name] == e, name
    facts = [json.loads(x) for x in (tmp_path / "out" / "d0v2_facts.jsonl").read_text().splitlines()]
    assert len(facts) == 480 and sum(f["changed"] for f in facts) == 48
    assert all((f["object"] != f["object_v1"]) == f["changed"] for f in facts)


# ---------------------------------------------------------------- extra unknown-train rows (Ender 2026-11-01)


@pytest.fixture(scope="module")
def xu_cfg() -> t4.Tier4Config:
    return t4.Tier4Config.from_dict(small_dict(extra_unknown_frac=0.2))


@pytest.fixture(scope="module")
def xu_gen(xu_cfg):
    return t4.generate(xu_cfg, t4.proxy_tokens)


def test_extra_unknown_config_validation(small_cfg):
    assert small_cfg.extra_unknown_frac == 0 and t4.domain_files(small_cfg) == t4.DOMAIN_FILES
    with pytest.raises(t4.ConfigError):
        t4.Tier4Config.from_dict(small_dict(extra_unknown_frac=-0.1))
    with pytest.raises(t4.ConfigError):
        t4.Tier4Config.from_dict(small_dict(extra_unknown_frac="0.2"))
    cfg = t4.Tier4Config.from_dict(small_dict(extra_unknown_frac=0.2))
    assert t4.domain_files(cfg) == t4.DOMAIN_FILES + ["unknown_train_extra"]


def test_extra_unknown_keeps_every_original_file_byte_identical(small_cfg, gen, xu_cfg, xu_gen):
    files, w, stats = gen
    xf, xw, xstats = xu_gen
    assert xw.facts == w.facts and xw.split_of == w.split_of and xw.owner == w.owner and xw.orphans == w.orphans
    assert xw.unknown_train == w.unknown_train and xw.unknown_test == w.unknown_test
    assert xw.unknown_eval == w.unknown_eval and xw.domains == w.domains
    assert xstats == stats
    assert list(xf) == t4.file_names(xu_cfg)
    assert set(xf) == set(files) | {f"d{k}_unknown_train_extra" for k in range(8)}
    for name, rows in files.items():  # all 64 generated files, in the frac-0 order
        assert t4._sha(t4._dump(xf[name])) == t4._sha(t4._dump(rows)), name
    assert [x for x in xf if not x.endswith("_unknown_train_extra")] == list(files)
    assert w.unknown_extra == [] and len(xw.unknown_extra) == 8


def _words_of(names) -> set[str]:
    """The words of multi-word names (make_names' exclusion set, minus the names themselves)."""
    return {w for n in names if " " in n for w in n.split()}


def test_extra_unknown_names_and_rows(small_cfg, xu_cfg, xu_gen):
    xf, w, _ = xu_gen
    others = set(w.owner) | {e.name for e in w.orphans} | {e.name for es in w.unknown_train + w.unknown_test for e in es} \
        | {e.name for es in w.unknown_eval.values() for e in es}
    taken = _words_of(others)
    extra_names = [e.name for es in w.unknown_extra for e in es]
    assert len(extra_names) == len(set(extra_names)) == 8 * 60  # round(0.2 * 2400 / 8) per domain
    for es in w.unknown_extra:
        assert Counter(e.kind for e in es) == t4.kind_counts(60, xu_cfg.kind_frac)
        for e in es:  # disjoint from every other pool, words of multi-word names included (make_names' rule)
            assert e.name not in others and e.name not in taken
            assert w.pool[e.name] == "unknown_extra" and w.kind[e.name] == e.kind
            assert 1 <= e.tokens <= 4 and e.tokens == t4.proxy_tokens(e.name)
    for k in range(8):
        base, extra = xf[f"d{k}_unknown_train"], xf[f"d{k}_unknown_train_extra"]
        assert len(extra) == 2 * len(base) == 480  # 2x: frac 0.2 vs 0.1, same rows per name
        assert all(r.answer == t4.UNKNOWN and r.family == "unknown" and r.domain == k and r.owners == [None]
                   and r.subject not in w.owner and w.pool[r.subject] == "unknown_extra" for r in extra)
        assert {r.subject for r in extra} == {e.name for e in w.unknown_extra[k]}
        assert all(r.id.startswith(f"unknown-d{k}_unknown_train_extra-") for r in extra)
        per = Counter((r.subject, r.relations[0]) for r in extra)
        assert set(per.values()) == {xu_cfg.unknown_phrasings}
        assert all(r.phrasing_id < t4.N_TRAIN_PHRASINGS for r in extra)
        assert all(r.question[r.span[0]:r.span[1]] == r.subject for r in extra)


def test_extra_unknown_with_upgrade_mirrors_the_file(xu_cfg):
    cfg = t4.Tier4Config.from_dict(small_dict(extra_unknown_frac=0.2, upgrade=UPGRADE))
    files, w, _ = t4.generate(cfg, t4.proxy_tokens)
    names = t4.file_names(cfg)
    assert list(files) == names and "d0v2_unknown_train_extra" in names
    assert names.index("d0v2_unknown_train_extra") < names.index("d0v2_changed_test")
    a, b = files["d0_unknown_train_extra"], files["d0v2_unknown_train_extra"]
    assert [(r.question, r.answer, r.subject) for r in a] == [(r.question, r.answer, r.subject) for r in b]


def test_cli_proxy_with_extra_unknown(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(small_dict()))
    assert t4.main(["--config", str(base), "--out", str(tmp_path / "base_out"), "--proxy-lengths"]) == 0
    mb = json.loads((tmp_path / "base_out" / "manifest.json").read_text())
    cfg = tmp_path / "t4u.yaml"
    cfg.write_text(yaml.safe_dump(small_dict(extra_unknown_frac=0.2)))
    assert t4.main(["--config", str(cfg), "--out", str(tmp_path / "out"), "--print"]) == 0
    assert t4.main(["--config", str(cfg), "--out", str(tmp_path / "out"), "--proxy-lengths"]) == 0
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert len(mb["files"]) == 66 and "unknown_extra" not in mb
    assert set(m["files"]) == set(mb["files"]) | {f"d{k}_unknown_train_extra" for k in range(8)}
    for name, e in mb["files"].items():  # all 66 on disk, entities and facts included
        assert m["files"][name] == e, name
        assert (tmp_path / "out" / f"{name}.jsonl").read_bytes() == (tmp_path / "base_out" / f"{name}.jsonl").read_bytes()
    assert m["unknown_extra"] == {"frac": 0.2, "names_per_domain": 60,
                                  "files": [f"d{k}_unknown_train_extra" for k in range(8)]}
    assert m["name_tokens"] == mb["name_tokens"] and m["per_n"] == mb["per_n"]
    rows = [json.loads(x) for x in (tmp_path / "out" / "d3_unknown_train_extra.jsonl").read_text().splitlines()]
    assert len(rows) == m["files"]["d3_unknown_train_extra"]["rows"] == 480
    assert {r["answer"] for r in rows} == {t4.UNKNOWN}
    ents = {json.loads(x)["name"] for x in (tmp_path / "out" / "entities.jsonl").read_text().splitlines()}
    assert not ents & {r["subject"] for r in rows}  # the extra names are in no table


def test_tier4_u_config_is_tier4_plus_extra_unknown_frac():
    base = yaml.safe_load(open("configs/data/tier4.yaml"))
    u = yaml.safe_load(open("configs/data/tier4_u.yaml"))
    assert u.pop("extra_unknown_frac") == 0.2
    assert u.pop("output") == {"dir": "data/tier4_u", "sample_rows": 20}
    base.pop("output")
    assert u == base and u["unknown_train_frac"] == 0.1  # 0.1 + 0.2 = 0.3 of train rows about unknown names
    cfg = t4.Tier4Config.from_yaml("configs/data/tier4_u.yaml")
    assert cfg.upgrade is None
    names = t4.file_names(cfg)
    assert len(names) == 72 and [x for x in names if not x.endswith("_unknown_train_extra")] == \
        t4.file_names(t4.Tier4Config.from_yaml("configs/data/tier4.yaml"))
    w = t4.make_world(cfg, t4.proxy_tokens)
    assert [len(es) for es in w.unknown_extra] == [350] * 8  # round(0.2 * 14000 / 8); d{k}_unknown_train has 175
    assert len(t4.gen_domain(cfg, w, 0)["d0_unknown_train_extra"]) == 2800 == 2 * 1400
