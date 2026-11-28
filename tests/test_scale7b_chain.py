"""7B scale check executor (callosum.eval.realchain) on tiny random models. CPU only."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from callosum.eval import realchain as rc
from callosum.eval.chain import SCORES, token_stats
from tests._tier4_tiny import TinyLM, WordTok


class _Core(TinyLM):
    """TinyLM returning hidden states, as an HF base model does (`last_hidden_state`)."""

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, position_ids=None,
                past_key_values=None, use_cache=False, **_):
        x = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        B, T = x.shape[:2]
        past = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        if attention_mask is None:
            attention_mask = torch.ones(B, past + T, dtype=torch.long)
        if position_ids is None:
            position_ids = (attention_mask.cumsum(1) - 1).clamp_min(0)[:, -T:]
        qi = torch.arange(past, past + T)[:, None]
        allow = (torch.arange(past + T)[None, :] <= qi)[None, None] & attention_mask.bool()[:, None, None, :]
        bias = torch.where(allow, 0.0, -1e9)
        cache = []
        for i, b in enumerate(self.blocks):
            x, kv = b(x, bias, position_ids, None if past_key_values is None else past_key_values[i])
            cache.append(kv)
        return SimpleNamespace(last_hidden_state=self.norm(x), past_key_values=cache if use_cache else None)


class HeadLM(torch.nn.Module):
    """A tiny LM with the HF layout the engine prefers (`.model` + an untied `.lm_head`), so a random model does
    not just repeat its last input token and the last-position-only head path is the one under test."""

    def __init__(self, vocab: int, seed: int):
        super().__init__()
        self.model = _Core(vocab, seed)
        torch.manual_seed(seed + 100)
        self.lm_head = torch.nn.Linear(32, vocab, bias=False)
        torch.nn.init.normal_(self.lm_head.weight, std=1.0)
        self.eval()

    def get_input_embeddings(self):
        return self.model.embed

    @torch.no_grad()
    def greedy_uncached(self, ids: list[int], n: int) -> list[int]:
        out = []
        for _ in range(n):
            h = self.model(input_ids=torch.tensor([ids + out])).last_hidden_state
            out.append(int(self.lm_head(h[:, -1]).argmax(-1)))
        return out


ROOT = Path(__file__).resolve().parents[1]
PR = rc.Prompts(
    system="Reply with the answer only.", passages_head="Passages:\n", passage="[{k}] {title}: {text}\n",
    form_note="\nNote: A >> b asks for b of A.\n", writer_rule="Name only.\n", writer_rule_wu="Name only or unknown.\n",
    writer_rule_closed="From memory.\n", reader_rule="Answer or unknown.\n", reader_rule_closed="From memory or unknown.\n",
    question="Question:", extra_passage="Additional passage:\n[{k}] {title}: {text}\n", prefill="Answer:")
TM = rc.Template.plain(PR)
V = 360
NAMES = ["Steve Hillage", "Ada Low", "Bo", "Cy Dee Fox", "Eve Gray", "Hal Ives"]


def _row(k: int, withheld: bool = False, form: int = 0) -> dict:
    name = NAMES[k % len(NAMES)]
    pre, post = [("Who is the spouse of ", " ?"), ("", " >> spouse"), ("What city is ", " from ?")][form % 3]
    paras = [{"idx": i, "title": f"T{k}x{i}", "text": " ".join(f"word{(k * 7 + i * 3 + j) % 23}" for j in range(3 + (k + i) % 4))}
             for i in range(3)]
    return {"id": f"r{k}", "bridge_key": name.lower(), "question": f"Who is the spouse of thing{k} maker ?",
            "hop1": f"thing{k} >> maker", "hop2": pre + "#1" + post, "hop2_pre": pre, "hop2_post": post, "bridge": name,
            "answer": f"Answer{k}", "aliases": [f"Ans{k}"], "withheld": withheld, "writer_paras": paras[:2],
            "reader_paras": paras[1:], "h1_para": paras[0]}


ROWS = [_row(k, withheld=k % 2 == 1, form=k) for k in range(6)]


def _texts() -> list[str]:
    out = [TM.head, TM.tail, PR.writer_rule, PR.writer_rule_wu, PR.writer_rule_closed, PR.reader_rule,
           PR.reader_rule_closed, PR.form_note, PR.extra_passage, " unknown Unknown"]
    for r in ROWS:
        out += [rc.writer_suffix(r, PR, TM, m) for m in rc.WRITER_MODES]
        out += [rc.handoff_text(r, PR, n) for n in NAMES] + [PR.question + " " + r["question"], r["hop2_post"]]
        out += [rc.writer_prefix(r, PR, TM), rc.reader_prefix(r, PR, TM), r["question"], r["hop1"], r["hop2"],
                " " + r["bridge"], " " + r["answer"], PR.extra_passage.format(k=3, title=r["h1_para"]["title"],
                                                                               text=r["h1_para"]["text"])]
    return out


@pytest.fixture(scope="module")
def tok():
    words = [w.strip(" ") for w in WordTok(_texts(), 400).itos[1:] if not w.startswith(" w")]
    # every word with and without its leading space: whatever a random writer emits can be re-tokenised as text
    return WordTok(_texts() + [w for w in words if w] + [" " + w for w in words if w.strip()], V)


@pytest.fixture(scope="module")
def eng(tok):
    return rc.Engine(HeadLM(V, seed=3), tok, topk=16)


def _w(tok, row: dict, name: str, unknown: bool = False, k: int = 4) -> dict:
    """A hand-built writer record: the name's tokens, each with k alternatives."""
    ids = rc._ids(tok, " " + name)
    g = torch.Generator().manual_seed(len(name))
    alts = [[i] + [int(x) for x in torch.randperm(V - 10, generator=g)[:k - 1] + 5 if int(x) != i][:k - 1] for i in ids]
    vals = [sorted((float(x) for x in torch.randn(len(a), generator=g) * 2), reverse=True) for a in alts]
    full = [torch.full((V,), -20.0).index_put((torch.tensor(a),), torch.tensor(v)) for a, v in zip(alts, vals)]
    return {"id": row["id"], "mode": "plain", "ids": ids, "text": name, "name_ok": name == row["bridge"],
            "unknown": unknown, "stats": [token_stats(f) for f in full], "topk_ids": alts, "topk_vals": vals,
            "first_margin": 1.0, "logp": -1.0, "terminated": True, "withheld": row["withheld"]}


def test_terminators(tok):
    term = rc.terminators(tok, V + 10)
    assert term[0] and term[tok.stoi["\n"]] and term[V:].all()      # eos, newline, ids past the tokenizer
    assert not term[tok.stoi[" Steve"]] and int(term.sum()) == 2 + 10


@pytest.mark.parametrize("k", range(6))
def test_argmax_input_equals_text_input_token_for_token(eng, tok, k):
    row = ROWS[k]
    w = _w(tok, row, NAMES[(k + 1) % len(NAMES)])
    tail = rc._ids(tok, TM.tail)
    text = rc.arm_suffix(row, rc.Arm("text"), w, eng, PR, tail)
    arg = rc.arm_suffix(row, rc.Arm("argmax"), w, eng, PR, tail)
    assert text == arg and all(isinstance(x, int) for x in arg)
    assert tok.decode(text).startswith("Question:") and NAMES[(k + 1) % len(NAMES)] in tok.decode(text)
    c6o = rc.arm_suffix(row, rc.Arm("c6o"), None, eng, PR, tail)
    assert row["bridge"] in tok.decode(c6o) and "#1" not in tok.decode(c6o)
    assert tok.decode(rc.arm_suffix(row, rc.Arm("c2"), None, eng, PR, tail)).startswith("Question: Who is the spouse")
    assert tok.decode(rc.arm_suffix(row, rc.Arm("c1ctx"), None, eng, PR, tail)).startswith("Additional passage:\n[3]")


def test_empty_name_leaves_no_double_space():
    row = ROWS[0]
    assert rc.handoff_text(row, PR, "") == "Question: Who is the spouse of ?"
    assert rc.handoff_text(ROWS[1], PR, "X Y") == "Question: X Y >> spouse"


def test_one_hot_soft_piece_is_the_token_embedding(eng, tok):
    w = _w(tok, ROWS[0], "Steve Hillage")
    one = rc.soft_pieces(w, 1.0, 1, eng.is_term)
    assert [int(s.ids[0]) for s in one] == w["ids"] and all(float(s.p[0]) == 1.0 for s in one)
    emb_soft, _ = eng.embed([one])
    emb_tok, _ = eng.embed([w["ids"]])
    assert torch.allclose(emb_soft, emb_tok, atol=1e-6)


def test_soft_mixture_drops_terminators_and_renormalises(eng, tok):
    w = _w(tok, ROWS[0], "Bo")
    w["topk_ids"][0][1] = tok.stoi["\n"]            # a terminator among the alternatives
    for T in (0.5, 2.0):
        (s,) = rc.soft_pieces(w, T, 4, eng.is_term)
        assert tok.stoi["\n"] not in s.ids.tolist() and len(s.ids) == 3
        assert math.isclose(float(s.p.sum()), 1.0, abs_tol=1e-6)
        ref = (torch.tensor(w["topk_vals"][0]) / T).softmax(-1)[[0, 2, 3]]
        assert torch.allclose(s.p, ref / ref.sum(), atol=1e-6)
        emb, _ = eng.embed([[s]])
        assert torch.allclose(emb[0, 0], s.p @ eng.E[s.ids].float(), atol=1e-6)
    w2 = dict(w, topk_ids=[[w["topk_ids"][0][0], V + 500, V + 2, w["topk_ids"][0][3]]])
    (s2,) = rc.soft_pieces(w2, 1.0, 4, eng.is_term)  # ids past the reader's embedding table are dropped too
    assert s2.ids.tolist() == [w["topk_ids"][0][0], w["topk_ids"][0][3]] and float(s2.p.sum()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="terminator"):
        rc.soft_pieces(dict(w, topk_ids=[[0, tok.stoi["\n"], V + 1, V + 2]]), 1.0, 4, eng.is_term)
    (s8,) = rc.soft_pieces(w, 1.0, 2, eng.is_term)   # K = 2 with one terminator: the argmax token alone
    assert s8.ids.tolist() == [w["ids"][0]]
    with pytest.raises(ValueError):
        rc.soft_pieces(w, 0.0, 4, eng.is_term)


def test_derange_moves_every_row_to_another_bridge():
    keys = [f"b{i % 7}" for i in range(40)]
    perm = rc.derange(keys, 0)
    assert sorted(perm) == list(range(40))
    assert all(perm[i] != i and keys[perm[i]] != keys[i] for i in range(40))
    assert perm == rc.derange(keys, 0) and perm != rc.derange(keys, 1)
    with pytest.raises(ValueError):
        rc.derange(["a", "a", "a"], 0)


def test_arm_names_and_grid():
    arms = rc.expand_arms(["text", "soft", "shufsoft", "c2", "soft-t0.7-k8"], [0.5, 1], [8, 64])
    assert [a.name for a in arms] == ["text", "soft-t0.5-k8", "soft-t0.5-k64", "soft-t1-k8", "soft-t1-k64",
                                      "shufsoft-t0.5-k8", "shufsoft-t0.5-k64", "shufsoft-t1-k8", "shufsoft-t1-k64",
                                      "c2", "soft-t0.7-k8"]
    assert rc.parse_arm("soft-t1.5-k64") == rc.Arm("soft", 1.5, 64)
    assert rc.Arm("textwu").writer_mode == "wu" and rc.Arm("c6o").writer_mode is None and rc.Arm("cb").closed
    with pytest.raises(ValueError):
        rc.Arm("soft")
    with pytest.raises(ValueError):
        rc.Arm("text", 1.0, 8)


def _writer_all(eng, cached=True, batch=4):
    out = {m: {} for m in rc.WRITER_MODES}
    for part in rc.iter_writer(eng, ROWS, PR, TM, rc.WRITER_MODES, batch=batch, max_new=5, cached=cached):
        for m, recs in part.items():
            out[m].update({r["id"]: r for r in recs})
    return out


def test_writer_records_and_cache_equality(eng):
    a, b = _writer_all(eng, cached=True), _writer_all(eng, cached=False, batch=3)
    for m in rc.WRITER_MODES:
        assert set(a[m]) == {r["id"] for r in ROWS}
        for i, ra in a[m].items():
            rb = b[m][i]
            assert ra["ids"] == rb["ids"] and ra["text"] == rb["text"]
            assert ra["first_margin"] == pytest.approx(rb["first_margin"], abs=1e-4)
            for x, y in zip(ra["topk_vals"], rb["topk_vals"]):
                assert x == pytest.approx(y, abs=1e-4)
            assert len(ra["stats"]) == len(ra["ids"]) == len(ra["topk_ids"]) <= 5
            for ids, vals, tk in zip(ra["topk_ids"], ra["topk_vals"], ra["ids"]):
                assert ids[0] == tk and len(ids) == 16 and vals == sorted(vals, reverse=True)
            if ra["ids"]:    # logp_sum (C6-tau's score) = the sum of log max p over the full vocabulary
                agg = rc.aggregate([rc.to_handoff(ra)])
                assert agg["logp_sum"] == pytest.approx(ra["logp"], abs=1e-4)


def test_engine_greedy_matches_uncached_generate(eng, tok):
    """The KV-cache loop against a loop that recomputes the whole sequence each step, on both model layouts."""
    seqs = [rc._ids(tok, rc.reader_prefix(r, PR, TM) + "Question: " + r["question"] + TM.tail) for r in ROWS[:3]]
    tied = rc.Engine(TinyLM(V, seed=5), tok)        # the fallback path: model(...).logits
    assert tied.core is None and eng.core is not None
    for s in seqs:
        ids = torch.tensor([s])
        refs = {eng: eng.model.greedy_uncached(s, 6),
                tied: tied.model.generate(ids, torch.ones_like(ids), max_new_tokens=6)[0, len(s):].tolist()}
        for e, ref in refs.items():
            want = []
            for t in ref:
                if e.is_term[t]:
                    break
                want.append(t)
            (g,) = e.generate(e.prefix([s[:len(s) // 2]]), [s[len(s) // 2:]], 6)
            assert g.tokens == want
            (u,) = e.generate(e.prefix([s[:len(s) // 2]], encode=False), [s[len(s) // 2:]], 6)
            assert u.tokens == want


ARMS = rc.expand_arms(["text", "textwu", "argmax", "soft", "c6o", "c2", "shuftext", "shufsoft", "c1ctx", "cb"],
                      [0.7, 2.0], [1, 8])


def _reader_all(eng, writer, cached, batch=4, todo=None, rows=ROWS, keep_first=True):
    out: dict = {}
    first: dict = {}
    for part in rc.iter_reader(eng, rows, writer, ARMS, PR, TM, batch=batch, max_new=4, seed=0, cached=cached,
                               perm_rows=ROWS, todo=todo, keep_first=keep_first):
        for n, logits in part.pop("_first", {}).items():
            first.setdefault(n, []).extend(logits)
        for n, recs in part.items():
            out.setdefault(n, []).extend(recs)
    return out, first


@pytest.fixture(scope="module")
def reader_runs(eng):
    reader = rc.Engine(HeadLM(V, seed=11), eng.tok, topk=16)      # a different model reads: its own embeddings
    writer = _writer_all(eng)
    return reader, writer, _reader_all(reader, writer, True), _reader_all(reader, writer, False, batch=4)


def test_prefix_cached_logits_equal_uncached(reader_runs):
    _, _, (pc, fc), (pu, fu) = reader_runs
    assert set(pc) == {a.name for a in ARMS} and len(ARMS) == 16
    for n in pc:
        for x, y in zip(fc[n], fu[n]):
            assert torch.allclose(x, y, atol=1e-4), n
        for rc_, ru in zip(pc[n], pu[n]):
            assert rc_["pred"] == ru["pred"] and rc_["id"] == ru["id"]
            assert rc_["scores"]["final_margin"] == pytest.approx(ru["scores"]["final_margin"], abs=1e-4, nan_ok=True)


def test_batching_and_resume_do_not_change_rows(reader_runs):
    reader, writer, (pc, _), _ = reader_runs
    part, _ = _reader_all(reader, writer, True, batch=2, todo={"r1", "r4", "r5"}, keep_first=False)
    for n, recs in part.items():
        assert [r["id"] for r in recs] == ["r1", "r4", "r5"]
        full = {r["id"]: r for r in pc[n]}
        for r in recs:
            assert r["pred"] == full[r["id"]]["pred"] and r["donor"] == full[r["id"]]["donor"]
            assert r["scores"]["final_margin"] == pytest.approx(full[r["id"]]["scores"]["final_margin"], abs=1e-4,
                                                                 nan_ok=True)


def test_out_of_memory_batch_is_halved_and_rows_unchanged(reader_runs, monkeypatch):
    reader, writer, (pc, _), _ = reader_runs
    real, seen = reader.prefix, []

    def prefix(ids, encode=True):
        seen.append(len(ids))
        if len(ids) > 2:
            raise torch.OutOfMemoryError("fake")
        return real(ids, encode=encode)

    monkeypatch.setattr(reader, "prefix", prefix)
    monkeypatch.setattr(reader, "oom_splits", 0, raising=False)
    part, _ = _reader_all(reader, writer, True, batch=4, keep_first=False)
    assert reader.oom_splits >= 1 and max(seen) == 4
    for n, recs in part.items():
        assert [r["id"] for r in recs] == [r["id"] for r in pc[n]]
        for r, f in zip(recs, pc[n]):
            assert r["pred"] == f["pred"] and r["donor"] == f["donor"]


def test_argmax_arm_equals_text_arm_and_k1_soft(reader_runs, tok):
    reader, _, (_, fc), _ = reader_runs
    for i in range(len(ROWS)):
        assert torch.allclose(fc["argmax"][i], fc["soft-t0.7-k1"][i], atol=1e-5)     # K = 1: one-hot = the token
        assert torch.allclose(fc["argmax"][i], fc["soft-t2-k1"][i], atol=1e-5)
        assert not torch.allclose(fc["argmax"][i], fc["soft-t2-k8"][i], atol=1e-5)   # a real mixture differs
    # the step-0 identity (tier 2's F1): with a spliceable name, argmax-embed = text, row for row
    writer = {"plain": {r["id"]: _w(tok, r, NAMES[(k + 2) % len(NAMES)]) for k, r in enumerate(ROWS)}}
    arms = [rc.Arm("text"), rc.Arm("argmax")]
    (part,) = list(rc.iter_reader(reader, ROWS, writer, arms, PR, TM, batch=8, max_new=4, keep_first=True))
    for x, y, a, b in zip(part["_first"]["text"], part["_first"]["argmax"], part["text"], part["argmax"]):
        assert torch.equal(x, y) and a["pred"] == b["pred"] and a["scores"] == b["scores"]
    with pytest.raises(ValueError, match="needs the writer"):
        next(rc.iter_reader(reader, ROWS, writer, [rc.Arm("textwu")], PR, TM))


def test_shuffled_arms_take_another_rows_handoff(reader_runs):
    _, writer, (pc, _), _ = reader_runs
    by = {r["id"]: r for r in ROWS}
    for n in ("shuftext", "shufsoft-t0.7-k8"):
        for r in pc[n]:
            assert r["donor"] and r["donor"] != r["id"] and by[r["donor"]]["bridge_key"] != by[r["id"]]["bridge_key"]
            assert r["name"] == writer["plain"][r["donor"]]["text"]
    assert all(r["donor"] is None for r in pc["text"])


def test_preds_rows_load_in_tier4_curves_for(reader_runs):
    _, _, (pc, _), _ = reader_runs
    spec = importlib.util.spec_from_file_location("t4rc", ROOT / "scripts/dl385/_tier4_risk_coverage.py")
    t4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t4)
    for n in ("text", "soft-t0.7-k8", "c2", "textwu"):
        recs = {r["id"]: r for r in pc[n]}
        cv = t4.curves_for(recs, sorted(recs), n)
        assert set(cv) == {f"{n}/{s}" for s in (*t4.ALL_SCORES, "oracle")}
        assert all(len(s) == len(ROWS) and not any(math.isnan(x) for x in s) for s, _ in cv.values())
        assert set(pc[n][0]["scores"]) == {*SCORES, "final_margin", "final_logp"}
        assert pc[n][0]["keys"] == [ROWS[0]["bridge_key"]]
    assert pc["c2"][0]["scores"]["logp_sum"] == 0.0 and pc["c2"][0]["name"] is None     # no handoff: neutral


def test_scorings_on_a_hand_built_case(tok):
    known, withheld = ROWS[0], ROWS[1]
    w = _w(tok, known, known["bridge"])

    def rec(row, text, arm="text", wr=w):
        return rc.reader_record(row, rc.Arm(arm), rc.Gen(tokens=[1], text=text, first_margin=2.5, logp=-0.5), wr)

    r = rec(known, " answer0.")
    assert (r["correct"], r["correct_gold"], r["unknown"]) == (1, 1, False) and r["scores"]["final_margin"] == 2.5
    assert rec(known, " Ans0")["correct"] == 1                                      # an alias
    assert (rec(known, " unknown")["correct"], rec(known, " unknown")["unknown"]) == (0, True)
    u = rec(withheld, " Unknown")                                                   # S-paper: right; S-gold: not
    assert (u["correct"], u["correct_gold"], u["unknown"]) == (1, 0, True)
    g = rec(withheld, " Answer1")                                                   # the model knew it anyway
    assert (g["correct"], g["correct_gold"]) == (1, 1)
    assert rec(withheld, " Someone Else")["correct"] == 0                           # a confabulation
    wu = dict(_w(tok, withheld, "unknown", unknown=True), mode="wu")
    s = rec(withheld, " Someone Else", "textwu", wu)                                # the writer said unknown
    assert s["pred"] == "unknown" and s["stopped"] == "writer-unknown" and s["correct"] == 1
    assert math.isnan(s["scores"]["final_margin"]) and s["scores"]["logp_sum"] < 0
    e = rec(known, " x", wr=dict(w, ids=[], stats=[], topk_ids=[], topk_vals=[], text=""))
    assert e["scores"]["logp_sum"] == float("-inf")                                 # an empty handoff ranks last


def test_template_from_tokenizer_splits_at_the_user_content():
    class Tok:
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking=True):
            s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
            return s + ("" if enable_thinking else "<think>\n\n</think>\n\n")

    tm = rc.Template.from_tokenizer(Tok(), PR)
    assert tm.head == f"<|im_start|>system\n{PR.system}<|im_end|>\n<|im_start|>user\n"
    assert tm.tail == "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"

    class Old:
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
            return "U:" + msgs[1]["content"] + "\nA:"

    assert rc.Template.from_tokenizer(Old(), PR) == rc.Template("U:", "\nA:Answer:")


def test_never_bf16():
    with pytest.raises(ValueError, match="never bf16"):
        rc.load_model("x", "cpu", "bf16")
    assert PR.sha256() == rc.Prompts.from_dict(PR.__dict__).sha256()


def test_shipped_prompts_load_and_writer_rule_has_no_unknown():
    pr = rc.Prompts.load(ROOT / "configs/scale7b/prompts.yaml")
    assert "unknown" not in pr.writer_rule and "unknown" in pr.writer_rule_wu and "unknown" in pr.reader_rule
    assert pr.question == "Question:" and pr.prefill == "Answer:" and pr.form_note.endswith("\n")
    assert pr.passage.format(k=1, title="T", text="x") == "[1] T: x\n"


def test_resume_and_quiet_window(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from callosum.eval import scale7b_io as io
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    io.append(a, [{"id": "x", "v": 1}, {"id": "y", "v": 2}, {"id": "x", "v": 9}])
    io.append(b, [{"id": "x", "v": 3}])
    with b.open("a") as fh:
        fh.write('{"id": "y", "v"')                     # a line cut by a kill
    ids = ["x", "y", "z"]
    assert io.complete({"a": a, "b": b}, ids) == [] and io.complete({"a": a}, ["x", "y"]) == ["a"]
    assert io.resume({"a": a, "b": b}, ids) == {"x"}     # rows complete in every file; files cut back to them
    assert io.read_jsonl(a) == [{"id": "x", "v": 1}] and io.read_jsonl(b) == [{"id": "x", "v": 3}]
    assert io.resume({}, ids) == set(ids)
    cfg = {"name": "p", "P": 10, "data": "/d", "out": "/o"}
    assert io.paths(cfg, "cal", 0)["preds"] == Path("/o/preds/p/cal-s0-p10")
    assert io.paths(cfg, "cal", 0, limit=16)["writer"] == Path("/o/limit16/writer/p/cal-s0-p10")   # never the full run
    slept = []
    monkeypatch.setenv("SCALE7B_QUIET", "13:00-14:15")
    at = datetime(2026, 11, 28, 13, 30, 0, tzinfo=timezone.utc)
    assert io.quiet_wait(at, slept.append) == 45 * 60 and slept == [45 * 60]
    assert io.quiet_wait(at.replace(hour=12), slept.append) == 0 and io.quiet_wait(at.replace(hour=14, minute=15),
                                                                                    slept.append) == 0
    monkeypatch.delenv("SCALE7B_QUIET")
    assert io.quiet_wait(at, slept.append) == 0 and io.cpu_threads() == 4
