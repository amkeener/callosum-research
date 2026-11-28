#!/usr/bin/env python3
"""7B scale check driver (plan-adw-7b-scale-check): the tokenizer check, the prompt freeze, a writer + reader
stage on one card or two, and the budget projection.

    # step 2: the pair's tokenizers in full (every ordinary id -> the same string; end tokens; chat frames)
    python3 scripts/dl385/_scale7b_run.py tokcheck --pair configs/scale7b/p1.yaml [--json PATH]

    # step 9: freeze the prompt wording after the pilot (cal and test refuse to run on any other wording)
    python3 scripts/dl385/_scale7b_run.py freeze --pair configs/scale7b/p1.yaml [--note TEXT] [--print]

    # steps 8, 10, 12, 13: writer then reader for each seed
    python3 scripts/dl385/_scale7b_run.py stage --pair configs/scale7b/p1.yaml --split test --seeds 0 1 2
        --writer-device cuda:0 --reader-device cuda:1 [--tk-from select.json] [--sweep] [--P 10] [--limit N]
        [--batch N] [--dtype fp16] [--T ...] [--K ...] [--arms ...] [--allow-unfrozen] [--print]
      two cards (the devices differ): the writer runs the seeds in order on its card while the reader follows on
      the other, starting each seed when that seed's writer records are complete (--wait).
      one card (the same device twice): per seed the writer process runs and exits, then the reader process.
      One model is resident per process, so neither mode needs both models on one card.

    # after the probe and the pilot: projected GPU-hours for cal + test x 3 + the replication
    python3 scripts/dl385/_scale7b_run.py budget --pair configs/scale7b/p1.yaml [--spent H] [--limit-h 24]

--print shows the commands (and each stage's own --print plan) without running anything and needs no GPU.
Exit: 0 ok, 2 usage, 3 input missing, 5 prompts not frozen, 6 tokenizers differ, 7 a stage failed,
8 projected budget over the limit.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from callosum.eval import scale7b_io as io

HERE = Path(__file__).resolve().parent
ROWS = {"cal": 1000, "test": 3000}


def tokcheck(cfg: dict) -> dict:
    """The models' tokenizers against the first one's. ok = every id below the smaller size decodes to the same
    string except ids that are special / added in either, the end token agrees, the newline terminators agree and
    both embedding tables cover the shared ids. The tables may differ in size (padding rows past the tokenizer):
    the soft arm drops any id the reader's table or tokenizer does not have."""
    from transformers import AutoConfig, AutoTokenizer

    from callosum.eval import realchain as rc
    ids = list(dict.fromkeys(m["id"] for m in cfg["models"]))
    toks = {i: AutoTokenizer.from_pretrained(i) for i in ids}
    pr = rc.Prompts.load(io.ROOT / cfg["prompts"])
    rep: dict = {"models": {}, "pairs": []}
    for i, t in toks.items():
        c = AutoConfig.from_pretrained(i)
        tm = rc.Template.from_tokenizer(t, pr)
        rep["models"][i] = {"len": len(t), "embedding_rows": c.vocab_size, "eos": t.eos_token, "eos_id": t.eos_token_id,
                            "im_end_id": t.convert_tokens_to_ids("<|im_end|>"), "added": len(t.get_added_vocab()),
                            "chat_tail": tm.tail, "chat_head_ok": tm.head.endswith("<|im_start|>user\n"),
                            "prefill_ids": t(pr.prefill, add_special_tokens=False)["input_ids"]}
    a = ids[0]
    probe = ["Question: Who is the spouse of Steve Hillage ?", "Passages:\n[1] Grant's First Stand: a jazz album.\n",
             " Søren Kierkegaard", "Question: Miquette Giraudy >> spouse", " unknown", "Answer:", ".\n\n"]
    for b in ids[1:] or [a]:
        ta, tb = toks[a], toks[b]
        n = min(len(ta), len(tb))
        added = set(ta.get_added_vocab().values()) | set(tb.get_added_vocab().values())
        da, db = ta.batch_decode([[i] for i in range(n)]), tb.batch_decode([[i] for i in range(n)])
        diff = [i for i in range(n) if da[i] != db[i]]
        ordinary = [i for i in diff if i not in added]
        nl_a = {i for i in range(n) if "\n" in da[i]}
        nl_b = {i for i in range(n) if "\n" in db[i]}
        same_enc = all(ta(x, add_special_tokens=False)["input_ids"] == tb(x, add_special_tokens=False)["input_ids"]
                       for x in probe)
        only = {"only_in_first": sorted(set(ta.get_added_vocab()) - set(tb.get_added_vocab())),
                "only_in_second": sorted(set(tb.get_added_vocab()) - set(ta.get_added_vocab()))}
        ok = (not ordinary and same_enc and nl_a == nl_b
              and rep["models"][a]["im_end_id"] == rep["models"][b]["im_end_id"]
              and min(rep["models"][a]["embedding_rows"], rep["models"][b]["embedding_rows"]) >= n)
        rep["pairs"].append({"first": a, "second": b, "ids_compared": n, "differing_ids": len(diff),
                             "differing_ordinary_ids": len(ordinary), "differing_examples": [
                                 [i, da[i], db[i]] for i in diff[:8]], "added_tokens": only,
                             "newline_terminators": [len(nl_a), len(nl_b)], "same_encoding_on_probe_strings": same_enc,
                             "ok": ok})
    rep["ok"] = all(p["ok"] for p in rep["pairs"])
    return rep


def stage_cmds(a, seed: int) -> tuple[list[str], list[str]]:
    common = ["--pair", a.pair, "--split", a.split, "--seed", str(seed)]
    for flag, v in (("--P", a.P), ("--limit", a.limit), ("--batch", a.batch), ("--dtype", a.dtype), ("--out", a.out)):
        if v is not None:
            common += [flag, str(v)]
    if a.allow_unfrozen:
        common.append("--allow-unfrozen")
    w = [sys.executable, str(HERE / "_scale7b_writer.py"), *common, "--device", a.writer_device]
    r = [sys.executable, str(HERE / "_scale7b_reader.py"), *common, "--device", a.reader_device]
    if a.tk_from:
        r += ["--tk-from", a.tk_from]
    if a.sweep:
        r.append("--sweep")
    for flag, v in (("--T", a.T), ("--K", a.K), ("--arms", a.arms)):
        if v:
            r += [flag, *map(str, v)]
    return w, r


def run_stage(a) -> int:
    cmds = [stage_cmds(a, s) for s in a.seeds]
    two = a.writer_device != a.reader_device
    if a.dry:
        print(f"# {'two cards: writer and reader in parallel' if two else 'one card: writer, then reader, per seed'}")
        for w, r in cmds:
            for c in (w, r + (["--wait", str(a.wait)] if two else [])):
                print(" ".join(c))
                subprocess.run([*c, "--print"], check=False)
        return 0
    rcodes: list[int] = []

    cfg = io.load_pair(a.pair)
    failed = [Path(f"{io.paths(cfg, a.split, s, a.P, a.out, a.limit)['writer']}.failed") for s in a.seeds]
    for f in failed:
        f.unlink(missing_ok=True)

    def chain(which: int, extra: list[str]) -> None:
        for k, pair in enumerate(cmds):
            code = subprocess.run([*pair[which], *extra], check=False).returncode
            rcodes.append(code)
            if code:
                if which == 0:      # tell the waiting reader that these writer records will not come
                    for f in failed[k:]:
                        f.parent.mkdir(parents=True, exist_ok=True)
                        f.write_text(f"writer exit {code}\n")
                return

    if two:
        tw = threading.Thread(target=chain, args=(0, []))
        tr = threading.Thread(target=chain, args=(1, ["--wait", str(a.wait)]))
        tw.start()
        tr.start()
        tw.join()
        tr.join()
    else:
        for w, r in cmds:
            for c in (w, r):
                code = subprocess.run(c, check=False).returncode
                rcodes.append(code)
                if code:
                    break
            if rcodes[-1]:
                break
    bad = [c for c in rcodes if c]
    if bad:
        print(f"stage: a process failed (exit codes {rcodes})", file=sys.stderr)
        return bad[0] if bad[0] in (3, 5) else 7
    return 0


def budget(cfg: dict, spent: float, limit_h: float, out: str | None, test_rows: int, p2_test_rows: int) -> dict:
    """GPU-hours projected from the pilot's measured seconds per row (writer and reader done markers). The pilot ran
    the cal arm set (the grid), so the test lines are upper bounds; P2 is costed at P1's rates."""
    pt = io.paths(cfg, "pilot", 0, cfg["P"], out)
    w, r = Path(f"{pt['writer']}.done.json"), pt["preds"] / "done.json"
    if not (w.is_file() and r.is_file()):
        return {"error": f"pilot done markers missing ({w}, {r})"}
    wm, rm = json.loads(w.read_text()), json.loads(r.read_text())
    ws, rs = wm["model_seconds"] / max(1, wm["ran"]), rm["model_seconds"] / max(1, rm["ran"])
    per_row_h = (ws + rs) / 3600
    lines = {"cal P1": 1000 * per_row_h, "test P1 x 3 seeds": 3 * test_rows * per_row_h,
             "P2 cal + test": (1000 + p2_test_rows) * per_row_h}
    total = spent + sum(lines.values())
    return {"writer_s_per_row": round(ws, 3), "reader_s_per_row": round(rs, 3),
            "writer_tok_per_s": wm.get("prompt_tokens_per_s"), "reader_tok_per_s": rm.get("prompt_tokens_per_s"),
            "spent_h": spent, "lines_h": {k: round(v, 2) for k, v in lines.items()}, "total_h": round(total, 2),
            "limit_h": limit_h, "ok": total <= limit_h,
            "cut_order": ["drop the exploratory test sweep (no --sweep)", "P2 test to 2,000 rows",
                          "P1 test to 2,000 rows", "never the three data seeds"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tokcheck")
    p.add_argument("--pair", required=True)
    p.add_argument("--json", default=None)
    p = sub.add_parser("freeze")
    p.add_argument("--pair", required=True)
    p.add_argument("--note", default="")
    p.add_argument("--print", action="store_true", dest="dry")
    p = sub.add_parser("budget")
    p.add_argument("--pair", required=True)
    p.add_argument("--spent", type=float, default=1.0, help="GPU-hours already used (probe + pilot)")
    p.add_argument("--limit-h", type=float, default=24.0)
    p.add_argument("--test-rows", type=int, default=3000)
    p.add_argument("--p2-test-rows", type=int, default=3000)
    p.add_argument("--out", default=None)
    p = sub.add_parser("stage")
    p.add_argument("--pair", required=True)
    p.add_argument("--split", required=True, choices=["pilot", "cal", "test"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--writer-device", default="cuda:0")
    p.add_argument("--reader-device", default="cuda:0")
    p.add_argument("--tk-from", default=None)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--wait", type=float, default=720.0, help="two cards: minutes the reader waits for the writer")
    for flag, typ in (("--P", int), ("--limit", int), ("--batch", int)):
        p.add_argument(flag, type=typ, default=None)
    p.add_argument("--dtype", default=None, choices=["fp16", "fp32"])
    p.add_argument("--out", default=None)
    p.add_argument("--T", nargs="+", type=float, default=None)
    p.add_argument("--K", nargs="+", type=int, default=None)
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--allow-unfrozen", action="store_true")
    p.add_argument("--print", action="store_true", dest="dry")
    a = ap.parse_args(argv)
    cfg = io.load_pair(a.pair)
    if a.cmd == "tokcheck":
        rep = tokcheck(cfg)
        print(json.dumps(rep, indent=1, ensure_ascii=False))
        if a.json:
            Path(a.json).parent.mkdir(parents=True, exist_ok=True)
            Path(a.json).write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
        return 0 if rep["ok"] else 6
    if a.cmd == "freeze":
        st = io.lock_state(cfg["prompts"])
        if a.dry:
            print(json.dumps({"would_lock": cfg["prompts"], **st, "P": cfg["P"], "lock": str(io.LOCK)}, indent=1))
            return 0
        print(json.dumps(io.write_lock(cfg["prompts"], cfg["P"], a.note), indent=1))
        print(f"frozen: commit {io.LOCK.relative_to(io.ROOT)} with {cfg['prompts']} before cal runs")
        return 0
    if a.cmd == "budget":
        rep = budget(cfg, a.spent, a.limit_h, a.out, a.test_rows, a.p2_test_rows)
        print(json.dumps(rep, indent=1))
        if "error" in rep:
            return 3
        return 0 if rep["ok"] else 8
    return run_stage(a)


if __name__ == "__main__":
    sys.exit(main())
