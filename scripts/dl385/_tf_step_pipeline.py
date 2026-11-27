#!/usr/bin/env python3
"""Training-free step channel, end to end on data v4 (phase 1b, step 4; 2026-10-26).

    python3 scripts/dl385/_tf_step_pipeline.py <A dir> <B dir> [--steps 1] [--step-vocab digits|free]
        [--tens-layers 26 27 28] [--units-layers 26 27 28] [--units-step 1] [--b-layer 4] [--fit-rows 800]
        [--files joint_ood_key joint_id_test] [--data data/tier1_v4] [--limit 1000] [--device cuda]
        [--tokenizer Qwen/Qwen3-0.6B] [--json out.json]

`_tf_pipeline.py` with the writer's token steps (`_a_step_probe.step_states`, design (a) of
plan-adw-phase1b-writer-steps): per key occurrence A runs on the prompt's own tokens up to the key
and takes --steps greedy steps (digit-constrained by default). Nothing is trained; every fit sees only
--fit-rows joint_train items (training keys), never a held-out key.
1. Two ridge decoders (standardised, lambda by 5-fold CV grouped by key): tens from A's state at the key
   token (t=0), units from A's state at step --units-step; each from the layer among --tens-layers /
   --units-layers with the best grouped-CV accuracy on the training keys (no held-out key is used).
2. The fine v4 codebook: `_classmean_patch.fit_means` on B's block-(--b-layer - 1) literal states; on
   two-digit values its span classes are offset 2 = tens, offset 1 = units, earlier offsets leading.
3. Per test item: decoded value 10 * tens + units per key occurrence -> codebook entries written into
   B's key span at --b-layer (`_tf_pipeline.evaluate`) -> greedy generation -> exact-match score.
Columns, same rows each: decode accuracy (tens, units, value) on the split's keys; **pipeline** (ridge-
decoded digits -> codebook); A-argmax (A's own greedy digit run -> codebook, no ridge); oracle (true
digits -> codebook: the codebook ceiling, ~0.71 on v4); **C6-step** (A's greedy digit run from the same
prefix pasted into B's prompt as text in place of the key, an empty run as "0" like c6s: the text
channel with exactly the writer's steps; the pre-registered comparison for C3-step); c6o (true values
as text). Pre-registered (plan): pipeline on joint_ood_key 0.30-0.45; go needs >= 0.25 with units >= 0.5.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from _a_step_probe import Prefix, digit_ids, greedy_digits, key_prefixes, step_states
from _classmean_patch import fit_means
from _cross_patch import _enc
from _tap_probe import LAMS, _fit
from _tf_pipeline import evaluate
from callosum.data.adapters import load_rows
from callosum.eval.scoring import score_rows
from callosum.eval.tier1_eval import MAX_NEW_TOKENS
from callosum.train.data import KEY
from callosum.train.trainees import load_tokenizer


def fit_grouped(X: torch.Tensor, y: torch.Tensor, keys: list[str], n_classes: int) -> dict:
    """Ridge classifier, lambda by 5-fold CV with folds grouped by key (as `_a_value_probe.grouped_ridge`)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = ((X - mu) / sd).double()
    Y = torch.nn.functional.one_hot(y, n_classes).double()
    uk = sorted(set(keys))
    g = torch.Generator().manual_seed(0)
    fold_of_key = {k: int(f) for k, f in zip(uk, torch.randint(0, 5, (len(uk),), generator=g))}
    fold = torch.tensor([fold_of_key[k] for k in keys])
    best, best_acc = LAMS[0], -1.0
    for lam in LAMS:
        acc = 0.0
        for f in range(5):
            te = fold == f
            if not te.any() or te.all():
                continue
            W = _fit(Z[~te], Y[~te], lam)
            acc += ((Z[te] @ W).argmax(-1) == y[te]).float().mean().item() / 5
        if acc > best_acc:
            best, best_acc = lam, acc
    return {"W": _fit(Z, Y, best), "mu": mu, "sd": sd, "lam": best, "cv_acc": best_acc}


def predict_ridge(dec: dict, X: torch.Tensor) -> torch.Tensor:
    return ((((X - dec["mu"]) / dec["sd"]).double()) @ dec["W"]).argmax(-1)


def decoded_values(prefixes: list[Prefix], tens: torch.Tensor, units: torch.Tensor) -> dict[tuple[int, int], int]:
    """(row index, key index) -> 10 * tens + units, the value whose codebook entries are written."""
    return {(p.row, p.ki): int(10 * t + u) for p, t, u in zip(prefixes, tens.tolist(), units.tolist())}


def c6_step_rows(rows: list[dict], texts: dict[tuple[int, int], str]) -> tuple[list[dict], int]:
    """C6-step: every key occurrence replaced by A's greedy digit run from its prefix (empty -> "0", as c6s)."""
    out, empty = [], 0
    for r_i, r in enumerate(rows):
        ki = iter(range(len(KEY.findall(r["question"]))))

        def sub(m, r_i=r_i, ki=ki):
            nonlocal empty
            s = texts[(r_i, next(ki))]
            empty += not s
            return s or "0"
        out.append({**r, "question": KEY.sub(sub, r["question"])})
    return out, empty


@torch.no_grad()
def generate_plain(b, tok, rows: list[dict], batch: int, device) -> float:
    from callosum.train.data import prompt_text
    preds = {}
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        ids, mask, _ = _enc(tok, [prompt_text(r) for r in chunk], device)
        gen = b.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                         pad_token_id=tok.pad_token_id)
        preds.update({r["id"]: t for r, t in zip(chunk, tok.batch_decode(gen[:, ids.shape[1]:],
                                                                         skip_special_tokens=True))})
    return score_rows(rows, preds)["accuracy"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--step-vocab", choices=["digits", "free"], default="digits")
    ap.add_argument("--tens-layers", type=int, nargs="+", default=[26, 27, 28])
    ap.add_argument("--units-layers", type=int, nargs="+", default=[26, 27, 28])
    ap.add_argument("--units-step", type=int, default=1)
    ap.add_argument("--b-layer", type=int, default=4)
    ap.add_argument("--fit-rows", type=int, default=800)
    ap.add_argument("--files", nargs="*", default=["joint_ood_key", "joint_id_test"])
    ap.add_argument("--data", default="data/tier1_v4")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--json", default=None, help="also write the numbers here")
    args = ap.parse_args(argv)
    if not 1 <= args.units_step <= args.steps:
        ap.error("--units-step must be in 1..--steps")
    from transformers import AutoModelForCausalLM
    dtype = torch.float16 if torch.device(args.device).type == "cuda" else torch.float32
    tok = load_tokenizer(args.tokenizer)
    tok.padding_side = "left"
    a = AutoModelForCausalLM.from_pretrained(args.a, dtype=dtype).to(args.device).eval()
    b = AutoModelForCausalLM.from_pretrained(args.b, dtype=dtype).to(args.device).eval()
    dig = digit_ids(tok)
    dl = dig.tolist()
    values = {r["key"]: r["value"] for r in load_rows(Path(args.data) / "keys.jsonl")}
    layers = sorted({*args.tens_layers, *args.units_layers})

    def steps_of(rows):
        ps = key_prefixes(tok, rows, values)
        return ps, step_states(a, ps, layers, args.steps, args.step_vocab, dig, tok.pad_token_id, args.batch,
                               args.device)

    fit_rows = load_rows(Path(args.data) / "joint_train.jsonl")[: args.fit_rows]
    ps, so = steps_of(fit_rows)
    y = torch.tensor([p.value for p in ps])
    keys = [p.key for p in ps]
    dec_t = max((dict(fit_grouped(so.feats[(L, 0)], y // 10, keys, 10), layer=L) for L in args.tens_layers),
                key=lambda d: d["cv_acc"])
    dec_u = max((dict(fit_grouped(so.feats[(L, args.units_step)], y % 10, keys, 10), layer=L)
                 for L in args.units_layers), key=lambda d: d["cv_acc"])
    means, _ = fit_means(b, tok, fit_rows, values, args.b_layer, args.batch, args.device)
    res: dict = {"a": args.a, "b": args.b, "data": args.data, "steps": args.steps, "step_vocab": args.step_vocab,
                 "tens_layer": dec_t["layer"], "units_layer": dec_u["layer"], "units_step": args.units_step,
                 "b_layer": args.b_layer, "fit_occurrences": len(ps), "fit_keys": len(set(keys)),
                 "tens_cv": dec_t["cv_acc"], "units_cv": dec_u["cv_acc"], "codebook_classes": len(means["fine"]),
                 "splits": {}}
    print(f"\ndecoders on {len(ps)} training key occurrences ({len(set(keys))} keys): tens from layer "
          f"{dec_t['layer']} at the key token (lambda {dec_t['lam']:g}, grouped CV {dec_t['cv_acc']:.3f}); units "
          f"from layer {dec_u['layer']} at step {args.units_step} (lambda {dec_u['lam']:g}, grouped CV "
          f"{dec_u['cv_acc']:.3f}); codebook: {len(means['fine'])} fine classes at B layer {args.b_layer}")
    print("| split | keys | tens | units | value | A greedy text | **pipeline** | A-argmax -> codebook | oracle "
          "(true digits) | **C6-step** | c6o |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for f in args.files:
        rows = load_rows(Path(args.data) / f"{f}.jsonl")[: args.limit]
        pt, st = steps_of(rows)
        yt = torch.tensor([p.value for p in pt])
        tens = predict_ridge(dec_t, st.feats[(dec_t["layer"], 0)])
        units = predict_ridge(dec_u, st.feats[(dec_u["layer"], args.units_step)])
        texts = {(p.row, p.ki): greedy_digits(r, dl) for p, r in zip(pt, st.free.tolist())}
        s = {"keys": len(pt),
             "tens_acc": (tens == yt // 10).float().mean().item(),
             "units_acc": (units == yt % 10).float().mean().item(),
             "value_acc": ((tens == yt // 10) & (units == yt % 10)).float().mean().item(),
             "a_text_acc": sum(texts[(p.row, p.ki)] == str(p.value) for p in pt) / len(pt)}
        s["pipeline"] = evaluate(b, tok, rows, decoded_values(pt, tens, units), means["fine"], args.b_layer,
                                 args.batch, args.device)
        s["a_argmax_codebook"] = evaluate(b, tok, rows, {w: int(t or "0") for w, t in texts.items()},
                                          means["fine"], args.b_layer, args.batch, args.device)
        s["oracle"] = evaluate(b, tok, rows, {(p.row, p.ki): p.value for p in pt}, means["fine"], args.b_layer,
                               args.batch, args.device)
        c6rows, s["c6_step_empty"] = c6_step_rows(rows, texts)
        s["c6_step"] = generate_plain(b, tok, c6rows, args.batch, args.device)
        s["c6o"] = generate_plain(b, tok, [{**r, "question": KEY.sub(lambda m: str(values[m.group(0)]), r["question"])}
                                           for r in rows], args.batch, args.device)
        res["splits"][f] = s
        print(f"| {f} | {s['keys']} | {s['tens_acc']:.3f} | {s['units_acc']:.3f} | {s['value_acc']:.3f} | "
              f"{s['a_text_acc']:.3f} | **{s['pipeline']:.3f}** | {s['a_argmax_codebook']:.3f} | {s['oracle']:.3f} | "
              f"**{s['c6_step']:.3f}** | {s['c6o']:.3f} |", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
