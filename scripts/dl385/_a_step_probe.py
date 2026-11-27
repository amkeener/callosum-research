#!/usr/bin/env python3
"""Does A's state one greedy step after the key carry the units digit? (phase 1b, step 3; 2026-10-26)

    python3 scripts/dl385/_a_step_probe.py <A dir> [--steps 1] [--step-vocab digits|free]
        [--layers 26 27 28] [--fit-rows 800] [--limit 1000] [--data data/tier1_v4] [--device cuda]
        [--tokenizer Qwen/Qwen3-0.6B] [--json out.json]

The prompt-only probe (`_a_value_probe.py`, data v4) found A-inline's tens digit at 0.90 at the key token
and the units digit at chance in every prompt-only state: the state carries A's next-token decision.
Here the writer takes token steps (plan-adw-phase1b-writer-steps, design (a)). Per key occurrence in a
joint prompt, the prefix is the prompt's own tokens up to the key's last token (A-inline's training
format: "<context>K0017" -> "42"); A runs on the left-padded prefix batch, its argmax (over the ten digit
tokens with --step-vocab digits, unconstrained with free) is appended, and that repeats --steps times
(no KV cache: the prefix is recomputed each step). States are captured at --layers at the key token
(t=0) and at each fed step token (t=1..T). Layer L = hidden_states[L] = block L-1 output, except that
the last one (28 on Qwen3-0.6B) is after the final RMSNorm (checked under transformers 4.57 and 5.20).
Reported, fit on --fit-rows joint_train items (training keys), scored on joint_ood_key (held-out keys):
  (i)   A's free argmax at the key token: a digit? equal to the first digit of the value? to the tens
        digit (v // 10; differs from the first digit for v < 10)? and at step 1 (given the fed digit):
        equal to the units digit for v >= 10; A's greedy digit run (its own text for the value) == str(v)
  (ii)  ridge (standardised, lambda by 5-fold CV grouped by key, `_a_value_probe.grouped_ridge`) for tens
        and units from each state; pre-registered: tens at t=0 ~0.90, **units at t=1 >= 0.70**
  (iii) value (100-way) from the concatenation of the key-token and step states
--device cpu with a tiny random model checks the plumbing only (tests/test_step_probe.py does the same).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from _a_value_probe import grouped_ridge
from callosum.data.adapters import load_rows
from callosum.train.data import KEY, prompt_text, tok_spans
from callosum.train.trainees import load_tokenizer

DIGITS = [str(i) for i in range(10)]


@dataclass
class Prefix:
    row: int        # index into the rows list
    ki: int         # key index in the expression (0 = first key)
    key: str
    value: int
    ids: list[int]  # the prompt's own token ids up to and including the key's last token


def digit_ids(tok) -> torch.Tensor:
    ids = tok.convert_tokens_to_ids(DIGITS)
    assert len(set(ids)) == 10 and tok.unk_token_id not in ids, f"digits are not single tokens: {ids}"
    return torch.tensor(ids)


def key_prefixes(tok, rows: list[dict], values: dict[str, int]) -> list[Prefix]:
    """One prefix per key occurrence, cut from the full prompt's tokenisation (so the key tokens are the
    ones the bus sees in the full prompt, never a re-tokenised boundary)."""
    out = []
    for r_i, r in enumerate(rows):
        text = prompt_text(r)
        e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        spans = [(m.start(), m.end()) for m in KEY.finditer(text)]
        for ki, (m, kt) in enumerate(zip(KEY.finditer(text), tok_spans(e["offset_mapping"], spans))):
            out.append(Prefix(r_i, ki, m.group(0), values[m.group(0)], list(e["input_ids"][: kt[-1] + 1])))
    return out


def left_pad(seqs: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, n - len(s):] = torch.tensor(s)
        mask[i, n - len(s):] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)  # as generate() does for left-padded rows
    return ids.to(device), mask.to(device), pos.to(device)


@dataclass
class StepOut:
    feats: dict[tuple[int, int], torch.Tensor]  # (layer, t) -> (N, d) fp32; t = 0 key token, t >= 1 step t
    free: torch.Tensor                          # (N, T+1) unconstrained argmax token at t (next-token decision)
    fed: torch.Tensor                           # (N, T) token appended at step t+1 (digit-constrained or free)


@torch.no_grad()
def step_states(model, prefixes: list[Prefix], layers: list[int], steps: int, step_vocab: str,
                dig: torch.Tensor, pad_id: int, batch: int, device) -> StepOut:
    feats: dict[tuple[int, int], list] = {(L, t): [] for L in layers for t in range(steps + 1)}
    free, fed = [], []
    dig_d = dig.to(device)
    for i in range(0, len(prefixes), batch):
        seqs = [list(p.ids) for p in prefixes[i:i + batch]]
        f_chunk, fed_chunk = [], []
        for t in range(steps + 1):
            ids, mask, pos = left_pad(seqs, pad_id, device)
            out = model(input_ids=ids, attention_mask=mask, position_ids=pos, output_hidden_states=True,
                        logits_to_keep=1)
            for L in layers:
                feats[(L, t)].append(out.hidden_states[L][:, -1].float().cpu())
            logits = out.logits[:, -1].float()
            f = logits.argmax(-1)
            f_chunk.append(f.cpu())
            if t < steps:
                nxt = dig_d[logits[:, dig_d].argmax(-1)] if step_vocab == "digits" else f
                fed_chunk.append(nxt.cpu())
                seqs = [s + [int(x)] for s, x in zip(seqs, nxt.tolist())]
        free.append(torch.stack(f_chunk, 1))
        fed.append(torch.stack(fed_chunk, 1) if fed_chunk else torch.zeros(len(seqs), 0, dtype=torch.long))
        print(f"  steps {i + len(seqs)}/{len(prefixes)}", file=sys.stderr, end="\r")
    return StepOut({k: torch.cat(v) for k, v in feats.items()}, torch.cat(free), torch.cat(fed))


def greedy_digits(free_row: list[int], dig: list[int]) -> str:
    """A's own text for the value: the run of digit argmaxes from the key token on (stops at a non-digit).
    Valid as greedy text because a fed digit-constrained token equals the free argmax while it is a digit."""
    s = ""
    for tkn in free_row:
        if tkn not in dig:
            break
        s += str(dig.index(tkn))
    return s


def argmax_stats(so: StepOut, prefixes: list[Prefix], dig: torch.Tensor) -> dict[str, float]:
    v = torch.tensor([p.value for p in prefixes])
    dl = dig.tolist()
    f0 = so.free[:, 0]
    first = dig[torch.tensor([int(str(x)[0]) for x in v.tolist()])]
    two = v >= 10
    st = {
        "n": len(prefixes),
        "key_argmax_is_digit": torch.isin(f0, dig).float().mean().item(),
        "key_argmax_eq_first_digit": (f0 == first).float().mean().item(),
        "key_argmax_eq_tens": (f0 == dig[v // 10]).float().mean().item(),
        "key_argmax_eq_tens_v>=10": (f0[two] == dig[v[two] // 10]).float().mean().item(),
        "greedy_text_eq_value": sum(greedy_digits(r, dl) == str(p.value)
                                    for r, p in zip(so.free.tolist(), prefixes)) / len(prefixes),
    }
    if so.free.shape[1] > 1:
        ok_tens = two & (f0 == dig[v // 10])
        st["step1_argmax_eq_units_v>=10"] = (so.free[two, 1] == dig[v[two] % 10]).float().mean().item()
        st["step1_argmax_eq_units_given_tens"] = (
            (so.free[ok_tens, 1] == dig[v[ok_tens] % 10]).float().mean().item() if ok_tens.any() else float("nan"))
    return st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--step-vocab", choices=["digits", "free"], default="digits")
    ap.add_argument("--layers", type=int, nargs="*", default=[26, 27, 28])
    ap.add_argument("--fit-rows", type=int, default=800)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--data", default="data/tier1_v4")
    ap.add_argument("--test-file", default="joint_ood_key")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--json", default=None, help="also write the numbers here")
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM
    dtype = torch.float16 if torch.device(args.device).type == "cuda" else torch.float32
    tok = load_tokenizer(args.tokenizer)
    a = AutoModelForCausalLM.from_pretrained(args.a, dtype=dtype).to(args.device).eval()
    dig = digit_ids(tok)
    values = {r["key"]: r["value"] for r in load_rows(Path(args.data) / "keys.jsonl")}
    tr = key_prefixes(tok, load_rows(Path(args.data) / "joint_train.jsonl")[: args.fit_rows], values)
    te = key_prefixes(tok, load_rows(Path(args.data) / f"{args.test_file}.jsonl")[: args.limit], values)
    run = lambda ps: step_states(a, ps, args.layers, args.steps, args.step_vocab, dig, tok.pad_token_id,  # noqa: E731
                                 args.batch, args.device)
    so_tr, so_te = run(tr), run(te)
    ytr, yte = torch.tensor([p.value for p in tr]), torch.tensor([p.value for p in te])
    keys_tr = [p.key for p in tr]
    res: dict = {"a": args.a, "data": args.data, "steps": args.steps, "step_vocab": args.step_vocab,
                 "fit_occurrences": len(tr), "fit_keys": len(set(keys_tr)), "test_file": args.test_file,
                 "test_occurrences": len(te), "argmax_test": argmax_stats(so_te, te, dig),
                 "argmax_fit": argmax_stats(so_tr, tr, dig), "ridge": []}
    print(f"\nA = {args.a}; data {args.data}; --steps {args.steps} --step-vocab {args.step_vocab}; fit {len(tr)} key "
          f"occurrences ({len(set(keys_tr))} training keys), test {len(te)} occurrences in {args.test_file}")
    print("\n(i) A's argmax | " + " | ".join(res["argmax_test"]) + "\n|---|" + "---|" * len(res["argmax_test"]))
    for split in ("test", "fit"):
        print(f"| {split} | " + " | ".join(f"{x:.3f}" if isinstance(x, float) else str(x)
                                           for x in res[f"argmax_{split}"].values()) + " |")
    targets = {"tens": (lambda v: v // 10, 10), "units": (lambda v: v % 10, 10), "value": (lambda v: v, 100)}
    states = [(f"t{t}" if t else "key", [t]) for t in range(args.steps + 1)]
    if args.steps:
        states.append(("key+steps", list(range(args.steps + 1))))
    print("\n(ii)/(iii) ridge: held-out accuracy (grouped-CV accuracy on training keys)")
    print("| layer (block) | state | tens | units | value |\n|---|---|---|---|---|")
    for L in args.layers:
        for name, ts in states:
            Xtr = torch.cat([so_tr.feats[(L, t)] for t in ts], -1)
            Xte = torch.cat([so_te.feats[(L, t)] for t in ts], -1)
            row = {"layer": L, "state": name}
            for tname, (fn, n) in targets.items():
                acc, cv, lam = grouped_ridge(Xtr, fn(ytr), keys_tr, Xte, fn(yte), n)
                row[tname] = {"test": acc, "cv": cv, "lam": lam}
            res["ridge"].append(row)
            print(f"| {L} (block {L - 1}) | {name} | " + " | ".join(
                f"{row[t]['test']:.3f} ({row[t]['cv']:.3f})" for t in targets) + " |", flush=True)
    if args.steps:
        best = max((r for r in res["ridge"] if r["state"] == "t1"), key=lambda r: r["units"]["test"])
        print(f"\npre-registration: units from the step-1 state, best layer {best['layer']}: "
              f"{best['units']['test']:.3f} (go >= 0.5, no-go < 0.3, predicted >= 0.70)")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
