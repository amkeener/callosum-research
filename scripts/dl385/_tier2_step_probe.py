#!/usr/bin/env python3
"""Tier 2 go/no-go: does A, stepping greedily after the A-hop phrase, produce the bridge entity token by token?
(plan-adw-phase2-tier2-data step 5, pre-registration (1))

    python3 scripts/dl385/_tier2_step_probe.py <A dir> [--b <B dir>] [--steps 4] [--step-vocab names|free]
        [--layers 26 27 28] [--fit-rows 1500] [--limit 1000] [--data data/tier2] [--device cuda]
        [--json out.json]

Per joint row the prefix is the prompt's own tokens up to the last token of the A-hop phrase "<P>'s <rel>"
(A's inline training format: "<context><P>'s <rel>" -> " <O>"). A runs on the left-padded prefixes and takes
--steps greedy steps (argmax over the tokens of every B-entity name plus eos with --step-vocab names,
unconstrained with free), the prefix recomputed each step (no cache: this is the reference path).
Target at offset j: token j of " <O>" (the bridge entity as A's training target tokenises it), eos past its end.
Reported, ridge fit on --fit-rows joint_train rows (train people), scored on joint_ood_key (held-out people):
  (i)   A's own steps: per-offset token accuracy, and the whole name right (all tokens, then eos or the step
        budget) = A's inline recall inside B's question
  (ii)  ridge (standardised, lambda by 5-fold CV grouped by person, `_a_value_probe.grouped_ridge`) for the
        offset-j token from the state at step j (j = 0: the phrase's last token), per layer
  (iii) with --b: landmarks on the same rows: c6o (B on the literal question: the bridge entity substituted)
        and c6s (B on the question with A's own greedy name substituted; the training-free text pipeline)
Pre-registration (1): A's per-offset token accuracy on held-out people >= 0.8 at every offset = go; the first
offset only = the single-pass limit again, no go for C3 as designed.
--device cpu with a tiny random model checks the plumbing only (tests/test_tier2_step_probe.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from _a_step_probe import left_pad
from _a_value_probe import grouped_ridge
from callosum.data.adapters import load_rows
from callosum.eval.scoring import exact_match
from callosum.train.data import prompt_text, tok_spans
from callosum.train.trainees import load_tokenizer


@dataclass
class Prefix:
    row: int
    person: str
    bridge: str
    target: list[int]   # tokens of " <bridge>" then eos
    ids: list[int]      # the prompt's own tokens up to and including the phrase's last token


def phrase_prefixes(tok, rows: list[dict]) -> list[Prefix]:
    """One prefix per row, cut from the full prompt's tokenisation at the A-hop phrase's last token."""
    out = []
    for i, r in enumerate(rows):
        text = prompt_text(r)
        e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        (span,) = tok_spans(e["offset_mapping"], [tuple(r["span"])])
        tgt = tok(" " + r["bridge"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        out.append(Prefix(i, r["subject"], r["bridge"], tgt, list(e["input_ids"][: span[-1] + 1])))
    return out


def targets(prefixes: list[Prefix], steps: int, eos: int) -> torch.Tensor:
    """(N, steps) target token per offset: the name's tokens, eos past its end."""
    t = torch.full((len(prefixes), steps), eos, dtype=torch.long)
    for i, p in enumerate(prefixes):
        n = min(len(p.target), steps)
        t[i, :n] = torch.tensor(p.target[:n])
    return t


def name_vocab(tok, data: Path) -> torch.Tensor:
    """Every token of every B-entity name as it follows a space, plus eos (the constrained step vocabulary)."""
    ids = {tok.eos_token_id}
    for e in load_rows(data / "entities.jsonl"):
        if e["kind"] != "a_person":
            ids.update(tok(" " + e["name"], add_special_tokens=False)["input_ids"])
    return torch.tensor(sorted(ids))


@torch.no_grad()
def step_states(model, prefixes: list[Prefix], layers: list[int], steps: int, vocab: torch.Tensor | None,
                pad_id: int, batch: int, device) -> tuple[dict[tuple[int, int], torch.Tensor], torch.Tensor]:
    """-> features (layer, t) -> (N, d) fp32 for t = 0..steps-1 (state whose next token is offset t), and the
    (N, steps) tokens A emitted (constrained to `vocab` if given)."""
    feats: dict[tuple[int, int], list] = {(L, t): [] for L in layers for t in range(steps)}
    emitted = []
    v = vocab.to(device) if vocab is not None else None
    for i in range(0, len(prefixes), batch):
        seqs = [list(p.ids) for p in prefixes[i:i + batch]]
        chunk = []
        for t in range(steps):
            ids, mask, pos = left_pad(seqs, pad_id, device)
            out = model(input_ids=ids, attention_mask=mask, position_ids=pos, output_hidden_states=True,
                        logits_to_keep=1)
            for L in layers:
                feats[(L, t)].append(out.hidden_states[L][:, -1].float().cpu())
            logits = out.logits[:, -1].float()
            nxt = v[logits[:, v].argmax(-1)] if v is not None else logits.argmax(-1)
            chunk.append(nxt.cpu())
            seqs = [s + [int(x)] for s, x in zip(seqs, nxt.tolist())]
        emitted.append(torch.stack(chunk, 1))
        print(f"  steps {i + len(seqs)}/{len(prefixes)}", file=sys.stderr, end="\r")
    return {k: torch.cat(x) for k, x in feats.items()}, torch.cat(emitted)


def name_right(emitted: torch.Tensor, prefixes: list[Prefix], eos: int) -> torch.Tensor:
    """(N,) bool: A's steps spell the whole name and then stop (or the step budget ends exactly at its end)."""
    ok = []
    for row, p in zip(emitted.tolist(), prefixes):
        n = len(p.target) - 1  # name tokens without eos
        ok.append(row[:n] == p.target[:n] and (len(row) <= n or row[n] == eos))
    return torch.tensor(ok)


def a_names(tok, emitted: torch.Tensor, eos: int) -> list[str]:
    out = []
    for row in emitted.tolist():
        cut = row.index(eos) if eos in row else len(row)
        out.append(tok.decode(row[:cut]).strip())
    return out


@torch.no_grad()
def b_answers(b, tok, prompts: list[str], device, batch: int = 256, max_new: int = 12) -> list[str]:
    out = []
    for i in range(0, len(prompts), batch):
        enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts[i:i + batch]]
        ids, mask, _ = left_pad(enc, tok.pad_token_id, device)
        g = b.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, do_sample=False,
                       pad_token_id=tok.pad_token_id)
        out += [tok.decode(x[ids.shape[1]:], skip_special_tokens=True) for x in g]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("--b", default=None, help="specialist B: adds the c6o / c6s landmarks")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--step-vocab", choices=["names", "free"], default="names")
    ap.add_argument("--layers", type=int, nargs="*", default=[26, 27, 28])
    ap.add_argument("--fit-rows", type=int, default=1500)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--data", default="data/tier2")
    ap.add_argument("--test-file", default="joint_ood_key")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM
    dtype = torch.float16 if torch.device(args.device).type == "cuda" else torch.float32
    tok = load_tokenizer(args.tokenizer)
    eos = tok.eos_token_id
    data = Path(args.data)
    a = AutoModelForCausalLM.from_pretrained(args.a, dtype=dtype).to(args.device).eval()
    vocab = name_vocab(tok, data) if args.step_vocab == "names" else None
    fit_rows = load_rows(data / "joint_train.jsonl")
    fit_rows = [fit_rows[i] for i in torch.randperm(len(fit_rows), generator=torch.Generator().manual_seed(0))
                .tolist()[: args.fit_rows]]
    test_rows = load_rows(data / f"{args.test_file}.jsonl")[: args.limit]
    tr, te = phrase_prefixes(tok, fit_rows), phrase_prefixes(tok, test_rows)
    run = lambda ps: step_states(a, ps, args.layers, args.steps, vocab, tok.pad_token_id, args.batch,  # noqa: E731
                                 args.device)
    (f_tr, e_tr), (f_te, e_te) = run(tr), run(te)
    y_tr, y_te = targets(tr, args.steps, eos), targets(te, args.steps, eos)
    res: dict = {"a": args.a, "data": args.data, "steps": args.steps, "step_vocab": args.step_vocab,
                 "vocab_size": None if vocab is None else len(vocab), "fit_rows": len(tr),
                 "test_file": args.test_file, "test_rows": len(te),
                 "a_offset_acc_test": (e_te == y_te).float().mean(0).tolist(),
                 "a_offset_acc_fit": (e_tr == y_tr).float().mean(0).tolist(),
                 "a_name_right_test": name_right(e_te, te, eos).float().mean().item(),
                 "a_name_right_fit": name_right(e_tr, tr, eos).float().mean().item(), "ridge": []}
    lens = torch.tensor([len(p.target) - 1 for p in te])
    res["a_name_right_by_len_test"] = {int(n): name_right(e_te[lens == n], [p for p, m in zip(te, lens == n) if m],
                                                          eos).float().mean().item() for n in lens.unique()}
    print(f"\nA = {args.a}; {args.steps} steps, vocab {args.step_vocab} ({res['vocab_size']}); fit {len(tr)} "
          f"joint_train rows, test {len(te)} rows of {args.test_file}")
    print("(i) A's own steps, per-offset token accuracy: test " + " / ".join(f"{x:.3f}" for x in res["a_offset_acc_test"])
          + "; fit " + " / ".join(f"{x:.3f}" for x in res["a_offset_acc_fit"]))
    print(f"    whole name right: test {res['a_name_right_test']:.3f} (by name length "
          + ", ".join(f"{k}: {v:.3f}" for k, v in res["a_name_right_by_len_test"].items())
          + f"), fit {res['a_name_right_fit']:.3f}")
    classes = sorted(set(y_tr.flatten().tolist()) | set(y_te.flatten().tolist()))
    cls = {c: i for i, c in enumerate(classes)}
    to_cls = lambda y: torch.tensor([cls[int(x)] for x in y])  # noqa: E731
    groups = [p.person for p in tr]
    print("(ii) ridge, offset-j token from the state at step j: held-out accuracy (grouped CV on train people)")
    print("| layer | " + " | ".join(f"offset {j}" for j in range(args.steps)) + " |\n|---|" + "---|" * args.steps)
    for L in args.layers:
        row = {"layer": L}
        for j in range(args.steps):
            acc, cv, lam = grouped_ridge(f_tr[(L, j)], to_cls(y_tr[:, j]), groups, f_te[(L, j)],
                                         to_cls(y_te[:, j]), len(classes))
            row[j] = {"test": acc, "cv": cv, "lam": lam}
        res["ridge"].append(row)
        print(f"| {L} | " + " | ".join(f"{row[j]['test']:.3f} ({row[j]['cv']:.3f})" for j in range(args.steps))
              + " |", flush=True)
    if args.b:
        del a
        b = AutoModelForCausalLM.from_pretrained(args.b, dtype=dtype).to(args.device).eval()
        names = a_names(tok, e_te, eos)
        lit = [prompt_text({"question": r["literal"]}) for r in test_rows]
        sub = [prompt_text({"question": r["question"][:r["span"][0]] + n + r["question"][r["span"][1]:]})
               for r, n in zip(test_rows, names)]
        own = [prompt_text(r) for r in test_rows]
        for name, prompts in (("c6o", lit), ("c6s", sub), ("b_alone", own)):
            preds = b_answers(b, tok, prompts, args.device)
            res[name] = sum(exact_match(p, r["answer"]) for p, r in zip(preds, test_rows)) / len(test_rows)
        print(f"(iii) B on the same rows: c6o {res['c6o']:.3f}, c6s {res['c6s']:.3f}, B alone {res['b_alone']:.3f}")
    worst = min(res["a_offset_acc_test"])
    res["go"] = worst >= 0.8
    print(f"\npre-registration (1): min per-offset token accuracy on held-out people {worst:.3f} "
          f"(go >= 0.8): {'GO' if res['go'] else 'NO GO'}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
