#!/usr/bin/env python3
"""Tier 2 latent confabulation probe (plan step 17, pre-registration (5)): is the bus readable?

    python3 scripts/dl385/_tier2_latent_probe.py <bridge run dir> [--fit-file joint_train] [--fit-rows 3000]
        [--test-file joint_ood_key] [--limit 2000] [--device cuda] [--batch 256] [--json out.json]

For each row the bridge's reader is run on the prompt (bus written from A's prompt and steps) and three feature
sets are taken at the span: (bus) the aligned latents the reader's head reads, per slot, at the span's last token
and averaged over the span; (head) the head's top-1 probability and entropy per aligned offset; (B) B's own tapped
state at the span's last token on the bridged forward. The label is whether the bridged B answers the row
correctly (greedy, exact match). A standardised L2 logistic regression is fit on --fit-file rows (train people)
and scored on --test-file (held-out people): AUC >= 0.8 = "the bus is readable" (opens the support-layer research
nodes), < 0.6 = not. The behavioural margin AUC (callosum.eval.confabulation) is the comparison.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from callosum.data.adapters import load_rows
from callosum.eval.confabulation import auc
from callosum.eval.scoring import exact_match
from callosum.eval.tier1_eval import load_run, predict
from callosum.models.specialists import TapHooks
from callosum.train.data import collate_prompt, encode, to_device
from callosum.train.trainees import load_tokenizer


@torch.no_grad()
def features(tr, tok, rows: list[dict], device, batch: int) -> dict[str, torch.Tensor]:
    enc = encode(tok, rows, 256)
    out: dict[str, list] = {"bus": [], "head": [], "b": []}
    reader = tr.reader
    b_model = tr.cm.specialists[reader]
    for i in range(0, len(enc), batch):
        bt = to_device(collate_prompt(enc[i:i + batch], tok.pad_token_id, tr.writer_steps), device)
        r = bt["reader"]
        with TapHooks(b_model, [tr.cm.taps[reader][-1]]) as hooks:
            tr.cm(reader, r, {w: bt["writer"] for w in tr.writers})
        span = r["write_mask"].bool()
        last = span.int().cumsum(1).argmax(1)  # last span token per row (left-padded prompts)
        ar = torch.arange(span.shape[0], device=span.device)
        bus_f, head_f = [], []
        for s in range(len(tr.cm.taps[reader])):
            rd = tr.cm.bus.readers[s][reader]
            ctx = next(iter(rd.last_ctx.values())).float()
            lg = next(iter(rd.last_logits.values())).float()
            w = span.unsqueeze(-1).float()
            bus_f += [ctx[ar, last], (ctx * w).sum(1) / w.sum(1).clamp_min(1)]
            p = lg.softmax(-1)
            ent = -(p * p.clamp_min(1e-9).log()).sum(-1)
            head_f += [(p.max(-1).values * span).sum(1, keepdim=True) / span.sum(1, keepdim=True).clamp_min(1),
                       (ent * span).sum(1, keepdim=True) / span.sum(1, keepdim=True).clamp_min(1)]
        out["bus"].append(torch.cat(bus_f, -1).cpu())
        out["head"].append(torch.cat(head_f, -1).cpu())
        out["b"].append(hooks.captured[0][ar, last].float().cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def logistic_auc(Xtr, ytr, Xte, yte, lam: float = 1e-2, steps: int = 500) -> float | None:
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    w = torch.zeros(Ztr.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")
    y = ytr.float()

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Ztr @ w + b, y) + lam * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    s = (Zte @ w + b).detach()
    return auc(s[yte.bool()].tolist(), s[~yte.bool()].tolist())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--fit-file", default="joint_train")
    ap.add_argument("--fit-rows", type=int, default=3000)
    ap.add_argument("--test-file", default="joint_ood_key")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cfg, summary, tr = load_run(Path(a.run), a.device)
    tok = load_tokenizer(cfg.tokenizer or cfg.models[cfg.reader])
    tr.pad = tok.pad_token_id
    data = Path(cfg.data_dir)
    fit = load_rows(data / f"{a.fit_file}.jsonl")
    fit = [fit[i] for i in torch.randperm(len(fit), generator=torch.Generator().manual_seed(0)).tolist()[:a.fit_rows]]
    test = load_rows(data / f"{a.test_file}.jsonl")[:a.limit]
    res: dict = {"run": a.run, "condition": cfg.condition, "seed": summary["seed"], "fit_file": a.fit_file,
                 "test_file": a.test_file}
    labels = {}
    for name, rows in (("fit", fit), ("test", test)):
        preds = predict(tr, tok, rows, a.device, a.batch)
        labels[name] = torch.tensor([exact_match(preds.get(r["id"]), r["answer"]) for r in rows])
        res[f"{name}_accuracy"] = labels[name].float().mean().item()
    f_fit, f_test = features(tr, tok, fit, a.device, a.batch), features(tr, tok, test, a.device, a.batch)
    for k in ("bus", "head", "b"):
        res[f"auc_{k}"] = logistic_auc(f_fit[k], labels["fit"], f_test[k], labels["test"])
    res["auc_all"] = logistic_auc(torch.cat([f_fit[k] for k in f_fit], -1), labels["fit"],
                                  torch.cat([f_test[k] for k in f_test], -1), labels["test"])
    aucs = [v for k, v in res.items() if k.startswith("auc_") and v is not None]
    best = max(aucs) if aucs else None  # None: the test rows were all right or all wrong
    res["verdict"] = ("undefined" if best is None else "readable" if best >= 0.8
                      else "not readable" if best < 0.6 else "between")
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
