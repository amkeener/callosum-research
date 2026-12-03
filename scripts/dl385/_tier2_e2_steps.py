#!/usr/bin/env python3
"""E2 diagnostics, D4's state collection (plan-adw-e2-diagnostics; pre-registration: experiments/tier2/README.md,
"E2 diagnostics (descriptive)"). Eval only: A2 from the freeze, loaded exactly as run 2's runner loads it
(`_tier2_inhibit.load_chain`: fp16 on the card, fp32 on cpu), never bf16; nothing trains.

    python3 scripts/dl385/_tier2_e2_steps.py [--files joint_train joint_val_key] [--data DIR] [--cache DIR]
        [--out DIR] [--device cuda:0] [--batch 128] [--limit N] [--force] [--print]

Per row: A2 is teacher-forced on the TRUE bridge name (owner decision 2): the writer prefix (run 2's
`writer_prefix`) followed by the name's first min(3, L) tokens as they follow a space, in one left-padded pass
(positions as `writer_pass`). Stored:
  final   (N, 4, d) fp16  the final-norm state after s = 0, 1, 2, 3 name tokens have been fed (step s exists when
                          s <= L; zeros otherwise; `valid`)
  mid     (N, 3, d) fp16  the residual entering layers 7, 14, 21 (`hidden_states[l]`) at step 0
  tf_argmax (N, 4)        A2's argmax over the step vocabulary (+ eos) at each valid step (-1 otherwise): the
                          teacher-forced agreement; the greedy name agreement is read from run 2's cached `toks`
  check                   step 0 against run 2's cached state, every row: cosine >= 0.999 and relative L2 error
                          <= 0.02 (fp16 tolerance). Any row outside it: the file is written with check.ok false and the
                          run exits 7; the analysis refuses such a file.
Out (default $CALLOSUM_SCRATCH/tier2/entity_vector_diag/states/<file>.pt, a new directory). Run 2's cache
(`--cache`, default $CALLOSUM_SCRATCH/tier2/entity_vector/states) is read only. A finished file with the same rows
and key is kept (--force redoes it). Never sets CUDA_VISIBLE_DEVICES (the GPU queue does).
Exit: 0 ok, 2 usage, 3 an input is missing, 7 the step-0 check failed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

FREEZE = "/path/to/host-disk/backups/callosum/freeze-2026-11-03"
RUN = f"{FREEZE}/tier2/runs/c3softt05-tier2-s0"
SPEC_A = f"{FREEZE}/tier2/runs/spec-a2-tier2-s0/final"
SPEC_B = f"{FREEZE}/tier2/runs/spec-b2-tier2-s0/final"
FILES = ("joint_train", "joint_val_key")
N_STEPS = 4            # s = 0..3
MID_LAYERS = (7, 14, 21)
COS_MIN = 0.999
REL_MAX = 0.02
STEPS_RULE = "teacher-forced true name, min(3, L) tokens fed, final-norm at prefix end + s, mid at step 0; v1"


def _scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def step_input(prefix: list[int], name: list[int]) -> tuple[list[int], int]:
    """The teacher-forced sequence (prefix + the name's first min(N_STEPS - 1, L) tokens) and that count."""
    n_fed = min(N_STEPS - 1, len(name))
    return list(prefix) + list(name[:n_fed]), n_fed


def step_positions(n_prefix: int, n_fed: int) -> list[int]:
    """Unpadded positions of the states after s = 0..n_fed tokens (step 0 = the prefix's last token)."""
    return [n_prefix - 1 + s for s in range(n_fed + 1)]


def valid_steps(L: int) -> list[bool]:
    return [s <= L for s in range(N_STEPS)]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def collect(A, tok, rows: list[dict], allowed, batch: int, device) -> dict:
    import torch

    from callosum.eval.chain import _embed
    from callosum.eval.entity_vector import name_ids, writer_prefix
    d = A.config.hidden_size
    n = len(rows)
    final = torch.zeros(n, N_STEPS, d, dtype=torch.float16)
    mid = torch.zeros(n, len(MID_LAYERS), d, dtype=torch.float16)
    tf = torch.full((n, N_STEPS), -1, dtype=torch.long)
    valid = torch.zeros(n, N_STEPS, dtype=torch.bool)
    al = allowed.to(device)
    for i in range(0, n, batch):
        chunk = rows[i:i + batch]
        seqs, meta = [], []
        for r in chunk:
            pre, name = writer_prefix(tok, r), name_ids(tok, r["bridge"])
            seq, n_fed = step_input(pre, name)
            seqs.append(seq)
            meta.append((len(pre), n_fed, len(name)))
        with torch.no_grad():
            emb, mask = _embed(A, seqs, None)
            pos = (mask.cumsum(1) - 1).clamp_min(0)
            out = A.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, output_hidden_states=True)
            H, hs = out.last_hidden_state, out.hidden_states
            width = mask.shape[1]
            for b, (seq, (n_pre, n_fed, L)) in enumerate(zip(seqs, meta)):
                off = width - len(seq)
                ps = [off + p for p in step_positions(n_pre, n_fed)]
                h = H[b, ps]
                final[i + b, :len(ps)] = h.half().cpu()
                lg = A.lm_head(h).float()[:, al]
                tf[i + b, :len(ps)] = al[lg.argmax(-1)].cpu()
                valid[i + b] = torch.tensor(valid_steps(L))
                mid[i + b] = torch.stack([hs[layer][b, ps[0]] for layer in MID_LAYERS]).half().cpu()
        print(f"  rows {i + len(chunk):6d}/{n}", flush=True)
    return {"final": final, "mid": mid, "tf_argmax": tf, "valid": valid}


def step0_check(final0, cached) -> dict:
    import torch
    a, c = final0.float(), cached.float()
    cos = torch.nn.functional.cosine_similarity(a, c, dim=-1)
    rel = (a - c).norm(dim=-1) / c.norm(dim=-1).clamp_min(1e-6)
    bad = ((cos < COS_MIN) | (rel > REL_MAX)).nonzero().flatten().tolist()
    return {"ok": not bad, "n": len(a), "n_bad": len(bad), "bad_rows": bad[:20], "cos_min": round(cos.min().item(), 6),
            "rel_max": round(rel.max().item(), 6), "rel_mean": round(rel.mean().item(), 6),
            "tolerance": {"cos_min": COS_MIN, "rel_max": REL_MAX}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", default=list(FILES))
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--a", default=SPEC_A)
    ap.add_argument("--b", default=SPEC_B)
    ap.add_argument("--data", default="data/tier2")
    ap.add_argument("--cache", default=os.path.join(_scratch(), "tier2", "entity_vector", "states"))
    ap.add_argument("--out", default=os.path.join(_scratch(), "tier2", "entity_vector_diag", "states"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="the first N rows per file (smoke runs)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--print", action="store_true", help="dry run: inputs, outputs, row counts; no model is loaded")
    a = ap.parse_args(argv)
    data, cache, out = Path(a.data), Path(a.cache), Path(a.out)
    missing = [str(data / f"{f}.jsonl") for f in a.files if not (data / f"{f}.jsonl").is_file()]
    missing += [str(cache / f"{f}.pt") for f in a.files if not (cache / f"{f}.pt").is_file()]
    missing += [str(data / "entities.jsonl")] if not (data / "entities.jsonl").is_file() else []
    missing += [p for p in (a.a, a.b) if not (Path(p) / "config.json").is_file()]
    missing += [str(Path(a.run) / x) for x in ("run_config.json", "summary.json", "final/bus.pt")
                if not (Path(a.run) / x).is_file()]
    if a.print:
        print(f"e2_steps: files={a.files} device={a.device} batch={a.batch} limit={a.limit} a={a.a} cache={cache} "
              f"-> {out}" + (f" MISSING {missing}" if missing else ""))
        for f in a.files:
            p = data / f"{f}.jsonl"
            nrow = len(_jsonl(p)) if p.is_file() else 0
            nrow = min(nrow, a.limit) if a.limit else nrow
            print(f"  {f:16s} rows={nrow:6d} steps={N_STEPS} mid={list(MID_LAYERS)} "
                  f"{'kept' if (out / f'{f}.pt').is_file() and not a.force else 'to run'}")
        return 0
    if missing:
        print(f"e2_steps: missing {missing}", file=sys.stderr)
        return 3

    import torch

    import _tier2_inhibit as ti
    from callosum.eval.entity_vector import cache_key
    from callosum.train.data import entity_vocab
    if torch.device(a.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    t0 = time.time()
    ns = argparse.Namespace(run=a.run, a=a.a, b=a.b, data=str(data), device=a.device)
    tr, tok = ti.load_chain(ns)
    A = tr.cm.specialists[tr.writers[0]]
    eos = int(tok.eos_token_id)
    allowed = torch.tensor(sorted(set(entity_vocab(tok, data)) | {eos}))
    rc = 0
    for f in a.files:
        rows = _jsonl(data / f"{f}.jsonl")
        rows = rows[:a.limit] if a.limit else rows
        C = torch.load(cache / f"{f}.pt", map_location="cpu", weights_only=False)
        if C["ids"][:len(rows)] != [r["id"] for r in rows]:
            print(f"e2_steps: {f}: the cached states' rows differ from the data", file=sys.stderr)
            return 3
        key = cache_key(rule=STEPS_RULE, cached=C["key"], writer=a.a, steps=N_STEPS, mid=list(MID_LAYERS))
        p = out / f"{f}.pt"
        if p.is_file() and not a.force:
            old = torch.load(p, map_location="cpu", weights_only=False)
            if old.get("ids") == [r["id"] for r in rows] and old.get("key") == key:
                print(f"e2_steps: {f} kept ({p}); step-0 check ok={old['check']['ok']}")
                rc = rc or (0 if old["check"]["ok"] else 7)
                continue
        print(f"e2_steps: {f} n={len(rows)}", flush=True)
        res = collect(A, tok, rows, allowed, a.batch, a.device)
        res["check"] = step0_check(res["final"][:, 0], C["state"][:len(rows)])
        res.update(ids=[r["id"] for r in rows], key=key, cached_key=C["key"], mid_layers=list(MID_LAYERS),
                   device=a.device, dtype=str(next(A.parameters()).dtype), limit=a.limit)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        torch.save(res, tmp)
        os.replace(tmp, p)
        print(f"e2_steps: {f} step-0 check {res['check']}", flush=True)
        if not res["check"]["ok"]:
            rc = 7
    print(f"e2_steps: {'STEP-0 CHECK FAILED' if rc else 'done'} after {(time.time() - t0) / 60:.1f} min", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
