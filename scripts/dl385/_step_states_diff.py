#!/usr/bin/env python3
"""Debug (2026-10-26): ComposedModel._step_states vs _a_step_probe.step_states on the same rows.

    python3 scripts/dl385/_step_states_diff.py --config configs/tier1/c3step-tier1-k1.yaml [--rows 32]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


from _a_step_probe import digit_ids, key_prefixes, step_states
from callosum.data.adapters import load_rows
from callosum.train.config import RunConfig
from callosum.train.data import collate_prompt, encode, to_device
from callosum.train.trainees import build_trainee, load_tokenizer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tier1/c3step-tier1-k1.yaml")
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cfg = RunConfig.from_yaml(a.config)
    tr = build_trainee(cfg, a.device, 0)
    tok = load_tokenizer(cfg.tokenizer)
    data = Path(cfg.data_dir)
    values = {r["key"]: r["value"] for r in load_rows(data / "keys.jsonl")}
    rows = load_rows(data / "joint_train.jsonl")[: a.rows]
    A = tr.cm.specialists["a"]
    name = "a"
    # mine
    items = encode(tok, rows, 128)
    b = to_device(collate_prompt(items, tok.pad_token_id, 1), a.device)
    w = b["writer"]
    ids, mask, key_ends = w["input_ids"], w["attention_mask"].bool(), w["key_ends"]
    starts = mask.int().argmax(1)
    my_prefix = [[ids[r, int(starts[r]):int(key_ends[r, k]) + 1].tolist() for k in range(key_ends.shape[1]) if key_ends[r, k] >= 0]
                 for r in range(len(rows))]
    with __import__("torch").no_grad():
        pl = A(input_ids=w["input_ids"], attention_mask=w["attention_mask"]).logits
    st, valid = tr.cm._step_states(A, name, w, pl)
    # probe
    dig = digit_ids(tok)
    ps = key_prefixes(tok, rows, values)
    so = step_states(A, ps, [28], 1, "digits", dig, tok.pad_token_id, 64, a.device)
    probe_prefix: dict[tuple[int, int], list[int]] = {(p.row, p.ki): p.ids for p in ps}
    n_bad = 0
    for r in range(len(rows)):
        for k, pre in enumerate(my_prefix[r]):
            if probe_prefix.get((r, k)) != pre:
                n_bad += 1
                if n_bad <= 3:
                    print(f"row {r} key {k}: mine {tok.decode(pre)!r} vs probe {tok.decode(probe_prefix.get((r, k), []))!r}")
    print(f"prefix mismatches: {n_bad} / {sum(len(x) for x in my_prefix)}")
    # fed tokens and states for key 0 of each row
    fed_probe = {(p.row, p.ki): int(so.fed[i, 0]) for i, p in enumerate(ps)}
    feats_probe = {(p.row, p.ki): so.feats[(28, 1)][i] for i, p in enumerate(ps)}
    # recompute my fed token by rerunning one step manually on my prefix for key 0, row 0
    diffs = []
    for r in range(len(rows)):
        for k in range(key_ends.shape[1]):
            if key_ends[r, k] < 0:
                continue
            mine = st[0][r, k].float().cpu()  # slot 0 = block 27 output (pre final norm); probe layer 28 = post norm
            probe = feats_probe[(r, k)]
            diffs.append((mine - probe).abs().max().item())
    print(f"state max|diff| (block 27 pre-norm vs probe hidden_states[28] post-norm; expected large): "
          f"median {sorted(diffs)[len(diffs) // 2]:.3f}")
    # compare pre-norm properly: rerun probe-style but capture block 27 via output_hidden_states[27+1]? hidden_states[28]
    # is post-norm, hidden_states[27] = block 26 output. Compare mine slot 1 (block 26) to probe layer 27.
    so27 = step_states(A, ps, [27], 1, "digits", dig, tok.pad_token_id, 64, a.device)
    f27 = {(p.row, p.ki): so27.feats[(27, 1)][i] for i, p in enumerate(ps)}
    d27 = []
    for r in range(len(rows)):
        for k in range(key_ends.shape[1]):
            if key_ends[r, k] < 0:
                continue
            d27.append((st[1][r, k].float().cpu() - f27[(r, k)]).abs().max().item())
    print(f"block 26 output: mine (slot 1) vs probe layer 27: max|diff| median {sorted(d27)[len(d27) // 2]:.4f}, "
          f"max {max(d27):.4f}; rms of the probe state {f27[(0, 0)].pow(2).mean().sqrt():.3f}")
    print(f"fed tokens: {[fed_probe[(0, k)] for k in range(len(my_prefix[0]))]} (probe row 0) vs mine "
          f"{tr.cm.last_step_tokens[0].tolist()}")
    # isolate the forward: the probe's loop on MY prefixes, block 26 (layer 27)
    from _a_step_probe import Prefix
    mine_ps = [Prefix(r, k, "", 0, pre) for r in range(len(rows)) for k, pre in enumerate(my_prefix[r])]
    so_m = step_states(A, mine_ps, [27], 1, "digits", dig, tok.pad_token_id, 64, a.device)
    dm = []
    for i, p in enumerate(mine_ps):
        dm.append((st[1][p.row, p.ki].float().cpu() - so_m.feats[(27, 1)][i]).abs().max().item())
    print(f"probe loop on my prefixes vs my states (block 26): max|diff| median {sorted(dm)[len(dm) // 2]:.4f} max {max(dm):.4f}; "
          f"fed row 0 {[int(so_m.fed[i, 0]) for i, p in enumerate(mine_ps) if p.row == 0]}")
    print("row 0 prefixes mine:", [tok.decode(x) for x in my_prefix[0]])
    print("row 0 prefixes probe:", [tok.decode(probe_prefix[(0, k)]) for k in range(len(my_prefix[0]))])
    print(f"valid row 0: {valid[0].tolist()}  key_ends row 0: {key_ends[0].tolist()}  starts {int(starts[0])}")
    return 0




def _single(argv=None) -> int:
    """One prefix, three ways: hidden_states[27] vs TapHooks block 26 on the same call, vs _step_states."""
    import torch

    from callosum.models.specialists import TapHooks
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tier1/c3step-tier1-k1.yaml")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cfg = RunConfig.from_yaml(a.config)
    tr = build_trainee(cfg, a.device, 0)
    tok = load_tokenizer(cfg.tokenizer)
    A = tr.cm.specialists["a"]
    ids = torch.tensor([tok("What is K1324", add_special_tokens=False)["input_ids"] + [22]], device=a.device)
    mask = torch.ones_like(ids)
    pos = (mask.cumsum(-1) - 1)
    with TapHooks(A, [27, 26, 25]) as hooks:
        out = A(input_ids=ids, attention_mask=mask, position_ids=pos, output_hidden_states=True)
    for L, s in ((28, 0), (27, 1), (26, 2)):
        hs = out.hidden_states[L][0, -1].float()
        cap = hooks.captured[s][0, -1].float()
        print(f"hidden_states[{L}] vs TapHooks block {27 - s}: max|diff| {(hs - cap).abs().max().item():.4f}  rms {hs.pow(2).mean().sqrt():.2f}")
    with TapHooks(A, [27, 26, 25]) as hooks2:
        A(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1)
    for s in range(3):
        print(f"with logits_to_keep=1, block {27 - s}: max|diff| vs plain {(hooks2.captured[s][0, -1].float() - hooks.captured[s][0, -1].float()).abs().max().item():.4f}")
    w = {"input_ids": ids[:, :-1], "attention_mask": mask[:, :-1], "key_ends": torch.tensor([[ids.shape[1] - 2]], device=a.device)}
    with torch.no_grad():
        pl = A(input_ids=w["input_ids"], attention_mask=w["attention_mask"]).logits
    st, valid = tr.cm._step_states(A, "a", w, pl)
    print("fed", tr.cm.last_step_tokens.tolist(), "valid", valid.tolist())
    for s in range(3):
        print(f"_step_states block {27 - s}: max|diff| vs plain {(st[s][0, 0].float() - hooks.captured[s][0, -1].float()).abs().max().item():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(_single() if "--single" in sys.argv and sys.argv.remove("--single") is None else main())
