"""Debug (2026-10-25): decompose a trained C3 bridge's loss on one joint_train batch, and test whether
the bridge is content-blind because of massive activations.

    python3 scripts/dl385/_bridge_loss_diag.py <run dir with final/bus.pt> <config yaml> [n_rows] [--device cpu]

Loss: (1) B alone (= the bridge at step 0, gates zero), (2) the trained bridge, (3) the trained bridge
with the writer fed another row's prompt (derangement). (2) ~ (3) means the bridge's contribution is
content-independent.
Writer side, per slot: |h_a| stats; after the Writer's LayerNorm the share of squared norm in the top 3
dims (1.0 = the massive-activation dims own the normalised vector) and the mean cosine between the
LayerNorm outputs of different prompts at one position (1.0 = identical whatever the prompt); the mean
off-diagonal cosine between the latents of different prompts (1.0 = content-blind bus).
Reader side, per slot: the same for B's stream, the reader's query and the residual add delta, plus
|delta| / |h| and the gate means.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

from callosum.bridge import bus as bus_mod
from callosum.bridge.composed import derange_writer
from callosum.data.adapters import load_rows
from callosum.train.config import RunConfig
from callosum.train.data import answer_loss, collate_train, encode
from callosum.train.trainees import BridgeTrainee, load_tokenizer

POS = 5  # a prompt position every row has


def hstats(h: torch.Tensor) -> dict:
    hf = h.float()
    med = hf.abs().median().item()
    return {"|h|": round(hf.norm(dim=-1).mean().item(), 1), "max|h|": round(hf.abs().amax().item(), 1),
            "median|h|": round(med, 3), "dims>100xmed": int((hf.abs().amax(dim=(0, 1)) > 100 * med).sum())}


def top3_share(z: torch.Tensor) -> float:
    e = z.float().pow(2)
    return round((e.topk(3, dim=-1).values.sum(-1) / e.sum(-1)).mean().item(), 3)


def xcos(v: torch.Tensor) -> float:
    """Mean off-diagonal cosine between rows (one vector per prompt)."""
    v = v.float().flatten(1)
    v = v / (v.norm(dim=-1, keepdim=True) + 1e-9)
    c = v @ v.T
    n = v.shape[0]
    return round(((c.sum() - c.diag().sum()) / (n * (n - 1))).item(), 3)


def main(argv: list[str]) -> int:
    run, yaml = Path(argv[0]), argv[1]
    n = int(argv[2]) if len(argv) > 2 and not argv[2].startswith("--") else 128
    device = argv[argv.index("--device") + 1] if "--device" in argv else "cpu"
    cfg = RunConfig.from_yaml(yaml)
    t = BridgeTrainee(cfg, device, torch.float32, 42)
    t.load_trainable_state(torch.load(run / "final" / "bus.pt", map_location=device))
    tok = load_tokenizer(cfg.tokenizer)
    t.pad = tok.pad_token_id
    rows = load_rows(Path("data/tier1/joint_train.jsonl"))
    rows = random.Random(0).sample(rows, n)
    batch = collate_train(encode(tok, rows), tok.pad_token_id)
    batch = {k: ({kk: vv.to(device) for kk, vv in v.items()} if isinstance(v, dict) else v)
             for k, v in batch.items()}
    r = batch["reader"]
    wstats: dict[int, dict] = {}
    rstats: dict[int, dict] = {}
    origW, origR = bus_mod.Writer.forward, bus_mod.Reader.forward

    def patchedW(self, h, mask):
        lat, lm = origW(self, h, mask)
        z = self.norm(h.float())
        wstats[id(self)] = {**hstats(h), "LN top3 share": top3_share(z), "LN xcos@pos": xcos(z[:, POS]),
                            "latents xcos": xcos(lat)}
        return lat, lm

    def patchedR(self, h, bus, write_mask=None):
        out = origR(self, h, bus, write_mask)
        hf = h.float()
        z = self.norm(hf)
        q = self.query(z)
        d = out.float() - hf
        rstats[id(self)] = {**hstats(h), "LN top3 share": top3_share(z), "query xcos@pos": xcos(q[:, POS]),
                            "delta xcos@pos": xcos(d[:, POS]), "|delta|": round(d.norm(dim=-1).mean().item(), 1),
                            "|delta|/|h|": round((d.norm(dim=-1) / hf.norm(dim=-1)).mean().item(), 3)}
        return out

    bus_mod.Writer.forward, bus_mod.Reader.forward = patchedW, patchedR
    with torch.no_grad():
        b = t.cm.specialists["b"]
        l_alone = answer_loss(b(input_ids=r["input_ids"], attention_mask=r["attention_mask"]).logits,
                              r["labels"]).item()
        l_bridge = t.loss(batch).item()
        gates = {k: round(v["mean"], 3) for k, v in t.gate_stats().items()}
        w_snapshot, r_snapshot = list(wstats.values()), list(rstats.values())
        w, _ = derange_writer(batch["writer"], random.Random(0))
        l_derange = answer_loss(t.cm("b", {"input_ids": r["input_ids"], "attention_mask": r["attention_mask"], "write_mask": r.get("write_mask")},
                                     {"a": w}), r["labels"]).item()
    print(f"n={n} loss: B alone {l_alone:.3f} | trained bridge {l_bridge:.3f} | deranged writer {l_derange:.3f}")
    print(f"gate means {gates}")
    for s, v in enumerate(w_snapshot):
        print(f"slot {s} writer a: {v}")
    for s, v in enumerate(r_snapshot):
        print(f"slot {s} reader b: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
