"""Dump C2C per-layer gate logits from a fuser checkpoint directory.

Reads projector_{i}.pt state dicts on CPU (no model load) and records the scalar
key/value gate logits plus the hard-gate state used at eval time (logit > 0 => open).
This is the prior for Callosum's tap placement.

  python dump_gates.py --checkpoint <dir with projector_*.pt> --out gates.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch


def dump(checkpoint: Path) -> Dict[str, Any]:
    files = sorted(checkpoint.glob("projector_*.pt"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))
    if not files:
        raise FileNotFoundError(f"no projector_*.pt under {checkpoint}")
    layers: List[Dict[str, Any]] = []
    for f in files:
        sd = torch.load(f, map_location="cpu", weights_only=True)
        k = float(sd["key_gate_logit"])
        v = float(sd["value_gate_logit"])
        temp = float(sd["gate_temperature"]) if "gate_temperature" in sd else None
        layers.append({
            "layer": int(re.findall(r"\d+", f.name)[0]),
            "key_logit": k, "value_logit": v,
            "key_open": k > 0, "value_open": v > 0,
            "gate_temperature": temp,
            "n_params": int(sum(t.numel() for t in sd.values() if hasattr(t, "numel"))),
        })
    return {
        "checkpoint": str(checkpoint),
        "n_layers": len(layers),
        "n_key_open": sum(1 for x in layers if x["key_open"]),
        "n_value_open": sum(1 for x in layers if x["value_open"]),
        "layers": layers,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = dump(Path(a.checkpoint))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(d, indent=2))
    print(f"{d['n_layers']} layers: key open {d['n_key_open']}, value open {d['n_value_open']} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
