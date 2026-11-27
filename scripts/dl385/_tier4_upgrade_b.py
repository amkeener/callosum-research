#!/usr/bin/env python3
"""_tier4_upgrade_b.py - b(N = 8): the measured cost of one domain update (plan-adw-phase4-tier4 step 14, "Break-even").

    python3 scripts/dl385/_tier4_upgrade_b.py [--scratch $CALLOSUM_SCRATCH] [--spec-run spec-d0v2-tier4-s0]
        [--router-run router-n8v2-tier4-s42] [--out <scratch>/tier4/b_of_n8.json] [--print]

b = GPU-h of the specialist retrain (D0 on its v2 corpus) + GPU-h of the router refit, each the `gpu_hours` of the
run's summary.json (the training loop's wall time, quick evals included: the same measure as every S(N) term in
_tier4_queue_generalists.py). Writes {"n": 8, "b": ..., "parts": {"specialist": ..., "router_refit": ...}, "runs": {the
two summaries' step counts, stop reasons and evals}}. The plan assumes b constant in N (one specialist is the same
size at every N; the router refit grows slightly) and says so. Exit: 0 written, 3 a summary missing or unreadable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SUMMARY_KEYS = ("steps_done", "stop_reason", "gpu_hours", "nonfinite", "trainable_params", "final_eval", "eval")


def gpu_hours(summary: dict) -> float:
    return float(summary.get("gpu_hours") or summary.get("gpu_hours_train"))


def b_of(spec: dict, router: dict, n: int = 8) -> dict:
    parts = {"specialist": round(gpu_hours(spec), 4), "router_refit": round(gpu_hours(router), 4)}
    return {"n": n, "b": round(sum(parts.values()), 4), "parts": parts,
            "runs": {name: {k: s[k] for k in SUMMARY_KEYS if k in s}
                     for name, s in (("specialist", spec), ("router_refit", router))},
            "note": "b = retrain one specialist + refit the router, GPU-h from summary.json; assumed constant in N"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", default=os.environ.get("CALLOSUM_SCRATCH", "./scratch"))
    ap.add_argument("--spec-run", default="spec-d0v2-tier4-s0")
    ap.add_argument("--router-run", default="router-n8v2-tier4-s42")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=None, help="default <scratch>/tier4/b_of_n<N>.json")
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args(argv)
    runs = Path(a.scratch) / "tier4" / "runs"
    out = Path(a.out or Path(a.scratch) / "tier4" / f"b_of_n{a.n}.json")
    paths = {name: runs / run / "summary.json" for name, run in (("specialist", a.spec_run), ("router_refit", a.router_run))}
    if a.print:
        print(f"upgrade_b: {paths} -> {out}")
        return 0
    try:
        spec, router = (json.loads(paths[k].read_text()) for k in ("specialist", "router_refit"))
        rep = b_of(spec, router, a.n)
    except (OSError, TypeError, ValueError, KeyError) as e:
        print(f"upgrade_b: {e}", file=sys.stderr)
        return 3
    rep["runs"]["specialist"]["run"] = a.spec_run
    rep["runs"]["router_refit"]["run"] = a.router_run
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"b(N={a.n}) = {rep['b']} GPU-h = specialist {rep['parts']['specialist']} + router refit "
          f"{rep['parts']['router_refit']} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
