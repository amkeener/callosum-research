"""7B scale check: pair configs, file layout, the prompt freeze and resumable JSONL (plan-adw-7b-scale-check).
No torch import: the stage scripts' `--print` dry runs use this alone.

Layout under `out` (default $CALLOSUM_SCRATCH/scale7b):
    data/<split>-s<seed>-p<P>.jsonl                       rows (callosum.data.musique_split)
    writer/<pair>/<split>-s<seed>-p<P>.<mode>.jsonl       writer records (plain | wu | closed), + .done.json
    preds/<pair>/<split>-s<seed>-p<P>/<arm>.jsonl         preds rows per arm, + done.json
    preds/<pair>/select.json, gates.json, curves-<split>-s<seed>.json, reading.json
    probe/<model>.ref.json (fp32 CPU reference), probe/<model>.json
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "experiments" / "scale7b" / "prompts.lock"
FROZEN_SPLITS = ("cal", "test")


def scratch() -> str:
    return os.environ.get("CALLOSUM_SCRATCH", "./scratch")


def load_pair(path: str | Path) -> dict:
    """The pair YAML with {scratch} resolved; `models` is the chain in order (N = 2 is config)."""
    import yaml
    cfg = yaml.safe_load(Path(path).read_text())
    for k in ("data", "out"):
        cfg[k] = str(cfg[k]).format(scratch=scratch())
    if len(cfg["models"]) < 2 or cfg["models"][-1]["role"] != "reader":
        raise ValueError("models: writers in order, then the final reader")
    if cfg.get("dtype", "fp16") not in ("fp16", "fp32"):
        raise ValueError("dtype: fp16 | fp32 (never bf16)")
    return cfg


def model_of(cfg: dict, role: str) -> str:
    return next(m["id"] for m in cfg["models"] if m["role"] == role)


def stem(split: str, seed: int, P: int) -> str:
    return f"{split}-s{seed}-p{P}"


def paths(cfg: dict, split: str, seed: int, P: int | None = None, out: str | None = None,
          limit: int | None = None) -> dict[str, Path]:
    """A --limit run (a preflight) writes beside the full run (`-limit<N>`), never into it."""
    P = int(P or cfg["P"])
    base = Path(out or cfg["out"])
    st = stem(split, seed, P)
    if limit:
        base = base / f"limit{limit}"
    return {"data": Path(cfg["data"]) / f"{st}.jsonl", "writer": base / "writer" / cfg["name"] / st,
            "preds": base / "preds" / cfg["name"] / st, "pair": base / "preds" / cfg["name"],
            "probe": base / "probe", "logs": base / "logs"}


def writer_file(stem_path: Path, mode: str) -> Path:
    return Path(f"{stem_path}.{mode}.jsonl")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lock_state(prompts: str | Path, lock: Path = LOCK) -> dict:
    """Is the prompt file the frozen one? {"frozen": bool, "sha256": current, "locked": the lock's or None}."""
    cur = file_sha256(ROOT / prompts if not Path(prompts).is_absolute() else Path(prompts))
    locked = json.loads(lock.read_text())["sha256"] if lock.is_file() else None
    return {"frozen": locked == cur, "sha256": cur, "locked": locked}


def write_lock(prompts: str | Path, P: int, note: str = "", lock: Path = LOCK) -> dict:
    st = lock_state(prompts, lock)
    body = {"prompts": str(prompts), "sha256": st["sha256"], "P": int(P), "note": note}
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps(body, indent=1) + "\n")
    return body


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:   # a line cut by a kill: dropped, its row runs again
                break
    return out


def complete(files: dict[str, Path], ids: list[str]) -> list[str]:
    """Names whose file already holds every id (left alone by a rerun)."""
    want = set(ids)
    return [n for n, p in files.items() if want <= {r["id"] for r in read_jsonl(p)}]


def resume(files: dict[str, Path], ids: list[str]) -> set[str]:
    """Rows already complete in every file. Each file is rewritten to exactly those rows (one line per id, the
    first), so a resumed stage appends without duplicates. -> the done ids. Pass only the files still to be
    completed (`complete` names the finished ones): a file with no rows empties the others."""
    if not files:
        return set(ids)
    have = {n: {} for n in files}
    for n, p in files.items():
        for r in read_jsonl(p):
            have[n].setdefault(r["id"], r)
    want = set(ids)
    done = set.intersection(*(set(v) for v in have.values())) & want if have else set()
    for n, p in files.items():
        if p.is_file() and (set(have[n]) != done or len(read_jsonl(p)) != len(done)):
            p.write_text("".join(json.dumps(have[n][i]) + "\n" for i in ids if i in done))
    return done


def append(path: Path, recs: list[dict]) -> None:
    with Path(path).open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in recs)
        fh.flush()


def cpu_threads() -> int:
    """Threads a CPU run may use on the shared host (SCALE7B_CPU_THREADS, default 4)."""
    return max(1, int(os.environ.get("SCALE7B_CPU_THREADS", "4")))


def quiet_wait(now: datetime | None = None, sleep=time.sleep) -> float:
    """Shared-host quiet window: SCALE7B_QUIET="HH:MM-HH:MM" (UTC, same day). Inside it a CPU run sleeps until the
    window ends (called between batches, so set the start a batch early). -> seconds slept."""
    spec = os.environ.get("SCALE7B_QUIET", "")
    if "-" not in spec:
        return 0.0
    now = now or datetime.now(timezone.utc)
    a, b = (tuple(int(x) for x in part.split(":")) for part in spec.split("-"))
    cur = (now.hour, now.minute)
    if not a <= cur < b:
        return 0.0
    wait = (b[0] - now.hour) * 3600 + (b[1] - now.minute) * 60 - now.second
    sleep(max(0, wait))
    return float(max(0, wait))
