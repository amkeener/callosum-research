"""Pre-download the models, released fuser and datasets for the C2C reproduction.

Runs on dl385 inside the C2C venv (called by setup_venv.sh). Everything lands in the
hub cache under HF_HOME; `datasets.load_dataset` finds the parquet files there.
"""
from __future__ import annotations

import os
import sys

from huggingface_hub import snapshot_download

MODELS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen2.5-0.5B-Instruct"]
FUSER_REPO = "nics-efc/C2C_Fuser"
FUSER_FOLDER = "qwen3_0.6b+qwen2.5_0.5b_Fuser"
DATASETS = [
    "edinburgh-dawg/mmlu-redux-2.0",
    "allenai/openbookqa",
    "allenai/ai2_arc",
    "ceval/ceval-exam",
    "teknium/OpenHermes-2.5",
]


def main() -> int:
    print(f"HF_HOME={os.environ.get('HF_HOME', '~/.cache/huggingface')}")
    for repo in MODELS:
        p = snapshot_download(repo)
        print(f"model   {repo}: {p}")
    p = snapshot_download(FUSER_REPO, allow_patterns=[f"{FUSER_FOLDER}/*"])
    final = os.path.join(p, FUSER_FOLDER, "final")
    n = len([f for f in os.listdir(final) if f.endswith(".pt")]) if os.path.isdir(final) else 0
    print(f"fuser   {FUSER_REPO}/{FUSER_FOLDER}: {final} ({n} projector .pt files)")
    if n == 0:
        print("download_assets: fuser folder missing projector files", file=sys.stderr)
        return 1
    for repo in DATASETS:
        p = snapshot_download(repo, repo_type="dataset")
        print(f"dataset {repo}: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
