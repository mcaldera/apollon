"""Central path resolution. Everything large lives under APOLLON_DATA_DIR (default /data/tmp/apollon)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env", override=False)

DATA_DIR = Path(os.environ.get("APOLLON_DATA_DIR", "/data/tmp/apollon"))
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"
EMBEDDINGS = DATA_DIR / "embeddings"
CHECKPOINTS = DATA_DIR / "checkpoints"
RUNS = DATA_DIR / "runs"
EXPORTS = DATA_DIR / "exports"
MODELS = DATA_DIR / "models"  # third-party weights such as YuNet

for _k, _v in {
    "HF_HOME": DATA_DIR / "cache" / "hf",
    "TORCH_HOME": DATA_DIR / "cache" / "torch",
    "WANDB_DIR": DATA_DIR / "wandb",
}.items():
    os.environ.setdefault(_k, str(_v))


def ensure_dirs() -> None:
    for p in (RAW, PROCESSED, EMBEDDINGS, CHECKPOINTS, RUNS, EXPORTS, MODELS):
        p.mkdir(parents=True, exist_ok=True)
