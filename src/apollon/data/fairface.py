"""FairFace (CC BY 4.0): ~97.7k face crops with perceived race (7), gender (2), age (9 bins).

Raw parquet from HF Hub `HuggingFaceM4/FairFace` (configs "0.25" and "1.25" = padding around the face).
We re-detect + re-align the 1.25 version with our own pipeline (same as inference / browser) and store
aligned 256x256 RGB crops in a uint8 memmap.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from apollon import paths

RACES = ["East Asian", "Indian", "Black", "White", "Middle Eastern", "Latino_Hispanic", "Southeast Asian"]
GENDERS = ["Male", "Female"]
AGES = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
AGE_MID = np.array([1, 6, 15, 25, 35, 45, 55, 65, 75], dtype=np.float32)  # rough bin midpoints (years)

RAW_DIR = paths.RAW / "fairface"
OUT_DIR = paths.PROCESSED / "fairface"
SPLITS = ("train", "validation")


@dataclass
class AlignedSplit:
    images: np.memmap  # (N, S, S, 3) uint8 RGB
    meta: pd.DataFrame  # one row per image: file, age, gender, race, det_score, fallback, ...

    def __len__(self) -> int:
        return len(self.meta)


def load_split(split: str, out_dir: Path = OUT_DIR) -> AlignedSplit:
    info = json.loads((out_dir / f"{split}.json").read_text())
    imgs = np.memmap(out_dir / f"{split}.u8", dtype=np.uint8, mode="r", shape=tuple(info["shape"]))
    meta = pd.read_parquet(out_dir / f"{split}.parquet")
    assert len(meta) == imgs.shape[0]
    return AlignedSplit(imgs, meta)
