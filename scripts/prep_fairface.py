"""Detect + align all FairFace images into a memmap.

uv run python scripts/prep_fairface.py [--workers 48]
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from apollon.data.fairface import OUT_DIR, RAW_DIR, SPLITS
from apollon.faces.align import CROP_PRESETS, align_face

PRESET = CROP_PRESETS["loose"]
SIZE = PRESET["out_size"]
_det = None


def _init(preset="loose"):
    global _det, PRESET, SIZE
    PRESET = CROP_PRESETS[preset]
    SIZE = PRESET["out_size"]
    cv2.setNumThreads(1)
    from apollon.faces.detect import FaceDetector

    _det = FaceDetector()


def _work(args):
    i, loose_bytes, tight_bytes = args
    im = cv2.imdecode(np.frombuffer(loose_bytes, np.uint8), cv2.IMREAD_COLOR)
    f = _det.detect_main(im)
    if f is not None:
        out = align_face(im, f.landmarks, **PRESET)
        return i, cv2.cvtColor(out, cv2.COLOR_BGR2RGB), f.score, False, f.landmarks.ravel()
    # Fallback: FairFace's own dlib-aligned 0.25 crop (224px, ~same framing as our 224 center crop)
    tight = cv2.imdecode(np.frombuffer(tight_bytes, np.uint8), cv2.IMREAD_COLOR)
    tight = cv2.resize(tight, (224, 224))
    pad = (SIZE - 224) // 2
    out = cv2.copyMakeBorder(tight, pad, pad, pad, pad, cv2.BORDER_REFLECT_101) if pad else tight
    return i, cv2.cvtColor(out, cv2.COLOR_BGR2RGB), 0.0, True, np.full(10, np.nan, np.float32)


def _files(cfg: str, split: str):
    return sorted((RAW_DIR / cfg).glob(f"{split}-*.parquet"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--preset", default="loose", choices=list(CROP_PRESETS))
    args = ap.parse_args()
    out_dir = OUT_DIR if args.preset == "loose" else OUT_DIR.with_name(f"fairface_{args.preset}")
    out_dir.mkdir(parents=True, exist_ok=True)
    size = CROP_PRESETS[args.preset]["out_size"]

    for split in SPLITS:
        tl = pd.concat([pq.read_table(p).to_pandas() for p in _files("1.25", split)], ignore_index=True)
        tt = pd.concat([pq.read_table(p).to_pandas() for p in _files("0.25", split)], ignore_index=True)
        tl["file"] = tl["image"].map(lambda d: d["path"])
        tt["file"] = tt["image"].map(lambda d: d["path"])
        tt = tt.set_index("file").loc[tl["file"]].reset_index()  # align rows by file name
        assert (tl[["age", "gender", "race"]].values == tt[["age", "gender", "race"]].values).all()
        n = len(tl)
        mm = np.memmap(out_dir / f"{split}.u8", dtype=np.uint8, mode="w+", shape=(n, size, size, 3))
        scores = np.zeros(n, np.float32)
        fallback = np.zeros(n, bool)
        lms = np.zeros((n, 10), np.float32)
        jobs = ((i, tl.at[i, "image"]["bytes"], tt.at[i, "image"]["bytes"]) for i in range(n))
        with Pool(args.workers, initializer=_init, initargs=(args.preset,)) as pool:
            for i, img, s, fb, lm in tqdm(pool.imap_unordered(_work, jobs, chunksize=64), total=n, desc=split):
                mm[i] = img
                scores[i], fallback[i], lms[i] = s, fb, lm
        mm.flush()
        meta = tl[["file", "age", "gender", "race", "service_test"]].copy()
        meta["det_score"], meta["fallback"] = scores, fallback
        meta["landmarks"] = list(lms)
        meta.to_parquet(out_dir / f"{split}.parquet")
        (out_dir / f"{split}.json").write_text(json.dumps({"shape": [n, size, size, 3], "preset": args.preset}))
        print(f"{split}: n={n} fallback={fallback.mean():.3%}")


if __name__ == "__main__":
    main()
