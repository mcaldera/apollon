"""Step 4: detect + align downloaded Wikidata portraits -> memmap + meta (re-runnable while downloading).

Keeps a portrait only if it has exactly one dominant face:
  - main face score >= 0.8 and inter-ocular distance >= MIN_IOD px (enough resolution)
  - no second face larger than 40% of the main face (group photos are ambiguous)
Adds `grayscale` (photo-era cue for the shortcut audit) and a deterministic person-level split.

uv run python scripts/prep_wikidata.py [--workers 64]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from apollon.data.wikidata import OUT_DIR, RAW_DIR
from apollon.faces.align import CROP_PRESETS, align_face

MIN_IOD = 18.0
PRESET = CROP_PRESETS["loose"]
_det = None


def _init():
    global _det
    cv2.setNumThreads(1)
    from apollon.faces.detect import FaceDetector

    _det = FaceDetector(score_threshold=0.5)


def _work(args):
    i, path = args
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        return i, None, "unreadable"
    faces = _det.detect(im)
    faces = [f for f in faces if f.score >= 0.5]
    if not faces:
        return i, None, "no_face"
    faces.sort(key=lambda f: -f.size)
    main = faces[0]
    if main.score < 0.8:
        return i, None, "low_score"
    if len(faces) > 1 and faces[1].size > 0.4 * main.size:
        return i, None, "multi_face"
    iod = float(np.linalg.norm(main.landmarks[1] - main.landmarks[0]))
    if iod < MIN_IOD:
        return i, None, "too_small"
    out = align_face(im, main.landmarks, **PRESET)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    gray = bool(np.median(hsv[..., 1]) < 18)
    info = {"det_score": main.score, "iod": iod, "grayscale": gray, "img_h": im.shape[0], "img_w": im.shape[1]}
    return i, (cv2.cvtColor(out, cv2.COLOR_BGR2RGB), info), "ok"


def split_of(qid: str) -> str:
    h = int(hashlib.sha1(qid.encode()).hexdigest()[:8], 16) % 100
    return "train" if h < 80 else "val" if h < 85 else "calib" if h < 90 else "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--cap", type=int, default=6000)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sel = pd.read_parquet(RAW_DIR / f"selection_cap{args.cap}.parquet")
    sel["path"] = [RAW_DIR / "thumbs" / q[-2:] / f"{q}.jpg" for q in sel.qid]
    sel = sel[[p.exists() for p in sel.path]].reset_index(drop=True)
    n, s = len(sel), PRESET["out_size"]
    print(f"downloaded so far: {n:,}")

    tmp = OUT_DIR / "images.u8.tmp"
    mm = np.memmap(tmp, dtype=np.uint8, mode="w+", shape=(n, s, s, 3))
    keep, infos, reasons = np.zeros(n, bool), [None] * n, [None] * n
    with Pool(args.workers, initializer=_init) as pool:
        for i, res, why in tqdm(pool.imap_unordered(_work, enumerate(sel.path), chunksize=32), total=n, mininterval=10):
            reasons[i] = why
            if res is not None:
                mm[i], infos[i] = res
                keep[i] = True
    mm.flush()
    print(pd.Series(reasons).value_counts().to_string())

    # compact kept rows into the final memmap
    idx = np.where(keep)[0]
    final = np.memmap(OUT_DIR / "images.u8", dtype=np.uint8, mode="w+", shape=(len(idx), s, s, 3))
    for a in range(0, len(idx), 4096):
        final[a : a + 4096] = mm[idx[a : a + 4096]]
    final.flush()
    del mm
    tmp.unlink()

    meta = sel.iloc[idx].drop(columns=["path"]).reset_index(drop=True)
    meta = pd.concat([meta, pd.DataFrame([infos[i] for i in idx])], axis=1)
    meta["split"] = meta["qid"].map(split_of)
    meta.to_parquet(OUT_DIR / "meta.parquet")
    (OUT_DIR / "images.json").write_text(json.dumps({"shape": [len(idx), s, s, 3], "preset": "loose"}))
    print(f"kept {len(idx):,}/{n:,} ({len(idx) / max(n, 1):.1%}) | grayscale {meta.grayscale.mean():.1%}")
    print(meta.split.value_counts().to_string())


if __name__ == "__main__":
    main()
