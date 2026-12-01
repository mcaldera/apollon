"""Score every processed Wikidata portrait as photo vs. artwork (see apollon.data.photo_filter). CPU only.

Needs the clip_l14 image embeddings of the current dataset version (scripts/embed.py --dataset wikidata).
Writes processed/<DATASET>/photo_filter.parquet (one row per memmap row) and, for manual threshold checks,
runs/photo_filter_<DATASET>/: a per-class summary and image grids of the highest-scoring and borderline rows.

uv run python scripts/filter_portraits.py [--grids]
Then train/probe with data.max_nonphoto=<threshold> (train_teacher) or --max-nonphoto (probe_geo).
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd
import torch

from apollon import paths
from apollon.data.photo_filter import FILTER_FILE, class_text_embeddings, prompt_table, score
from apollon.data.wikidata import DATASET, OUT_DIR


@torch.no_grad()
def text_embeddings(prompts: list[str]) -> np.ndarray:
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", force_quick_gelu=True)
    tok = open_clip.get_tokenizer("ViT-L-14")
    return model.eval().encode_text(tok(prompts)).float().numpy()


def grid(imgs: np.memmap, rows: np.ndarray, labels: list[str], n_col: int = 10, size: int = 128) -> np.ndarray:
    tiles = []
    for r, lab in zip(rows, labels, strict=True):
        t = cv2.resize(np.asarray(imgs[r])[..., ::-1], (size, size))
        cv2.putText(t, lab, (2, size - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % n_col:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[i : i + n_col]) for i in range(0, len(tiles), n_col)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="clip_l14", help="must be the OpenAI CLIP ViT-L/14 embeddings")
    ap.add_argument("--grids", action="store_true", help="write image grids for manual threshold checks")
    ap.add_argument("--n-grid", type=int, default=100)
    args = ap.parse_args()

    meta = pd.read_parquet(OUT_DIR / "meta.parquet")
    emb = np.load(paths.EMBEDDINGS / DATASET / args.backbone / "all.npy", mmap_mode="r")
    assert len(emb) == len(meta), f"embeddings {len(emb)} != meta {len(meta)}: re-run scripts/embed.py"

    prompts, cls, names = prompt_table()
    class_emb = class_text_embeddings(text_embeddings(prompts), cls)
    p = score(np.asarray(emb), class_emb)
    out = pd.DataFrame({"qid": meta.qid.to_numpy(), "p_nonphoto": 1.0 - p[:, 0], "top": np.array(names)[p.argmax(1)]})
    for k, n in enumerate(names):
        out[f"p_{n}"] = p[:, k].astype(np.float32)
    out.to_parquet(FILTER_FILE)

    rundir = paths.RUNS / f"photo_filter_{DATASET}"
    rundir.mkdir(parents=True, exist_ok=True)
    summ = {
        "n": len(out),
        "top_class": out.top.value_counts().to_dict(),
        "excluded_at": {str(t): float((out.p_nonphoto > t).mean()) for t in (0.3, 0.5, 0.7, 0.9)},
        "excluded_at_0.9_by_split": out.p_nonphoto.gt(0.9).groupby(meta.split.to_numpy()).mean().to_dict(),
        "excluded_at_0.9_grayscale_vs_color": out.p_nonphoto.gt(0.9).groupby(meta.grayscale.to_numpy()).mean()
        .rename(index={True: "grayscale", False: "color"}).to_dict(),
    }  # fmt: skip
    (rundir / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))

    if args.grids:
        info = json.loads((OUT_DIR / "images.json").read_text())
        imgs = np.memmap(OUT_DIR / "images.u8", dtype=np.uint8, mode="r", shape=tuple(info["shape"]))
        rng = np.random.default_rng(0)
        pn = out.p_nonphoto.to_numpy()
        for name, lo, hi in (("certain_nonphoto", 0.9, 1.01), ("borderline", 0.4, 0.6), ("kept_photo", 0.0, 0.1)):
            cand = np.where((pn >= lo) & (pn < hi))[0]
            rows = np.sort(rng.choice(cand, min(args.n_grid, len(cand)), replace=False)) if len(cand) else cand
            if len(rows):
                labs = [f"{out.top[r][:5]} {pn[r]:.2f}" for r in rows]
                cv2.imwrite(str(rundir / f"grid_{name}.jpg"), grid(imgs, rows, labs))
        print(f"grids -> {rundir}")
    print(f"wrote {FILTER_FILE}")


if __name__ == "__main__":
    main()
