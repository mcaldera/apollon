"""Precompute frozen embeddings of aligned face crops for one or more backbones.

uv run python scripts/embed.py --dataset fairface --backbones clip_b16 siglip2_b16 ...
Writes EMBEDDINGS/<dataset>/<backbone>/<split>.npy (float16, N x D). For --dataset wikidata the output name is
$APOLLON_WIKIDATA (default "wikidata"), so each processed version gets its own embeddings.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from tqdm import tqdm

from apollon import paths
from apollon.models.backbone import BACKBONES, load_backbone


def iter_batches(images: np.ndarray, bs: int, crop: int = 224):
    s = images.shape[1]
    o = (s - crop) // 2
    for i in range(0, len(images), bs):
        yield np.ascontiguousarray(images[i : i + bs, o : o + crop, o : o + crop])


@torch.inference_mode()
def embed_split(model, images: np.ndarray, bs: int = 256) -> np.ndarray:
    out = []
    for b in tqdm(iter_batches(images, bs), total=(len(images) + bs - 1) // bs, leave=False):
        x = torch.from_numpy(b).cuda(non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
        with torch.autocast("cuda", dtype=torch.float16):
            f = model(x)
        out.append(f.float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fairface")
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_name = args.dataset
    if args.dataset.startswith("fairface"):  # fairface (loose crops) | fairface_tight
        from apollon.data.fairface import SPLITS, load_split

        splits = {s: load_split(s, paths.PROCESSED / args.dataset).images for s in SPLITS}
    elif args.dataset == "wikidata":
        import json

        from apollon.data.wikidata import DATASET, OUT_DIR

        out_name = DATASET  # APOLLON_WIKIDATA picks the version
        info = json.loads((OUT_DIR / "images.json").read_text())
        splits = {"all": np.memmap(OUT_DIR / "images.u8", dtype=np.uint8, mode="r", shape=tuple(info["shape"]))}
    else:
        raise ValueError(args.dataset)

    for name in args.backbones:
        od = paths.EMBEDDINGS / out_name / name
        if not args.overwrite and all(
            (od / f"{s}.npy").exists() and len(np.load(od / f"{s}.npy", mmap_mode="r")) == len(v)
            for s, v in splits.items()
        ):
            print(f"[skip] {name}")
            continue
        od.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        model = load_backbone(name).cuda()
        for s, imgs in splits.items():
            e = embed_split(model, imgs, args.bs)
            np.save(od / f"{s}.npy", e)
        print(f"[done] {name}: dim={e.shape[1]} in {time.time() - t0:.0f}s")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
