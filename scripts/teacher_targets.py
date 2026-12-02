"""Phase 5, step 1: precompute the teacher's outputs on every training image for offline distillation (GPU).

For each FairFace-train image (minus the calibration holdout) and each Wikidata train image, the teacher sees
2 mirror states (original, horizontally flipped aligned crop) x 2 views (full, face-only), exactly as the
student will. Stored per image: raw logits of every head (concatenated) and the pooled backbone feature.

  <DATA_DIR>/distill/<out>/{ff,wiki}_logits.f16   (n, 2 flips, 2 views, n_logits)   float16
                          {ff,wiki}_feats.f16    (n, 2 flips, 2 views, feat_dim)   float16
                          {ff,wiki}_rows.npy     memmap row of each slot
                          meta.json              heads/slices, teacher, data version; "complete" at the end

Resumable: progress is saved every few hundred batches; re-running continues where it stopped.

APOLLON_WIKIDATA=wikidata_full uv run python scripts/teacher_targets.py [<teacher>] [--limit N] [--out NAME]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from apollon import paths
from apollon.data.wikidata import DATASET
from apollon.release import load_release
from apollon.train.augment import to_input

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
from train_teacher import Data, Rows  # noqa: E402

VIEWS = ("full", "faceonly")
FLIPS = (False, True)
DISTILL = paths.DATA_DIR / "distill"


def load_teacher(name: str):
    from apollon.models.backbone import load_backbone
    from apollon.models.teacher import Teacher

    ck = torch.load(paths.CHECKPOINTS / "teacher" / name / "best.pt", map_location="cpu", weights_only=False)
    trained_on = ck.get("wiki_dataset", "wikidata")
    if trained_on != DATASET:
        sys.exit(f"teacher was trained on '{trained_on}' but APOLLON_WIKIDATA='{DATASET}'")
    cfg = OmegaConf.create(ck["cfg"])
    model = Teacher(load_backbone(cfg.backbone), ck["sizes"], cfg.dropout)
    model.load_state_dict(ck["model"])
    return model.cuda().eval(), ck, cfg


@torch.no_grad()
def teacher_outputs(teacher, x01: torch.Tensor, heads: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """(logits concatenated in `heads` order, pooled feature), both float32."""
    with torch.autocast("cuda", dtype=torch.float16):
        f = teacher.backbone(x01)
        logits = torch.cat([teacher.heads[h](f) for h in heads], 1)
    return logits.float(), f.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher", nargs="?", default=None)
    ap.add_argument("--out", default=None, help="output folder name (default: teacher name)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N images per source")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    name = args.teacher or load_release().teacher
    out = DISTILL / (args.out or name)
    out.mkdir(parents=True, exist_ok=True)

    teacher, ck, cfg = load_teacher(name)
    data = Data(cfg)
    heads = list(ck["sizes"])
    slices, o = {}, 0
    for h in heads:
        slices[h] = [o, o + ck["sizes"][h]]
        o += ck["sizes"][h]
    n_logits, dim = o, teacher.backbone.dim
    sources = {
        "ff": (data.ff_train.images, data.ff_tr_idx),
        "wiki": (data.wiki, data.wiki_split["train"]),
    }
    meta = {"teacher": name, "wiki_dataset": DATASET, "heads": heads, "slices": slices, "n_logits": n_logits,
            "feat_dim": dim, "views": list(VIEWS), "flips": [int(f) for f in FLIPS], "fairface_holdout_seed": cfg.seed,
            "layout": "(n, flip, view, d)", "complete": False}  # fmt: skip
    prog_f = out / "progress.json"
    prog = json.loads(prog_f.read_text()) if prog_f.exists() else {}
    (out / "meta.json").write_text(json.dumps(meta | {"n": {}}, indent=2))

    for src, (mm, idx) in sources.items():
        idx = np.asarray(idx)[: args.limit]
        n = len(idx)
        meta.setdefault("n", {})[src] = n
        np.save(out / f"{src}_rows.npy", idx)
        mode = "r+" if (out / f"{src}_logits.f16").exists() and prog.get(src, 0) > 0 else "w+"
        lg = np.memmap(out / f"{src}_logits.f16", np.float16, mode, shape=(n, 2, 2, n_logits))
        ft = np.memmap(out / f"{src}_feats.f16", np.float16, mode, shape=(n, 2, 2, dim))
        start = prog.get(src, 0) if mode == "r+" else 0
        start -= start % args.bs
        if start >= n:
            print(f"{src}: already done ({n:,})", flush=True)
            continue
        dl = DataLoader(Rows(mm, idx[start:]), args.bs, shuffle=False, num_workers=args.workers, pin_memory=True)
        t0, done = time.time(), start
        for b, (xb, _) in enumerate(dl):
            xb = xb.cuda(non_blocking=True)
            sl = slice(done, done + len(xb))
            for fi, flip in enumerate(FLIPS):
                xf = xb.flip(2) if flip else xb  # BHWC: mirror the aligned 256 crop
                for vi, view in enumerate(VIEWS):
                    lo, f = teacher_outputs(teacher, to_input(xf, data.face, faceonly=view == "faceonly"), heads)
                    lg[sl, fi, vi] = lo.half().cpu().numpy()
                    ft[sl, fi, vi] = f.half().cpu().numpy()
            done += len(xb)
            if b % 200 == 199 or done == n:
                lg.flush()
                ft.flush()
                prog[src] = done
                prog_f.write_text(json.dumps(prog))
                rate = (done - start) / (time.time() - t0)
                print(f"{src}: {done:,}/{n:,} images ({rate:.0f} img/s x 4 passes, "
                      f"ETA {(n - done) / max(rate, 1e-9) / 60:.0f} min)", flush=True)  # fmt: skip
        del lg, ft

    meta["complete"] = True
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
