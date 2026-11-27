"""Stage A (geo) shortcut audit: is the geo signal in the face, or in photo era / photo source / background?

1. Stratified test metrics of an existing geo probe (from probe_geo.py) by photo color, birth decade and sex,
   each next to a *stratum prior* (train label distribution within that stratum), so a stratum that is just
   easier (e.g. old photos are mostly European) does not look like model skill.
2. Non-face baselines with the same heads and protocol:
     meta        : grayscale, birth year, thumbnail aspect, face size, detector score (no pixels)
     meta+race7  : the above + FairFace race7 probabilities
   If these get close to the backbone, the backbone's number is mostly shortcut.
3. Pixel ablations: re-embed every crop with
     faceonly    : everything outside a fixed face ellipse set to gray (inner face only)
     context     : the face ellipse set to gray (hair, clothes, background only)
   and train/evaluate the probe on each. The ellipse comes from the fixed alignment template, so it is the
   same pixels for every image.

uv run python scripts/audit_geo_shortcuts.py [--backbone clip_l14] [--skip-ablations]
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch

from apollon import paths
from apollon.data.wikidata import OUT_DIR
from apollon.faces.align import CROP_PRESETS, template
from apollon.tracking import init_run

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
from embed import embed_split  # noqa: E402
from probe_geo import GeoTask, evaluate, select_and_predict, setup  # noqa: E402

DECADES = [(1900, 1940), (1940, 1960), (1960, 1980), (1980, 2030)]
GRAY = 128


def face_ellipse(out_size: int = 256) -> np.ndarray:
    """Boolean (S, S) mask of the inner face (brow..chin, cheek..cheek) in the aligned 'loose' crop."""
    t = template(**CROP_PRESETS["loose"])
    iod = float(np.linalg.norm(t[1] - t[0]))
    cx = t[:, 0].mean()
    cy = (t[:2, 1].mean() + t[3:, 1].mean()) / 2 - 0.05 * iod
    yy, xx = np.mgrid[:out_size, :out_size]
    return ((xx - cx) / (1.15 * iod)) ** 2 + ((yy - cy) / (1.55 * iod)) ** 2 <= 1


class Masked:
    """Array-like view of the image memmap that grays out masked pixels on slicing (for embed_split)."""

    def __init__(self, images: np.ndarray, gray_where: np.ndarray):
        self.images, self.gray_where = images, gray_where
        self.shape = images.shape

    def __len__(self):
        return len(self.images)

    def __getitem__(self, key):
        rows, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        b = np.array(self.images[rows])
        b[:, self.gray_where] = GRAY  # mask in full-crop coordinates, then apply any spatial crop
        return b[(slice(None), *rest)]


def strata(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    s = {"all": np.ones(len(meta), bool), "color": ~meta.grayscale.to_numpy(), "grayscale": meta.grayscale.to_numpy()}
    for a, b in DECADES:
        s[f"born {a}-{b - 1}"] = ((meta.birth_year >= a) & (meta.birth_year < b)).to_numpy()
    s["color & born>=1960"] = s["color"] & (meta.birth_year >= 1960).to_numpy()
    for sex in ("male", "female"):
        s[sex] = (meta.sex == sex).to_numpy()
    return s


def stratum_prior(task: GeoTask, train_mask: np.ndarray, n: int) -> dict:
    p = {}
    for k, (classes, y) in task.lab.items():
        f = np.bincount(y[train_mask & (y >= 0)], minlength=len(classes)).astype(np.float64) + 1e-9
        p[k] = np.tile(f / f.sum(), (n, 1))
    p["geocell"] = np.tile(task.cell_t[train_mask].mean(0), (n, 1))
    return p


def stratified(task: GeoTask, probs: dict[str, dict]) -> pd.DataFrame:
    """probs: name -> test-set probability dict (rows aligned with meta[te])."""
    te, tr = task.te.to_numpy(), task.tr.to_numpy()
    mte = task.meta[te].reset_index(drop=True)
    y_te = {k: v[te] for k, v in task.y.items()}
    rows = []
    for sname, smask in strata(task.meta).items():
        m = smask[te]
        if m.sum() < 200:
            continue
        ys = {k: v[m] for k, v in y_te.items()}
        cands = {"stratum prior": stratum_prior(task, tr & smask, int(m.sum()))}
        cands |= {n: {k: v[m] for k, v in p.items()} for n, p in probs.items()}
        for name, p in cands.items():
            r = evaluate(p, ys, task.cells, mte[m])
            rows.append(
                {
                    "stratum": sname,
                    "n_test": int(m.sum()),
                    "model": name,
                    "country": r["country/acc"],
                    "subregion": r["subregion/acc"],
                    "continent": r["continent/acc"],
                    "median_km": r["geo/median_km"],
                    "acc@750": r["geo/acc@750km"],
                }
            )
    return pd.DataFrame(rows)


def meta_features(meta: pd.DataFrame) -> np.ndarray:
    by = meta.birth_year.to_numpy(np.float32)
    f = [
        meta.grayscale.to_numpy(np.float32),
        (by - 1960) / 30,
        ((by - 1960) / 30) ** 2,
        np.log(meta.img_h / meta.img_w).to_numpy(np.float32),
        np.log(meta.iod).to_numpy(np.float32),
        meta.det_score.to_numpy(np.float32),
    ]
    f += [((by >= a) & (by < b)).astype(np.float32) for a, b in DECADES]
    return np.stack(f, 1)


def fmt(r: dict) -> str:
    return (
        f"country={r['country/acc']:.3f} (top5 {r['country/top5']:.3f}) subregion={r['subregion/acc']:.3f} "
        f"continent={r['continent/acc']:.3f} median={r['geo/median_km']:.0f}km @750={r['geo/acc@750km']:.3f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="clip_l14")
    ap.add_argument("--head", default="mlp")
    ap.add_argument("--wds", nargs="+", type=float, default=[1e-2, 1e-1, 1.0, 10.0])
    ap.add_argument("--skip-ablations", action="store_true")
    ap.add_argument("--bs", type=int, default=256)
    args = ap.parse_args()

    task = setup(fit_cells=False)  # same cells/labels as the probe_geo run
    te = task.te.to_numpy()
    y_te = {k: v[te] for k, v in task.y.items()}
    pdir = paths.RUNS / "probes_geo"
    results: dict[str, dict] = {}
    test_probs: dict[str, dict] = {}

    def run(name: str, X: np.ndarray):
        wd, p = select_and_predict(task, X, args.head, args.wds)
        r = {"input": name, "head": args.head, "wd": wd, **evaluate(p, y_te, task.cells, task.meta[te])}
        results[name], test_probs[name] = r, p
        np.savez_compressed(pdir / f"audit_{name}_{args.head}_probs.npz", **p)
        wr = init_run(
            f"geoaudit-{name}-{args.head}",
            {"input": name, "head": args.head, "wd": wd},
            group="stageA-geo-audit",
            job_type="audit",
        )
        wr.log({k: v for k, v in r.items() if isinstance(v, float)})
        wr.finish()
        print(f"{name:24s} wd={wd:<5g} {fmt(r)}", flush=True)

    # reference: the backbone probe and race7 from probe_geo.py
    for name in (args.backbone, "race7"):
        p = dict(np.load(pdir / f"{name}_{args.head}_probs.npz"))
        test_probs[name] = p
        results[name] = {"input": name, **evaluate(p, y_te, task.cells, task.meta[te])}
        print(f"{name:24s} (from probe_geo) {fmt(results[name])}", flush=True)

    # 2. non-face baselines
    M = meta_features(task.meta)
    race = np.log(np.load(pdir / "wikidata_race7.npy") + 1e-4).astype(np.float32)
    run("meta", M)
    run("meta+race7", np.concatenate([M, race], 1))

    # 3. pixel ablations
    if not args.skip_ablations:
        from apollon.models.backbone import load_backbone

        info = json.loads((OUT_DIR / "images.json").read_text())
        imgs = np.memmap(OUT_DIR / "images.u8", dtype=np.uint8, mode="r", shape=tuple(info["shape"]))
        face = face_ellipse(imgs.shape[1])
        model = None
        for variant, gray_where in (("faceonly", ~face), ("context", face)):
            f = paths.EMBEDDINGS / f"wikidata_{variant}" / args.backbone / "all.npy"
            if not (f.exists() and len(np.load(f, mmap_mode="r")) == len(imgs)):
                if model is None:
                    model = load_backbone(args.backbone).cuda()
                f.parent.mkdir(parents=True, exist_ok=True)
                np.save(f, embed_split(model, Masked(imgs, gray_where), args.bs))
            run(f"{args.backbone}_{variant}", np.load(f).astype(np.float32))
        del model
        torch.cuda.empty_cache()

    # 1. stratified view (backbone, race7, ablations) vs stratum prior
    ablations = [k for k in test_probs if k.endswith(("_faceonly", "_context"))]
    keep = [args.backbone, "race7", "meta", "meta+race7", *ablations]
    df = stratified(task, {k: test_probs[k] for k in keep if k in test_probs})
    df.to_csv(pdir / f"audit_{args.backbone}_strata.csv", index=False)
    (pdir / f"audit_{args.backbone}.json").write_text(json.dumps(results, indent=2))

    pd.set_option("display.width", 200)
    print("\n== country acc / median km by stratum ==")
    for col in ("country", "median_km"):
        t = df.pivot_table(index="stratum", columns="model", values=col, sort=False)
        t.insert(0, "n_test", df.groupby("stratum", sort=False).n_test.first())
        print(f"\n[{col}]\n" + t.round(3 if col != "median_km" else 0).to_string())

    wr = init_run(
        f"geoaudit-{args.backbone}-strata", {"backbone": args.backbone}, group="stageA-geo-audit", job_type="audit"
    )
    import wandb

    wr.log({"strata": wandb.Table(dataframe=df)})
    wr.finish()


if __name__ == "__main__":
    main()
