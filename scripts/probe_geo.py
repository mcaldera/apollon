"""Stage A (geo): probes on frozen embeddings of Wikidata portraits.

Heads (jointly trained): continent, subregion, country (modern, from birthplace), geocell (haversine-smoothed).
Selection on `val`, report on `test` (calib is reserved for conformal prediction later).

Baselines:
  prior        : always predict the training label distribution (geocell: most frequent cell)
  race7->geo   : same heads, but the input is only FairFace 7-class race probabilities from the best
                 FairFace probe -> how much do we learn beyond coarse perceived ethnicity?

uv run python scripts/probe_geo.py --backbones clip_l14 siglip2_so400m ... [--min-country 30] [--max-nonphoto 0.9]
Dataset version: $APOLLON_WIKIDATA (default "wikidata"); outputs go to runs/probes_geo[_<version>][_photo<t>].
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from apollon import paths
from apollon.data import photo_filter
from apollon.data.wikidata import DATASET, OUT_DIR, PROBE_DIR
from apollon.eval.geo_metrics import geo_report, topk_acc
from apollon.eval.metrics import ece
from apollon.geo.geocells import GeoCells
from apollon.geo.targets import smooth_targets
from apollon.tracking import init_run


def labels(meta: pd.DataFrame, min_country: int):
    tr = meta.split == "train"
    out = {}
    for col, name in (("continent", "continent"), ("subregion", "subregion"), ("birth_iso3", "country")):
        vc = meta.loc[tr, col].value_counts()
        classes = sorted(vc[vc >= (min_country if name == "country" else 1)].index)
        idx = {c: i for i, c in enumerate(classes)}
        y = meta[col].map(idx)
        if name == "country":  # rare countries -> "OTHER" class
            classes.append("OTHER")
            y = y.fillna(len(classes) - 1)
        out[name] = (classes, y.fillna(-1).astype(int).to_numpy())
    return out


class GeoProbe(nn.Module):
    def __init__(self, d: int, sizes: dict[str, int], kind: str = "mlp", hidden: int = 2048):
        super().__init__()
        self.trunk = (
            nn.Identity() if kind == "linear" else nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(0.2))
        )
        h = d if kind == "linear" else hidden
        self.heads = nn.ModuleDict({k: nn.Linear(h, n) for k, n in sizes.items()})

    def forward(self, x):
        z = self.trunk(x)
        return {k: h(z) for k, h in self.heads.items()}


def train(x, y, cell_t, sizes, xev, kind, wd, epochs=30, bs=1024, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    m = GeoProbe(x.shape[1], sizes, kind).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(x) + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(x), device="cuda")
        for i in range(0, len(x), bs):
            b = perm[i : i + bs]
            o = m(x[b])
            loss = sum(F.cross_entropy(o[k], y[k][b], ignore_index=-1) for k in y)
            loss = loss + -(cell_t[b] * F.log_softmax(o["geocell"], 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
    m.eval()
    with torch.no_grad():
        return {k: torch.softmax(v, 1).cpu().numpy() for k, v in m(xev).items()}


def evaluate(p: dict, y: dict, cells: GeoCells, meta_ev: pd.DataFrame) -> dict:
    r = {}
    for k in ("continent", "subregion", "country"):
        m = y[k] >= 0
        r[f"{k}/acc"] = float((p[k][m].argmax(1) == y[k][m]).mean())
        r[f"{k}/top5"] = topk_acc(p[k][m], y[k][m], 5) if k != "continent" else r[f"{k}/acc"]
        r[f"{k}/ece"] = ece(p[k][m], y[k][m])
    c = p["geocell"].argmax(1)
    r.update(geo_report(cells.lat[c], cells.lon[c], meta_ev.lat.to_numpy(), meta_ev.lon.to_numpy()))
    return r


def cells_name(n_cells: int, max_nonphoto: float | None = None) -> str:
    return f"geocells_k{n_cells}" + ("" if max_nonphoto is None else f"_photo{max_nonphoto:g}") + ".json"


def probe_dir(max_nonphoto: float | None = None):
    return PROBE_DIR if max_nonphoto is None else PROBE_DIR.with_name(f"{PROBE_DIR.name}_photo{max_nonphoto:g}")


@dataclass
class GeoTask:
    meta: pd.DataFrame
    lab: dict  # name -> (classes, y)
    cells: GeoCells
    cell_t: np.ndarray  # (N, n_cells) smoothed geocell targets
    tr: pd.Series
    va: pd.Series
    te: pd.Series

    @property
    def y(self) -> dict[str, np.ndarray]:
        return {k: v[1] for k, v in self.lab.items()}

    @property
    def sizes(self) -> dict[str, int]:
        return {k: len(v[0]) for k, v in self.lab.items()} | {"geocell": len(self.cells)}


def setup(
    min_country: int = 30, n_cells: int = 1000, fit_cells: bool = True, max_nonphoto: float | None = None
) -> GeoTask:
    """Labels, geocells (fit on train and saved, or loaded from the last fit) and soft cell targets.

    max_nonphoto: drop artworks (paintings, sculptures, ...) via the photo filter; they get split 'excluded'.
    Cells fit with a filter are saved under a separate name, so filtered and unfiltered runs never mix.
    """
    meta = photo_filter.apply(pd.read_parquet(OUT_DIR / "meta.parquet"), max_nonphoto)
    lab = labels(meta, min_country)
    tr, va, te = (meta.split == s for s in ("train", "val", "test"))
    path = OUT_DIR / cells_name(n_cells, max_nonphoto)
    if fit_cells:
        cells = GeoCells.fit(meta.lat[tr], meta.lon[tr], k=n_cells)
        cells.save(path)
    else:
        cells = GeoCells.load(path)
    idx, pt = smooth_targets(cells, meta.lat.to_numpy(), meta.lon.to_numpy())
    cell_t = np.zeros((len(meta), len(cells)), np.float32)
    np.put_along_axis(cell_t, idx, pt, 1)
    return GeoTask(meta, lab, cells, cell_t, tr, va, te)


def select_and_predict(task: GeoTask, X: np.ndarray, kind: str, wds) -> tuple[float, dict]:
    """Standardize on train, pick weight decay on val (country acc + acc@750km), refit, predict test."""
    tr, va, te = task.tr, task.va, task.te
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xg = torch.from_numpy((X - mu) / sd).float().cuda()
    Y = {k: torch.from_numpy(v).long().cuda() for k, v in task.y.items()}
    T = torch.from_numpy(task.cell_t).cuda()
    trI, vaI, teI = (torch.from_numpy(np.where(m)[0]).cuda() for m in (tr, va, te))
    Ytr = {k: v[trI] for k, v in Y.items()}
    best = None
    for wd in wds:
        p = train(Xg[trI], Ytr, T[trI], task.sizes, Xg[vaI], kind, wd)
        r = evaluate(p, {k: v[va.to_numpy()] for k, v in task.y.items()}, task.cells, task.meta[va])
        score = r["country/acc"] + r["geo/acc@750km"]
        if best is None or score > best[0]:
            best = (score, wd)
    wd = best[1]
    return wd, train(Xg[trI], Ytr, T[trI], task.sizes, Xg[teI], kind, wd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", required=True)
    ap.add_argument("--heads", nargs="+", default=["linear", "mlp"])
    ap.add_argument("--wds", nargs="+", type=float, default=[1e-2, 1e-1, 1.0, 10.0])
    ap.add_argument("--min-country", type=int, default=30)
    ap.add_argument("--cells", type=int, default=1000)
    ap.add_argument("--race-from", default="clip_l14", help="FairFace probe used for the race7->geo baseline")
    ap.add_argument("--max-nonphoto", type=float, default=None, help="photo filter threshold (None = off)")
    args = ap.parse_args()

    task = setup(args.min_country, args.cells, max_nonphoto=args.max_nonphoto)
    meta, lab, cells, cell_t, tr, va, te = task.meta, task.lab, task.cells, task.cell_t, task.tr, task.va, task.te
    sizes = task.sizes
    print(
        f"n={len(meta):,} train={tr.sum():,} val={va.sum():,} test={te.sum():,} | cells={len(cells)} "
        f"countries={sizes['country']} subregions={sizes['subregion']}"
    )
    outdir = probe_dir(args.max_nonphoto)
    outdir.mkdir(parents=True, exist_ok=True)
    yt = task.y

    def run_inputs(name, X):
        for kind in args.heads:
            wd, p = select_and_predict(task, X, kind, args.wds)
            r = {
                "backbone": name,
                "head": kind,
                "wd": wd,
                "n_train": int(tr.sum()),
                "n_test": int(te.sum()),
                **evaluate(p, {k: v[te.to_numpy()] for k, v in yt.items()}, cells, meta[te]),
            }
            (outdir / f"{name}_{kind}.json").write_text(json.dumps(r, indent=2))
            np.savez_compressed(outdir / f"{name}_{kind}_probs.npz", **p)
            run = init_run(
                f"geoprobe-{name}-{kind}",
                {k: r[k] for k in ("backbone", "head", "wd", "n_train")},
                group="stageA-geo",
                job_type="probe",
            )
            run.log({k: v for k, v in r.items() if isinstance(v, float)})
            run.finish()
            print(
                f"{name:16s} {kind:6s} wd={wd:<5g} country={r['country/acc']:.3f} (top5 {r['country/top5']:.3f}) "
                f"subregion={r['subregion/acc']:.3f} continent={r['continent/acc']:.3f} "
                f"median={r['geo/median_km']:.0f}km @750={r['geo/acc@750km']:.3f} @2500={r['geo/acc@2500km']:.3f}",
                flush=True,
            )

    # --- prior baseline
    pri = {}
    for k, (classes, y) in lab.items():
        f = np.bincount(y[tr.to_numpy() & (y >= 0)], minlength=len(classes)).astype(np.float64)
        pri[k] = np.tile(f / f.sum(), (te.sum(), 1))
    pri["geocell"] = np.tile(cell_t[tr.to_numpy()].mean(0), (te.sum(), 1))
    r = {
        "backbone": "prior",
        "head": "-",
        **evaluate(pri, {k: v[te.to_numpy()] for k, v in yt.items()}, cells, meta[te]),
    }
    (outdir / "prior.json").write_text(json.dumps(r, indent=2))
    print(
        f"{'prior':16s} {'-':6s}            country={r['country/acc']:.3f} (top5 {r['country/top5']:.3f}) "
        f"subregion={r['subregion/acc']:.3f} continent={r['continent/acc']:.3f} median={r['geo/median_km']:.0f}km "
        f"@750={r['geo/acc@750km']:.3f} @2500={r['geo/acc@2500km']:.3f}"
    )

    # --- race7 baseline: FairFace race probabilities only
    ck = torch.load(paths.CHECKPOINTS / "probes" / f"fairface_{args.race_from}_mlp.pt", weights_only=False)
    import sys

    sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
    from probe import Probe  # noqa: E402

    rp = Probe(len(ck["mu"]), "mlp")
    rp.load_state_dict(ck["state_dict"])
    rp = rp.cuda().eval()
    E = np.load(paths.EMBEDDINGS / DATASET / args.race_from / "all.npy").astype(np.float32)
    with torch.no_grad():
        race = torch.softmax(rp(torch.from_numpy((E - ck["mu"]) / ck["sd"]).cuda())["race"], 1).cpu().numpy()
    np.save(outdir / "wikidata_race7.npy", race)
    run_inputs("race7", np.log(race + 1e-4))

    for bb in args.backbones:
        run_inputs(bb, np.load(paths.EMBEDDINGS / DATASET / bb / "all.npy").astype(np.float32))


if __name__ == "__main__":
    main()
