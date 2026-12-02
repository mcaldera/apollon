"""Phase 4: temperature scaling + split-conformal sets for a trained teacher.

Two steps, so only the first one needs the GPU:

  predict (GPU) : run the best EMA checkpoint on the calibration data and save softmax outputs to
                  runs/teacher/<name>/calib_probs.npz (+ calib_meta.json). Calibration data:
                    Wikidata `calib` split (5% of people, never used for training or selection), full + face-only
                    FairFace-train holdout (never used for selection: the teacher's score() is Wikidata-only)
                  Test outputs come from training (test_probs.npz); --test re-predicts them.
  fit (CPU)     : per head, fit a temperature on calib (kept only if it lowers calib ECE in >= --min-p of
                  bootstrap resamples, else T=1), then calibrate conformal sets (LAC + APS, marginal and
                  class-conditional by continent / race) and evaluate everything on test. Writes
                  checkpoints/teacher/<name>/calibration.json (what inference/the browser needs) and
                  reports/phase4_<name>.md, and logs to W&B.

The Wikidata version must match the one the teacher was trained on ($APOLLON_WIKIDATA, see wikidata.py).

uv run python scripts/calibrate.py predict teacher_clip_l14_v0 [--test]
uv run python scripts/calibrate.py fit teacher_clip_l14_v0 [--alpha 0.1] [--no-wandb]
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from apollon import paths
from apollon.calib.conformal import METHODS, calibrate, evaluate_sets
from apollon.calib.temperature import apply_temperature, fit_temperature, nll, p_ece_improves
from apollon.data.fairface import OUT_DIR as FF_DIR
from apollon.data.wikidata import DATASET
from apollon.eval.metrics import ece

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))

WIKI_HEADS = ("continent", "subregion", "country", "geocell")
FF_HEADS = ("race", "gender", "age")
CAL_MODES = ("full", "faceonly")  # context-only is an audit view, not something we deploy


def dirs(name: str):
    return paths.CHECKPOINTS / "teacher" / name, paths.RUNS / "teacher" / name


def check_dataset(trained_on: str) -> None:
    if trained_on != DATASET:
        sys.exit(f"checkpoint was trained on Wikidata version '{trained_on}', but APOLLON_WIKIDATA='{DATASET}'. "
                 f"Run with APOLLON_WIKIDATA={trained_on}.")  # fmt: skip


# --------------------------------------------------------------------------------------------- predict (GPU)
def cmd_predict(args) -> None:
    import torch
    from omegaconf import OmegaConf
    from train_teacher import MODES, Data, predict

    from apollon.models.backbone import load_backbone
    from apollon.models.teacher import Teacher

    ckdir, rundir = dirs(args.name)
    ck = torch.load(ckdir / "best.pt", map_location="cpu", weights_only=False)
    check_dataset(ck.get("wiki_dataset", "wikidata"))
    cfg = OmegaConf.create(ck["cfg"])
    data = Data(cfg)
    assert data.sizes == ck["sizes"], f"label space changed since training: {data.sizes} vs {ck['sizes']}"
    model = Teacher(load_backbone(cfg.backbone), ck["sizes"], cfg.dropout)
    model.load_state_dict(ck["model"])
    model = model.cuda().eval()

    def run(split: str, modes) -> dict:
        out = {}
        for mode in modes:
            p = predict(model, data.wiki, data.wiki_split[split], data.face, mode)
            out |= {f"wiki_{mode}/{k}": v for k, v in p.items() if k in WIKI_HEADS}
        return out

    cal = run("calib", CAL_MODES)
    p = predict(model, data.ff_train.images, data.ff_val_idx, data.face, "full")
    cal |= {f"fairface/{k}": p[k] for k in FF_HEADS}
    np.savez_compressed(rundir / "calib_probs.npz", **cal)
    if args.test:
        te = run("test", MODES)
        p = predict(model, data.ff_test.images, np.arange(len(data.ff_test)), data.face, "full")
        te |= {f"fairface/{k}": p[k] for k in FF_HEADS}
        np.savez_compressed(rundir / "test_probs.npz", **te)
    n = {s: len(data.wiki_split[s]) for s in ("calib", "test")} | {"ff_calib": len(data.ff_val_idx)}
    meta = {"cfg": ck["cfg"], "wiki_dataset": DATASET, "best_epoch": ck["epoch"], "n": n}
    (rundir / "calib_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {rundir / 'calib_probs.npz'} ({', '.join(f'{k}={v:,}' for k, v in meta['n'].items())})")


# ------------------------------------------------------------------------------------------------- fit (CPU)
def majority_group(cls_y: np.ndarray, grp: np.ndarray, n_cls: int, n_grp: int) -> np.ndarray:
    """Group id per class = most frequent group among training samples of that class (n_grp if unseen)."""
    m = (cls_y >= 0) & (grp >= 0)
    ct = np.zeros((n_cls, n_grp + 1), np.int64)
    np.add.at(ct, (cls_y[m], grp[m]), 1)
    ct[:, n_grp] = 0
    out = ct.argmax(1)
    out[ct.sum(1) == 0] = n_grp
    return out


def wiki_labels(cfg: dict):
    """Per split: labels for every Wikidata head, the true-continent group, and class->continent maps."""
    from omegaconf import OmegaConf
    from probe_geo import setup as geo_setup
    from train_teacher import max_nonphoto

    c = OmegaConf.create(cfg)
    geo = geo_setup(c.data.min_country, c.data.cells, fit_cells=False, max_nonphoto=max_nonphoto(c))
    meta = geo.meta
    conts = geo.lab["continent"][0]
    cont_id = meta.continent.map({k: i for i, k in enumerate(conts)}).fillna(-1).astype(int).to_numpy()
    cell = geo.cells.assign(meta.lat.to_numpy(), meta.lon.to_numpy())
    y_all = geo.y | {"geocell": cell}
    tr = (meta.split == "train").to_numpy()
    n_g = len(conts)
    gmap = {}
    for h in WIKI_HEADS:
        k = len(geo.cells) if h == "geocell" else len(geo.lab[h][0])
        gmap[h] = majority_group(y_all[h][tr], cont_id[tr], k, n_g)
    if "OTHER" in geo.lab["country"][0]:  # pooled rare countries span continents: own group
        gmap["country"][geo.lab["country"][0].index("OTHER")] = n_g
    names = [*conts, "OTHER/unseen"]
    out = {}
    for s in ("calib", "test"):
        idx = np.where(meta.split.to_numpy() == s)[0]
        out[s] = ({h: y_all[h][idx] for h in WIKI_HEADS}, meta.continent.iloc[idx].fillna("?").to_numpy())
    return out, gmap, names


def ff_labels(cfg: dict):
    from train_teacher import fairface_holdout

    from apollon.data.fairface import RACES

    tr = pd.read_parquet(FF_DIR / "train.parquet")
    te = pd.read_parquet(FF_DIR / "validation.parquet")
    hold, _ = fairface_holdout(len(tr), cfg["seed"], cfg["data"]["fairface_val_frac"])
    races = np.array(RACES)
    return {
        "calib": ({h: tr[h].to_numpy()[hold] for h in FF_HEADS}, races[tr.race.to_numpy()[hold]]),
        "test": ({h: te[h].to_numpy() for h in FF_HEADS}, races[te.race.to_numpy()]),
    }


def fit_head(pc, yc, pt, yt, gt, group_of_class, alpha, min_p: float) -> tuple[dict, dict]:
    """Temperature + conformal for one head. Returns (results on test, what inference needs).

    T is fit on calib by NLL, then kept only if it lowers calib ECE in >= min_p of bootstrap resamples;
    otherwise T=1 (a no-op). The decision uses calib only, never test.
    """
    mc, mt = yc >= 0, yt >= 0  # subregion etc. can be unlabeled
    pc, yc, pt, yt, gt = pc[mc], yc[mc], pt[mt], yt[mt], gt[mt]
    t_fit = fit_temperature(pc, yc)
    p_better = p_ece_improves(pc, yc, t_fit)
    t = t_fit if p_better >= min_p else 1.0
    pc_t, pt_t = apply_temperature(pc, t), apply_temperature(pt, t)
    r = {"T": t, "T_fit": t_fit, "p_ece_better": p_better, "n_calib": int(len(yc)), "n_test": int(len(yt)),
         "ece_before": ece(pt, yt), "ece_after": ece(pt_t, yt), "nll_before": nll(pt, yt), "nll_after": nll(pt_t, yt),
         "acc": float((pt.argmax(1) == yt).mean())}  # fmt: skip
    keep = {"temperature": t, "conformal": {}}
    for method in METHODS:
        for variant, goc in (("marginal", None), ("classwise", group_of_class)):
            cp = calibrate(pc_t, yc, alpha, method, goc)
            ev = evaluate_sets(cp.predict(pt_t), yt, gt)
            r[f"{method}_{variant}"] = ev
            keep["conformal"][f"{method}_{variant}"] = cp.to_json()
    return r, keep


def fmt_table(rows: list[dict], alpha: float) -> str:
    lines = [
        "| head | n test | acc | T (fit, P) | ECE before → after | NLL before → after "
        "| LAC cov / size | APS cov / size | worst-group cov (APS marginal → classwise) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        a, b = r["aps_marginal"], r["aps_classwise"]
        lines.append(
            f"| {r['head']} | {r['n_test']:,} | {r['acc']:.3f} "
            f"| {r['T']:.2f} ({r['T_fit']:.2f}, {r['p_ece_better']:.2f}) "
            f"| {r['ece_before']:.3f} → {r['ece_after']:.3f} | {r['nll_before']:.3f} → {r['nll_after']:.3f} "
            f"| {r['lac_marginal']['coverage']:.3f} / {r['lac_marginal']['size_mean']:.1f} "
            f"| {a['coverage']:.3f} / {a['size_mean']:.1f} "
            f"| {a['worst_group_coverage']:.3f} ({a['worst_group']}) → {b['worst_group_coverage']:.3f} "
            f"({b['worst_group']}) |"
        )
    lines.append(f"\nTarget coverage {1 - alpha:.2f}. Worst group: true continent (Wikidata) / race (FairFace). "
                 "T = applied temperature; fit = NLL-optimal T on calib; P = share of calib bootstrap resamples in "
                 "which the fitted T lowers ECE. The fitted T is applied only if P >= min_p, else T = 1.")
    return "\n".join(lines)


def cmd_fit(args) -> None:
    ckdir, rundir = dirs(args.name)
    m = json.loads((rundir / "calib_meta.json").read_text())
    check_dataset(m["wiki_dataset"])
    cal, te = np.load(rundir / "calib_probs.npz"), np.load(rundir / "test_probs.npz")
    wl, gmap, gnames = wiki_labels(m["cfg"])
    fl = ff_labels(m["cfg"])

    rows, keep = [], {"alpha": args.alpha, "wiki_dataset": m["wiki_dataset"], "continent_groups": gnames}
    for mode in CAL_MODES:
        for h in WIKI_HEADS:
            k = f"wiki_{mode}/{h}"
            yc, (yt, gt) = wl["calib"][0][h], (wl["test"][0][h], wl["test"][1])
            assert len(cal[k]) == len(yc) and len(te[k]) == len(yt), f"{k}: probs/labels length mismatch"
            r, kp = fit_head(cal[k], yc, te[k], yt, gt, gmap[h], args.alpha, args.min_p)
            rows.append({"head": k} | r)
            keep[k] = kp
    for h in FF_HEADS:
        k = f"fairface/{h}"
        yc, (yt, gt) = fl["calib"][0][h], (fl["test"][0][h], fl["test"][1])
        assert len(cal[k]) == len(yc) and len(te[k]) == len(yt), f"{k}: probs/labels length mismatch"
        r, kp = fit_head(cal[k], yc, te[k], yt, gt, np.arange(cal[k].shape[1]), args.alpha, args.min_p)
        rows.append({"head": k} | r)
        keep[k] = kp

    (ckdir / "calibration.json").write_text(json.dumps(keep))
    (rundir / "calibration_results.json").write_text(json.dumps(rows, indent=2))

    tol = 0.02
    ece_ok = all(r["ece_after"] <= r["ece_before"] + 1e-4 for r in rows)
    cov_ok = all(abs(r[f"{mt}_marginal"]["coverage"] - (1 - args.alpha)) <= tol for r in rows for mt in METHODS)
    table = fmt_table(rows, args.alpha)
    report = (
        f"# Phase 4: calibration + conformal sets ({args.name})\n\n"
        f"Wikidata version `{m['wiki_dataset']}`, best epoch {m['best_epoch']}. Calibration: Wikidata `calib` split "
        f"and the FairFace-train holdout; evaluation: Wikidata `test` and FairFace validation.\n\n{table}\n\n"
        f"## Phase 4 checks\n- ECE does not increase after temperature scaling: {'PASS' if ece_ok else 'FAIL'}\n"
        f"- Marginal coverage within ±{tol:.0%} of {1 - args.alpha:.0%} (LAC and APS, all heads): "
        f"{'PASS' if cov_ok else 'FAIL'}\n\n"
        "Geocell APS sets are the map's highest-density region: the smallest set of cells holding mass ≥ qhat "
        "(stored in `calibration.json`).\n"
    )
    out = paths.REPO_ROOT / "reports" / f"phase4_{args.name}.md"
    out.write_text(report)
    print(report)
    print(f"wrote {out} and {ckdir / 'calibration.json'}")

    if not args.no_wandb:
        from apollon.tracking import init_run

        run = init_run(f"calib-{args.name}", {"alpha": args.alpha, "teacher": args.name}, group="phase4-calib",
                       job_type="calibrate")  # fmt: skip
        flat = {}
        for r in rows:
            for kk, v in r.items():
                if isinstance(v, float):
                    flat[f"{r['head']}/{kk}"] = v
                elif isinstance(v, dict):
                    flat |= {f"{r['head']}/{kk}/{a}": b for a, b in v.items() if isinstance(b, float)}
        run.log(flat)
        run.summary.update({"ece_ok": ece_ok, "coverage_ok": cov_ok})
        run.finish()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="GPU: softmax outputs on the calibration data")
    p.add_argument("name")
    p.add_argument("--test", action="store_true", help="also re-predict the test sets")
    f = sub.add_parser("fit", help="CPU: temperatures + conformal sets, evaluated on test")
    f.add_argument("name")
    f.add_argument("--alpha", type=float, default=0.1)
    f.add_argument("--min-p", type=float, default=0.9, help="bootstrap share needed to keep the fitted T")
    f.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()
    cmd_predict(args) if args.cmd == "predict" else cmd_fit(args)


if __name__ == "__main__":
    main()
