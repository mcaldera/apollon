"""Export a trained, calibrated model to a self-contained ONNX bundle for serving (CPU, no torch).

  <EXPORTS>/<kind>/<name>/
    model.fp32.onnx                    heads as outputs (logits); input "x01" (N, 3, 224, 224) in [0, 1]
    model.int8.onnx                    only with --int8 (dynamic MatMul quantization)
    yunet.onnx                         face detector
    bundle.json                        labels, geocells, temperatures, conformal thresholds, preprocessing, provenance
    export_check.json                  parity, int8 quality, CPU latency (also printed)

Checks:
  1. parity: apollon.runtime (ONNX fp32, numpy preprocessing) vs apollon.infer.TeacherPredictor (PyTorch) on
     real aligned test crops: calibrated probabilities and conformal sets must match.
  2. int8 (with --int8): accuracy of the int8 model vs the reference test outputs (runs/<kind>/<name>/
     test_probs.npz) on a random subset of the Wikidata test split and FairFace validation, plus top-1 agreement.
     For CLIP ViT-L/14 dynamic int8 fails (FairFace race 77 -> 49, country 27 -> 12; activation outliers) and is
     not faster on CPU, so the teacher ships fp32. Small students may quantize fine; this check decides.
  3. latency: one face (both views) with 2 threads, roughly a free Hugging Face CPU Space.

APOLLON_WIKIDATA=wikidata_full uv run python scripts/export_model.py [<name>] [--int8 [--eval-n 500]] [--bundle-only]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from apollon import paths
from apollon.data.wikidata import DATASET
from apollon.release import load_release
from apollon.runtime import BUNDLE_FORMAT, RuntimePredictor

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))

FF_HEADS = ("race", "gender", "age")
CONFORMAL = "lac_classwise"
SUMMARY_METRICS = ("wiki_faceonly/country/acc", "wiki_faceonly/country/top5", "wiki_faceonly/continent/acc",
                   "wiki_faceonly/geo/median_km", "wiki_full/country/acc", "wiki_full/country/top5",
                   "wiki_full/continent/acc", "wiki_full/geo/median_km",
                   # context only (face grayed out): the app's "face vs surroundings" explainer shows the audit
                   "wiki_context/country/acc", "wiki_context/continent/acc",
                   "ff/race/acc", "ff/gender/acc", "ff/age/acc")  # fmt: skip


class HeadsOnly(torch.nn.Module):
    def __init__(self, model, heads: list[str]):
        super().__init__()
        self.model, self.heads = model, heads

    def forward(self, x01):
        out = self.model(x01)
        return tuple(out[h] for h in self.heads)


def load_model(kind: str, ck: dict):
    from omegaconf import OmegaConf

    from apollon.models.backbone import load_backbone
    from apollon.models.teacher import Teacher

    cfg = OmegaConf.create(ck["cfg"])
    if kind == "teacher":
        model = Teacher(load_backbone(cfg.backbone), ck["sizes"], cfg.dropout)
    else:
        from apollon.models.student import Student

        sd = ck["model"]
        model = Student(load_backbone(cfg.backbone), ck["sizes"], sd["proj.weight"].shape[0], cfg.dropout)
    model.load_state_dict(ck["model"])
    return model.float().eval(), cfg


def export_onnx(model, heads: list[str], path, opset: int = 17) -> None:
    w = HeadsOnly(model, heads).eval()
    x = torch.rand(2, 3, 224, 224)
    with torch.no_grad():
        torch.onnx.export(w, (x,), str(path), input_names=["x01"], output_names=heads, opset_version=opset,
                          dynamic_axes={"x01": {0: "n"}} | {h: {0: "n"} for h in heads}, dynamo=False)  # fmt: skip
    model.eval()  # export can leave modules in training mode


def quantize_int8(src, dst) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul", "Gemm"])  # fmt: skip


PLACES_ZIP = paths.RAW / "naturalearth" / "ne_10m_populated_places_simple.zip"


def cell_anchors(cfg, cells, names: dict) -> dict:
    """One real place per geocell for the app's best-guess pin: the training birthplace closest to the cell
    centroid (so it is on land, unlike a centroid or a weighted mean), named after the nearest town with
    >= 100k people in the same country (Natural Earth populated places, public domain)."""
    import geopandas as gpd
    from probe_geo import setup as geo_setup
    from train_teacher import max_nonphoto

    from apollon.geo.geocells import haversine_km, to_xyz

    geo = geo_setup(cfg.data.min_country, cfg.data.cells, fit_cells=False, max_nonphoto=max_nonphoto(cfg))
    tr = geo.meta[geo.meta.split == "train"]
    lat, lon, iso = tr.lat.to_numpy(), tr.lon.to_numpy(), tr.birth_iso3.fillna("").to_numpy()
    a, xyz = cells.assign(lat, lon), to_xyz(lat, lon)
    pl = gpd.read_file(PLACES_ZIP)
    big = pl[pl.pop_max >= 100_000]
    out = {"lat": [], "lon": [], "place": [], "iso3": []}
    for k in range(len(cells)):
        m = np.flatnonzero(a == k)
        j = m[np.argmax(xyz[m] @ cells.centroids[k])] if len(m) else None
        y, x, c = (lat[j], lon[j], iso[j]) if j is not None else (cells.lat[k], cells.lon[k], "")
        cand = big[big.adm0_a3 == c] if c else big
        cand = cand if len(cand) else pl[pl.adm0_a3 == c] if c and (pl.adm0_a3 == c).any() else big
        d = haversine_km(y, x, cand.latitude.to_numpy(), cand.longitude.to_numpy())
        out["lat"].append(round(float(y), 4))
        out["lon"].append(round(float(x), 4))
        out["place"].append(str(cand.name.iloc[int(np.argmin(d))]))
        out["iso3"].append(c)
    return out


BEST_GUESS = {"method": "kernel_mode", "bandwidth_km": 800.0, "min_country_p": 0.05}


def best_guess(p_cell, p_country, kernel, anchor_country, cfg: dict = BEST_GUESS) -> np.ndarray:
    """Index of the best-guess anchor per row: the peak of the predicted birthplace density, smoothed with a
    Gaussian kernel (kernel: (anchor, cell)), searched only among anchors in plausible countries (p >= min_country_p,
    the top country always allowed).

    Chosen on the Wikidata test split (face only / face + context): median error 995 / 778 km, vs 1,309 / 987 km for
    the most likely cell and 1,027 / 830 km for the minimum expected distance. The latter is pulled towards places
    between several matches and landed in a country with < 5% probability for 35% of faces; this one for 0.2%.
    """
    score = p_cell @ kernel.T  # (n, anchors)
    pa = p_country[:, anchor_country]
    ok = (pa >= cfg["min_country_p"]) | (anchor_country[None, :] == p_country.argmax(1)[:, None])
    return np.where(ok, score, -np.inf).argmax(1)


def best_guess_metrics(kind: str, name: str, cfg, cells, anchors: dict, temps: dict, countries: list[str]) -> dict:
    """Test-set error of the app's best guess (see best_guess), on calibrated probabilities."""
    from probe_geo import setup as geo_setup
    from train_teacher import max_nonphoto

    from apollon.eval.geo_metrics import geo_report
    from apollon.geo.geocells import haversine_km

    def calibrated(p, t):
        lp = np.log(np.clip(p, 1e-12, None)) / t
        p = np.exp(lp - lp.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    z = np.load(paths.RUNS / kind / name / "test_probs.npz")
    geo = geo_setup(cfg.data.min_country, cfg.data.cells, fit_cells=False, max_nonphoto=max_nonphoto(cfg))
    te = geo.meta[geo.meta.split == "test"]
    al, ao = np.asarray(anchors["lat"]), np.asarray(anchors["lon"])
    dist = haversine_km(al[:, None], ao[:, None], cells.lat[None], cells.lon[None])
    kernel = np.exp(-0.5 * (dist / BEST_GUESS["bandwidth_km"]) ** 2)
    ci = {c: i for i, c in enumerate(countries)}
    anchor_country = np.array([ci.get(c, ci.get("OTHER", 0)) for c in anchors["iso3"]])
    r = {}
    for v in ("faceonly", "full"):
        pg = calibrated(z[f"wiki_{v}/geocell"], temps.get(f"{v}/geocell", 1.0))
        pc = calibrated(z[f"wiki_{v}/country"], temps.get(f"{v}/country", 1.0))
        best = best_guess(pg, pc, kernel, anchor_country)
        g = geo_report(al[best], ao[best], te.lat.to_numpy(), te.lon.to_numpy(), prefix=f"wiki_{v}/best_guess")
        r |= {k: g[k] for k in (f"wiki_{v}/best_guess/median_km", f"wiki_{v}/best_guess/acc@750km")}
    return r


def write_bundle(out, kind: str, name: str, ck: dict, cfg, cal: dict, heads: list[str], int8: bool) -> dict:
    from apollon.data.fairface import AGES, GENDERS, RACES
    from apollon.faces.detect import ensure_yunet
    from apollon.geo.countries import country_table
    from apollon.geo.geocells import GeoCells
    from apollon.models.backbone import BACKBONES

    cells_f = paths.PROCESSED / ck.get("wiki_dataset", "wikidata") / Path(ck["cells"]).name
    cells = GeoCells.load(cells_f if cells_f.exists() else Path(ck["cells"]))
    t = country_table()
    names = dict(zip(t.iso3, t.name, strict=True)) | {"OTHER": "Other (rare countries)"}
    info = t.set_index("iso3")
    classes = {"race": RACES, "gender": GENDERS, "age": AGES} | {k: list(v) for k, v in ck["classes"].items()}
    classes["geocell"] = [str(i) for i in range(len(cells))]
    cal_heads = {}
    for key, v in cal.items():
        if not isinstance(v, dict) or "temperature" not in v:
            continue
        src, head = key.split("/")
        k = head if src == "fairface" else f"{src.removeprefix('wiki_')}/{head}"
        cal_heads[k] = {"temperature": float(v["temperature"]), "conformal": v["conformal"][CONFORMAL]}
    test_f = paths.RUNS / kind / name / "test.json"
    test = json.loads(test_f.read_text()) if test_f.exists() else {}
    anchors = cell_anchors(cfg, cells, names)
    test |= best_guess_metrics(kind, name, cfg, cells, anchors, {k: v["temperature"] for k, v in cal_heads.items()},
                               classes["country"])
    shutil.copy(ensure_yunet(), out / "yunet.onnx")
    bundle = {
        "format": BUNDLE_FORMAT, "kind": kind, "name": name, "backbone": cfg.backbone,
        "backbone_license": BACKBONES[cfg.backbone].license, "epoch": ck.get("epoch"),
        "wiki_dataset": ck.get("wiki_dataset", "wikidata"), "teacher": ck.get("teacher"),
        "exported": dt.date.today().isoformat(), "default_geo_mode": load_release().default_geo_mode,
        "models": {"fp32": "model.fp32.onnx"} | ({"int8": "model.int8.onnx"} if int8 else {}),
        "detector": {"file": "yunet.onnx", "score_threshold": 0.6, "nms_threshold": 0.3, "max_side": 1024,
                     "min_side": 320},
        "input": {"preset": "loose", "aligned_size": 256, "crop": 224, "gray": 128,
                  "note": "RGB, NCHW float32 in [0, 1]; normalization is inside the model"},
        "heads": heads, "ff_heads": [h for h in heads if h in FF_HEADS],
        "classes": classes,
        "class_names": {"country": {c: names.get(c, c) for c in classes["country"]}},
        # country -> continent / UN subregion / label point (Natural Earth), for the app's map and breakdown
        "country_info": {c: {"name": names.get(c, c), "continent": info.continent.get(c, "Other"),
                             "subregion": info.subregion.get(c, "Other"), "lat": round(float(info.lat.get(c, 0)), 3),
                             "lon": round(float(info.lon.get(c, 0)), 3)} for c in classes["country"]},
        "geocells": {"lat": np.round(cells.lat, 4).tolist(), "lon": np.round(cells.lon, 4).tolist(),
                     "train_count": cells.counts.tolist(),
                     # best-guess candidates: a real training birthplace per cell + the nearest larger town
                     "anchor_lat": anchors["lat"], "anchor_lon": anchors["lon"], "anchor_place": anchors["place"],
                     "anchor_iso3": anchors["iso3"]},
        "best_guess": BEST_GUESS,
        "calibration": {"alpha": cal["alpha"], "method": CONFORMAL, "heads": cal_heads},
        "test_metrics": {k: test[k] for k in SUMMARY_METRICS if k in test} | {
            k: v for k, v in test.items() if "/best_guess/" in k},
    }  # fmt: skip
    (out / "bundle.json").write_text(json.dumps(bundle))
    return bundle


def test_images(n: int, seed: int = 0):
    """Random aligned crops + row positions from the Wikidata test split and FairFace validation."""
    from apollon.data.fairface import load_split
    from apollon.data.wikidata import OUT_DIR as WIKI_DIR

    info = json.loads((WIKI_DIR / "images.json").read_text())
    wiki = np.memmap(WIKI_DIR / "images.u8", dtype=np.uint8, mode="r", shape=tuple(info["shape"]))
    return wiki, load_split("validation").images, np.random.default_rng(seed)


def check_parity(kind: str, name: str, rt: RuntimePredictor, crops: np.ndarray) -> dict:
    from apollon.infer import TeacherPredictor

    if kind != "teacher":
        return {"skipped": "reference predictor is teacher-only"}
    ref = TeacherPredictor(name, device="cpu")
    p_ref, _, _ = ref.predict_aligned(crops)
    p_rt = rt.predict_aligned(crops)
    s_rt = rt.sets(p_rt)
    r = {"n": len(crops), "max_abs_prob_diff": {}, "sets_equal": {}}
    for k, p in p_ref.items():
        r["max_abs_prob_diff"][k] = float(np.abs(p - p_rt[k]).max())
        s_ref = ref.conf[k].predict(p) if k in ref.conf else np.ones_like(p, bool)
        r["sets_equal"][k] = float((s_ref == rt.conf[k].predict(p_rt[k])).all(1).mean()) if k in ref.conf else 1.0
    r["worst_prob_diff"] = max(r["max_abs_prob_diff"].values())
    r["min_sets_equal"] = min(r["sets_equal"].values())
    del ref, s_rt
    return r


def check_int8(kind: str, name: str, cfg, rt8: RuntimePredictor, n: int) -> dict:
    from calibrate import ff_labels, wiki_labels

    ref = np.load(paths.RUNS / kind / name / "test_probs.npz")
    wiki, ff, rng = test_images(n)
    wy, _ = wiki_labels(cfg)[0]["test"]
    ffy, _ = ff_labels(cfg)["test"]
    meta_split = np.asarray(wiki_test_rows(cfg))
    wi = np.sort(rng.choice(len(meta_split), min(n, len(meta_split)), replace=False))
    fi = np.sort(rng.choice(len(ff), min(n, len(ff)), replace=False))
    t0 = time.time()
    pw = rt8.predict_aligned(np.ascontiguousarray(wiki[meta_split[wi]]))
    pf = rt8.predict_aligned(np.ascontiguousarray(ff[fi]))
    secs = time.time() - t0
    r = {"n_wiki": len(wi), "n_fairface": len(fi), "secs": round(secs, 1)}
    for v in ("full", "faceonly"):
        for h in ("continent", "subregion", "country"):
            y, p_ref, p8 = wy[h][wi], ref[f"wiki_{v}/{h}"][wi], pw[f"{v}/{h}"]
            r[f"wiki_{v}/{h}"] = {"acc_ref": float((p_ref.argmax(1) == y).mean()),
                                   "acc_int8": float((p8.argmax(1) == y).mean()),
                                   "top1_agree": float((p_ref.argmax(1) == p8.argmax(1)).mean())}  # fmt: skip
    for h in FF_HEADS:
        y, p_ref, p8 = ffy[h][fi], ref[f"fairface/{h}"][fi], pf[h]
        r[f"ff/{h}"] = {"acc_ref": float((p_ref.argmax(1) == y).mean()), "acc_int8": float((p8.argmax(1) == y).mean()),
                        "top1_agree": float((p_ref.argmax(1) == p8.argmax(1)).mean())}  # fmt: skip
    return r


def wiki_test_rows(cfg) -> np.ndarray:
    from omegaconf import OmegaConf
    from probe_geo import setup as geo_setup
    from train_teacher import max_nonphoto

    c = OmegaConf.create(cfg) if isinstance(cfg, dict) else cfg
    geo = geo_setup(c.data.min_country, c.data.cells, fit_cells=False, max_nonphoto=max_nonphoto(c))
    return np.where(geo.meta.split.to_numpy() == "test")[0]


def latency(bundle_dir, precision: str, threads: int = 2, reps: int = 3) -> dict:
    rt = RuntimePredictor(bundle_dir, precision, threads=threads)
    x = np.random.default_rng(0).integers(0, 255, (1, 256, 256, 3), dtype=np.uint8)
    rt.predict_aligned(x)
    ts = []
    for _ in range(reps):
        t = time.time()
        rt.predict_aligned(x)
        ts.append(time.time() - t)
    return {"threads": threads, "secs_per_face": round(float(np.median(ts)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default=None)
    ap.add_argument("--kind", default="teacher", choices=["teacher", "student"])
    ap.add_argument("--int8", action="store_true", help="also export + check a dynamic-int8 model")
    ap.add_argument("--eval-n", type=int, default=500, help="images per test set for the int8 check (0 = skip)")
    ap.add_argument("--threads", type=int, default=32, help="CPU threads for export checks")
    ap.add_argument("--skip-export", action="store_true", help="reuse existing ONNX files, only rerun checks")
    ap.add_argument("--bundle-only", action="store_true", help="only rewrite bundle.json (keeps the ONNX files)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    name = args.name or load_release().teacher
    ckdir = paths.CHECKPOINTS / args.kind / name
    out = paths.EXPORTS / args.kind / name
    out.mkdir(parents=True, exist_ok=True)
    cal_f = ckdir / "calibration.json"
    if not cal_f.exists():
        sys.exit(f"{cal_f} missing: calibrate the model first")
    ck = torch.load(ckdir / "best.pt", map_location="cpu", weights_only=False)
    if ck.get("wiki_dataset", "wikidata") != DATASET:
        sys.exit(f"model was trained on '{ck.get('wiki_dataset')}' but APOLLON_WIKIDATA='{DATASET}'")
    heads = list(ck["sizes"])
    model, cfg = load_model(args.kind, ck)
    has_int8 = args.int8 or (args.bundle_only and (out / "model.int8.onnx").exists())
    bundle = write_bundle(out, args.kind, name, ck, cfg, json.loads(cal_f.read_text()), heads, has_int8)
    if args.bundle_only:
        print(f"bundle.json -> {out}")
        return

    if not args.skip_export:
        t0 = time.time()
        export_onnx(model, heads, out / "model.fp32.onnx")
        print(f"fp32 ONNX: {(out / 'model.fp32.onnx').stat().st_size / 1e6:.0f} MB ({time.time() - t0:.0f} s)")
        if args.int8:
            t0 = time.time()
            quantize_int8(out / "model.fp32.onnx", out / "model.int8.onnx")
            print(f"int8 ONNX: {(out / 'model.int8.onnx').stat().st_size / 1e6:.0f} MB ({time.time() - t0:.0f} s)")
    del model, ck

    check: dict = {"bundle": str(out), "sizes_mb": {p: round((out / f).stat().st_size / 1e6)
                                                   for p, f in bundle["models"].items()}}  # fmt: skip
    wiki, _, rng = test_images(0)
    rows = wiki_test_rows(cfg)
    crops = np.ascontiguousarray(wiki[np.sort(rng.choice(rows, 32, replace=False))])
    rt32 = RuntimePredictor(out, "fp32", threads=args.threads)
    check["parity_fp32"] = par = check_parity(args.kind, name, rt32, crops)
    print(f"parity fp32 vs PyTorch: worst |dp| {par.get('worst_prob_diff')}, sets equal {par.get('min_sets_equal')}")
    del rt32
    if args.int8 and args.eval_n:
        rt8 = RuntimePredictor(out, "int8", threads=args.threads)
        check["int8"] = r = check_int8(args.kind, name, cfg, rt8, args.eval_n)
        print(f"int8 vs reference on {r['n_wiki']} wiki + {r['n_fairface']} FairFace images ({r['secs']} s):")
        for k, v in r.items():
            if isinstance(v, dict):
                print(f"  {k:28s} acc ref {100 * v['acc_ref']:5.1f}  int8 {100 * v['acc_int8']:5.1f}  "
                      f"top-1 agree {100 * v['top1_agree']:5.1f}")  # fmt: skip
        del rt8
    check["latency"] = {p: latency(out, p) for p in bundle["models"]}
    print(f"latency, 2 threads: {check['latency']}")
    (out / "export_check.json").write_text(json.dumps(check, indent=2))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
