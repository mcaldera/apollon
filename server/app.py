"""Apollon web server: JSON API around apollon.runtime (ONNX on CPU) plus the static frontend in server/static/.

  APOLLON_BUNDLE=/data/tmp/apollon/exports/teacher/teacher_clip_l14_v1 \
      uv run --extra serve uvicorn server.app:app --port 7860

Environment:
  APOLLON_BUNDLE      exported bundle directory (scripts/export_model.py); default: the released teacher's export
  APOLLON_HF_REPO     Hugging Face model repo holding the bundle (e.g. mcaldera/apollon-teacher). If set, bundle.json,
                      the detector and the model for APOLLON_PRECISION are downloaded into APOLLON_BUNDLE (default
                      /tmp/apollon/bundle) at startup. A gated or private repo needs HF_TOKEN (a Space secret).
  APOLLON_HF_REVISION branch, tag or commit of that repo (default: main)
  APOLLON_PRECISION   fp32 (default) | int8 (if the bundle has it)
  APOLLON_THREADS     ONNX Runtime intra-op threads (default: the container's CPU quota)
  APOLLON_MAX_FACES   faces analysed per photo (default 5)
  APOLLON_MAX_QUEUE   requests allowed to wait for the model before answering 503 (default 8)

Privacy: uploads are decoded in memory, never written to disk and never logged. Only timing is logged.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from apollon.runtime import RuntimePredictor

log = logging.getLogger("uvicorn.error")  # shows up in the uvicorn / Space logs
STATIC = Path(__file__).parent / "static"
MAX_BYTES = 15 * 1024 * 1024
MAX_SIDE = 2048  # larger photos are downscaled before detection (YuNet works at <= 1024 anyway)
GEO_HEADS = ("continent", "subregion", "country", "geocell")
FF_HEADS = ("race", "gender", "age")
Image.MAX_IMAGE_PIXELS = 60_000_000  # refuse decompression bombs


def default_bundle() -> Path:
    from apollon import paths
    from apollon.release import load_release

    return paths.EXPORTS / "teacher" / load_release().teacher


def fetch_bundle(repo: str, dest: Path, precision: str, revision: str | None = None) -> Path:
    """Download the files a RuntimePredictor needs from a Hub model repo into dest; already-current files are kept.

    The weights live in their own (gated) repo, so a public Space ships code only. huggingface_hub reads the token
    from HF_TOKEN.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    def get(name: str) -> None:
        hf_hub_download(repo, name, revision=revision, local_dir=dest)

    t0 = time.perf_counter()
    try:
        get("bundle.json")
        meta = json.loads((dest / "bundle.json").read_text())
        if precision not in meta["models"]:
            raise ValueError(f"{repo}: bundle has no {precision!r} model (has {sorted(meta['models'])})")
        for name in (meta["models"][precision], meta["detector"]["file"]):
            get(name)
    except (GatedRepoError, RepositoryNotFoundError) as e:
        raise RuntimeError(f"cannot read {repo}: set HF_TOKEN to a token with read access to it "
                           "(on a Space: Settings -> Variables and secrets)") from e  # fmt: skip
    log.info("bundle %s@%s -> %s in %.0f s", repo, revision or "main", dest, time.perf_counter() - t0)
    return dest


def resolve_bundle(precision: str) -> Path:
    """The bundle directory to serve: fetched from APOLLON_HF_REPO if set, else APOLLON_BUNDLE or the local export."""
    if repo := os.environ.get("APOLLON_HF_REPO"):
        dest = Path(os.environ.get("APOLLON_BUNDLE") or "/tmp/apollon/bundle")
        return fetch_bundle(repo, dest, precision, os.environ.get("APOLLON_HF_REVISION") or None)
    return Path(os.environ.get("APOLLON_BUNDLE") or default_bundle())


def available_cpus() -> int:
    """CPUs this process may really use: the cgroup quota (containers, e.g. HF Spaces) or the affinity mask.

    os.cpu_count() reports the host's cores inside a CPU-limited container; ONNX Runtime would then start one
    thread per host core and thrash against the quota (2 CPUs, 182 threads: minutes per request).
    """
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    for f, parse in (("/sys/fs/cgroup/cpu.max", lambda t: t.split()),  # cgroup v2: "<quota> <period>" or "max ..."
                     ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", lambda t: [t.strip(), Path(
                         "/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip()])):  # fmt: skip
        try:
            quota, period = parse(Path(f).read_text())
            if quota not in ("max", "-1"):
                n = min(n, max(1, int(int(quota) / int(period))))
            break
        except (OSError, ValueError):
            continue
    return n


def load_predictor() -> RuntimePredictor:
    precision = os.environ.get("APOLLON_PRECISION", "fp32")
    bundle = resolve_bundle(precision)
    threads = int(os.environ.get("APOLLON_THREADS") or available_cpus())
    log.info("onnxruntime threads: %d", threads)
    return RuntimePredictor(bundle, precision, threads=threads)


def decode(data: bytes) -> np.ndarray:
    """Bytes -> upright RGB uint8 (EXIF orientation applied, alpha dropped, long side <= MAX_SIDE)."""
    try:
        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as e:  # noqa: BLE001 - any decoder failure is the client's problem
        raise HTTPException(415, "Could not read this image. Please upload a JPEG, PNG or WebP photo.") from e
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return np.asarray(im)


def jpeg_data_url(rgb: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def head_json(p: np.ndarray, s: np.ndarray, digits: int = 5) -> dict:
    return {"p": np.round(p.astype(float), digits).tolist(), "set": np.flatnonzero(s).tolist()}


def build_meta(rt: RuntimePredictor) -> dict:
    m = rt.meta
    return {
        "model": {k: m.get(k) for k in ("name", "kind", "backbone", "backbone_license", "wiki_dataset", "exported",
                                        "teacher")} | {"precision": rt.precision},
        "default_geo_mode": m["default_geo_mode"],
        "alpha": m["calibration"]["alpha"],
        "classes": {h: m["classes"][h] for h in (*FF_HEADS, "continent", "subregion", "country")},
        "country_names": m["class_names"]["country"],
        "countries": m.get("country_info", {}),  # iso3 -> name, continent, subregion, label lat/lon
        "geocells": m["geocells"],
        "best_guess": m.get("best_guess"),
        "test_metrics": m.get("test_metrics", {}),
    }  # fmt: skip


def create_app(rt: RuntimePredictor | None = None) -> FastAPI:
    state: dict = {"rt": rt, "meta": build_meta(rt) if rt else None, "waiting": 0}
    infer_lock = threading.Lock()  # one inference at a time: the CPU is the bottleneck
    max_faces = int(os.environ.get("APOLLON_MAX_FACES", 5))
    max_queue = int(os.environ.get("APOLLON_MAX_QUEUE", 8))

    def predictor() -> RuntimePredictor:
        if state["rt"] is None:
            state["rt"] = load_predictor()
            state["meta"] = build_meta(state["rt"])
        return state["rt"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await asyncio.to_thread(predictor)
        log.info("model %s (%s) ready", state["rt"].name, state["rt"].precision)
        yield

    app = FastAPI(title="Apollon", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=2048)  # meta, world map and results compress 3-5x

    @app.get("/api/health")
    async def health() -> dict:
        return {"ok": state["rt"] is not None, "in_flight": state["waiting"]}

    @app.get("/api/meta")
    async def meta() -> JSONResponse:
        predictor()
        # revalidate every time: the page and its meta must change together when the app or model is updated
        return JSONResponse(state["meta"], headers={"Cache-Control": "no-cache"})

    def run(img: np.ndarray) -> dict:
        r = predictor()
        with infer_lock:
            t0 = time.perf_counter()
            res = r.predict(img, max_faces)
        faces = []
        for f in res:
            geo = {v: {h: head_json(f.probs[f"{v}/{h}"], f.sets[f"{v}/{h}"]) for h in GEO_HEADS}
                   for v in ("faceonly", "full")}  # fmt: skip
            faces.append({
                "box": np.round(f.face.box, 1).tolist(),
                "landmarks": np.round(f.face.landmarks, 1).tolist(),
                "score": round(f.face.score, 3),
                "avatar": jpeg_data_url(cv2.resize(f.view("full", r.face_mask, r.crop), (160, 160),
                                                   interpolation=cv2.INTER_AREA)),
                **{h: head_json(f.probs[h], f.sets[h], 4) for h in FF_HEADS},
                "age_years": None if f.age_years is None else round(f.age_years, 1),
                "geo": geo,
            })  # fmt: skip
        return {"image": {"w": int(img.shape[1]), "h": int(img.shape[0])}, "faces": faces,
                "ms": round(1000 * (time.perf_counter() - t0))}  # fmt: skip

    @app.post("/api/predict")
    async def predict(image: UploadFile = File(...)) -> dict:  # noqa: B008 - FastAPI idiom
        data = await image.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Image too large (max 15 MB).")
        img = await asyncio.to_thread(decode, data)
        del data
        if state["waiting"] >= max_queue:
            raise HTTPException(503, "Busy right now, please try again in a few seconds.")
        state["waiting"] += 1
        try:
            out = await asyncio.to_thread(run, img)
        finally:
            state["waiting"] -= 1
        log.info("predict: %d face(s), %d ms", len(out["faces"]), out["ms"])
        return out

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

        @app.get("/")
        async def index() -> FileResponse:
            return FileResponse(STATIC / "index.html")

    return app


app = create_app()
