"""Assemble a *static* Hugging Face Space: the same web page, with the model running in the visitor's browser.

  uv run python scripts/build_static_space.py [<name>] [--model-url <url>] [--out <dir>]

Needs <EXPORTS>/web/<name>/ from scripts/export_web.py. Writes <EXPORTS>/static_space/<name>/:
  README.md               Space config (sdk: static, cross-origin isolation headers for multi-threaded WASM)
  index.html              server/static/index.html + the local runtime, privacy wording for on-device inference
  static/                 server/static/ unchanged (app.js still calls /api/meta and /api/predict)
  static/local/local.js   web/local.js: answers those two calls in the browser
  static/local/*.json     runtime.json (constants the port must match exactly) and meta.json (what /api/meta returns)
  static/local/ort/       onnxruntime-web (MIT), WebGPU build with WASM fallback
  static/local/yunet.dyn.onnx

The model itself is NOT in the Space: the page downloads it from --model-url (default: model.fp16w.onnx in the Hub
model repo, hf_repo in configs/release.yaml), which must then be public (ungated). The browser caches it.

The server Space (scripts/build_space.py) is independent of this and keeps working.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apollon import paths
from apollon.faces.align import CROP_PRESETS, template
from apollon.faces.mask import GRAY, face_ellipse
from apollon.release import load_release
from apollon.runtime import age_edges, conformal_from_json

ORT_VERSION = "1.31.1"
ORT_FILES = ["ort.webgpu.min.js", "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm"]
PRECISION = "fp16w"

README = """\
---
title: Apollon
emoji: 🌍
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
short_description: Perceived demographics and a geographic similarity map
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

Apollon: a face photo in, perceived race, gender and age, and a map of where people who look similar were born.
Runs entirely in your browser (onnxruntime-web, WebGPU or WASM): the photo is never uploaded.
Model: `{name}` ({backbone}, fp16 weights, exported {exported}), downloaded once from {model_url}.
"""

# (old, new) replacements in index.html; each must match exactly once, so a changed page fails loudly
HTML_PATCHES = [
    ('<script src="/static/vendor/d3.min.js" defer></script>',
     '<link rel="stylesheet" href="/static/local/local.css">\n'
     '<script>window.APOLLON_STATIC = {config};</script>\n'
     '<script src="/static/local/ort/ort.webgpu.min.js"></script>\n'
     '<script src="/static/local/local.js"></script>\n'
     '<script src="/static/vendor/d3.min.js" defer></script>'),
    ("Photos are processed in memory and never stored.", "It runs in your browser: photos are never uploaded."),
    ("      Your photo is analysed in memory and never stored.</p>",
     "      Runs in your browser: your photo never leaves this device.<br>\n"
     '      <span id="local-status">The very first time, it takes a moment to get everything ready.</span></p>'),
    ('      <li>Drawing your map</li>\n    </ul>',
     '      <li>Drawing your map</li>\n    </ul>\n'
     '    <div class="local-setup" id="local-setup" hidden>\n'
     '      <p class="local-setup-title" id="local-setup-title"></p>\n'
     '      <div class="local-bar"><i id="local-bar"></i></div>\n'
     '      <p class="local-setup-note">This only happens the first time. Next time it starts right away.</p>\n'
     '    </div>'),
    ("Your photo is sent to the server, analysed in memory and discarded right away.\n"
     "        Nothing is stored or logged, and no third-party services are loaded.",
     "Your photo is analysed in your browser and never uploaded. The model is downloaded once from\n"
     "        Hugging Face and kept in your browser's cache. No other third-party services are loaded."),
]  # fmt: skip


def ort_dist(version: str = ORT_VERSION) -> Path:
    """onnxruntime-web's dist/ from the npm registry, cached under <DATA>/cache."""
    d = paths.DATA_DIR / "cache" / f"onnxruntime-web-{version}"
    dist = d / "package" / "dist"
    if not all((dist / f).exists() for f in ORT_FILES):
        d.mkdir(parents=True, exist_ok=True)
        tgz = d / "pkg.tgz"
        url = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{version}.tgz"
        with urllib.request.urlopen(url, timeout=120) as r:
            tgz.write_bytes(r.read())
        with tarfile.open(tgz) as t:
            t.extractall(d, filter="data")
    return dist


def runtime_json(bundle: dict) -> dict:
    """Everything the JS port needs, precomputed here where it must equal the Python runtime bit for bit."""
    inp = bundle["input"]
    preset = CROP_PRESETS[inp["preset"]]
    t = template(**preset)
    size = preset["out_size"]
    # face ellipse: the parameters of apollon.faces.mask.face_ellipse, checked against it
    iod = float(np.linalg.norm(t[1] - t[0]))
    cx, cy = float(t[:, 0].mean()), float((t[:2, 1].mean() + t[3:, 1].mean()) / 2 - 0.05 * iod)
    ax, ay = 1.15 * iod, 1.55 * iod
    yy, xx = np.mgrid[:size, :size]
    mask = ((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2 <= 1
    ref = face_ellipse(inp["preset"])
    if not (mask == ref).all():
        sys.exit("face ellipse parameters do not reproduce apollon.faces.mask.face_ellipse")
    classes, cal = bundle["classes"], bundle["calibration"]["heads"]
    conformal = {}
    for k, v in cal.items():
        c = conformal_from_json(v["conformal"])
        conformal[k] = {"method": c.method, "thresholds": c.thresholds(len(classes[k.split("/")[-1]])).tolist()}
    return {
        "heads": bundle["heads"], "ff_heads": bundle["ff_heads"],
        "input": {"size": size, "crop": inp["crop"], "gray": inp.get("gray", GRAY)},
        "template": t.astype(float).tolist(),
        "mask": {"cx": cx, "cy": cy, "ax": ax, "ay": ay, "size": size, "count": int(ref.sum())},
        "detector": bundle["detector"] | {"file": "yunet.dyn.onnx"},
        "temps": {k: v["temperature"] for k, v in cal.items()},
        "conformal": conformal,
        "age_edges": age_edges(classes["age"]).tolist(),
    }  # fmt: skip


def main():
    sys.path.insert(0, str(paths.REPO_ROOT))
    from server.app import build_meta

    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default=None)
    ap.add_argument("--model-url", default=None, help="where browsers download the model (default: the Hub repo)")
    ap.add_argument("--hf-revision", default="main")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    release = load_release()
    name = args.name or release.teacher
    web = paths.EXPORTS / "web" / name
    if not (web / "bundle.json").exists():
        sys.exit(f"{web} missing: run scripts/export_web.py first")
    bundle = json.loads((web / "bundle.json").read_text())
    model = web / bundle["models"][PRECISION]
    url = args.model_url or f"https://huggingface.co/{release.hf_repo}/resolve/{args.hf_revision}/{model.name}"
    mb = round(model.stat().st_size / 1e6)

    out = Path(args.out) if args.out else paths.EXPORTS / "static_space" / name
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(paths.REPO_ROOT / "server" / "static", out / "static")
    local = out / "static" / "local"
    (local / "ort").mkdir(parents=True)
    for f in ("local.js", "local.css"):
        shutil.copy(paths.REPO_ROOT / "web" / f, local / f)
    shutil.copy(web / "yunet.dyn.onnx", local / "yunet.dyn.onnx")
    dist = ort_dist()
    for f in ORT_FILES:
        shutil.copy(dist / f, local / "ort" / f)
    (local / "ort" / "NOTICE.txt").write_text(
        f"onnxruntime-web {ORT_VERSION} (npm), Copyright (c) Microsoft Corporation, MIT License:\n"
        "https://github.com/microsoft/onnxruntime/blob/main/LICENSE\n"
    )
    (local / "runtime.json").write_text(json.dumps(runtime_json(bundle)))
    (local / "meta.json").write_text(json.dumps(build_meta(SimpleNamespace(meta=bundle, precision=PRECISION))))

    html = (paths.REPO_ROOT / "server" / "static" / "index.html").read_text()
    config = json.dumps({"base": "/static/local/", "model": url, "modelMB": mb})
    for old, new in HTML_PATCHES:
        if html.count(old) != 1:
            sys.exit(f"index.html changed, patch no longer applies: {old[:60]!r}")
        html = html.replace(old, new.replace("{config}", config).replace("{mb}", str(mb)))
    (out / "index.html").write_text(html)
    (out / "static" / "index.html").unlink()
    (out / "README.md").write_text(README.format(model_url=url, **bundle))
    lfs = "".join(f"*.{e} filter=lfs diff=lfs merge=lfs -text\n" for e in ("wasm", "onnx"))
    (out / ".gitattributes").write_text(lfs)

    big = [f for f in out.rglob("*.onnx") if f.stat().st_size > 5e6]
    if big:
        sys.exit(f"model weights inside the Space: {big}")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"static space -> {out} ({size:.0f} MB); model ({mb} MB) from {url}")


if __name__ == "__main__":
    main()
