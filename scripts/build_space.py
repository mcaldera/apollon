"""Assemble a Hugging Face Docker Space (or any container host) from an exported bundle.

  uv run python scripts/build_space.py [--bundle <export dir>] [--precision fp32] [--out <dir>]

Writes <EXPORTS>/space/<model name>/ with:
  README.md         Space config (Docker SDK, port 7860)
  Dockerfile        python:3.12-slim, runtime deps only (no torch)
  requirements.txt  pinned to the versions tested here
  apollon/          only the modules the torch-free runtime needs
  server/           FastAPI app + static frontend
  bundle/           bundle.json, yunet.onnx, model.<precision>.onnx

Local test:  docker build -t apollon <out> && docker run --rm -p 7860:7860 apollon
Deploy:      hf upload <user>/<space> <out> --repo-type space   (create the Space first, SDK "Docker")
"""

from __future__ import annotations

import argparse
import json
import shutil
from importlib.metadata import version
from pathlib import Path

from apollon import paths
from apollon.release import load_release

RUNTIME_MODULES = ["__init__.py", "paths.py", "runtime.py", "calib/__init__.py", "calib/conformal.py",
                   "faces/__init__.py", "faces/align.py", "faces/detect.py", "faces/mask.py"]  # fmt: skip
REQUIREMENTS = ["numpy", "opencv-python-headless", "onnxruntime", "pillow", "python-dotenv", "fastapi", "uvicorn",
                "python-multipart"]  # fmt: skip

DOCKERFILE = """\
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 \\
    PYTHONPATH=/home/user/app APOLLON_BUNDLE=/home/user/app/bundle APOLLON_PRECISION={precision} \\
    APOLLON_DATA_DIR=/tmp/apollon
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .
EXPOSE 7860
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers"]
"""

README = """\
---
title: Apollon
emoji: 🌍
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Perceived demographics and a geographic similarity map
---

Apollon: a face photo in, perceived race, gender and age, and a map of where people who look similar were born.
Model: `{name}` ({backbone}, {precision}, exported {exported}). Photos are processed in memory and never stored.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=None, help="export dir (default: the released teacher's export)")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "int8"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    bdir = Path(args.bundle) if args.bundle else paths.EXPORTS / "teacher" / load_release().teacher
    meta = json.loads((bdir / "bundle.json").read_text())
    out = Path(args.out) if args.out else paths.EXPORTS / "space" / meta["name"]
    if out.exists():
        shutil.rmtree(out)
    (out / "bundle").mkdir(parents=True)

    src = paths.REPO_ROOT / "src" / "apollon"
    for m in RUNTIME_MODULES:
        (out / "apollon" / m).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / m, out / "apollon" / m)
    shutil.copytree(paths.REPO_ROOT / "server", out / "server", ignore=shutil.ignore_patterns("__pycache__"))

    model = meta["models"][args.precision]
    meta["models"] = {args.precision: model}
    (out / "bundle" / "bundle.json").write_text(json.dumps(meta))
    for f in (model, meta["detector"]["file"]):
        shutil.copy(bdir / f, out / "bundle" / f)

    (out / "requirements.txt").write_text("".join(f"{p}=={version(p)}\n" for p in REQUIREMENTS))
    (out / "Dockerfile").write_text(DOCKERFILE.format(precision=args.precision))
    (out / "README.md").write_text(README.format(precision=args.precision, **meta))
    (out / ".gitattributes").write_text("*.onnx filter=lfs diff=lfs merge=lfs -text\n")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"space -> {out} ({size:.0f} MB)")


if __name__ == "__main__":
    main()
