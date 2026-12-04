"""Assemble a Hugging Face Docker Space (or any container host) from an exported bundle.

  uv run python scripts/build_space.py [--bundle <export dir>] [--precision fp32] [--out <dir>]
                                       [--hf-repo <user>/<model repo>] [--hf-revision main] [--embed-weights]

Writes <EXPORTS>/space/<model name>/ with:
  README.md         Space config (Docker SDK, port 7860)
  Dockerfile        python:3.12-slim, runtime deps only (no torch)
  requirements.txt  pinned to the versions tested here
  apollon/          only the modules the torch-free runtime needs
  server/           FastAPI app + static frontend

By default the Space holds code only: at startup it downloads bundle.json, yunet.onnx and model.<precision>.onnx from
the gated model repo (`hf_repo` in configs/release.yaml, or --hf-repo), with the HF_TOKEN Space secret. Files in a
public Space can be downloaded by anyone, so the weights must not be in it. --embed-weights copies them into bundle/
instead, for a self-contained container (private Space, local test without a token).

Local test (Hub mode):  docker build -t apollon <out> && docker run --rm -e HF_TOKEN -p 7860:7860 apollon
Deploy:  hf repos create <user>/<space> --type space --sdk docker --public
         hf spaces secrets add <user>/<space> -s HF_TOKEN        (a read token for the model repo only)
         hf upload <user>/<space> <out> . --repo-type space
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
HUB_REQUIREMENTS = ["huggingface_hub"]
HUB_BUNDLE_DIR = "/tmp/apollon/bundle"  # writable by the container user; re-downloaded on every restart

DOCKERFILE = """\
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 \\
    PYTHONPATH=/home/user/app APOLLON_PRECISION={precision} APOLLON_DATA_DIR=/tmp/apollon \\
    {bundle_env}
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
{model_link}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=None, help="export dir (default: the released teacher's export)")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "int8"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--hf-repo", default=None, help="model repo the Space downloads the bundle from "
                                                    "(default: hf_repo in configs/release.yaml)")  # fmt: skip
    ap.add_argument("--hf-revision", default="main", help="branch, tag or commit of --hf-repo")
    ap.add_argument("--embed-weights", action="store_true", help="copy the model into the Space (public if it is)")
    args = ap.parse_args()
    release = load_release()
    bdir = Path(args.bundle) if args.bundle else paths.EXPORTS / "teacher" / release.teacher
    meta = json.loads((bdir / "bundle.json").read_text())
    hf_repo = None if args.embed_weights else (args.hf_repo or release.hf_repo)
    if not args.embed_weights and not hf_repo:
        raise SystemExit("no model repo: set hf_repo in configs/release.yaml, pass --hf-repo, or --embed-weights")
    out = Path(args.out) if args.out else paths.EXPORTS / "space" / meta["name"]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    src = paths.REPO_ROOT / "src" / "apollon"
    for m in RUNTIME_MODULES:
        (out / "apollon" / m).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / m, out / "apollon" / m)
    shutil.copytree(paths.REPO_ROOT / "server", out / "server", ignore=shutil.ignore_patterns("__pycache__"))

    model = meta["models"][args.precision]
    requirements = REQUIREMENTS
    if args.embed_weights:
        (out / "bundle").mkdir()
        meta["models"] = {args.precision: model}
        (out / "bundle" / "bundle.json").write_text(json.dumps(meta))
        for f in (model, meta["detector"]["file"]):
            shutil.copy(bdir / f, out / "bundle" / f)
        (out / ".gitattributes").write_text("*.onnx filter=lfs diff=lfs merge=lfs -text\n")
        bundle_env, model_link = "APOLLON_BUNDLE=/home/user/app/bundle", ""
    else:
        requirements = REQUIREMENTS + HUB_REQUIREMENTS
        bundle_env = f"APOLLON_BUNDLE={HUB_BUNDLE_DIR} APOLLON_HF_REPO={hf_repo} APOLLON_HF_REVISION={args.hf_revision}"
        model_link = f"Model card: [{hf_repo}](https://huggingface.co/{hf_repo}).\n"

    (out / "requirements.txt").write_text("".join(f"{p}=={version(p)}\n" for p in requirements))
    (out / "Dockerfile").write_text(DOCKERFILE.format(precision=args.precision, bundle_env=bundle_env))
    (out / "README.md").write_text(README.format(precision=args.precision, model_link=model_link, **meta))
    weights = sorted(str(f.relative_to(out)) for f in out.rglob("*.onnx"))
    if not args.embed_weights and weights:
        raise SystemExit(f"weights in a code-only Space: {weights}")  # e.g. a model file left under server/
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    where = f"weights embedded: {weights}" if args.embed_weights else f"weights from {hf_repo}@{args.hf_revision}"
    print(f"space -> {out} ({size:.1f} MB; {where})")


if __name__ == "__main__":
    main()
