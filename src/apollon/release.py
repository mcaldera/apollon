"""Which trained teacher is "the" model. Downstream code asks here instead of hard-coding a run name.

configs/release.yaml names it; APOLLON_TEACHER overrides it for one command. A checkpoint directory
(checkpoints/teacher/<name>/) is self-describing: best.pt carries cfg, label spaces, class names, the geocell
file and the Wikidata version; calibration.json carries temperatures and conformal thresholds.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from apollon import paths

RELEASE_FILE = paths.REPO_ROOT / "configs" / "release.yaml"


@dataclass(frozen=True)
class Release:
    teacher: str
    default_geo_mode: str = "faceonly"
    decision: str = ""
    hf_repo: str = ""  # Hugging Face model repo the Space downloads the exported bundle from

    @property
    def ckdir(self) -> Path:
        return paths.CHECKPOINTS / "teacher" / self.teacher

    @property
    def rundir(self) -> Path:
        return paths.RUNS / "teacher" / self.teacher


def load_release(path: Path = RELEASE_FILE) -> Release:
    d = yaml.safe_load(path.read_text())
    r = Release(d["teacher"], d.get("default_geo_mode", "faceonly"), (d.get("decision") or "").strip(),
                d.get("hf_repo") or "")  # fmt: skip
    if t := os.environ.get("APOLLON_TEACHER"):
        r = Release(t, r.default_geo_mode, "")  # not the released model, so not its Hub repo either
    if r.default_geo_mode not in ("faceonly", "full"):
        raise ValueError(f"default_geo_mode must be faceonly|full, got {r.default_geo_mode!r}")
    return r
