"""Reference inference: image -> faces -> per-face predictions. Shared by the dev demo and tests.

Nothing is written to disk; images only live in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from apollon import paths
from apollon.data.fairface import AGES, GENDERS, RACES
from apollon.faces.align import align_face, center_crop
from apollon.faces.detect import Face, FaceDetector
from apollon.models.backbone import load_backbone

LABELS = {"race": RACES, "gender": GENDERS, "age": AGES}


@dataclass
class FacePrediction:
    face: Face
    crop: np.ndarray  # aligned 224x224 RGB
    probs: dict[str, dict[str, float]]


class ProbePredictor:
    """Frozen backbone + Stage-A probe heads (prototype)."""

    def __init__(self, backbone: str, head: str = "mlp", device: str | None = None):
        import sys

        sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
        from probe import Probe  # noqa: E402

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(paths.CHECKPOINTS / "probes" / f"fairface_{backbone}_{head}.pt", map_location="cpu",
                        weights_only=False)
        self.backbone = load_backbone(backbone).to(self.device)
        self.probe = Probe(len(ck["mu"]), head)
        self.probe.load_state_dict(ck["state_dict"])
        self.probe.to(self.device).eval()
        self.mu = torch.from_numpy(ck["mu"]).to(self.device)
        self.sd = torch.from_numpy(ck["sd"]).to(self.device)
        self.detector = FaceDetector()

    @torch.inference_mode()
    def predict_crops(self, crops_rgb: np.ndarray) -> dict[str, np.ndarray]:
        x = torch.from_numpy(crops_rgb).to(self.device).permute(0, 3, 1, 2).float().div_(255)
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            f = self.backbone(x).float()
        out = self.probe((f - self.mu) / self.sd)
        return {t: torch.softmax(v.float(), 1).cpu().numpy() for t, v in out.items()}

    def predict(self, img_rgb: np.ndarray) -> list[FacePrediction]:
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        faces = self.detector.detect(bgr)
        if not faces:
            return []
        crops = np.stack([center_crop(cv2.cvtColor(align_face(bgr, f.landmarks), cv2.COLOR_BGR2RGB))
                          for f in faces])
        p = self.predict_crops(crops)
        return [
            FacePrediction(f, crops[i], {t: dict(zip(LABELS[t], map(float, p[t][i]), strict=True)) for t in p})
            for i, f in enumerate(faces)
        ]


# --------------------------------------------------------------------------------------------- teacher
GEO_HEADS = ("continent", "subregion", "country", "geocell")
GEO_MODES = ("full", "faceonly")


@dataclass
class TeacherFacePrediction:
    face: Face
    crop: np.ndarray  # 224x224 RGB, what the model sees in "full" mode
    crop_faceonly: np.ndarray  # same crop with the context grayed out
    probs: dict[str, np.ndarray]  # calibrated: "race", "gender", "age", "<mode>/<geo head>"
    sets: dict[str, np.ndarray]  # 90% conformal set (bool mask) per head, same keys as probs


class TeacherPredictor:
    """Fine-tuned multi-task teacher + Phase-4 calibration (temperature + class-conditional LAC sets).

    Uses the same pipeline as training: YuNet -> 5-point "loose" alignment (256) -> 224 center crop, and
    the fixed face ellipse for face-only mode.
    """

    def __init__(self, name: str | None = None, device: str | None = None, conformal: str = "lac_classwise"):
        import json

        from apollon.calib.conformal import Conformal
        from apollon.faces.align import CROP_PRESETS
        from apollon.faces.mask import face_ellipse
        from apollon.geo.geocells import GeoCells
        from apollon.models.teacher import Teacher
        from apollon.release import load_release

        name = name or load_release().teacher
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckdir = paths.CHECKPOINTS / "teacher" / name
        ck = torch.load(ckdir / "best.pt", map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        self.model = Teacher(load_backbone(cfg["backbone"]), ck["sizes"], cfg["dropout"])
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.epoch = ck["epoch"]
        self.classes = dict(LABELS) | ck["classes"]
        cells = Path(ck["cells"])  # absolute when trained; fall back to the same file under this data dir
        if not cells.exists():
            cells = paths.PROCESSED / ck.get("wiki_dataset", "wikidata") / cells.name
        self.cells = GeoCells.load(cells)
        self.preset = CROP_PRESETS["loose"]
        self.face_mask = torch.from_numpy(face_ellipse("loose")).to(self.device)
        self.detector = FaceDetector()

        cal = json.loads((ckdir / "calibration.json").read_text())
        self.temps: dict[str, float] = {}
        self.conf: dict[str, Conformal] = {}
        for key, v in cal.items():
            if not isinstance(v, dict) or "temperature" not in v:
                continue
            src, head = key.split("/")
            k = head if src == "fairface" else f"{src.removeprefix('wiki_')}/{head}"
            c = v["conformal"][conformal]
            g = c.get("group_of_class")
            self.temps[k] = float(v["temperature"])
            self.conf[k] = Conformal(c["method"], c["alpha"], c["qhat"], None if g is None else np.asarray(g),
                                     {int(i): q for i, q in c.get("group_qhat", {}).items()})
        self.alpha = float(cal["alpha"])

    def label(self, key: str) -> list[str]:
        head = key.split("/")[-1]
        return self.classes[head] if head != "geocell" else [str(i) for i in range(len(self.cells))]

    @torch.inference_mode()
    def predict_aligned(self, aligned_rgb: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """aligned_rgb: (N, 256, 256, 3) uint8 -> (calibrated probs, full crops, face-only crops)."""
        from apollon.calib.temperature import apply_temperature
        from apollon.train.augment import to_input

        xb = torch.from_numpy(aligned_rgb).to(self.device)
        n = len(xb)
        x = torch.cat([to_input(xb, self.face_mask, faceonly=False), to_input(xb, self.face_mask, faceonly=True)])
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            out = self.model(x)
        raw = {k: torch.softmax(v.float(), 1).cpu().numpy() for k, v in out.items()}
        probs: dict[str, np.ndarray] = {}
        for k, p in raw.items():
            if k in LABELS:  # FairFace heads: full crop only (that is what they were calibrated on)
                probs[k] = p[:n]
            else:
                probs |= {f"full/{k}": p[:n], f"faceonly/{k}": p[n:]}
        probs = {k: apply_temperature(p, self.temps[k]) if k in self.temps else p for k, p in probs.items()}
        crops = (x.permute(0, 2, 3, 1).clamp(0, 1) * 255).round().byte().cpu().numpy()
        return probs, crops[:n], crops[n:]

    def predict(self, img_rgb: np.ndarray) -> list[TeacherFacePrediction]:
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        faces = sorted(self.detector.detect(bgr), key=lambda f: -f.size)
        if not faces:
            return []
        aligned = np.stack([cv2.cvtColor(align_face(bgr, f.landmarks, **self.preset), cv2.COLOR_BGR2RGB)
                            for f in faces])
        probs, full, fo = self.predict_aligned(aligned)
        sets = {k: self.conf[k].predict(p) if k in self.conf else np.ones_like(p, bool) for k, p in probs.items()}
        for k, s in sets.items():  # never show an empty set: fall back to top-1 (only raises coverage)
            empty = ~s.any(1)
            s[empty, probs[k][empty].argmax(1)] = True
        return [
            TeacherFacePrediction(f, full[i], fo[i], {k: p[i] for k, p in probs.items()},
                                  {k: s[i] for k, s in sets.items()})
            for i, f in enumerate(faces)
        ]
