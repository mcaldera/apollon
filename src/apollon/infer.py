"""Reference inference: image -> faces -> per-face predictions. Shared by the dev demo and tests.

Nothing is written to disk; images only live in memory.
"""

from __future__ import annotations

from dataclasses import dataclass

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
