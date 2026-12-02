"""Face detection with OpenCV YuNet (MIT-licensed ONNX, ~230 KB).

The same ONNX model is used later in the browser (onnxruntime-web), so preprocessing stays identical.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from apollon import paths

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = paths.MODELS / "face_detection_yunet_2023mar.onnx"


def ensure_yunet(path: Path = YUNET_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(YUNET_URL, headers={"User-Agent": "apollon-research/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    return path


@dataclass
class Face:
    box: np.ndarray  # (4,) x, y, w, h in original image pixels
    landmarks: np.ndarray  # (5, 2): image-left eye, image-right eye, nose, image-left mouth, image-right mouth
    score: float

    @property
    def center(self) -> np.ndarray:
        return self.box[:2] + self.box[2:] / 2

    @property
    def size(self) -> float:
        return float(np.sqrt(self.box[2] * self.box[3]))


class FaceDetector:
    """Thin wrapper around cv2.FaceDetectorYN that handles resizing and returns Face objects."""

    def __init__(self, score_threshold: float = 0.6, nms_threshold: float = 0.3, max_side: int = 1024,
                 min_side: int = 320, model_path: Path | None = None):
        self.max_side = max_side
        self.min_side = min_side
        self._det = cv2.FaceDetectorYN.create(
            str(model_path or ensure_yunet()), "", (320, 320), score_threshold, nms_threshold, 5000
        )

    def detect(self, img_bgr: np.ndarray) -> list[Face]:
        h, w = img_bgr.shape[:2]
        # Scale so the long side is <= max_side and the short side >= min_side (helps tight crops)
        scale = min(self.max_side / max(h, w), max(1.0, self.min_side / min(h, w)))
        img = img_bgr
        if abs(scale - 1.0) > 1e-3:
            img = cv2.resize(img_bgr, (round(w * scale), round(h * scale)),
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self._det.setInputSize((img.shape[1], img.shape[0]))
        _, out = self._det.detect(img)
        faces: list[Face] = []
        if out is None:
            return faces
        for row in out:
            box = row[:4] / scale
            lm = row[4:14].reshape(5, 2) / scale
            faces.append(Face(box=box.astype(np.float32), landmarks=lm.astype(np.float32), score=float(row[14])))
        faces.sort(key=lambda f: -f.score)
        return faces

    def detect_main(self, img_bgr: np.ndarray) -> Face | None:
        """Pick the 'main' face: large and close to the image center (for dataset crops)."""
        faces = self.detect(img_bgr)
        if not faces:
            return None
        h, w = img_bgr.shape[:2]
        c = np.array([w / 2, h / 2])
        diag = float(np.hypot(w, h))

        def key(f: Face) -> float:
            return f.size / diag - 0.5 * float(np.linalg.norm(f.center - c)) / diag + 0.2 * f.score

        return max(faces, key=key)
