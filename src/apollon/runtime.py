"""Deployable inference from an exported bundle: ONNX model + bundle.json + YuNet. No torch.

Depends only on numpy, OpenCV and onnxruntime, so it fits a small CPU server container. The steps are the
same as in training and in apollon.infer.TeacherPredictor (checked by scripts/export_model.py):

  YuNet -> 5-point "loose" alignment (256) -> two views: full, and face-only (context outside the fixed face
  ellipse set to gray) -> 224 center crop -> model (normalization is inside the ONNX graph) -> softmax(logits / T)
  per head -> class-conditional conformal sets (empty sets fall back to the top-1 class).

The FairFace heads (race, gender, age) are read from the full view only, as they were calibrated. Geo heads are
reported for both views ("full/<head>", "faceonly/<head>").

Bundle layout (written by scripts/export_model.py):
  <dir>/bundle.json   labels, geocells, temperatures, conformal thresholds, preprocessing, provenance
  <dir>/model.<precision>.onnx
  <dir>/yunet.onnx
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from apollon.calib.conformal import Conformal
from apollon.faces.align import CROP_PRESETS, align_face
from apollon.faces.detect import Face, FaceDetector
from apollon.faces.mask import GRAY, face_ellipse

BUNDLE_FORMAT = 1
VIEWS = ("full", "faceonly")


def softmax_t(logits: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True)).astype(np.float32)


def conformal_from_json(c: dict) -> Conformal:
    g = c.get("group_of_class")
    return Conformal(c["method"], c["alpha"], c["qhat"], None if g is None else np.asarray(g),
                     {int(i): q for i, q in c.get("group_qhat", {}).items()})  # fmt: skip


def make_views(aligned_u8: np.ndarray, face_mask: np.ndarray, crop: int = 224) -> np.ndarray:
    """(N, S, S, 3) uint8 -> (2N, 3, crop, crop) float32 in [0, 1]: N full views, then N face-only views."""
    x = aligned_u8.astype(np.float32) / 255.0
    fo = np.where(face_mask[None, :, :, None], x, np.float32(GRAY / 255.0))
    o = (x.shape[1] - crop) // 2
    both = np.concatenate([x, fo])[:, o : o + crop, o : o + crop]
    return np.ascontiguousarray(both.transpose(0, 3, 1, 2))


@dataclass
class FaceResult:
    face: Face
    aligned: np.ndarray  # (S, S, 3) uint8 RGB, the aligned crop before the view / center crop
    probs: dict[str, np.ndarray]  # calibrated: "race", "gender", "age", "<view>/<geo head>"
    sets: dict[str, np.ndarray]  # conformal set (bool mask) per key, never empty

    def view(self, mode: str, face_mask: np.ndarray, crop: int = 224) -> np.ndarray:
        """What the model saw, as a uint8 RGB image."""
        x = self.aligned if mode == "full" else np.where(face_mask[:, :, None], self.aligned, np.uint8(GRAY))
        o = (x.shape[0] - crop) // 2
        return np.ascontiguousarray(x[o : o + crop, o : o + crop])


class RuntimePredictor:
    def __init__(self, bundle_dir: Path | str, precision: str = "fp32", threads: int | None = None):
        import onnxruntime as ort

        self.dir = Path(bundle_dir)
        self.meta = m = json.loads((self.dir / "bundle.json").read_text())
        if m.get("format") != BUNDLE_FORMAT:
            raise ValueError(f"bundle format {m.get('format')} != {BUNDLE_FORMAT}")
        self.name, self.precision = m["name"], precision
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(self.dir / m["models"][precision]), so,
                                         providers=["CPUExecutionProvider"])  # fmt: skip
        self.input_name = self.sess.get_inputs()[0].name
        self.heads: list[str] = m["heads"]
        self.ff_heads: list[str] = m["ff_heads"]
        inp = m["input"]
        self.preset = CROP_PRESETS[inp["preset"]]
        self.crop = inp["crop"]
        self.face_mask = face_ellipse(inp["preset"])
        d = m["detector"]
        self.detector = FaceDetector(d["score_threshold"], d["nms_threshold"], d["max_side"], d["min_side"],
                                     model_path=self.dir / d["file"])  # fmt: skip
        cal = m["calibration"]
        self.alpha = cal["alpha"]
        self.temps = {k: v["temperature"] for k, v in cal["heads"].items()}
        self.conf = {k: conformal_from_json(v["conformal"]) for k, v in cal["heads"].items()}
        self.classes: dict[str, list[str]] = m["classes"]
        self.cell_lat = np.asarray(m["geocells"]["lat"], np.float32)
        self.cell_lon = np.asarray(m["geocells"]["lon"], np.float32)

    def logits(self, x: np.ndarray, bs: int = 8) -> dict[str, np.ndarray]:
        outs = [self.sess.run(self.heads, {self.input_name: x[i : i + bs]}) for i in range(0, len(x), bs)]
        return {h: np.concatenate([o[j] for o in outs]) for j, h in enumerate(self.heads)}

    def predict_aligned(self, aligned_u8: np.ndarray) -> dict[str, np.ndarray]:
        """(N, S, S, 3) uint8 RGB aligned crops -> calibrated probabilities per key."""
        n = len(aligned_u8)
        lg = self.logits(make_views(aligned_u8, self.face_mask, self.crop))
        probs = {}
        for h, z in lg.items():
            if h in self.ff_heads:
                probs[h] = softmax_t(z[:n], self.temps.get(h, 1.0))
            else:
                for v, zz in (("full", z[:n]), ("faceonly", z[n:])):
                    probs[f"{v}/{h}"] = softmax_t(zz, self.temps.get(f"{v}/{h}", 1.0))
        return probs

    def sets(self, probs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for k, p in probs.items():
            s = self.conf[k].predict(p) if k in self.conf else np.ones_like(p, bool)
            empty = ~s.any(1)  # never show an empty set: fall back to top-1 (only raises coverage)
            s[empty, p[empty].argmax(1)] = True
            out[k] = s
        return out

    def detect(self, img_rgb: np.ndarray, max_faces: int = 5) -> list[Face]:
        faces = self.detector.detect(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        return sorted(faces, key=lambda f: -f.size)[:max_faces]

    def align(self, img_rgb: np.ndarray, faces: list[Face]) -> np.ndarray:
        return np.stack([align_face(img_rgb, f.landmarks, **self.preset) for f in faces])

    def predict(self, img_rgb: np.ndarray, max_faces: int = 5) -> list[FaceResult]:
        """img_rgb: (H, W, 3) uint8. Faces are ordered largest first."""
        faces = self.detect(img_rgb, max_faces)
        if not faces:
            return []
        aligned = self.align(img_rgb, faces)
        probs = self.predict_aligned(aligned)
        sets = self.sets(probs)
        return [FaceResult(f, aligned[i], {k: p[i] for k, p in probs.items()}, {k: s[i] for k, s in sets.items()})
                for i, f in enumerate(faces)]  # fmt: skip
