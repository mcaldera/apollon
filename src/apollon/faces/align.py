"""5-point similarity alignment to a canonical face crop.

The canonical template is the widely used ArcFace 112x112 landmark layout, scaled into a box of
`face_box` pixels centered inside an `out_size` canvas, so there is context (hair, jaw, ears) around
the face. Defaults: out_size=256, face_box=150 -> a 224 center crop corresponds to ~25% padding,
roughly matching FairFace's "0.25" crops.

This exact math is reimplemented in the browser app (web/) and covered by a parity test.
"""

from __future__ import annotations

import cv2
import numpy as np

ARCFACE_112 = np.array(
    [
        [38.2946, 51.6963],  # image-left eye
        [73.5318, 51.5014],  # image-right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # image-left mouth corner
        [70.7299, 92.2041],  # image-right mouth corner
    ],
    dtype=np.float32,
)


# Named crop presets. "loose" keeps hair/ears/shoulders (our default); "tight" matches FairFace's own
# 0.25-padding dlib crops (measured: inter-ocular distance ~78px and landmark centroid y ~109px @224).
CROP_PRESETS: dict[str, dict] = {
    "loose": {"out_size": 256, "face_box": 150.0, "center_y": None},
    "tight": {"out_size": 224, "face_box": 247.0, "center_y": 109.0 / 224.0},
}


def template(out_size: int = 256, face_box: float = 150.0, center_y: float | None = None) -> np.ndarray:
    """ArcFace landmark layout scaled to `face_box` px and centered in an `out_size` canvas.

    If `center_y` is given (fraction of out_size), the landmark centroid is moved vertically to it.
    """
    t = ARCFACE_112 / 112.0 * face_box + (out_size - face_box) / 2.0
    if center_y is not None:
        t[:, 1] += center_y * out_size - t[:, 1].mean()
    return t


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity (Umeyama, no reflection) mapping src->dst. Returns a 2x3 matrix.

    Closed form so it's trivially portable to JS (no RANSAC/LMEDS randomness).
    """
    src = src.astype(np.float64)
    dst = dst.astype(np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    var_s = (s**2).sum() / len(src)
    cov = d.T @ s / len(src)
    # For 2D similarity: a = scale*cos, b = scale*sin
    a = (cov[0, 0] + cov[1, 1]) / var_s
    b = (cov[1, 0] - cov[0, 1]) / var_s
    m = np.array([[a, -b, 0.0], [b, a, 0.0]])
    m[:, 2] = mu_d - m[:, :2] @ mu_s
    return m.astype(np.float32)


def align_face(img: np.ndarray, landmarks: np.ndarray, out_size: int = 256, face_box: float = 150.0,
               center_y: float | None = None, border: int = cv2.BORDER_REFLECT_101) -> np.ndarray:
    m = similarity_transform(landmarks, template(out_size, face_box, center_y))
    return cv2.warpAffine(img, m, (out_size, out_size), flags=cv2.INTER_LINEAR, borderMode=border)


def center_crop(img: np.ndarray, size: int = 224) -> np.ndarray:
    h, w = img.shape[:2]
    y, x = (h - size) // 2, (w - size) // 2
    return img[y : y + size, x : x + size]
