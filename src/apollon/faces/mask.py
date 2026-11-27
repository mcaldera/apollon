"""Fixed inner-face ellipse in aligned-crop coordinates (for context masking and the shortcut audit).

Because every crop is aligned to the same landmark template, the same ellipse covers brow..chin and
cheek..cheek for every image. Verified visually on Wikidata crops (see audit_geo_shortcuts.py).
"""

from __future__ import annotations

import numpy as np

from apollon.faces.align import CROP_PRESETS, template

GRAY = 128


def face_ellipse(preset: str = "loose") -> np.ndarray:
    """Boolean (S, S) mask, True inside the inner face, for a crop made with CROP_PRESETS[preset]."""
    p = CROP_PRESETS[preset]
    t = template(**p)
    s = p["out_size"]
    iod = float(np.linalg.norm(t[1] - t[0]))
    cx = t[:, 0].mean()
    cy = (t[:2, 1].mean() + t[3:, 1].mean()) / 2 - 0.05 * iod
    yy, xx = np.mgrid[:s, :s]
    return ((xx - cx) / (1.15 * iod)) ** 2 + ((yy - cy) / (1.55 * iod)) ** 2 <= 1
