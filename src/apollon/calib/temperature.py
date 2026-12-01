"""Temperature scaling on saved softmax outputs.

The teacher's eval saves probabilities, not logits; log(p) equals the logits up to a per-row constant, which
softmax ignores, so softmax(log(p) / T) is exactly temperature scaling of the original logits.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-12


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(p, EPS, None)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, None)).mean())


def fit_temperature(p: np.ndarray, y: np.ndarray, bounds: tuple[float, float] = (0.05, 20.0)) -> float:
    """T minimizing calibration-set NLL (1-D, convex in practice; bounded search over log T)."""
    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    res = minimize_scalar(lambda lt: nll(apply_temperature(p, float(np.exp(lt))), y), bounds=(lo, hi),
                          method="bounded", options={"xatol": 1e-4})  # fmt: skip
    return float(np.exp(res.x))
