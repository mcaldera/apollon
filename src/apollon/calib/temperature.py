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


def p_ece_improves(p: np.ndarray, y: np.ndarray, t: float, n_boot: int = 500, seed: int = 0) -> float:
    """Fraction of bootstrap resamples of (p, y) in which temperature t gives a lower ECE than T=1.

    The NLL-optimal T can still raise ECE slightly when it is close to 1; this tells a real gain from noise.
    """
    from apollon.eval.metrics import ece_from

    pt = apply_temperature(p, t)
    c0, k0 = p.max(1), p.argmax(1) == y
    c1, k1 = pt.max(1), pt.argmax(1) == y
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        wins += ece_from(c1[i], k1[i]) < ece_from(c0[i], k0[i]) - 1e-9  # ignore float round-off
    return wins / n_boot
