"""Soft geo targets: haversine label smoothing + ancestry mixtures.

For one location y the target over cells is  t_j ∝ exp(-(d(y, c_j) - d(y, c_y)) / tau)   (PIGEON-style),
i.e. the true cell gets the largest mass and nearby cells get some, far cells ~0.
A person with known parents' birthplaces gets a mixture: w_self * t(self) + w_parent * t(parent) + ...
"""

from __future__ import annotations

import numpy as np

from apollon.geo.geocells import GeoCells, pairwise_km, to_xyz

DEFAULT_WEIGHTS = {"self": 0.5, "father": 0.25, "mother": 0.25}


def smooth_targets(
    cells: GeoCells, lat: np.ndarray, lon: np.ndarray, tau_km: float = 75.0, topk: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Sparse soft targets: (N, topk) cell indices and (N, topk) probabilities (rows sum to 1)."""
    d = pairwise_km(to_xyz(np.asarray(lat), np.asarray(lon)), cells.centroids)  # (N, K)
    idx = np.argpartition(d, kth=min(topk, d.shape[1] - 1), axis=1)[:, :topk]
    dd = np.take_along_axis(d, idx, 1)
    logit = -(dd - dd.min(1, keepdims=True)) / tau_km
    p = np.exp(logit)
    p /= p.sum(1, keepdims=True)
    return idx.astype(np.int32), p.astype(np.float32)


def mixture_targets(
    cells: GeoCells,
    comps: dict[str, tuple[np.ndarray, np.ndarray]],
    weights: dict[str, float] = DEFAULT_WEIGHTS,
    tau_km: float = 75.0,
) -> np.ndarray:
    """Dense (N, K) mixture target. `comps` maps component name -> (lat, lon) arrays with NaN = missing.

    Missing components are dropped and the remaining weights renormalized per row.
    """
    n = len(next(iter(comps.values()))[0])
    out = np.zeros((n, len(cells)), np.float32)
    wsum = np.zeros(n, np.float32)
    for name, (lat, lon) in comps.items():
        m = ~np.isnan(lat)
        if not m.any():
            continue
        idx, p = smooth_targets(cells, lat[m], lon[m], tau_km)
        rows = np.where(m)[0]
        np.add.at(out, (rows[:, None], idx), weights[name] * p)
        wsum[rows] += weights[name]
    out /= np.maximum(wsum, 1e-9)[:, None]
    return out
