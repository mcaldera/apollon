"""Adaptive geocells: spherical k-means over training birthplaces.

Dense regions (e.g. Europe) get small cells, sparse regions large ones. A point belongs to the cell with
the nearest centroid (spherical Voronoi), so the partition is defined everywhere on Earth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EARTH_KM = 6371.0088


def to_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def to_latlon(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xyz = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
    return np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1))), np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def pairwise_km(xyz_a: np.ndarray, xyz_b: np.ndarray) -> np.ndarray:
    """Great-circle distance matrix between unit vectors (A x B)."""
    return EARTH_KM * np.arccos(np.clip(xyz_a @ xyz_b.T, -1.0, 1.0))


@dataclass
class GeoCells:
    centroids: np.ndarray  # (K, 3) unit vectors
    counts: np.ndarray  # (K,) training points per cell

    @property
    def lat(self) -> np.ndarray:
        return to_latlon(self.centroids)[0]

    @property
    def lon(self) -> np.ndarray:
        return to_latlon(self.centroids)[1]

    def __len__(self) -> int:
        return len(self.centroids)

    def assign(self, lat, lon, bs: int = 65536) -> np.ndarray:
        x = to_xyz(np.asarray(lat), np.asarray(lon))
        return np.concatenate([np.argmax(x[i : i + bs] @ self.centroids.T, 1) for i in range(0, len(x), bs)])

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"centroids": self.centroids.tolist(), "counts": self.counts.tolist()}))

    @classmethod
    def load(cls, path: Path) -> GeoCells:
        d = json.loads(path.read_text())
        return cls(np.asarray(d["centroids"], np.float64), np.asarray(d["counts"], np.int64))

    @classmethod
    def fit(cls, lat, lon, k: int = 1500, iters: int = 30, seed: int = 0, min_count: int = 10) -> GeoCells:
        """Spherical k-means (k-means++ init on a subsample); drops cells with < min_count points."""
        rng = np.random.default_rng(seed)
        x = to_xyz(np.asarray(lat, np.float64), np.asarray(lon, np.float64))
        # duplicates (many people share a birthplace city) are fine: they just pull centroids
        sub = x[rng.choice(len(x), min(len(x), 200_000), replace=False)]
        c = sub[rng.choice(len(sub), 1)]
        d = np.full(len(sub), np.inf)
        for _ in range(1, k):  # k-means++ init (chordal distance^2 ~ 2 - 2cos)
            d = np.minimum(d, 2 - 2 * (sub @ c[-1]))
            p = np.maximum(d, 0) / np.maximum(d, 0).sum()
            c = np.vstack([c, sub[rng.choice(len(sub), 1, p=p)]])
        cells = cls(c, np.zeros(k, np.int64))
        for _ in range(iters):
            a = cells.assign(*to_latlon(x))
            new = np.zeros_like(c)
            np.add.at(new, a, x)
            cnt = np.bincount(a, minlength=len(c))
            keep = cnt > 0
            c = new[keep] / np.linalg.norm(new[keep], axis=1, keepdims=True)
            cells = cls(c, cnt[keep])
        a = cells.assign(*to_latlon(x))
        cnt = np.bincount(a, minlength=len(c))
        keep = cnt >= min_count
        cells = cls(c[keep], cnt[keep])
        cells.counts = np.bincount(cells.assign(*to_latlon(x)), minlength=len(cells))
        return cells
