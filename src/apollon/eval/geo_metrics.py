"""Geolocation metrics (great-circle error, accuracy at standard distance thresholds)."""

from __future__ import annotations

import numpy as np

from apollon.geo.geocells import haversine_km

THRESHOLDS_KM = (25, 200, 750, 2500)  # street/city/region/country/continent-ish, as in geolocation literature


def geo_report(pred_lat, pred_lon, true_lat, true_lon, prefix: str = "geo") -> dict[str, float]:
    d = haversine_km(pred_lat, pred_lon, true_lat, true_lon)
    out = {f"{prefix}/median_km": float(np.median(d)), f"{prefix}/mean_km": float(np.mean(d))}
    for t in THRESHOLDS_KM:
        out[f"{prefix}/acc@{t}km"] = float((d <= t).mean())
    return out


def topk_acc(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    top = np.argpartition(-probs, kth=min(k, probs.shape[1] - 1), axis=1)[:, :k]
    return float((top == y[:, None]).any(1).mean())
