"""Classification metrics with a fairness lens: per-group accuracy and calibration."""

from __future__ import annotations

import numpy as np


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float((probs.argmax(1) == y).mean())


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of the top-1 prediction."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def macro_f1(probs: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y, probs.argmax(1), average="macro"))


def per_group_accuracy(probs: np.ndarray, y: np.ndarray, groups: np.ndarray, names: list[str]) -> dict[str, float]:
    pred = probs.argmax(1)
    return {names[g]: float((pred[groups == g] == y[groups == g]).mean()) for g in np.unique(groups)}


def off_by_one(probs: np.ndarray, y: np.ndarray) -> float:
    """For ordinal targets (age bins): prediction within one bin."""
    return float((np.abs(probs.argmax(1) - y) <= 1).mean())


def classification_report(probs: np.ndarray, y: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}/acc": accuracy(probs, y),
        f"{prefix}/macro_f1": macro_f1(probs, y),
        f"{prefix}/ece": ece(probs, y),
    }
