"""Classification metrics with a fairness lens: per-group accuracy and calibration."""

from __future__ import annotations

import numpy as np


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    return float((probs.argmax(1) == y).mean())


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of the top-1 prediction."""
    return ece_from(probs.max(1), probs.argmax(1) == y, n_bins)


def ece_from(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """ECE from top-1 confidences and correctness (equal-width bins, right-closed like the original loop)."""
    b = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    gap = np.bincount(b, correct.astype(float), n_bins) - np.bincount(b, conf, n_bins)
    return float(np.abs(gap).sum() / len(conf))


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
