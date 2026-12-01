"""Split-conformal prediction sets: "with 90% confidence the label is in {AT, DE, CH, CZ}".

Scores (lower = more conforming):
  lac : 1 - p_k                                   -> smallest sets on average, weaker conditional coverage
  aps : total mass of classes with p_j >= p_k     -> adaptive; for geocells this is the highest-density region
                                                     (HDR): the smallest set of cells holding mass >= qhat,
                                                     i.e. the contour drawn on the map
Calibration: qhat = the ceil((n+1)(1-alpha))/n quantile of the true-label scores on a held-out calib split.
Guarantee: P(y in set) >= 1 - alpha marginally, if calib and test are exchangeable.

Class-conditional ("Mondrian") variant: classes are mapped to groups (e.g. country -> continent, race -> itself)
and each group gets its own qhat from the calib samples whose *true* label is in that group. A candidate class
k is tested against qhat[group(k)], so no group label is needed at inference, and coverage holds within every
group. That is the fairness-relevant version: marginal 90% can hide 75% for an under-represented region.
Groups with fewer than `min_n` calib samples fall back to the marginal qhat.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

METHODS = ("lac", "aps")


def class_scores(p: np.ndarray, method: str) -> np.ndarray:
    """Nonconformity score of every candidate class (N, K)."""
    if method == "lac":
        return 1.0 - p
    if method == "aps":
        order = np.argsort(-p, axis=1, kind="stable")
        cs = np.cumsum(np.take_along_axis(p, order, 1), 1)
        s = np.empty_like(p)
        np.put_along_axis(s, order, cs, 1)
        return s
    raise ValueError(method)


def true_scores(p: np.ndarray, y: np.ndarray, method: str) -> np.ndarray:
    if method == "lac":
        return 1.0 - p[np.arange(len(y)), y]
    if method == "aps":
        py = p[np.arange(len(y)), y]
        return (p * (p >= py[:, None])).sum(1)
    raise ValueError(method)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1 - alpha) quantile; inf (= include everything) if n is too small."""
    n = len(scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if n == 0 or level > 1:
        return float("inf")
    return float(np.quantile(scores, level, method="higher"))


@dataclass
class Conformal:
    method: str
    alpha: float
    qhat: float
    group_of_class: np.ndarray | None = None  # (K,) int group id per class; None = marginal only
    group_qhat: dict[int, float] = field(default_factory=dict)

    def thresholds(self, n_classes: int) -> np.ndarray:
        """Per-class score threshold (K,)."""
        if self.group_of_class is None:
            return np.full(n_classes, self.qhat)
        return np.array([self.group_qhat.get(int(g), self.qhat) for g in self.group_of_class])

    def predict(self, p: np.ndarray) -> np.ndarray:
        """Boolean prediction-set mask (N, K)."""
        return class_scores(p, self.method) <= self.thresholds(p.shape[1])[None] + 1e-12

    def to_json(self) -> dict:
        d = {"method": self.method, "alpha": self.alpha, "qhat": self.qhat}
        if self.group_of_class is not None:
            d["group_of_class"] = self.group_of_class.tolist()
            d["group_qhat"] = {str(k): v for k, v in self.group_qhat.items()}
        return d


def calibrate(
    p: np.ndarray,
    y: np.ndarray,
    alpha: float,
    method: str,
    group_of_class: np.ndarray | None = None,
    min_n: int = 50,
) -> Conformal:
    s = true_scores(p, y, method)
    c = Conformal(method, alpha, conformal_quantile(s, alpha))
    if group_of_class is not None:
        c.group_of_class = np.asarray(group_of_class)
        g = c.group_of_class[y]
        for gid in np.unique(c.group_of_class):
            m = g == gid
            if m.sum() >= min_n:
                c.group_qhat[int(gid)] = conformal_quantile(s[m], alpha)
    return c


def evaluate_sets(sets: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, min_group_n: int = 30) -> dict:
    """Coverage and set size, overall and per group (groups: (N,) labels of the test samples).

    The worst group is taken over groups with >= min_group_n test samples (tiny groups are pure noise).
    """
    hit = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    r = {"coverage": float(hit.mean()), "size_mean": float(size.mean()), "size_median": float(np.median(size)),
         "empty": float((size == 0).mean())}  # fmt: skip
    if groups is not None:
        gs, n = np.unique(groups, return_counts=True)
        per = {str(g): float(hit[groups == g].mean()) for g in gs}
        r["group_coverage"] = per
        r["group_n"] = {str(g): int(c) for g, c in zip(gs, n, strict=True)}
        big = {g: v for g, v in per.items() if r["group_n"][g] >= min_group_n} or per
        r["worst_group"] = min(big, key=big.get)
        r["worst_group_coverage"] = big[r["worst_group"]]
    return r
