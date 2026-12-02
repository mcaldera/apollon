import numpy as np

from apollon.eval.metrics import accuracy, ece, off_by_one, per_group_accuracy


def test_perfect_calibration_and_accuracy():
    p = np.eye(3)[[0, 1, 2, 1]]
    y = np.array([0, 1, 2, 1])
    assert accuracy(p, y) == 1.0
    assert ece(p, y) < 1e-9


def test_overconfident_ece():
    p = np.tile([0.9, 0.1], (10, 1))
    y = np.array([0] * 5 + [1] * 5)
    assert abs(ece(p, y) - 0.4) < 1e-9


def test_groups_and_ordinal():
    p = np.eye(4)[[0, 1, 3, 3]]
    y = np.array([0, 2, 3, 0])
    assert off_by_one(p, y) == 0.75
    assert per_group_accuracy(p, y, np.array([0, 0, 1, 1]), ["a", "b"]) == {"a": 0.5, "b": 0.5}


def test_ece_matches_reference_loop():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(5) * 0.5, 2000)
    y = rng.integers(0, 5, 2000)
    conf, correct = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, 16)
    ref = sum(
        m.mean() * abs(correct[m].mean() - conf[m].mean())
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        if (m := (conf > lo) & (conf <= hi)).any()
    )
    assert abs(ece(p, y) - ref) < 1e-12
