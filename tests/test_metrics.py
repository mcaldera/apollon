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
