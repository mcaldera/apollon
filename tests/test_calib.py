import numpy as np
import pandas as pd
import pytest

from apollon.calib.conformal import calibrate, class_scores, conformal_quantile, evaluate_sets, true_scores
from apollon.calib.temperature import apply_temperature, fit_temperature, nll, p_ece_improves


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _sample(n, k=10, t_true=1.0, seed=0):
    """Labels drawn from softmax(z / t_true); the model reports softmax(z) -> miscalibrated by t_true."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 3, (n, k))
    p_true = _softmax(z / t_true)
    y = np.array([rng.choice(k, p=row) for row in p_true])
    return _softmax(z), y


def test_temperature_recovers_known_overconfidence():
    p, y = _sample(20_000, t_true=2.0)
    t = fit_temperature(p, y)
    assert 1.8 < t < 2.2
    assert nll(apply_temperature(p, t), y) < nll(p, y)


def test_ece_gate_keeps_real_gain_and_rejects_noop():
    p, y = _sample(5_000, t_true=2.0)
    assert p_ece_improves(p, y, fit_temperature(p, y), n_boot=100) > 0.95  # clearly overconfident -> keep T
    p, y = _sample(5_000, t_true=1.0)
    assert p_ece_improves(p, y, 1.0, n_boot=100) == 0.0  # T=1 never strictly improves


def test_temperature_one_is_identity():
    p, _ = _sample(100)
    np.testing.assert_allclose(apply_temperature(p, 1.0), p, atol=1e-6)


def test_conformal_quantile_small_n_is_inf():
    assert conformal_quantile(np.array([0.1, 0.2]), alpha=0.1) == float("inf")


def test_aps_scores_match_true_scores():
    p, y = _sample(500)
    s_all = class_scores(p, "aps")
    np.testing.assert_allclose(s_all[np.arange(len(y)), y], true_scores(p, y, "aps"), atol=1e-6)
    # the top class's APS score is its own probability; scores grow as probability falls
    top = p.argmax(1)
    np.testing.assert_allclose(s_all[np.arange(len(y)), top], p.max(1), atol=1e-6)


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_marginal_coverage(method):
    p, y = _sample(20_000, seed=1)
    pc, yc, pt, yt = p[:10_000], y[:10_000], p[10_000:], y[10_000:]
    c = calibrate(pc, yc, alpha=0.1, method=method)
    r = evaluate_sets(c.predict(pt), yt)
    assert abs(r["coverage"] - 0.9) < 0.015
    assert 1 <= r["size_mean"] < 10


def test_aps_sets_are_nested_in_alpha():
    p, y = _sample(5_000, seed=2)
    s90 = calibrate(p, y, 0.1, "aps").predict(p)
    s80 = calibrate(p, y, 0.2, "aps").predict(p)
    assert (s80 <= s90).all()


def test_classwise_fixes_group_undercoverage():
    """Group B is harder (flatter, partly wrong probabilities): marginal under-covers it, classwise does not."""
    rng = np.random.default_rng(3)
    n, k = 40_000, 6  # classes 0-2: group A, 3-5: group B
    y = rng.integers(0, k, n)
    z = rng.normal(0, 1, (n, k))
    hard = y >= 3
    z[np.arange(n), y] += np.where(hard, 0.8, 4.0)
    p = _softmax(z)
    goc = np.array([0, 0, 0, 1, 1, 1])
    grp = np.where(hard, "B", "A")
    cal, te = slice(0, n // 2), slice(n // 2, n)
    marg = evaluate_sets(calibrate(p[cal], y[cal], 0.1, "lac").predict(p[te]), y[te], grp[te])
    cw = evaluate_sets(calibrate(p[cal], y[cal], 0.1, "lac", goc).predict(p[te]), y[te], grp[te])
    assert marg["group_coverage"]["B"] < 0.87
    assert cw["group_coverage"]["B"] > 0.88 and cw["group_coverage"]["A"] > 0.88


def test_photo_filter_apply(tmp_path, monkeypatch):
    from apollon.data import photo_filter

    meta = pd.DataFrame({"qid": ["Q1", "Q2", "Q3"], "split": ["train", "test", "train"]})
    f = tmp_path / "photo_filter.parquet"
    pd.DataFrame({"qid": ["Q1", "Q2", "Q3"], "p_nonphoto": [0.1, 0.9, 0.6]}).to_parquet(f)
    monkeypatch.setattr(photo_filter, "FILTER_FILE", f)
    assert photo_filter.apply(meta, None) is meta
    out = photo_filter.apply(meta, 0.5)
    assert out.split.tolist() == ["train", "excluded", "excluded"]
    assert meta.split.tolist() == ["train", "test", "train"]  # input untouched
    with pytest.raises(ValueError):
        photo_filter.apply(meta.iloc[:2], 0.5)


def test_photo_filter_prompt_table_and_score():
    from apollon.data.photo_filter import class_text_embeddings, prompt_table, score

    prompts, cls, names = prompt_table()
    assert len(prompts) == len(cls) and names[0] == "photo" and cls.max() == len(names) - 1
    rng = np.random.default_rng(0)
    c = class_text_embeddings(rng.normal(size=(len(prompts), 16)), cls)
    p = score(c[[0, 3]] * 5.0, c)  # images equal to class embeddings -> that class wins
    assert p.argmax(1).tolist() == [0, 3]
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
