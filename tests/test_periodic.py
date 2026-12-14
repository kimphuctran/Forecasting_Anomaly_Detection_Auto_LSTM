"""Checks for joint fixed-clock seasonality and disjoint simulation seeds."""

import numpy as np
import pytest

from bench.anomaly import SEEDS as ORIGINAL, WINDOW
from bench.periodic import Hybrid, SEEDS, SeasonalProfile


def periodic_matrix(period):
    phase = np.arange(5000) * (2 * np.pi / period)
    # One large-amplitude harmonic must not outweigh three channels at the fundamental.
    return np.column_stack((np.sin(phase), np.cos(phase), np.sin(phase + .3),
                            1000 * np.cos(2 * phase), np.ones(len(phase))))


@pytest.mark.parametrize("period", [40, 100])
def test_period_comes_from_joint_training_spectrum(period):
    assert set(SEEDS).isdisjoint(ORIGINAL)
    x = periodic_matrix(period)
    model = SeasonalProfile.fit(x)
    assert model.phase_mean.shape == (period, 5)
    assert np.max(model.score(x[77:444], 77)) < 1e-16
    assert np.min(model.score(x[77:444], 80)) > 1e-6
    changed = x[77:444].copy()
    changed[:, -1] += 1
    assert (model.score(changed, 77) > 1).all()


def test_template_uses_only_clock_and_observed_prefix():
    rng = np.random.default_rng(108)
    x = periodic_matrix(100) + rng.normal(0, .1, (5000, 5))
    model = SeasonalProfile.fit(x[:4000])
    before = model.score(x[4000:4700], 4000)
    x[4700:, 2] += 2000
    after = model.score(x[4000:], 4000)
    np.testing.assert_array_equal(before, after[:700 - WINDOW + 1])
    assert after[700 - WINDOW + 1] > before.max()


def test_joint_distance_detects_broken_dependence_at_equal_marginal_energy():
    rng = np.random.default_rng(506)
    train = periodic_matrix(100) + rng.normal(0, .01, (5000, 5))
    train[:, :2] += rng.normal(0, .2, (5000, 1))
    model = SeasonalProfile.fit(train)
    expected = model.phase_mean.copy()
    matched = expected.copy()
    matched[:, :2] += .2
    broken = matched.copy()
    broken[:, 1] -= .4
    np.testing.assert_allclose((matched - expected)**2, (broken - expected)**2)
    assert model.score(broken, 0).mean() > 10 * model.score(matched, 0).mean()


def test_reject_invalid_training_and_scoring_inputs():
    for x in (np.ones(400), np.ones((400, 5)), np.full((400, 5), np.nan),
              np.ones((WINDOW, 5))):
        with pytest.raises(ValueError):
            SeasonalProfile.fit(x)
    model = SeasonalProfile.fit(periodic_matrix(100))
    for block, offset in ((np.zeros((20, 4)), 0), (np.zeros((WINDOW - 1, 5)), 0),
                          (np.full((20, 5), np.inf), 0), (np.zeros((20, 5)), -1)):
        with pytest.raises(ValueError):
            model.score(block, offset)


def test_hybrid_respects_calibrated_limits():
    class Fixed:
        def predict(self, block):
            values = np.array([4., 7., 2.])
            return {"ocsvm": values}, {"ocsvm": values > 3.}

    profile = SeasonalProfile(np.zeros((10, 5)), np.ones(5), np.eye(5))
    detector = Hybrid(Fixed(), profile, 5., 1.)
    signal = np.zeros((WINDOW + 2, 5))
    signal[-1, 2] = 4
    _, _, pred = detector.predict(signal, 7000)
    np.testing.assert_array_equal(pred["ocsvm"], [1, 1, 0])
    np.testing.assert_array_equal(pred["seasonal"], [0, 0, 1])
    np.testing.assert_array_equal(pred["hybrid"], [0, 1, 1])


def test_hybrid_limits_use_only_calibration_with_correct_phase(monkeypatch):
    x = periodic_matrix(100) + np.random.default_rng(108).normal(0, .1, (5000, 5))
    train, val, cal = np.split(x, [4000, 4507])

    class Fixed:
        def predict(self, block):
            assert block is cal
            scores = np.linspace(-1, .6, len(block) - WINDOW + 1)
            return {"ocsvm": scores}, {"ocsvm": scores > .5}

    monkeypatch.setattr("bench.periodic.fit_detector", lambda *args: Fixed())
    model = Hybrid.fit(train, val, cal, seed=3)
    reference = SeasonalProfile.fit(train)
    assert model.seasonal_limit == pytest.approx(reference.score(cal, 4507).max())
    assert model.svm_limit == pytest.approx(.6)
    _, _, pred = model.predict(cal, 4507)
    assert not pred["hybrid"].any()
    assert pred["ocsvm"].any()
