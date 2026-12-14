"""Checks for fixed-clock seasonality and disjoint simulation seeds."""

import numpy as np
import pytest

from bench.anomaly import SEEDS as ORIGINAL, WINDOW, waveform
from bench.periodic import Hybrid, SEEDS, SeasonalProfile


def test_period_comes_from_training_only():
    assert not set(SEEDS) & set(ORIGINAL)
    for period in (40, 100):
        x = np.sin(np.arange(5000) * (2 * np.pi / period))
        model = SeasonalProfile.fit(x)
        assert len(model.phase_mean) == period
        assert np.max(model.score(x[77:444], 77)) < 1e-20
        assert np.min(model.score(x[77:444], 80)) > 1e-6
    with pytest.raises(ValueError):
        SeasonalProfile.fit(np.ones(400))


def test_template_uses_only_clock_and_observed_prefix():
    x, _ = waveform(2400)
    model = SeasonalProfile.fit(x[:5000])
    before = model.score(x[7000:7700], 7000)
    x[7700:] += 2000
    after = model.score(x[7000:], 7000)
    np.testing.assert_array_equal(before, after[:700 - WINDOW + 1])


def test_hybrid_respects_calibrated_limits():
    class Fixed:
        def predict(self, block):
            values = np.array([4., 7., 2.])
            return {"ocsvm": values}, {"ocsvm": values > 3.}

    detector = Hybrid(Fixed(), SeasonalProfile(np.zeros(10)), 5., 1.)
    signal = np.zeros(WINDOW + 2)
    signal[-1] = 4
    _, _, pred = detector.predict(signal, 7000)
    np.testing.assert_array_equal(pred["ocsvm"], [1, 1, 0])
    np.testing.assert_array_equal(pred["seasonal"], [0, 0, 1])
    np.testing.assert_array_equal(pred["hybrid"], [0, 1, 1])
