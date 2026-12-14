"""Integrity checks for the synthetic anomaly benchmark."""

import numpy as np
import pytest
import torch

from bench.anomaly import (
    METHODS, QUANTILE, SPLITS, WINDOW, fit_detector, metrics, trailing_mean,
    waveform, windows,
)


@pytest.fixture(scope="module")
def fitted():
    torch.set_num_threads(1)
    x, _ = waveform(1234)
    train, val, cal, test = np.split(x, SPLITS[1:-1])
    detector = fit_detector(train, val, cal, 1234, epochs=3)
    return detector, train, val, cal, test


def test_disjoint_windows_and_endpoint_alignment():
    x, y = waveform(1234)
    assert x[0] == pytest.approx(0.09428703274649862)
    np.testing.assert_array_equal(np.flatnonzero(y), np.arange(8000, 8500))
    indices = np.arange(len(x))
    for start, stop in zip(SPLITS, SPLITS[1:]):
        w = windows(indices[start:stop], 0, 1)
        assert tuple(w.shape) == (stop - start - WINDOW + 1, WINDOW, 1)
        assert (w.min().item(), w.max().item()) == (start, stop - 1)
        np.testing.assert_array_equal(w[:, -1, 0].numpy(), indices[start + WINDOW - 1:stop])
    np.testing.assert_array_equal(np.flatnonzero(y[7009:]), np.arange(991, 1491))


def test_training_statistics_best_epoch_and_calibration(fitted):
    detector, train, val, cal, _ = fitted
    assert (detector.mean, detector.std) == (train.mean(), train.std())
    assert detector.best_epoch == np.argmin(detector.validation_losses) + 1
    x = windows(val, detector.mean, detector.std)
    with torch.no_grad():
        loss = (detector.model(x) - x).square().mean().item()
    assert loss == pytest.approx(min(detector.validation_losses))
    cal_scores, _ = detector.predict(cal)
    for method in METHODS:
        expected = np.quantile(cal_scores[method], QUANTILE, method="higher")
        assert detector.thresholds[method] == pytest.approx(expected)


def test_future_changes_do_not_affect_previous_scores_or_alarms(fitted):
    detector, _, _, _, test = fitted
    altered = test.copy()
    altered[123:] += 1000
    first, alarms = detector.predict(test)
    second, other_alarms = detector.predict(altered)
    n = 123 - WINDOW + 1
    for method in METHODS:
        np.testing.assert_allclose(first[method][:n], second[method][:n])
        np.testing.assert_array_equal(alarms[method][:n], other_alarms[method][:n])
        assert not np.array_equal(first[method][n:], second[method][n:])


def test_warm_up_and_no_point_adjustment():
    np.testing.assert_allclose(trailing_mean([1, 2, 3, 4, 5, 6]), [1, 1.5, 2, 2.5, 3, 4])
    labels = np.array([0, 1, 1, 1, 0])
    alarms = np.array([0, 0, 1, 1, 1], dtype=bool)
    result = metrics(labels, alarms.astype(float), alarms)
    assert [result[k] for k in ("tp", "fp", "fn", "tn", "delay")] == [2, 1, 1, 1, 1]
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["macro_f1"] == pytest.approx((2 / 3 + 0.5) / 2)


def test_reject_invalid_training_data():
    with pytest.raises(ValueError, match="variance"):
        fit_detector(np.ones(50), np.ones(50), np.ones(50), 1234)
    with pytest.raises(ValueError, match="at least"):
        windows(np.ones(WINDOW - 1), 0, 1)
