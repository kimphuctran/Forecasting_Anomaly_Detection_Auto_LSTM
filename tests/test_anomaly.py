"""Integrity checks for the multivariate LSTM autoencoder and its residual detectors."""

import numpy as np
import pytest
import torch
from sklearn.covariance import LedoitWolf

from bench.anomaly import (
    CHANNELS, METHODS, QUANTILE, SPLITS, WINDOW, fit_detector, metrics, residuals,
    trailing_mean, waveform, windows,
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
    assert x.shape == (10000, 5) and len(CHANNELS) == 5
    np.testing.assert_array_equal(np.flatnonzero(y), np.arange(8000, 8500))
    indices = np.arange(len(x) * 5).reshape(-1, 5)
    for start, stop in zip(SPLITS, SPLITS[1:]):
        w = windows(indices[start:stop], np.zeros(5), np.ones(5))
        assert tuple(w.shape) == (stop - start - WINDOW + 1, WINDOW, 5)
        np.testing.assert_array_equal(w[0].numpy(), indices[start:start + WINDOW])
        np.testing.assert_array_equal(w[-1].numpy(), indices[stop - WINDOW:stop])
        np.testing.assert_array_equal(w[:, -1].numpy(), indices[start + WINDOW - 1:stop])
    np.testing.assert_array_equal(np.flatnonzero(y[7009:]), np.arange(991, 1491))


def test_training_statistics_best_epoch_and_calibration(fitted):
    detector, train, val, cal, _ = fitted
    np.testing.assert_allclose(detector.mean, train.mean(axis=0))
    np.testing.assert_allclose(detector.std, train.std(axis=0))
    assert detector.best_epoch == np.argmin(detector.validation_losses) + 1
    x = windows(val, detector.mean, detector.std)
    with torch.no_grad():
        decoded = detector.model(x)
        assert tuple(decoded.shape) == (len(val) - WINDOW + 1, WINDOW, 5)
        loss = (decoded - x).square().mean().item()
    assert loss == pytest.approx(min(detector.validation_losses))
    cal_scores, _ = detector.predict(cal)
    for method in METHODS:
        expected = np.quantile(cal_scores[method], QUANTILE, method="higher")
        assert detector.thresholds[method] == pytest.approx(expected)


def test_full_training_residual_covariance_only(fitted):
    detector, train, _, _, _ = fitted
    raw = residuals(detector.model, windows(train, detector.mean, detector.std))
    assert raw.shape == (4991, WINDOW, 5)
    cov = LedoitWolf(store_precision=False).fit(raw.reshape(len(raw), -1))
    w = detector.svm.transform
    assert w.shape == (50, 50)
    assert detector.svm.svm.n_features_in_ == 50
    np.testing.assert_allclose(detector.svm.centre, cov.location_)
    np.testing.assert_allclose(w.T @ cov.covariance_ @ w, np.eye(50), atol=1e-8)


def test_future_changes_do_not_affect_previous_scores_or_alarms(fitted):
    detector, _, _, _, test = fitted
    first, alarms = detector.predict(test)
    n = 123 - WINDOW + 1
    for channel in range(len(CHANNELS)):
        altered = test.copy()
        altered[123:, channel] += 1000
        second, other_alarms = detector.predict(altered)
        for method in METHODS:
            np.testing.assert_allclose(first[method][:n], second[method][:n])
            np.testing.assert_array_equal(alarms[method][:n], other_alarms[method][:n])
            assert not np.array_equal(first[method][n:], second[method][n:])


def test_score_short_prefix_independently(fitted):
    detector, _, _, _, test = fitted
    full, _ = detector.predict(test)
    prefix, _ = detector.predict(test[:500])
    for method in METHODS:
        np.testing.assert_allclose(full[method][:500 - WINDOW + 1], prefix[method], atol=1e-6)


def test_warm_up_and_no_point_adjustment():
    np.testing.assert_allclose(trailing_mean([1, 2, 3, 4, 5, 6]), [1, 1.5, 2, 2.5, 3, 4])
    labels = np.array([0, 1, 1, 1, 0])
    alarms = np.array([0, 0, 1, 1, 1], dtype=bool)
    result = metrics(labels, alarms.astype(float), alarms)
    assert [result[k] for k in ("tp", "fp", "fn", "tn", "delay")] == [2, 1, 1, 1, 1]
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["macro_f1"] == pytest.approx((2 / 3 + 0.5) / 2)


def test_reject_invalid_training_data(fitted):
    detector, train, val, cal, test = fitted
    invalid = train.copy()
    invalid[:, 2] = 3
    with pytest.raises(ValueError, match="variance"):
        fit_detector(invalid, val, cal, 1234)
    for bad in (test[:WINDOW-1], test[:, :4], test[:, 0], np.full((20, 5), np.nan)):
        with pytest.raises(ValueError):
            detector.predict(bad)
