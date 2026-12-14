"""Independent checks for lag discovery, rolling scores and attribution alignment."""

import numpy as np
import pytest

from bench.anomaly import WINDOW
from bench.relations import PAIRS, RelationDetector


@pytest.fixture(scope="module")
def sequence():
    rng = np.random.default_rng(16)
    n = 3000
    x = np.broadcast_to(np.sin(2 * np.pi * np.arange(n)[:, None] / 40), (n, 5)).copy()
    a, b = rng.normal(0, .15, (2, n + 4))
    x[:, 0] += a[2:-2]
    x[:, 1] -= a[:-4]
    x[:, 2] += b[1:-3]
    x[:, 3] += b[4:]
    x[:, 4] += a[2:-2]
    x += rng.normal(0, .01, x.shape)
    return x


@pytest.fixture(scope="module")
def fitted(sequence):
    return RelationDetector.fit(sequence[:2000], sequence[2250:2627], 2250)


def test_lag_orientation_sign_and_training_only_calibration(sequence, fitted):
    assert len(fitted.names) == 15
    for pair, lag, sign in (((0, 1), 2, -1), ((2, 3), -3, 1), ((0, 4), 0, 1)):
        k = PAIRS.index(pair)
        assert fitted.lags[k] == lag
        assert fitted.coefficients[k] == sign
        assert f"lag {lag:+d}, sign {sign:+d}" in fitted.names[5 + k]
    scores = fitted.predict(sequence[2250:2627], 2250).score
    assert fitted.threshold == pytest.approx(np.quantile(scores, .995, method="higher"))
    altered = RelationDetector.fit(sequence[:2000], sequence[2250:2627] + 1, 2250)
    np.testing.assert_array_equal(fitted.lags, altered.lags)
    np.testing.assert_array_equal(fitted.scales, altered.scales)
    assert altered.threshold > fitted.threshold


def test_exact_additivity_and_causal_prefix(sequence, fitted):
    x = sequence[2627:].copy()
    first = fitted.predict(x[:91], 2627)
    x[91:] += 100
    result = fitted.predict(x, 2627)
    n = len(x) - WINDOW + 1
    assert result.cells.shape == (n, 43, 5)
    assert result.terms.shape == (n, 15)
    assert (result.cells >= 0).all() and (result.terms >= 0).all()
    np.testing.assert_allclose(result.cells.sum(axis=(1, 2)), result.score, rtol=1e-13)
    np.testing.assert_allclose(result.terms.sum(axis=1), result.score, rtol=1e-13)
    for field in ("score", "cells", "terms"):
        reference = getattr(first, field)
        np.testing.assert_array_equal(getattr(result, field)[:len(reference)], reference)
    assert not result.cells[0, :-WINDOW].any()


def test_independent_timestamp_allocation(sequence, fitted):
    block = sequence[2627:2737]
    result = fitted.predict(block, 2627)
    phase = (np.arange(len(block)) + 2627) % len(fitted.profile.phase_mean)
    z = (block - fitted.profile.phase_mean[phase]) / fitted.profile.scale
    for t in (9, 40, 42, 87):
        cells = np.zeros((43, 5))
        lo = max(t - 39, 0)
        for s in range(lo, t + 1):
            cells[42 + s - t] += z[s] ** 2 / (10 * (t - lo + 1))
        for r, (i, j) in enumerate(PAIRS):
            lag = fitted.lags[r]
            lo_pair = max(lo, abs(lag))
            for s in range(lo_pair, t + 1):
                ti, tj = s - max(lag, 0), s + min(lag, 0)
                previous, now = (z[ti, i], z[tj, j]) if lag >= 0 else (z[tj, j], z[ti, i])
                value = now - fitted.coefficients[r] * previous - fitted.centres[r]
                half = (value / fitted.scales[r]) ** 2 / (40 * (t - lo_pair + 1))
                cells[42 + ti - t, i] += half
                cells[42 + tj - t, j] += half
        np.testing.assert_allclose(result.cells[t - WINDOW + 1], cells, atol=1e-14)


def test_invalid_blocks_and_constant_channel(sequence, fitted):
    with pytest.raises(ValueError):
        RelationDetector.fit(sequence[:2000], sequence[1990:2250], 1990)
    with pytest.raises(ValueError):
        fitted.predict(sequence[:9], 0)
    with pytest.raises(ValueError):
        fitted.predict(sequence[:200, :4], 0)
    with pytest.raises(ValueError):
        fitted.predict(np.full((10, 5), np.inf), 0)
    x = sequence.copy()
    x[:, 4] = 3
    model = RelationDetector.fit(x[:2000], x[2000:2500], 2000)
    assert np.isfinite(model.threshold)
    assert model.lags[PAIRS.index((1, 4))] == 0
