"""Audit signed score decompositions independently of the plotting code."""

import numpy as np
import pytest
import torch
from sklearn.svm import OneClassSVM

from bench.anomaly import SMOOTH, WINDOW, ResidualSVM, fit_detector, waveform
from bench.periodic import SeasonalProfile


@pytest.fixture(scope="module")
def fitted():
    torch.set_num_threads(1)
    x, _ = waveform(1234)
    train, validation, calibration = np.split(x[:2000], [1200, 1600])
    detector = fit_detector(train, validation, calibration, seed=121, epochs=1)
    return detector, SeasonalProfile.fit(train), x[2007:2187]


def check_totals(explanation, reference, width):
    assert explanation.cells.shape == (len(reference), width, 5)
    assert np.isfinite(explanation.cells).all()
    np.testing.assert_allclose(explanation.by_time, explanation.cells.sum(axis=2), atol=1e-12)
    np.testing.assert_allclose(explanation.by_channel, explanation.cells.sum(axis=1), atol=1e-12)
    np.testing.assert_allclose(explanation.score, reference, atol=1e-10, rtol=1e-9)
    total = explanation.baseline + explanation.cells.sum(axis=(1, 2))
    np.testing.assert_allclose(total, reference, atol=1e-10, rtol=1e-9)


def test_lstm_explanations_match_external_scores_and_raw_timestamps(fitted):
    detector, _, block = fitted
    # Build windows and raw residuals without the detector's scoring helpers.
    z = (block - detector.mean) / detector.std
    x = torch.tensor(np.stack([z[i:i + WINDOW] for i in range(len(z) - WINDOW + 1)]),
                     dtype=torch.float32)
    with torch.no_grad():
        errors = (x - detector.model(x)).numpy().astype(float)
    svm = detector.svm
    whitened = (errors.reshape(len(errors), -1) - svm.centre) @ svm.transform
    raw_svm = -svm.svm.decision_function(whitened)
    raw_mse = (errors ** 2).mean(axis=(1, 2))
    baseline, raw_cells = svm.contributions(errors)
    np.testing.assert_allclose(baseline + raw_cells.sum(axis=(1, 2)), raw_svm, atol=1e-10)
    explanations = detector.explain(block)
    values, _ = detector.predict(block)
    assert set(explanations) == {"ocsvm", "mse"}
    assert explanations["ocsvm"].baseline == pytest.approx(baseline)
    assert explanations["mse"].baseline == 0
    assert (explanations["mse"].cells >= 0).all()
    assert (raw_cells < 0).any() and (raw_cells > 0).any()

    width = WINDOW + SMOOTH - 1
    assert width == 14
    for name, raw_score, cells in (("ocsvm", raw_svm, raw_cells),
                                   ("mse", raw_mse, errors ** 2 / (WINDOW * 5))):
        explanation = explanations[name]
        # At output i, window j covers absolute rows j, ..., j+WINDOW-1.
        # The oldest possible absolute row at that output is i-SMOOTH+1.
        expected = np.zeros((len(errors), width, 5))
        reference = np.zeros(len(errors))
        for i in range(len(errors)):
            oldest = i - SMOOTH + 1
            starts = range(max(0, oldest), i + 1)
            reference[i] = raw_score[starts.start:i + 1].mean()
            for j in starts:
                k = j - oldest
                expected[i, k:k + WINDOW] += cells[j] / len(starts)
        check_totals(explanation, reference, width)
        np.testing.assert_allclose(values[name], reference, atol=1e-10)
        np.testing.assert_allclose(explanation.cells, expected, atol=1e-10)
        for i in range(SMOOTH - 1):
            assert not explanation.cells[i, :SMOOTH - 1 - i].any()


def test_whitening_preserves_the_original_residual_coordinates(fitted):
    detector, _, _ = fitted
    svm = detector.svm
    errors = np.tile(svm.centre, (3, 1)).reshape(3, WINDOW, 5)
    errors[1, 2, 1] += 1e-12
    errors[2, 2, 1] += 0.7
    baseline, cells = svm.contributions(errors)
    assert cells.shape == errors.shape
    assert np.isfinite(cells).all()
    assert baseline == pytest.approx(-svm.svm.decision_function(np.zeros((1, 50)))[0])
    np.testing.assert_allclose(cells[0], 0, atol=1e-14)
    # A displacement of one unwhitened residual can affect many whitened coordinates.
    mask = np.ones((WINDOW, 5), dtype=bool)
    mask[2, 1] = False
    np.testing.assert_allclose(cells[:, mask], 0, atol=1e-14)
    assert abs(cells[2, 2, 1]) > 1e-9
    query = (errors.reshape(len(errors), -1) - svm.centre) @ svm.transform
    np.testing.assert_allclose(baseline + cells.sum(axis=(1, 2)),
                               -svm.svm.decision_function(query), atol=1e-10)


def test_equal_kernel_distances_keep_cancelling_signed_terms():
    # The origin and (1, 1) are equidistant from the sole support vector (1, 0).
    # At equal distance the limiting RBF slope is still nonzero.
    support = np.zeros((1, WINDOW * 5))
    support[0, 0] = 1
    gamma = 0.4
    model = OneClassSVM(kernel="rbf", gamma=gamma, nu=0.5).fit(support)
    svm = ResidualSVM(np.zeros(WINDOW * 5), np.eye(WINDOW * 5), model)
    query = np.zeros((3, WINDOW, 5))
    query[:, 0, 0] = 1
    query[:, 0, 1] = [1., 1. + 1e-12, 1. - 1e-12]
    baseline, cells = svm.contributions(query)
    slope = model.dual_coef_[0, 0] * gamma * np.exp(-gamma)
    np.testing.assert_allclose(cells[:, 0, 0], -slope, rtol=1e-8)
    np.testing.assert_allclose(cells[:, 0, 1], slope, rtol=1e-8)
    np.testing.assert_allclose(baseline + cells.sum(axis=(1, 2)),
                               -model.decision_function(query.reshape(3, -1)), atol=1e-12)


def test_seasonal_cells_match_the_joint_quadratic_form(fitted):
    _, profile, block = fitted
    explanation = profile.explain(block, 2007)
    phases = (2007 + np.arange(len(block))) % len(profile.phase_mean)
    z = (block - profile.phase_mean[phases]) / profile.scale
    energy = np.array([row @ profile.precision @ row for row in z])
    reference = np.convolve(energy, np.ones(WINDOW) / WINDOW, mode="valid")
    expected = np.stack([z[i:i + WINDOW] * (z[i:i + WINDOW] @ profile.precision)
                         for i in range(len(reference))]) / WINDOW
    assert explanation.baseline == 0
    check_totals(explanation, reference, WINDOW)
    np.testing.assert_allclose(profile.score(block, 2007), reference, atol=1e-10)
    np.testing.assert_allclose(explanation.cells, expected, atol=1e-10)
    assert (explanation.cells < 0).any()


def test_explanations_are_prefix_invariant(fitted):
    detector, profile, block = fitted
    cutoff = 83
    altered = block.copy()
    altered[cutoff:, 2] += 50

    def explain(x):
        return {**detector.explain(x), "seasonal": profile.explain(x, 2007)}

    full, prefix, changed = explain(block), explain(block[:cutoff]), explain(altered)
    for name, original in full.items():
        stop = cutoff - WINDOW + 1
        np.testing.assert_allclose(prefix[name].cells, original.cells[:stop], atol=1e-6)
        np.testing.assert_allclose(changed[name].cells[:stop], original.cells[:stop], atol=1e-10)
        assert not np.allclose(changed[name].cells[stop], original.cells[stop])


def test_endpoint_explains_both_hybrid_branches_and_never_uses_future(fitted):
    from bench.periodic import Hybrid
    from bench.relations import RelationDetector
    from bench.xai import inspect_endpoint

    detector, profile, block = fitted
    x, _ = waveform(1234)
    rule = RelationDetector.fit(x[:1200], x[1600:2000], 1600)
    model = Hybrid(detector, profile, 0.3, 10.)
    data = block.copy()
    data[60:] = np.nan
    record = inspect_endpoint(model, rule, data, 2066, offset=2007)
    for name in ("ocsvm", "mse", "seasonal", "relations"):
        item = record[name]
        assert item["score"] == pytest.approx(item["baseline"] + np.sum(item["cells"]))
        assert item["alarm"] == (item["margin"] > 0)
    assert sum(record["relations"]["terms"].values()) == pytest.approx(record["relations"]["score"])
    assert record["hybrid"]["margins"]["ocsvm"] == pytest.approx(record["ocsvm"]["score"] - .3)
    assert record["hybrid"]["margins"]["seasonal"] == pytest.approx(record["seasonal"]["score"] - 10)
    _, _, pred = model.predict(block[:60], 2007)
    assert record["hybrid"]["alarm"] == bool(pred["hybrid"][-1])
    for index in (2007, 2015, 2187):
        with pytest.raises(ValueError):
            inspect_endpoint(model, rule, block, index, offset=2007)
