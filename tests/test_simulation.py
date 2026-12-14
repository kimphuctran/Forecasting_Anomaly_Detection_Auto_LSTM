"""Integrity checks for the five-channel generator and its paired stress cases."""

import csv

import numpy as np

from bench.anomaly import CHANNELS, waveform
from bench.signals import normal_process
from bench.simulation import export_reference, scenarios


def test_training_channels_are_distinct_and_event_is_multivariate():
    x, y = waveform(1234)
    assert len(set(CHANNELS)) == len(CHANNELS) == 5
    assert x.shape == (10000, 5) and y.shape == (10000,)
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(np.flatnonzero(y), np.arange(8000, 8500))
    train = x[:5000]
    assert np.linalg.matrix_rank(train - train.mean(axis=0)) == 5
    normal, _ = normal_process(1234, len(x))
    np.testing.assert_array_equal(x[y == 0], normal[y == 0])
    affected = np.any(x != normal, axis=0)
    assert np.asarray(CHANNELS)[affected].tolist() == ["demand", "orders", "shipments"]


def test_paired_stress_scenarios():
    samples = list(scenarios(1234))
    assert len(samples) == 6
    pairs = {name: (x, y) for name, x, y in samples}
    assert set(pairs) == {"normal", "oscillation", "half_amplitude", "level_shift",
                          "single_channel", "dependence_drop"}
    base, y = pairs.pop("normal")
    assert base.shape == (3000, 5) and not y.any()
    onsets = []
    for name, (signal, label) in pairs.items():
        assert signal.shape == (3000, 5) and np.isfinite(signal).all()
        assert label.shape == (3000,) and label.sum() == 500
        event = np.flatnonzero(label)
        np.testing.assert_array_equal(event, np.arange(event[0], event[0] + 500))
        np.testing.assert_array_equal(signal[label == 0], base[label == 0])
        changed = np.any(signal != base, axis=0)
        assert changed.any()
        if name == "single_channel":
            assert changed.sum() == 1
        onsets.append(event[0])
    assert len(set(onsets)) == 1
    assert onsets[0] != np.flatnonzero(list(scenarios(1235))[1][2])[0]
    np.testing.assert_allclose(pairs["oscillation"][0] - base,
                               2 * (pairs["half_amplitude"][0] - base), atol=1e-12)


def test_dependence_drop_reverses_lagged_order_shipment_link():
    # Remove seasonal means learnt exclusively from the normal training prefix.
    train = waveform(1234)[0][:5000]
    template = train.reshape(50, 100, 5).mean(axis=0)
    pairs = {name: (x, y) for name, x, y in scenarios(1234)}
    base, _ = pairs["normal"]
    shifted, label = pairs["dependence_drop"]
    affected = np.any(shifted != base, axis=0)
    assert np.asarray(CHANNELS)[affected].tolist() == ["shipments"]
    event = np.flatnonzero(label)

    def lagged_correlation(signal):
        residuals = signal[event] - template[event % len(template)]
        return np.corrcoef(residuals[:-1, 1], residuals[1:, 2])[0, 1]

    assert lagged_correlation(base) > 0
    assert lagged_correlation(shifted) < 0


def test_export_preserves_original_indices(tmp_path):
    path = tmp_path / "series.csv"
    export_reference(path, [1234])
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10000
    assert list(rows[0]) == ["seed", "index", "split", *CHANNELS, "label"]
    assert [int(r["index"]) for r in rows if r["label"] == "1"] == list(range(8000, 8500))
    assert [rows[i]["split"] for i in (0, 5000, 6000, 7000)] == [
        "train", "validation", "calibration", "test"]
    x, y = waveform(1234)
    np.testing.assert_allclose([[float(r[c]) for c in CHANNELS] for r in rows], x, atol=1e-12)
    np.testing.assert_array_equal([int(r["label"]) for r in rows], y)
