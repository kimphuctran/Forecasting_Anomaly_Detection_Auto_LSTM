import csv

import numpy as np

from bench.simulation import export_reference, scenarios


def test_paired_stress_scenarios():
    samples = list(scenarios(1234))
    name, base, y = samples[0]
    assert name == "normal" and not y.any()
    onsets = []
    for _, signal, label in samples[1:]:
        assert len(signal) == 3000 and label.sum() == 500
        np.testing.assert_array_equal(signal[label == 0], base[label == 0])
        onsets.append(np.flatnonzero(label)[0])
    assert len(set(onsets)) == 1
    assert onsets[0] != np.flatnonzero(list(scenarios(1235))[1][2])[0]
    np.testing.assert_allclose(samples[1][1] - base, 2 * (samples[2][1] - base), atol=1e-12)


def test_export_preserves_original_indices(tmp_path):
    path = tmp_path / "series.csv"
    export_reference(path, [1234])
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10000
    assert [int(r["index"]) for r in rows if r["label"] == "1"] == list(range(8000, 8500))
    assert [rows[i]["split"] for i in (0, 5000, 6000, 7000)] == [
        "train", "validation", "calibration", "test"]
