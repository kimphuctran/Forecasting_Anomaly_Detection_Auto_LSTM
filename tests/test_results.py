"""Recompute published scores from the prediction ledgers, without training or downloads."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_rows(name):
    with (RESULTS / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_anomaly_predictions_and_thresholds():
    rows = read_rows("anomaly_predictions.csv")
    report = json.loads((RESULTS / "anomaly.json").read_text())
    assert len(rows) == 2991 * len(report["runs"])
    for run in report["runs"]:
        series = [r for r in rows if int(r["seed"]) == run["seed"]]
        assert [int(r["index"]) for r in series] == list(range(7009, 10000))
        y = np.array([int(r["label"]) for r in series], dtype=bool)
        np.testing.assert_array_equal(np.flatnonzero(y) + 7009, np.arange(8000, 8500))
        for method, threshold in run["thresholds"].items():
            score = np.array([float(r[method + "_score"]) for r in series])
            pred = np.array([int(r[method + "_alarm"]) for r in series], dtype=bool)
            np.testing.assert_array_equal(pred, score > threshold)
            tp, tn = np.sum(pred & y), np.sum(~pred & ~y)
            fp, fn = np.sum(pred & ~y), np.sum(~pred & y)
            stats = run[method]
            assert [tp, tn, fp, fn] == [stats[k] for k in ("tp", "tn", "fp", "fn")]
            f1 = 2 * tp / (2 * tp + fp + fn)
            normal_f1 = 2 * tn / (2 * tn + fp + fn)
            assert stats["f1"] == pytest.approx(f1)
            assert stats["macro_f1"] == pytest.approx((f1 + normal_f1) / 2)
            assert stats["accuracy"] == pytest.approx((tp + tn) / len(y))
    for method, summary in report["summary"].items():
        for key in ("f1", "macro_f1", "precision", "recall", "accuracy"):
            values = [run[method][key] for run in report["runs"]]
            assert np.mean(values) == pytest.approx(summary[key]["mean"])
            assert np.std(values, ddof=1) == pytest.approx(summary[key]["sd"])


def test_stress_scenarios_use_identical_calibration():
    anomaly = json.loads((RESULTS / "anomaly.json").read_text())
    thresholds = {run["seed"]: run["thresholds"]["ocsvm"] for run in anomaly["runs"]}
    report = json.loads((RESULTS / "simulation.json").read_text())
    for name, summary in report["means"].items():
        rows = [r for r in report["runs"] if r["scenario"] == name]
        assert len(rows) == len(thresholds)
        assert {r["seed"] for r in rows} == set(thresholds)
        for row in rows:
            assert row["threshold"] == pytest.approx(thresholds[row["seed"]])
        for key, value in summary.items():
            assert np.mean([r[key] for r in rows]) == pytest.approx(value)
