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


def test_endpoint_coverage_and_rul_metrics():
    rows = read_rows("rul_predictions.csv")
    report = json.loads((RESULTS / "rul.json").read_text())
    assert [int(r["engine"]) for r in rows] == list(range(1, 101))
    assert sum(int(r["cycles"]) for r in rows) == 13096
    assert report["test_cap"] is None
    fold_means = {name: np.mean([min(f["validation_rmse_capped"]) for f in folds])
                  for name, folds in report["folds"].items()}
    assert report["selected"] == min(fold_means, key=fold_means.get)
    assert report["mean_validation_rmse_capped"] == pytest.approx(fold_means)
    for name, scores in report["scores"].items():
        ids = [i for fold in report["folds"][name] for i in fold["validation_engines"]]
        assert sorted(ids) == list(range(1, 101))
        for group, metrics in scores.items():
            error = np.array([float(r[name]) - float(r["truth"]) for r in rows
                              if group == "all" or (int(r["cycles"]) >= 120) == (group == "ge120")])
            assert len(error) == metrics["engines"]
            assert np.sqrt(np.mean(error**2)) == pytest.approx(metrics["rmse"])
            assert np.mean(np.abs(error)) == pytest.approx(metrics["mae"])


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


def test_periodic_fresh_seeds_and_predictions():
    import gzip
    report = json.loads((RESULTS / "periodic.json").read_text())
    reference = json.loads((RESULTS / "anomaly.json").read_text())
    assert {r["seed"] for r in reference["runs"]}.isdisjoint(r["seed"] for r in report["runs"])
    with gzip.open(RESULTS / "periodic_predictions.csv.gz", "rt", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2991 * 4 * len(report["runs"])
    for run in report["runs"]:
        for name, summary in run["scenarios"].items():
            subset = [r for r in rows if int(r["seed"]) == run["seed"] and r["scenario"] == name]
            assert [int(r["index"]) for r in subset] == list(range(7009, 10000))
            y = np.array([int(r["label"]) for r in subset], dtype=bool)
            svm = np.array([float(r["svm_score"]) for r in subset])
            seasonal = np.array([float(r["seasonal_score"]) for r in subset])
            assert y.sum() == (0 if name == "normal" else 500)
            decisions = {"ocsvm": svm > run["ocsvm_limit"],
                         "seasonal": seasonal > run["seasonal_limit"],
                         "hybrid": (svm > run["svm_limit"]) | (seasonal > run["seasonal_limit"])}
            for method, pred in decisions.items():
                np.testing.assert_array_equal(pred, [int(r[method]) for r in subset])
                if name == "normal":
                    assert pred.mean() == pytest.approx(summary[method]["false_positive_rate"])
                else:
                    f1 = 2 * np.sum(y & pred) / (y.sum() + pred.sum())
                    assert f1 == pytest.approx(summary[method]["f1"])
    for name, methods in report["means"].items():
        for method, metrics in methods.items():
            for key, value in metrics.items():
                vals = [r["scenarios"][name][method][key] for r in report["runs"]]
                assert np.mean(vals) == pytest.approx(value)


def test_reference_signal_archive():
    import gzip
    from bench.anomaly import waveform
    with gzip.open(RESULTS / "simulated_signals.csv.gz", "rt", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 50000
    for seed in range(1234, 1239):
        x, y = waveform(seed)
        series = [r for r in rows if int(r["seed"]) == seed]
        np.testing.assert_allclose([float(r["signal"]) for r in series], x, atol=1e-12)
        np.testing.assert_array_equal([int(r["label"]) for r in series], y)
