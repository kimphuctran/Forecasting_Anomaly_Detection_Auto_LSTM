"""Recompute published scores from the prediction ledgers, without training or downloads."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from bench.anomaly import CHANNELS, SEEDS, WINDOW, waveform
from bench.periodic import SEEDS as PERIODIC_SEEDS
from bench.simulation import scenarios

CASES = {"normal", "oscillation", "half_amplitude", "level_shift",
         "single_channel", "dependence_drop"}
ENDPOINTS = np.arange(7000 + WINDOW - 1, 10000)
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


def check_metrics(stats, labels, pred):
    """Reconstruct anomaly-positive statistics from individual decisions."""
    y = np.asarray(labels, dtype=bool)
    tp, tn = np.sum(pred & y), np.sum(~pred & ~y)
    fp, fn = np.sum(pred & ~y), np.sum(~pred & y)
    if not y.any():
        assert stats["fp"] == fp
        assert stats["false_positive_rate"] == pytest.approx(fp / len(y))
        return
    assert [tp, tn, fp, fn] == [stats[k] for k in ("tp", "tn", "fp", "fn")]
    check_ratios(stats)
    hits = np.flatnonzero(pred & y)
    delay = int(hits[0] - np.flatnonzero(y)[0]) if hits.size else None
    assert stats["delay"] == delay


def check_ratios(stats):
    tp, tn, fp, fn = (stats[k] for k in ("tp", "tn", "fp", "fn"))
    f1 = 2 * tp / (2 * tp + fp + fn)
    normal_f1 = 2 * tn / (2 * tn + fp + fn)
    assert stats["precision"] == pytest.approx(tp / max(1, tp + fp))
    assert stats["recall"] == pytest.approx(tp / (tp + fn))
    assert stats["f1"] == pytest.approx(f1)
    assert stats["macro_f1"] == pytest.approx((f1 + normal_f1) / 2)
    assert stats["accuracy"] == pytest.approx((tp + tn) / (tp + tn + fp + fn))


def test_anomaly_predictions_and_thresholds():
    rows = read_rows("anomaly_predictions.csv")
    report = json.loads((RESULTS / "anomaly.json").read_text())
    assert report["raw_split_boundaries"] == [0, 5000, 6000, 7000, 10000]
    assert report["channels"] == list(CHANNELS)
    assert report["window"] == WINDOW == 10
    assert report["residual_dimensions"] == WINDOW * len(CHANNELS)
    assert [r["seed"] for r in report["runs"]] == list(SEEDS)
    assert len(rows) == len(ENDPOINTS) * len(report["runs"])
    assert "signal" not in rows[0]
    for run in report["runs"]:
        series = [r for r in rows if int(r["seed"]) == run["seed"]]
        np.testing.assert_array_equal([int(r["index"]) for r in series], ENDPOINTS)
        y = (ENDPOINTS >= 8000) & (ENDPOINTS < 8500)
        np.testing.assert_array_equal([int(r["label"]) for r in series], y)
        x, _ = waveform(run["seed"])
        assert len(run["train_mean"]) == len(run["train_std"]) == 5
        np.testing.assert_allclose(run["train_mean"], x[:5000].mean(axis=0))
        np.testing.assert_allclose(run["train_std"], x[:5000].std(axis=0))
        assert np.isfinite(run["validation_mse"]).all()
        assert run["best_epoch"] == np.argmin(run["validation_mse"]) + 1
        assert set(run["thresholds"]) == {"ocsvm", "mse"}
        for method, threshold in run["thresholds"].items():
            score = np.array([float(r[method + "_score"]) for r in series])
            assert np.isfinite(score).all() and np.isfinite(threshold)
            pred = score > threshold
            np.testing.assert_array_equal(pred, [int(r[method + "_alarm"]) for r in series])
            check_metrics(run[method], y, pred)
    for method, summary in report["summary"].items():
        for key in ("f1", "macro_f1", "precision", "recall", "accuracy"):
            values = [run[method][key] for run in report["runs"]]
            assert np.mean(values) == pytest.approx(summary[key]["mean"])
            assert np.std(values, ddof=1) == pytest.approx(summary[key]["sd"])


def test_stress_scenarios_use_identical_calibration():
    anomaly = json.loads((RESULTS / "anomaly.json").read_text())
    thresholds = {run["seed"]: run["thresholds"]["ocsvm"] for run in anomaly["runs"]}
    report = json.loads((RESULTS / "simulation.json").read_text())
    truth = {(seed, name): y for seed in SEEDS for name, _, y in scenarios(seed)}
    assert report["channels"] == list(CHANNELS) and report["window"] == WINDOW
    assert set(report["means"]) == CASES
    assert len(report["runs"]) == len(SEEDS) * len(CASES)
    for name, summary in report["means"].items():
        rows = [r for r in report["runs"] if r["scenario"] == name]
        assert len(rows) == len(thresholds)
        assert {r["seed"] for r in rows} == set(thresholds)
        for row in rows:
            assert row["threshold"] == pytest.approx(thresholds[row["seed"]])
            assert row["endpoints"] == len(ENDPOINTS)
            y = truth[row["seed"], name]
            if name == "normal":
                assert not y.any()
                assert row["false_positive_rate"] == pytest.approx(row["fp"] / len(ENDPOINTS))
            else:
                assert row["onset"] == np.flatnonzero(y)[0]
                assert row["tp"] + row["fn"] == y[WINDOW - 1:].sum() == 500
                assert row["tn"] + row["fp"] == len(ENDPOINTS) - 500
                check_ratios(row)
        for key, value in summary.items():
            assert np.mean([r[key] for r in rows]) == pytest.approx(value)


def test_periodic_fresh_seeds_and_predictions():
    report = json.loads((RESULTS / "periodic.json").read_text())
    assert [r["seed"] for r in report["runs"]] == list(PERIODIC_SEEDS)
    assert set(SEEDS).isdisjoint(PERIODIC_SEEDS)
    assert report["channels"] == list(CHANNELS) and report["window"] == WINDOW
    assert set(report["means"]) == CASES
    groups = {}
    with gzip.open(RESULTS / "periodic_predictions.csv.gz", "rt", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            groups.setdefault((int(row["seed"]), row["scenario"]), []).append(row)
    assert set(groups) == {(seed, name) for seed in PERIODIC_SEEDS for name in CASES}
    for run in report["runs"]:
        assert set(run["scenarios"]) == CASES
        for name, _, truth in scenarios(run["seed"]):
            subset = groups[run["seed"], name]
            np.testing.assert_array_equal([int(r["index"]) for r in subset], ENDPOINTS)
            y = truth[WINDOW - 1:]
            np.testing.assert_array_equal([int(r["label"]) for r in subset], y)
            svm = np.array([float(r["svm_score"]) for r in subset])
            seasonal = np.array([float(r["seasonal_score"]) for r in subset])
            assert np.isfinite(svm).all() and np.isfinite(seasonal).all()
            assert y.sum() == (0 if name == "normal" else 500)
            decisions = {"ocsvm": svm > run["ocsvm_limit"],
                         "seasonal": seasonal > run["seasonal_limit"],
                         "hybrid": (svm > run["svm_limit"]) | (seasonal > run["seasonal_limit"])}
            for method, pred in decisions.items():
                np.testing.assert_array_equal(pred, [int(r[method]) for r in subset])
                check_metrics(run["scenarios"][name][method], y, pred)
    for name, methods in report["means"].items():
        for method, metrics in methods.items():
            for key, value in metrics.items():
                vals = [r["scenarios"][name][method][key] for r in report["runs"]]
                assert np.mean(vals) == pytest.approx(value)


def test_reference_signal_archive():
    with gzip.open(RESULTS / "simulated_signals.csv.gz", "rt", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == ["seed", "index", "split", *CHANNELS, "label"]
        rows = list(reader)
    assert len(rows) == 50000
    expected_split = ["train"] * 5000 + ["validation"] * 1000 + ["calibration"] * 1000 + ["test"] * 3000
    for seed in SEEDS:
        x, y = waveform(seed)
        series = [r for r in rows if int(r["seed"]) == seed]
        assert [int(r["index"]) for r in series] == list(range(10000))
        assert [r["split"] for r in series] == expected_split
        np.testing.assert_allclose([[float(r[c]) for c in CHANNELS] for r in series], x, atol=1e-12)
        np.testing.assert_array_equal([int(r["label"]) for r in series], y)
