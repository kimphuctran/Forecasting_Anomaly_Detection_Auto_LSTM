"""Fresh-seed comparison for stable periodic signals with a known sampling clock."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from .anomaly import Detector, SPLITS, WINDOW, fit_detector, metrics, waveform
from .simulation import scenarios

SEEDS = (2400, 2401, 2402, 2403, 2404)


@dataclass
class SeasonalProfile:
    phase_mean: np.ndarray

    @classmethod
    def fit(cls, train):
        """Estimate the dominant integer period and a template from normal training data."""
        train = np.asarray(train, dtype=float)
        if train.ndim != 1 or len(train) < 4 * WINDOW or not np.isfinite(train).all():
            raise ValueError("Expected a finite univariate training series")
        spectrum = np.abs(np.fft.rfft(train - train.mean()))
        # Require at least four complete repeats and at least two samples per repeat.
        peak = int(np.argmax(spectrum[4:])) + 4
        if spectrum[peak] <= 0:
            raise ValueError("No periodic variation found")
        period = round(len(train) / peak)
        phase = np.arange(len(train)) % period
        return cls(np.bincount(phase, weights=train) / np.bincount(phase))

    def score(self, block, offset):
        """Trailing residual energy at each endpoint, with phase fixed by the clock."""
        phase = (np.arange(len(block)) + offset) % len(self.phase_mean)
        squared = (np.asarray(block) - self.phase_mean[phase]) ** 2
        return np.lib.stride_tricks.sliding_window_view(squared, WINDOW).mean(axis=1)


@dataclass
class Hybrid:
    detector: Detector
    profile: SeasonalProfile
    svm_limit: float
    seasonal_limit: float

    @classmethod
    def fit(cls, train, validation, calibration, seed):
        detector = fit_detector(train, validation, calibration, seed)
        profile = SeasonalProfile.fit(train)
        svm_scores, _ = detector.predict(calibration)
        seasonal = profile.score(calibration, len(train) + len(validation))
        # Two simultaneous checks. Use a stricter cutoff on each component.
        return cls(detector, profile, float(max(svm_scores["ocsvm"])), float(max(seasonal)))

    def predict(self, block, offset):
        values, alarms = self.detector.predict(block)
        svm = values["ocsvm"]
        seasonal = self.profile.score(block, offset)
        seasonal_alarm = seasonal > self.seasonal_limit
        return svm, seasonal, {
            "ocsvm": alarms["ocsvm"],
            "seasonal": seasonal_alarm,
            "hybrid": (svm > self.svm_limit) | seasonal_alarm,
        }


def run_benchmark(output="results"):
    """Fit on new seeds and compare fixed rules on matched, independent test noise."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    runs = []
    with (output / "periodic_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["seed", "scenario", "index", "label", "svm_score", "seasonal_score",
                         "ocsvm", "seasonal", "hybrid"])
        for seed in SEEDS:
            signal, _ = waveform(seed)
            train, val, cal, _ = np.split(signal, SPLITS[1:-1])
            model = Hybrid.fit(train, val, cal, seed)
            row = {
                "seed": seed, "period": len(model.profile.phase_mean),
                "ocsvm_limit": model.detector.thresholds["ocsvm"],
                "svm_limit": model.svm_limit, "seasonal_limit": model.seasonal_limit,
                "best_epoch": model.detector.best_epoch, "scenarios": {},
            }
            for name, x, labels in scenarios(seed):
                svm, seasonal, predictions = model.predict(x, SPLITS[-2])
                y = labels[WINDOW - 1:]
                scores = {}
                for method, pred in predictions.items():
                    if y.any():
                        # Confusion metrics and detection delay refer to binary decisions.
                        stats = metrics(y, pred.astype(float), pred)
                        stats.pop("average_precision")
                        scores[method] = stats
                    else:
                        scores[method] = {"fp": int(pred.sum()), "false_positive_rate": float(pred.mean())}
                row["scenarios"][name] = scores
                for i, label in enumerate(y):
                    writer.writerow([seed, name, SPLITS[-2] + WINDOW - 1 + i, label, svm[i], seasonal[i],
                                     *(int(pred[i]) for pred in predictions.values())])
            runs.append(row)
            print(f"Completed new seed {seed}", flush=True)

    means = {}
    for name, scores in runs[0]["scenarios"].items():
        keys = ("false_positive_rate",) if name == "normal" else ("precision", "recall", "f1", "macro_f1")
        means[name] = {
            method: {key: float(np.mean([r["scenarios"][name][method][key] for r in runs]))
                     for key in keys} for method in scores
        }
    report = {"means": means, "runs": runs}
    (output / "periodic.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args.output)["means"], indent=2))
