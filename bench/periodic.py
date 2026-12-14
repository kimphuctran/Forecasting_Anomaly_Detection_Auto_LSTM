"""Joint seasonal anomaly scores for multiple channels on a common sampling clock."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
import torch

from .anomaly import CHANNELS, Detector, Explanation, SPLITS, WINDOW, fit_detector, metrics, waveform
from .simulation import scenarios

SEEDS = (2400, 2401, 2402, 2403, 2404)


@dataclass
class SeasonalProfile:
    phase_mean: np.ndarray
    scale: np.ndarray
    precision: np.ndarray

    @classmethod
    def fit(cls, train):
        """Learn a common period, per-channel means and joint residual precision."""
        train = np.asarray(train, dtype=float)
        if (train.ndim != 2 or train.shape[1] < 2 or len(train) < 4 * WINDOW
                or not np.isfinite(train).all()):
            raise ValueError("Expected a finite time-by-channel training matrix")
        varying = np.ptp(train, axis=0) > 0
        if not varying.any():
            raise ValueError("No periodic variation found")
        active = train[:, varying]
        z = (active - active.mean(axis=0)) / active.std(axis=0)
        # Standardising each channel prevents large physical units dominating the peak.
        # Only consider frequencies with at least four complete repeats in training.
        power = np.square(np.abs(np.fft.rfft(z, axis=0))).sum(axis=1)
        peak = int(np.argmax(power[4:])) + 4
        if not np.isfinite(power[peak]) or power[peak] <= 0:
            raise ValueError("No periodic variation found")
        period = round(len(train) / peak)
        phase = np.arange(len(train)) % period
        template = np.zeros((period, train.shape[1]))
        np.add.at(template, phase, train)
        template /= np.bincount(phase)[:, None]

        residual = train - template[phase]
        # Avoid dividing by round-off on constant or exactly repeating channels.
        reference = np.where(varying, train.std(axis=0), 1.0)
        scale = residual.std(axis=0)
        scale = np.where(scale > 1e-8 * reference, scale, reference)
        cov = LedoitWolf(assume_centered=True, store_precision=False).fit(residual / scale)
        precision = np.linalg.inv(cov.covariance_ + 1e-6 * np.eye(train.shape[1]))
        return cls(template, scale, precision)

    def explain(self, block, offset):
        """Allocate each quadratic cross term symmetrically to its two channels."""
        block = np.asarray(block, dtype=float)
        if (block.ndim != 2 or block.shape[1] != self.phase_mean.shape[1]
                or len(block) < WINDOW or not np.isfinite(block).all()):
            raise ValueError("Expected finite windows with the fitted channel count")
        if not isinstance(offset, (int, np.integer)) or offset < 0:
            raise ValueError("Offset must be a nonnegative integer sample index")
        phase = (np.arange(len(block)) + offset) % len(self.phase_mean)
        z = (block - self.phase_mean[phase]) / self.scale
        terms = z * (z @ self.precision) / WINDOW
        view = np.lib.stride_tricks.sliding_window_view(terms, WINDOW, axis=0)
        return Explanation(0., view.transpose(0, 2, 1))

    def score(self, block, offset):
        """Average squared Mahalanobis distance over the trailing window."""
        return self.explain(block, offset).score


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
    report = {"channels": list(CHANNELS), "window": WINDOW,
              "seasonal_score": "trailing mean squared Mahalanobis distance",
              "means": means, "runs": runs}
    (output / "periodic.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args.output)["means"], indent=2))
