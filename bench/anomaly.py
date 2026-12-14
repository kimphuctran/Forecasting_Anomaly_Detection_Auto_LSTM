"""Causal anomaly detection on five simulated supply-chain indices."""

import argparse
import csv
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.svm import OneClassSVM
import torch
from torch import nn

from .signals import CHANNELS, SPLITS, waveform

SEEDS = (1234, 1235, 1236, 1237, 1238)
WINDOW = 10
SMOOTH = 5
QUANTILE = 0.995
METHODS = ("ocsvm", "mse")


def check_block(block, channels=None):
    """Validate raw observations before broadcasting channel statistics."""
    x = np.asarray(block, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or len(x) < WINDOW or not np.isfinite(x).all():
        raise ValueError(f"Expected at least {WINDOW} finite rows with two or more channels")
    if channels is not None and x.shape[1] != channels:
        raise ValueError("Channel counts do not match")
    return x


def windows(block, mean, std):
    """Return (samples, time, channels) using one block and frozen training statistics."""
    mean, std = np.asarray(mean), np.asarray(std)
    if mean.ndim != 1 or std.shape != mean.shape or not np.isfinite(mean).all():
        raise ValueError("Expected one mean and scale per channel")
    if not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Every training channel must have finite, non-zero variance")
    x = (check_block(block, len(mean)) - mean) / std
    view = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0)
    return torch.from_numpy(np.ascontiguousarray(view.transpose(0, 2, 1), dtype=np.float32))


class Autoencoder(nn.Module):
    """Joint recurrent encoder and decoder with a shared four-dimensional code."""

    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.LSTM(channels, 24, batch_first=True)
        self.code = nn.Sequential(nn.Linear(24, 4), nn.Tanh())
        self.decoder = nn.LSTM(4, 24, batch_first=True)
        self.readout = nn.Linear(24, channels)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        latent = self.code(hidden[-1]).unsqueeze(1)
        decoded, _ = self.decoder(latent.expand(-1, x.size(1), -1))
        return self.readout(decoded)


def train_autoencoder(train, validation, seed, epochs):
    """Choose one checkpoint using normal validation reconstruction loss only."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Autoencoder(train.shape[-1])
        optimiser = torch.optim.Adam(model.parameters(), lr=0.005)
        losses = []
        best_loss = np.inf
        for epoch in range(1, epochs + 1):
            model.train()
            for batch in torch.randperm(len(train)).split(128):
                x = train[batch]
                optimiser.zero_grad()
                loss = (model(x) - x).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
            model.eval()
            with torch.no_grad():
                val = (model(validation) - validation).square().mean().item()
            if not np.isfinite(val):
                raise ValueError("Non-finite validation loss")
            losses.append(val)
            if val < best_loss:
                best_loss, best_epoch, state = val, epoch, deepcopy(model.state_dict())
            if epoch - best_epoch >= 5:
                break
        model.load_state_dict(state)
        return model, best_epoch, losses


@torch.no_grad()
def residuals(model, x):
    return (x - model(x)).numpy().astype(float)


def trailing_mean(values):
    """Only use available scores at or before each endpoint, including during warm-up."""
    total = np.cumsum(values, dtype=float)
    total[SMOOTH:] -= total[:-SMOOTH].copy()
    return total / np.minimum(np.arange(1, len(total) + 1), SMOOTH)


@dataclass
class ResidualSVM:
    """Whiten the joint lag-by-channel residual vector using fitting data alone."""

    centre: np.ndarray
    transform: np.ndarray
    svm: OneClassSVM

    @classmethod
    def fit(cls, errors):
        vectors = errors.reshape(len(errors), -1)
        covariance = LedoitWolf(store_precision=False).fit(vectors)
        lower = np.linalg.cholesky(covariance.covariance_)
        transform = np.linalg.solve(lower, np.eye(len(lower))).T
        x = (vectors - covariance.location_) @ transform
        # Store the numeric value of the RBF scale parameter for the score decomposition.
        variance = x.var()
        gamma = 1. / (x.shape[1] * variance) if variance else 1.
        svm = OneClassSVM(nu=.0055, kernel="rbf", gamma=gamma).fit(x)
        return cls(covariance.location_, transform, svm)

    def decision_function(self, errors):
        vectors = errors.reshape(len(errors), -1)
        return self.svm.decision_function((vectors - self.centre) @ self.transform)

    def contributions(self, errors):
        """Split the negative RBF decision function in the original residual coordinates.

        With centred errors x, whitening transform W and support s, distribute
        ||xW-s||² - ||s||² as x * ((xW-2s) @ W.T). Each kernel converts its
        distance change to a score change via the corresponding exact secant.
        """
        x = errors.reshape(len(errors), -1) - self.centre
        u = x @ self.transform
        support = self.svm.support_vectors_
        alpha = self.svm.dual_coef_.ravel()
        gamma = self.svm.gamma
        d0 = np.sum(support ** 2, axis=1)
        baseline = float(self.svm.offset_[0] - np.exp(-gamma * d0) @ alpha)
        delta = np.sum(u ** 2, axis=1, keepdims=True) - 2 * (u @ support.T)
        # Evaluate from the nearer endpoint. expm1 handles almost equal distances.
        distance = np.maximum(0., d0 + np.minimum(delta, 0.))
        gap = np.abs(delta)
        slope = np.divide(-np.expm1(-gamma * gap), gap,
                          out=np.full_like(gap, gamma), where=gap != 0)
        weights = alpha * np.exp(-gamma * distance) * slope
        # Sum over supports before returning to sensor coordinates.
        direction = u * weights.sum(axis=1, keepdims=True) - 2 * (weights @ support)
        return baseline, (x * (direction @ self.transform.T)).reshape(errors.shape)


@dataclass
class Explanation:
    """One additive score per endpoint, with time ordered from oldest to newest."""

    baseline: float
    cells: np.ndarray

    @property
    def score(self):
        return self.baseline + self.cells.sum(axis=(1, 2))

    @property
    def by_channel(self):
        return self.cells.sum(axis=1)

    @property
    def by_time(self):
        return self.cells.sum(axis=2)


def smooth_cells(cells):
    """Align overlapping residuals by their timestamps before averaging scores."""
    n, width, channels = cells.shape
    aligned = np.zeros((n, width + SMOOTH - 1, channels))
    for lag in range(min(n, SMOOTH)):
        left = SMOOTH - 1 - lag
        aligned[lag:, left:left + width] += cells[:n - lag]
    return aligned / np.minimum(np.arange(1, n + 1), SMOOTH)[:, None, None]


def explain_errors(errors, svm):
    baseline, parts = svm.contributions(errors)
    mse = errors ** 2 / (errors.shape[1] * errors.shape[2])
    return {"ocsvm": Explanation(baseline, smooth_cells(parts)),
            "mse": Explanation(0., smooth_cells(mse))}


def scores(errors, svm):
    return {key: explanation.score for key, explanation in explain_errors(errors, svm).items()}


@dataclass
class Detector:
    mean: np.ndarray
    std: np.ndarray
    model: Autoencoder
    svm: ResidualSVM
    thresholds: dict
    best_epoch: int
    validation_losses: list

    def explain(self, block):
        """Signed contributions from reconstructed residuals, not raw-input effects."""
        x = windows(block, self.mean, self.std)
        return explain_errors(residuals(self.model, x), self.svm)

    def predict(self, block):
        """Return causal scores and alarms for endpoints WINDOW - 1 through len(block) - 1."""
        values = {key: result.score for key, result in self.explain(block).items()}
        alarms = {key: values[key] > self.thresholds[key] for key in METHODS}
        return values, alarms


def fit_detector(train, validation, calibration, seed, *, epochs=30):
    """Use three disjoint normal blocks. Test signals and labels are never inputs."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    train = check_block(train)
    mean, std = train.mean(axis=0), train.std(axis=0)
    x = windows(train, mean, std)
    val = windows(validation, mean, std)
    model, best_epoch, losses = train_autoencoder(x, val, seed, epochs)
    svm = ResidualSVM.fit(residuals(model, x))
    cal = windows(calibration, mean, std)
    cal_scores = scores(residuals(model, cal), svm)
    thresholds = {
        key: float(np.quantile(value, QUANTILE, method="higher"))
        for key, value in cal_scores.items()
    }
    return Detector(mean, std, model, svm, thresholds, best_epoch, losses)


def metrics(y, values, alarms):
    """Pointwise metrics. Anomaly is positive. Delay refers to the single injected event."""
    tn, fp, fn, tp = map(int, confusion_matrix(y, alarms, labels=[0, 1]).ravel())
    event = np.flatnonzero(y)
    hits = event[alarms[event]]
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": float(f1_score(y, alarms, zero_division=0)),
        "macro_f1": float(f1_score(y, alarms, average="macro", zero_division=0)),
        "accuracy": (tp + tn) / len(y),
        "average_precision": float(average_precision_score(y, values)),
        "delay": int(hits[0] - event[0]) if hits.size else None,
    }


def evaluate(seed, writer):
    x, y = waveform(seed)
    train, val, cal, test = np.split(x, SPLITS[1:-1])
    detector = fit_detector(train, val, cal, seed)
    values, alarms = detector.predict(test)
    endpoints = np.arange(SPLITS[-2] + WINDOW - 1, SPLITS[-1])
    labels = y[endpoints]
    for i, index in enumerate(endpoints):
        writer.writerow([seed, index, labels[i], values["ocsvm"][i],
                         int(alarms["ocsvm"][i]), values["mse"][i],
                         int(alarms["mse"][i])])
    return {
        "seed": seed,
        "train_mean": detector.mean.tolist(), "train_std": detector.std.tolist(),
        "best_epoch": detector.best_epoch, "validation_mse": detector.validation_losses,
        "thresholds": detector.thresholds,
        **{key: metrics(labels, values[key], alarms[key]) for key in METHODS},
    }


def summarise(runs, method):
    summary = {}
    for key in runs[0][method]:
        values = [run[method][key] for run in runs]
        if None in values:
            summary[key] = {"mean": None, "sd": None}
        else:
            summary[key] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            }
    return summary


def run_benchmark(output="results", seeds=SEEDS):
    """Run all specified seeds and export every endpoint for independent verification."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with (output / "anomaly_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["seed", "index", "label", "ocsvm_score", "ocsvm_alarm",
                         "mse_score", "mse_alarm"])
        runs = []
        for seed in seeds:
            print(f"Fitting and evaluating anomaly detector for seed {seed}", flush=True)
            runs.append(evaluate(seed, writer))
    report = {
        "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__},
        "channels": list(CHANNELS), "raw_split_boundaries": list(SPLITS), "window": WINDOW,
        "residual_dimensions": WINDOW * len(CHANNELS),
        "trailing_mean_width": SMOOTH, "calibration_quantile": QUANTILE,
        "runs": runs, "summary": {key: summarise(runs, key) for key in METHODS},
    }
    (output / "anomaly.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    result = run_benchmark(args.output, args.seeds)
    print(json.dumps(result["summary"], indent=2))
