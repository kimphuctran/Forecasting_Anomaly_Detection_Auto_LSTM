"""Causal anomaly detection on the original synthetic waveform."""

import argparse
import csv
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.svm import OneClassSVM
import torch
from torch import nn

SEEDS = (1234, 1235, 1236, 1237, 1238)
SPLITS = (0, 5000, 6000, 7000, 10000)
WINDOW = 10
SMOOTH = 5
QUANTILE = 0.995
METHODS = ("ocsvm", "mse")


def waveform(seed):
    """Match the notebook's legacy noise generator without modifying global state."""
    t = np.arange(0.0, 100.0, 0.01)
    x = np.sin(4 * np.pi * t) + np.random.RandomState(seed).normal(0, 0.2, t.size)
    y = np.zeros(t.size, dtype=np.int64)
    x[8000:8500] -= 2 * np.sin(10 * np.pi * np.arange(0.0, 5.0, 0.01))
    y[8000:8500] = 1
    return x - 2 * np.sin(2 * np.pi * t), y


def windows(block, mean, std):
    """Form windows within a single raw block. Row i ends at i + WINDOW - 1."""
    values = (np.asarray(block, dtype=float) - mean) / std
    if values.ndim != 1 or len(values) < WINDOW or not np.isfinite(values).all():
        raise ValueError(f"Expected at least {WINDOW} finite univariate observations")
    view = np.lib.stride_tricks.sliding_window_view(values, WINDOW)
    return torch.from_numpy(view.astype(np.float32)).unsqueeze(-1)


class Autoencoder(nn.Module):
    """Compress each window into two coordinates, then reconstruct all ten values."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(1, 16, batch_first=True)
        self.code = nn.Sequential(nn.Linear(16, 2), nn.Tanh())
        self.decoder = nn.LSTM(2, 16, batch_first=True)
        self.readout = nn.Linear(16, 1)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        latent = self.code(hidden[-1]).unsqueeze(1)
        decoded, _ = self.decoder(latent.expand(-1, x.size(1), -1))
        return self.readout(decoded)


def train_autoencoder(train, validation, seed, epochs):
    """Choose one checkpoint using normal validation reconstruction loss only."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Autoencoder()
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
    return (x - model(x)).squeeze(-1).numpy().astype(float)


def trailing_mean(values):
    """Only use available scores at or before each endpoint, including during warm-up."""
    total = np.cumsum(values, dtype=float)
    total[SMOOTH:] -= total[:-SMOOTH].copy()
    return total / np.minimum(np.arange(1, len(total) + 1), SMOOTH)


def scores(errors, svm):
    return {
        "ocsvm": trailing_mean(-svm.decision_function(errors)),
        "mse": trailing_mean(np.mean(errors**2, axis=1)),
    }


@dataclass
class Detector:
    mean: float
    std: float
    model: Autoencoder
    svm: OneClassSVM
    thresholds: dict
    best_epoch: int
    validation_losses: list

    def predict(self, block):
        """Return causal scores and alarms for endpoints WINDOW - 1 through len(block) - 1."""
        x = windows(block, self.mean, self.std)
        values = scores(residuals(self.model, x), self.svm)
        alarms = {key: values[key] > self.thresholds[key] for key in METHODS}
        return values, alarms


def fit_detector(train, validation, calibration, seed, *, epochs=30):
    """Use three disjoint normal blocks. Test signals and labels are never inputs."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    mean, std = float(np.mean(train)), float(np.std(train))
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Training observations must have finite, non-zero variance")
    x = windows(train, mean, std)
    val = windows(validation, mean, std)
    model, best_epoch, losses = train_autoencoder(x, val, seed, epochs)
    svm = OneClassSVM(nu=0.0055, kernel="rbf", gamma=1.5).fit(residuals(model, x))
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
        writer.writerow([seed, index, labels[i], f"{values['ocsvm'][i]:.12g}",
                         int(alarms["ocsvm"][i]), f"{values['mse'][i]:.12g}",
                         int(alarms["mse"][i]), f"{x[index]:.12g}"])
    return {
        "seed": seed,
        "train_mean": detector.mean, "train_std": detector.std,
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
                         "mse_score", "mse_alarm", "signal"])
        runs = []
        for seed in seeds:
            print(f"Fitting and evaluating anomaly detector for seed {seed}", flush=True)
            runs.append(evaluate(seed, writer))
    report = {
        "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__},
        "raw_split_boundaries": list(SPLITS), "window": WINDOW,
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
