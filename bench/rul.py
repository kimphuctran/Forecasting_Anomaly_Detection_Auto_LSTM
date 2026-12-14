"""Endpoint remaining-life prediction on NASA C-MAPSS FD001, with engine-level folds."""

import argparse
import csv
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .fd001 import resolve, sha256

WINDOW = 30
CAP = 125.0
SEED = 1234
SENSORS = np.array([2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21])
MODES = ("plain", "context", "trend")


def read_engines(path):
    """Parse 26 raw columns. Keep engines separate and ordered by ID for truth alignment."""
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape[1] != 26 or not np.isfinite(rows).all():
        raise ValueError("Expected 26 finite columns in each C-MAPSS row")
    ids = np.unique(rows[:, 0])
    if not np.array_equal(ids, np.arange(1, len(ids) + 1)):
        raise ValueError("Engine IDs must be consecutive, starting at 1")
    engines = {}
    for unit in ids:
        engine = rows[rows[:, 0] == unit]
        engine = engine[engine[:, 1].argsort()]
        if not np.array_equal(engine[:, 1], np.arange(1, len(engine) + 1)):
            raise ValueError(f"Duplicated or missing cycle in engine {unit:g}")
        engines[int(unit)] = engine
    return engines


def folds(engines, k=5, seed=SEED):
    """Split whole training engines before fitting transforms or constructing windows."""
    if not 2 <= k <= len(engines):
        raise ValueError("Need at least one engine per fold")
    ids = np.random.default_rng(seed).permutation(sorted(engines))
    for group in np.array_split(ids, k):
        valid = set(map(int, group))
        yield ({i: e for i, e in engines.items() if i not in valid},
               {i: e for i, e in engines.items() if i in valid})


def channels(engine):
    # No identifiers, failure cycles, labels or future summaries in this matrix.
    return engine[:, [2, 3, 1, *(4 + SENSORS)]]


@dataclass
class Scaling:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, train):
        data = np.concatenate([channels(e) for e in train.values()])
        std = data.std(axis=0)
        return cls(data.mean(axis=0), np.where(std > 1e-10, std, 1.0))

    def transform(self, engine, mode):
        z = (channels(engine) - self.mean) / self.std
        if mode == "plain":
            return z.astype(np.float32)
        if mode not in MODES:
            raise ValueError("Unknown feature set")
        # Suppress noise by averaging channels that tend to move together in FD001.
        # Each summary uses only measurements available by the current cycle.
        s = z[:, 3:]
        rising = s[:, [0, 1, 2, 6, 10, 11]]
        falling = s[:, [3, 7, 12, 13]]
        health = np.column_stack((
            np.column_stack((rising, -falling)).mean(axis=1),
            s[:, [4, 8]].mean(axis=1),
            s[:, [5, 9]].mean(axis=1),
        ))
        n = np.arange(1, len(z) + 1)
        prefix = np.minimum(n, 30 if mode == "trend" else 20)
        initial = health.cumsum(axis=0)[prefix - 1] / prefix[:, None]
        total = np.vstack([np.zeros((1, 3)), health.cumsum(axis=0)])
        start = np.maximum(0, n - 10)
        recent = (total[n] - total[start]) / (n - start)[:, None]
        if mode == "trend":
            start = np.maximum(0, n - 40)
            slow = (total[n] - total[start]) / (n - start)[:, None]
            return np.column_stack((recent, recent - initial, recent - slow, z[:, 2])).astype(np.float32)
        return np.column_stack((s, recent, recent - initial, z[:, 2])).astype(np.float32)


def windows(features, ends):
    """One trailing window per zero-based endpoint, repeating only the first known row."""
    ends = np.asarray(ends)
    if ends.min() < 0 or ends.max() >= len(features):
        raise IndexError("Window endpoint outside the observed history")
    indices = ends[:, None] + np.arange(1 - WINDOW, 1)
    return features[indices.clip(min=0)]


def training_arrays(engines, scaling, mode, stride=3):
    """Training labels at observed cycle t use failure_cycle - t, including zero at failure."""
    samples, targets = [], []
    for engine in engines.values():
        ends = np.arange(min(len(engine), WINDOW) - 1, len(engine), stride)
        samples.append(windows(scaling.transform(engine, mode), ends))
        targets.append(np.minimum(len(engine) - 1 - ends, CAP))
    return (torch.from_numpy(np.concatenate(samples)),
            torch.tensor(np.concatenate(targets), dtype=torch.float32))


class Regressor(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.lstm = nn.LSTM(features, 32, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(32, 1))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return (self.head(h[-1]).flatten() + 0.5) * CAP


@dataclass
class Member:
    mode: str
    scaling: Scaling
    model: Regressor
    record: dict

    @torch.no_grad()
    def predict(self, engines):
        # Sorting by ID fixes the one-label-per-engine order of RUL_FD001.txt.
        x = np.concatenate([
            windows(self.scaling.transform(engines[i], self.mode), [len(engines[i]) - 1])
            for i in sorted(engines)
        ])
        return self.model(torch.from_numpy(x)).numpy().astype(float).clip(min=0)


def fit_member(train, valid, mode, seed, *, epochs=45, patience=8):
    """Return a restored validation checkpoint with its own training-only scaler."""
    if set(train) & set(valid) or not train or not valid:
        raise ValueError("Nonempty disjoint fit and validation engines required")
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")
    scaling = Scaling.fit(train)
    x, y = training_arrays(train, scaling, mode)
    vx, vy = training_arrays(valid, scaling, mode, stride=1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Regressor(x.size(-1))
        optimiser = torch.optim.AdamW(model.parameters(), lr=0.004)
        history = []
        best = np.inf
        for epoch in range(1, epochs + 1):
            model.train()
            for batch in torch.randperm(len(x)).split(128):
                optimiser.zero_grad()
                loss = ((model(x[batch]) - y[batch]) / CAP).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
            model.eval()
            with torch.no_grad():
                rmse = (model(vx) - vy).square().mean().sqrt().item()
            if not np.isfinite(rmse):
                raise ValueError("Non-finite validation loss")
            history.append(rmse)
            if rmse < best:
                best, best_epoch, state = rmse, epoch, deepcopy(model.state_dict())
            if epoch - best_epoch >= patience:
                break
        model.load_state_dict(state)
    record = {
        "seed": seed, "validation_engines": sorted(valid),
        "fit_windows": len(x), "validation_windows": len(vx),
        "best_epoch": best_epoch, "validation_rmse_capped": history,
    }
    return Member(mode, scaling, model, record)


def train_ensemble(engines, *, k=5, epochs=45):
    models = {mode: [] for mode in MODES}
    for fold, (train, valid) in enumerate(folds(engines, k)):
        for mode in MODES:
            member = fit_member(train, valid, mode, SEED + fold, epochs=epochs)
            models[mode].append(member)
            score = min(member.record["validation_rmse_capped"])
            print(f"Fold {fold + 1}/{k} {mode} validation RMSE {score:.3f}", flush=True)
    return models


def metrics(truth, pred):
    truth = np.asarray(truth, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if truth.ndim != 1 or truth.shape != pred.shape or not len(truth):
        raise ValueError("Expected one truth and one prediction per engine")
    if not np.isfinite(truth).all() or not np.isfinite(pred).all() or (truth < 0).any():
        raise ValueError("Invalid RUL values")
    error = pred - truth
    return {"engines": len(error), "rmse": float(np.sqrt(np.mean(error**2))),
            "mae": float(np.mean(np.abs(error))), "bias": float(error.mean())}


def validation_scores(models):
    """Mean of the restored validation RMSEs. Only training engines contribute."""
    return {mode: float(np.mean([min(m.record["validation_rmse_capped"]) for m in members]))
            for mode, members in models.items()}


def predict(models, test):
    return {mode: np.mean([m.predict(test) for m in members], axis=0)
            for mode, members in models.items()}


def evaluate(data, output, train_file, models):
    """Read the test split after training, then open the truth only after prediction."""
    validation = validation_scores(models)
    selected = min(validation, key=validation.get)
    test_file = resolve(data, "test")
    if sha256(test_file) == sha256(train_file):
        raise ValueError("Identical train and test files")
    test = read_engines(test_file)
    predictions = predict(models, test)
    truth_file = resolve(data, "RUL")
    truth = np.loadtxt(truth_file, ndmin=2)
    if truth.shape != (len(test), 1):
        raise ValueError("Expected one RUL row per engine, in engine ID order")
    truth = truth[:, 0]
    lengths = np.array([len(test[i]) for i in sorted(test)])
    scores = {}
    for mode, pred in predictions.items():
        scores[mode] = {"all": metrics(truth, pred)}
        for name, mask in (("ge120", lengths >= 120), ("lt120", lengths < 120)):
            if mask.any():
                scores[mode][name] = metrics(truth[mask], pred[mask])
    report = {
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
        "sha256": {"train": sha256(train_file), "test": sha256(test_file),
                   "RUL": sha256(truth_file)},
        "window": WINDOW, "training_cap": CAP, "test_cap": None,
        "folds": {mode: [m.record for m in members] for mode, members in models.items()},
        "mean_validation_rmse_capped": validation, "selected": selected,
        "scores": scores,
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "rul_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["engine", "cycles", "truth", *predictions])
        writer.writerows(zip(sorted(test), lengths, truth, *predictions.values(), strict=True))
    (output / "rul.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8")
    return report


def run_benchmark(data="data", output="results"):
    torch.set_num_threads(1)
    train_file = resolve(Path(data), "train")
    models = train_ensemble(read_engines(train_file))
    return evaluate(Path(data), Path(output), train_file, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args.data, args.output)["scores"], indent=2))
