"""Reproducible, paired stress tests for the synthetic anomaly detector."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .anomaly import SEEDS, WINDOW, fit_detector, metrics
from .signals import CHANNELS, SPLITS, intervene, normal_process, waveform


def scenarios(seed):
    """Match normal background and onset across all injected scenarios for one seed."""
    size = SPLITS[-1] - SPLITS[-2]
    base, flow = normal_process(seed, size, offset=SPLITS[-2], stream=1)
    yield "normal", base.copy(), np.zeros(size, dtype=np.int64)
    onset = int(np.random.default_rng([seed, 2]).integers(300, 2201))
    for name in ("oscillation", "half_amplitude", "level_shift",
                 "single_channel", "dependence_drop"):
        x, y = intervene(base, flow, onset, name)
        yield name, x, y


def export_reference(path, seeds):
    """Export all raw observations including warm-up points for each split."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["seed", "index", "split", *CHANNELS, "label"])
        for seed in seeds:
            signal, label = waveform(seed)
            for name, start, stop in zip(("train", "validation", "calibration", "test"),
                                          SPLITS[:-1], SPLITS[1:], strict=True):
                writer.writerows((seed, i, name, *signal[i], label[i]) for i in range(start, stop))


def run_stress(output="results", seeds=SEEDS, export=False):
    """Keep weights and threshold fixed across scenarios for each seed."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if export:
        export_reference(output / "simulated_signals.csv", seeds)
    runs = []
    for seed in seeds:
        signal, _ = waveform(seed)
        train, val, cal, _ = np.split(signal, SPLITS[1:-1])
        detector = fit_detector(train, val, cal, seed)
        for name, values, truth in scenarios(seed):
            scores, alarms = detector.predict(values)
            pred = alarms["ocsvm"]
            y = truth[WINDOW - 1:]
            row = {"seed": seed, "scenario": name, "threshold": detector.thresholds["ocsvm"],
                   "endpoints": len(y)}
            if y.any():
                row.update(onset=int(np.flatnonzero(truth)[0]),
                           **metrics(y, scores["ocsvm"], pred))
            else:
                row.update(fp=int(pred.sum()), false_positive_rate=float(pred.mean()))
            runs.append(row)
        print(f"Completed scenarios for seed {seed}", flush=True)
    summary = {}
    for name in sorted({row["scenario"] for row in runs}):
        rows = [r for r in runs if r["scenario"] == name]
        keys = ("false_positive_rate",) if name == "normal" else ("precision", "recall", "f1", "macro_f1")
        summary[name] = {key: float(np.mean([r[key] for r in rows])) for key in keys}
    report = {"channels": list(CHANNELS), "window": WINDOW, "means": summary, "runs": runs}
    (output / "simulation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results")
    parser.add_argument("--export", action="store_true", help="Export all labelled multivariate series")
    args = parser.parse_args()
    print(json.dumps(run_stress(args.output, export=args.export)["means"], indent=2))
