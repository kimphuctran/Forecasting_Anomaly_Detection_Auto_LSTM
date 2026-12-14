"""Audit additive anomaly scores at every endpoint and export alarm explanations."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from . import anomaly, periodic
from .anomaly import Explanation, WINDOW, residuals, trailing_mean, windows
from .periodic import Hybrid
from .relations import RelationDetector
from .signals import CHANNELS, SPLITS, waveform
from .simulation import scenarios

HOLDOUT = (3400, 3401, 3402, 3403, 3404)
GROUPS = {"reference": anomaly.SEEDS, "stress": anomaly.SEEDS,
          "comparison": periodic.SEEDS, "holdout": HOLDOUT}
# Used only to evaluate localisation after predictions have been made.
CHANGED = {"reference": (0, 1, 2), "oscillation": (0, 1, 2), "half_amplitude": (0, 1, 2),
           "level_shift": (3, 4), "single_channel": (4,), "dependence_drop": (2,)}
FIELDS = ("seed", "scenario", "index", "label", "method", "score", "threshold", "baseline",
          *CHANNELS, "peak_index", "peak_value", "hybrid_trigger", "top_term", "term_value")
START = SPLITS[-2]


def fit_models(seed):
    train, val, cal, _ = np.split(waveform(seed)[0], SPLITS[1:-1])
    return Hybrid.fit(train, val, cal, seed), RelationDetector.fit(train, cal, SPLITS[2])


def limits(model, rule):
    return {**model.detector.thresholds, "seasonal": model.seasonal_limit,
            "hybrid_svm": model.svm_limit, "relations": rule.threshold}


def explain_block(model, rule, block, offset=START):
    """Use measurements and clock only. Include both views of the relation score."""
    fields = model.detector.explain(block)
    fields["seasonal"] = model.profile.explain(block, offset)
    direct = rule.predict(block, offset)
    fields["relations"] = Explanation(0., direct.cells)
    return fields, direct.terms


def inspect_endpoint(model, rule, block, index, offset=START):
    """Explain one absolute time using just the available prefix, without event labels."""
    if not isinstance(index, (int, np.integer)) or not offset + WINDOW - 1 <= index < offset + len(block):
        raise ValueError("Choose a scored observation in this block")
    fields, terms = explain_block(model, rule, block[:index - offset + 1], offset)
    thresholds = limits(model, rule)
    result = {}
    for method, field in fields.items():
        score = float(terms[-1].sum() if method == "relations" else field.score[-1])
        threshold = thresholds[method]
        result[method] = dict(method=method, index=int(index), score=score,
                              threshold=threshold, baseline=field.baseline,
                              margin=score - threshold, alarm=score > threshold,
                              cells=field.cells[-1].tolist())
    result["relations"]["terms"] = dict(zip(rule.names, terms[-1].tolist(), strict=True))
    margins = {"ocsvm": result["ocsvm"]["score"] - model.svm_limit,
               "seasonal": result["seasonal"]["score"] - model.seasonal_limit}
    result["hybrid"] = dict(margins=margins, alarm=any(m > 0 for m in margins.values()))
    return result


def check_scores(model, block, fields, terms):
    """Compare to the original scoring paths independently of the allocation code."""
    detector, profile = model.detector, model.profile
    errors = residuals(detector.model, windows(block, detector.mean, detector.std))
    phase = (np.arange(len(block)) + START) % len(profile.phase_mean)
    z = (block - profile.phase_mean[phase]) / profile.scale
    energy = np.einsum("ni,ij,nj->n", z, profile.precision, z)
    direct = {"ocsvm": trailing_mean(-detector.svm.decision_function(errors)),
              "mse": trailing_mean(np.mean(errors**2, axis=(1, 2))),
              "seasonal": np.lib.stride_tricks.sliding_window_view(energy, WINDOW).mean(1),
              "relations": terms.sum(axis=1)}
    discrepancy = {}
    for key, field in fields.items():
        score = field.baseline + field.by_channel.sum(axis=1)
        np.testing.assert_allclose(score, direct[key], rtol=1e-10, atol=1e-10)
        discrepancy[key] = float(np.max(np.abs(score - direct[key])))
    return discrepancy


def statistics(y, alarm, name, channels=None):
    if name == "normal":
        return {"fp": int(alarm.sum()), "false_positive_rate": float(alarm.mean())}
    result = anomaly.metrics(y, alarm.astype(float), alarm)
    result.pop("average_precision")
    if channels is not None:
        correct = np.isin(channels.argmax(axis=1), CHANGED[name])
        hits = int(np.sum(correct & alarm & (y == 1)))
        result.update(top1_hits=hits, top1_rate=hits / result["tp"] if result["tp"] else None,
                      joint_rate=hits / int(y.sum()))
    return result


def write_alarms(writer, examples, seed, name, y, fields, terms, term_names, thresholds):
    """Record all alarms. The hybrid is the union of its triggering component rows."""
    metrics = {}
    joint = np.zeros(len(y), dtype=bool)
    for method, field in fields.items():
        score = terms.sum(axis=1) if method == "relations" else field.score
        threshold = thresholds[method]
        alarm = score > threshold
        trigger = np.zeros_like(alarm)
        if method in ("ocsvm", "seasonal"):
            trigger = score > thresholds["hybrid_svm" if method == "ocsvm" else method]
            joint |= trigger
        channels, times = field.by_channel, field.by_time
        metrics[method] = statistics(y, alarm, name, channels)
        keep_example = seed == HOLDOUT[0]
        for i in np.flatnonzero(alarm):
            t = int(i) + START + WINDOW - 1
            peak = int(times[i].argmax())
            top = int(terms[i].argmax()) if method == "relations" else None
            writer.writerow([seed, name, t, y[i], method, score[i], threshold, field.baseline,
                             *channels[i], t - times.shape[1] + 1 + peak, times[i, peak],
                             int(trigger[i]), term_names[top] if top is not None else "",
                             terms[i, top] if top is not None else ""])
            # This selection is for display only. All endpoints enter the audit.
            if keep_example and (y[i] or name == "normal"):
                example = dict(seed=seed, scenario=name, index=t, label=int(y[i]), method=method,
                               baseline=field.baseline, score=float(score[i]), threshold=threshold,
                               cells=field.cells[i].tolist())
                if method == "relations":
                    example["terms"] = dict(zip(term_names, terms[i].tolist(), strict=True))
                examples.append(example)
                keep_example = False
    metrics["hybrid"] = statistics(y, joint, name)
    return metrics


def summarise(rows):
    means = {}
    for name in dict.fromkeys(row["scenario"] for row in rows):
        subset = [row["metrics"] for row in rows if row["scenario"] == name]
        means[name] = {}
        for method, values in subset[0].items():
            summary = {}
            for key in values:
                samples = [row[method][key] for row in subset]
                summary[key] = None if None in samples else float(np.mean(samples))
            means[name][method] = summary
    return means


def run_benchmark(output="results"):
    """Run four cohorts. Share fitted models only across tests of the same seed."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    report = {"channels": list(CHANNELS), "models": {}, "groups": {}}
    examples, cached = [], {}
    for group, seeds in GROUPS.items():
        runs, errors = [], {}
        with gzip.open(output / f"xai_{group}.csv.gz", "wt", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(FIELDS)
            for seed in seeds:
                if seed not in cached:
                    cached[seed] = fit_models(seed)
                model, rule = cached[seed]
                thresholds = limits(model, rule)
                report["models"][str(seed)] = dict(
                    thresholds=thresholds, period=len(rule.profile.phase_mean),
                    terms=list(rule.names), correlations=rule.correlations.tolist(),
                    contrast_means=rule.centres.tolist(), contrast_scales=rule.scales.tolist())
                if group == "reference":
                    x, labels = waveform(seed)
                    cases = [("reference", x[START:], labels[START:])]
                else:
                    cases = scenarios(seed)
                for name, block, truth in cases:
                    fields, terms = explain_block(model, rule, block)
                    for key, value in check_scores(model, block, fields, terms).items():
                        errors[key] = max(errors.get(key, 0.), value)
                    y = truth[WINDOW - 1:]
                    metrics = write_alarms(writer, examples, seed, name, y, fields, terms,
                                           rule.names, thresholds)
                    runs.append(dict(seed=seed, scenario=name, endpoints=len(y), metrics=metrics))
                if group != "reference":
                    del cached[seed]
                print(f"Audited {group} seed {seed}", flush=True)
        report["groups"][group] = dict(seeds=list(seeds), endpoints=sum(r["endpoints"] for r in runs),
                                       means=summarise(runs), max_abs_error=errors, runs=runs)
    for filename, data in [("xai.json", report), ("xai_examples.json", examples)]:
        (output / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    result = run_benchmark(args.output)
    for key, group in result["groups"].items():
        print(key, group["endpoints"], group["max_abs_error"])
