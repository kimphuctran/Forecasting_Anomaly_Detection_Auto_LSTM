"""Recount archived alarms and signed attributions without importing any detectors."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1] / "results"
CHANNELS = ["demand", "orders", "shipments", "inventory", "delay"]
WIDTH = {"ocsvm": 14, "mse": 14, "seasonal": 10, "relations": 43}
TARGET = {"reference": (0, 1, 2), "oscillation": (0, 1, 2), "half_amplitude": (0, 1, 2),
          "level_shift": (3, 4), "single_channel": (4,), "dependence_drop": (2,), "normal": ()}
FIRST = {"reference": 1234, "stress": 1234, "comparison": 2400, "holdout": 3400}


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def historical_alarms(group):
    if group == "reference":
        data = pd.read_csv(ROOT / "anomaly_predictions.csv").assign(scenario="reference")
        flags = {"ocsvm": "ocsvm_alarm", "mse": "mse_alarm"}
    elif group == "comparison":
        data = pd.read_csv(ROOT / "periodic_predictions.csv.gz")
        flags = {m: m for m in ("ocsvm", "seasonal", "hybrid")}
    else:
        return {}
    return {(seed, case, m): set(rows.loc[rows[flag] == 1, "index"])
            for (seed, case), rows in data.groupby(["seed", "scenario"]) for m, flag in flags.items()}


def check_examples(examples, table):
    for ex in examples:
        key = (ex["seed"], ex["scenario"], ex["index"], ex["method"])
        row = table.loc[key]
        cells = np.asarray(ex["cells"], dtype=float)
        assert cells.shape == (WIDTH[ex["method"]], 5)
        assert np.isfinite(cells).all()
        np.testing.assert_allclose(cells.sum(axis=0), row[CHANNELS].to_numpy(float), atol=1e-9)
        assert ex["baseline"] + cells.sum() == pytest.approx(ex["score"], abs=1e-9)
        for key in ("baseline", "score", "threshold"):
            assert ex[key] == pytest.approx(row[key], abs=1e-9)


@pytest.mark.parametrize("group", FIRST)
def test_archived_explanations(group):
    report = read_json("xai.json")
    assert report["channels"] == CHANNELS and set(report["groups"]) == set(FIRST)
    detail = report["groups"][group]
    seeds = list(range(FIRST[group], FIRST[group] + 5))
    cases = {"reference"} if group == "reference" else set(TARGET) - {"reference"}
    expected = {(seed, case) for seed in seeds for case in cases}
    runs = detail["runs"]
    assert detail["seeds"] == seeds and detail["endpoints"] == len(expected) * 2991
    assert len(runs) == len(expected) and {(r["seed"], r["scenario"]) for r in runs} == expected
    a = pd.read_csv(ROOT / f"xai_{group}.csv.gz", float_precision="round_trip")
    assert set(zip(a.seed, a.scenario)) <= expected and set(a.method) <= set(WIDTH)
    assert a["index"].between(7009, 9999).all() and (a.score > a.threshold).all()
    assert a.peak_index.between(a["index"] - a.method.map(WIDTH) + 1, a["index"]).all()
    parts = a[CHANNELS].to_numpy(float)
    assert np.isfinite(parts).all() and np.isfinite(a.score).all()
    np.testing.assert_allclose(a.baseline + parts.sum(axis=1), a.score, rtol=1e-9, atol=1e-9)
    a["top"] = parts.argmax(axis=1)
    for (seed, method), rows in a.groupby(["seed", "method"]):
        limits = report["models"][str(seed)]["thresholds"]
        np.testing.assert_allclose(rows.threshold, limits[method], atol=1e-10)
        trigger = rows.score > limits["hybrid_svm"] if method == "ocsvm" else method == "seasonal"
        assert (rows.hybrid_trigger == trigger).all()
    table = a.set_index(["seed", "scenario", "index", "method"], verify_integrity=True)
    examples = read_json("xai_examples.json")
    assert examples and all(str(e["seed"]) in report["models"] and e["scenario"] in TARGET for e in examples)
    check_examples([e for e in examples if (e["seed"], e["scenario"]) in expected], table)
    assert set(detail["max_abs_error"]) == set(WIDTH)
    assert all(0 <= error < 1e-8 for error in detail["max_abs_error"].values())
    history = historical_alarms(group)
    stress = {(r["seed"], r["scenario"]): r for r in read_json("simulation.json")["runs"]}
    chunks = dict(tuple(a.groupby(["seed", "scenario"])))
    for run in runs:
        seed, case = run["seed"], run["scenario"]
        assert run["endpoints"] == 2991 and set(run["metrics"]) == set(WIDTH) | {"hybrid"}
        rows = chunks.get((seed, case), a.iloc[:0])
        onset = 8000 if case == "reference" else 7000 + int(np.random.default_rng([seed, 2]).integers(300, 2201))
        truth = set(range(onset, onset + 500)) if case != "normal" else set()
        assert (rows.label == rows["index"].isin(truth)).all()
        for method, stats in run["metrics"].items():
            mask = rows.hybrid_trigger == 1 if method == "hybrid" else rows.method == method
            active = rows[mask]
            alarms = set(active["index"])
            if (seed, case, method) in history:
                assert alarms == history[seed, case, method]
            tp, fp, fn = len(alarms & truth), len(alarms - truth), len(truth - alarms)
            if group == "stress" and method == "ocsvm":
                previous = stress[seed, case]
                assert fp == previous["fp"] and tp == previous.get("tp", 0)
            assert stats["fp"] == fp
            if not truth:
                assert stats["false_positive_rate"] == pytest.approx(fp / 2991)
                continue
            assert (stats["tp"], stats["fn"], stats["tn"]) == (tp, fn, 2491 - fp)
            assert stats["precision"] == pytest.approx(tp / max(1, tp + fp))
            assert stats["recall"] == pytest.approx(tp / 500)
            assert stats["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn))
            if method != "hybrid":
                hits = int(((active.label == 1) & active.top.isin(TARGET[case])).sum())
                assert stats["top1_hits"] == hits
                assert stats["top1_rate"] == (pytest.approx(hits / tp) if tp else None)
                assert stats["joint_rate"] == pytest.approx(hits / 500)
    assert set(detail["means"]) == cases
    for case, methods in detail["means"].items():
        assert set(methods) == set(WIDTH) | {"hybrid"}
        for method, metrics in methods.items():
            for name, value in metrics.items():
                values = [r["metrics"][method][name] for r in runs if r["scenario"] == case]
                if None not in values:
                    assert value == pytest.approx(np.mean(values))
