"""Small deterministic tests. No network or original FD001 files required."""

import numpy as np
import pytest
import torch

from bench import rul


def engine(i, n):
    x = np.random.default_rng(i).normal(size=(n, 26))
    x[:, 0], x[:, 1] = i, np.arange(1, n + 1)
    return x


@pytest.fixture
def fleet():
    return {i: engine(i, 39 + i) for i in range(1, 7)}


def test_group_split_and_scaler_isolation(fleet):
    seen = []
    for train, val in rul.folds(fleet, k=3):
        assert not train.keys() & val.keys()
        assert train.keys() | val.keys() == fleet.keys()
        seen.extend(val)
        scaler = rul.Scaling.fit(train)
        np.testing.assert_allclose(scaler.mean, np.concatenate(
            [rul.channels(e) for e in train.values()]).mean(axis=0))
        for e in val.values():
            e[:, 5:] += 1e5
        np.testing.assert_array_equal(scaler.mean, rul.Scaling.fit(train).mean)
    assert sorted(seen) == sorted(fleet)


@pytest.mark.parametrize("mode", rul.MODES)
def test_features_are_invariant_to_future_cycles_and_id(fleet, mode):
    scaler = rul.Scaling.fit(fleet)
    x = engine(7, 180)
    complete = scaler.transform(x, mode)
    x[:, 0] = 100000
    for end in (1, 8, 20, 33, 99):
        prefix = scaler.transform(x[:end], mode)
        np.testing.assert_array_equal(prefix, complete[:end])
        np.testing.assert_array_equal(rul.windows(prefix, [end - 1]),
                                      rul.windows(complete, [end - 1]))


def test_observed_endpoint_labels_and_no_engine_crossing(fleet):
    scaler = rul.Scaling.fit(fleet)
    x, y = rul.training_arrays(fleet, scaler, "plain", stride=1)
    count = 0
    for e in fleet.values():
        n = len(e) - rul.WINDOW + 1
        np.testing.assert_array_equal(y[count:count+n], np.arange(n - 1, -1, -1))
        z = scaler.transform(e, "plain")
        np.testing.assert_array_equal(x[count], z[:rul.WINDOW])
        np.testing.assert_array_equal(x[count+n-1], z[-rul.WINDOW:])
        count += n
    assert len(x) == count


def test_short_engine_uses_only_observed_rows():
    x = np.arange(5)[:, None]
    result = rul.windows(x, [4])[0, :, 0]
    np.testing.assert_array_equal(result[-5:], np.arange(5))
    assert np.all(result[:-5] == 0)


def test_restored_checkpoint_and_disjoint_engines(fleet):
    torch.set_num_threads(1)
    train, val = next(rul.folds(fleet, k=3))
    with pytest.raises(ValueError, match="disjoint"):
        rul.fit_member(train, train, "plain", 1, epochs=1)
    member = rul.fit_member(train, val, "context", 1, epochs=4)
    x, y = rul.training_arrays(val, member.scaling, "context", stride=1)
    with torch.no_grad():
        rmse = (member.model(x) - y).square().mean().sqrt().item()
    history = member.record["validation_rmse_capped"]
    assert member.record["best_epoch"] == np.argmin(history) + 1
    assert rmse == pytest.approx(min(history))


def test_score_all_engines_and_open_truth_last(tmp_path, monkeypatch):
    file = tmp_path / "train_FD001.txt"
    np.savetxt(file, engine(1, 80))
    np.savetxt(tmp_path / "test_FD001.txt", np.vstack([engine(2, 125), engine(1, 5)]))
    events = []

    class Fixed:
        record = {"validation_rmse_capped": [12.0]}

        def predict(self, engines):
            assert list(engines) == [1, 2]
            events.append("predict")
            # No truth file exists before both predictions are fixed.
            (tmp_path / "RUL_FD001.txt").write_text("150\n10\n")
            return np.array([125., 10.])

    original = rul.resolve

    def trace(data, kind):
        events.append(kind)
        return original(data, kind)
    monkeypatch.setattr(rul, "resolve", trace)
    report = rul.evaluate(tmp_path, tmp_path, file, {"fixed": [Fixed()]})
    assert events == ["test", "predict", "RUL"]
    scores = report["scores"]["fixed"]
    assert scores["all"]["engines"] == 2
    assert scores["all"]["rmse"] == pytest.approx(25 / np.sqrt(2))
    assert scores["lt120"]["mae"] == 25
    assert scores["ge120"]["mae"] == 0


def test_reject_bad_cycles_extra_columns_and_missing_truth(tmp_path):
    file = tmp_path / "bad.txt"
    x = engine(1, 35)
    x[1, 1] = 1
    np.savetxt(file, x)
    with pytest.raises(ValueError, match="cycle"):
        rul.read_engines(file)
    np.savetxt(file, np.column_stack([x, np.ones(len(x))]))
    with pytest.raises(ValueError, match="26"):
        rul.read_engines(file)
    with pytest.raises(ValueError, match="one truth"):
        rul.metrics([7], [7, 8])


def test_validation_selection_ignores_test_ranking(tmp_path):
    train = tmp_path / "train_FD001.txt"
    np.savetxt(train, engine(1, 120))
    np.savetxt(tmp_path / "test_FD001.txt", engine(1, 40))
    (tmp_path / "RUL_FD001.txt").write_text("55\n")

    class Member:
        def __init__(self, losses, prediction):
            self.record = {"validation_rmse_capped": losses}
            self.prediction = prediction

        def predict(self, engines):
            return np.array([self.prediction])

    models = {"lower_validation_error": [Member([12, 4], 20), Member([8, 6], 30)],
              "lower_test_error": [Member([10, 9], 55), Member([7, 8], 55)]}
    result = rul.evaluate(tmp_path, tmp_path, train, models)
    assert result["selected"] == "lower_validation_error"
    assert result["mean_validation_rmse_capped"]["lower_validation_error"] == 5
    assert result["scores"]["lower_validation_error"]["all"]["mae"] == 30
    assert result["scores"]["lower_test_error"]["all"]["mae"] == 0
