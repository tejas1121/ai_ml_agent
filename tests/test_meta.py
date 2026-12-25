"""Tests for AutoPilot's isolated meta-learning memory and warm start."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

from src.autopilot import automl, meta
from src.autopilot.clean import split_xy
from src.autopilot.inspect import inspect_dataset
from src.autopilot.models import ZooModel
from src.profiler import meta_features as profiler_meta_features
from src.profiler import profile_dataset
import scripts.run_autopilot as cli


def _table(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    x, z = rng.normal(size=(2, n))
    target = np.where(x + z > 0, "yes", "no")
    return pd.DataFrame({"x": x, "z": z, "target": target})


def _zoo() -> list[ZooModel]:
    return [
        ZooModel("logistic_regression", "linear", LogisticRegression(max_iter=1000)),
        ZooModel("extra_trees", "tree", ExtraTreesClassifier(n_estimators=5, random_state=0)),
    ]


def _metadata(dataset_hash: str, task_type: str = "binary") -> dict:
    X = pd.DataFrame({"x": np.arange(60, dtype=float), "group": ["a", "b"] * 30})
    y = pd.Series(np.tile([0, 1], 30))
    if task_type == "multiclass":
        y = pd.Series(np.tile([0, 1, 2], 20))
    if task_type == "regression":
        y = pd.Series(np.arange(60, dtype=float))
    result = meta.compute_meta_features(X, y, task_type)
    result["dataset_hash"] = dataset_hash
    return result


def test_meta_features_reuse_profiler_and_run_only_on_training_rows(tmp_path, monkeypatch):
    observed = {}
    original = meta.compute_meta_features

    def capture(X_train, y_train, task_type):
        observed["X"] = X_train.copy()
        observed["y"] = np.asarray(y_train).copy()
        return original(X_train, y_train, task_type)

    monkeypatch.setattr(automl.autopilot_meta, "DEFAULT_MEMORY_DB", tmp_path / "memory.db")
    monkeypatch.setattr(automl.autopilot_meta, "compute_meta_features", capture)
    frame = _table()
    prepared = automl.prepare_table(frame, "target")
    expected_train, _ = automl.holdout_split(prepared, seed=0)
    expected_report = inspect_dataset(expected_train, target="target", task="binary")
    expected_X, expected_y, _ = split_xy(expected_train, expected_report)

    result = automl.run_automl(
        frame,
        target="target",
        zoo=_zoo(),
        folds=3,
        max_trials=0,
        ensemble=False,
    )
    pd.testing.assert_frame_equal(observed["X"], expected_X)
    np.testing.assert_array_equal(observed["y"], expected_y)
    assert len(observed["X"]) == result.details["train_rows"]
    expected_profile = profile_dataset(expected_X, pd.Series(expected_y))
    assert result.search.meta_features["features"] == profiler_meta_features(expected_profile)
    assert result.search.meta_features["n_classes"] == 2


def test_training_hash_ignores_row_order_and_includes_target():
    X = pd.DataFrame({"value": [1, 2, 3, 4], "group": ["a", "b", "a", "b"]})
    y = pd.Series([0, 0, 1, 1])
    original = meta.compute_meta_features(X, y, "binary")
    reordered = meta.compute_meta_features(X.iloc[::-1], y.iloc[::-1], "binary")
    changed_target = meta.compute_meta_features(X, y.iloc[::-1], "binary")
    assert original["dataset_hash"] == reordered["dataset_hash"]
    assert original["dataset_hash"] != changed_target["dataset_hash"]
    assert _metadata("multiclass", "multiclass")["n_classes"] == 3
    assert _metadata("regression", "regression")["n_classes"] == 0


def test_autopilot_memory_round_trip_and_leave_one_dataset_out(tmp_path):
    database = tmp_path / "autopilot_memory.db"
    current = _metadata("current")
    same = _metadata("current")
    neighbor = _metadata("neighbor")
    other_task = _metadata("other-task", "multiclass")
    records = [{
        "model_family": "logistic_regression",
        "cv_score": 0.83,
        "best_parameters": {"C": 1.5, "class_weight": "balanced"},
    }]
    meta.save_autopilot_run(current, records, database)
    meta.save_autopilot_run(same, records, database)
    meta.save_autopilot_run(neighbor, records, database)
    meta.save_autopilot_run(other_task, records, database)

    with closing(sqlite3.connect(database)) as connection:
        rows = connection.execute(
            """
            SELECT runs.dataset_hash, runs.task_type, runs.n_classes,
                   results.model_family, results.cv_score, results.best_parameters_json
            FROM autopilot_runs AS runs
            JOIN autopilot_model_results AS results USING (run_id)
            """
        ).fetchall()
    assert len(rows) == 4
    expected_record = (
        "binary",
        2,
        "logistic_regression",
        0.83,
        '{"C":1.5,"class_weight":"balanced"}',
    )
    assert expected_record in [row[1:] for row in rows]
    assert any(row[1:3] == ("multiclass", 3) for row in rows)

    nearest = meta.retrieve_nearest_datasets(current, "binary", k=3, db_path=database)
    assert [item["dataset_hash"] for item in nearest] == ["neighbor"]
    assert nearest[0]["distance"] == 0
    suggestions = meta.suggest_warm_start(current, "binary", k=3, db_path=database)
    assert suggestions[0]["model_family"] == "logistic_regression"
    assert suggestions[0]["parameters"] == records[0]["best_parameters"]
    assert suggestions[0]["source_dataset_hash"] == "neighbor"


def test_autopilot_store_refuses_stage_one_database():
    with pytest.raises(ValueError, match="Stage I"):
        meta.save_autopilot_run(
            _metadata("unsafe"),
            [{"model_family": "logistic_regression", "cv_score": 0.8, "best_parameters": {}}],
            meta.PROJECT_ROOT / "results" / "memory_pool.db",
        )


def test_warm_start_off_keeps_default_search_order_and_results(tmp_path, monkeypatch):
    monkeypatch.setattr(automl.autopilot_meta, "DEFAULT_MEMORY_DB", tmp_path / "memory.db")
    metadata = _metadata("previous")
    meta.save_autopilot_run(
        metadata,
        [{"model_family": "extra_trees", "cv_score": 0.9, "best_parameters": {}}],
    )
    calls = []
    original = automl.cross_validate_model

    def capture(model, data, before_fold=None):
        calls.append(model.name)
        return original(model, data, before_fold)

    monkeypatch.setattr(automl, "cross_validate_model", capture)
    monkeypatch.setattr(
        automl.autopilot_meta,
        "suggest_warm_start",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("warm start was queried")),
    )
    first = automl.run_automl(
        _table(), target="target", zoo=_zoo(), folds=3, max_trials=0, ensemble=False
    )
    second = automl.run_automl(
        _table(), target="target", zoo=_zoo(), folds=3, max_trials=0, ensemble=False
    )
    assert calls == ["logistic_regression", "extra_trees"] * 2
    for key in ("selected", "selected_parameters", "cv", "test"):
        assert first.details[key] == second.details[key]


def test_cli_exposes_opt_in_warm_start_flag(tmp_path, monkeypatch):
    observed = {}

    class FakeResult:
        details = {"warnings": [], "columns_dropped": {}}
        leaderboard = SimpleNamespace(to_text=lambda: "LEADERBOARD")

        def save(self, _folder):
            return []

    def fake_run_automl(*_args, **kwargs):
        observed.update(kwargs)
        return FakeResult()

    monkeypatch.setattr(cli, "load_table", lambda _path: _table())
    monkeypatch.setattr(cli, "run_automl", fake_run_automl)
    assert cli.main(["input.csv", "--warm-start", "--out", str(tmp_path / "out")]) == 0
    assert observed["warm_start"] is True


def test_warm_start_suggestion_is_an_early_optuna_trial(tmp_path, monkeypatch):
    database = tmp_path / "autopilot_memory.db"
    monkeypatch.setattr(automl.autopilot_meta, "DEFAULT_MEMORY_DB", database)
    frame = _table()
    prepared = automl.prepare_table(frame, "target")
    train, _ = automl.holdout_split(prepared, seed=0)
    report = inspect_dataset(train, target="target", task="binary")
    X_train, y_train, _ = split_xy(train, report)
    previous = meta.compute_meta_features(X_train, y_train, "binary")
    previous["dataset_hash"] = "previous-dataset"
    warm_parameters = {
        "n_estimators": 100,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": None,
    }
    meta.save_autopilot_run(
        previous,
        [{"model_family": "extra_trees", "cv_score": 0.9,
          "best_parameters": warm_parameters}],
        database,
    )
    evaluated = []
    original = automl.cross_validate_model

    def capture(model, data, before_fold=None):
        evaluated.append(model.name)
        return original(model, data, before_fold)

    monkeypatch.setattr(automl, "cross_validate_model", capture)
    result = automl.run_automl(
        frame,
        target="target",
        zoo=_zoo(),
        folds=3,
        max_trials=1,
        time_budget=None,
        tune_top=1,
        ensemble=False,
        warm_start=True,
    )
    assert evaluated[0] == "extra_trees"
    assert result.search.tuning[0].model == "extra_trees"
    warm_trials = result.search.tuning[0].warm_start_trials
    assert len(warm_trials) == 1
    assert warm_trials[0]["parameters"] == warm_parameters
    assert (
        result.details["warm_start"]["retrieved_datasets"][0]["dataset_hash"]
        == "previous-dataset"
    )
    suggestion = result.details["warm_start"]["suggestions"][0]
    assert suggestion["model_family"] == "extra_trees"
    assert suggestion["enqueued"] and suggestion["used"]
    assert "previous-dat" in result.leaderboard.to_text()
    assert result.details["tuning"][0]["warm_start_trials"] == warm_trials
    result.save(tmp_path / "output")
    saved_details = json.loads((tmp_path / "output" / "run.json").read_text(encoding="utf-8"))
    assert saved_details["warm_start"] == result.details["warm_start"]
