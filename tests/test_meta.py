"""Tests for AutoPilot's isolated meta-learning memory and warm start."""

from __future__ import annotations

import json
import math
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
from src.autopilot.inspect import inspect_dataset, load_table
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


def _custom_metadata(dataset_hash: str, features: list[float]) -> dict:
    return {
        "features": features,
        "task_type": "binary",
        "n_classes": 2,
        "dataset_hash": dataset_hash,
    }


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


def test_training_hash_is_independent_of_table_format_and_column_order(tmp_path):
    frame = pd.DataFrame({
        "amount": [1, 2, 3],
        "category": ["a", "b", "a"],
        "target": ["no", "yes", "no"],
    })
    csv_path = tmp_path / "table.csv"
    xlsx_path = tmp_path / "table.xlsx"
    parquet_path = tmp_path / "table.parquet"
    json_path = tmp_path / "table.json"
    frame.to_csv(csv_path, index=False)
    frame.assign(amount=frame["amount"].astype(float)).loc[
        [2, 0, 1], ["target", "amount", "category"]
    ].to_excel(xlsx_path, index=False)
    frame.loc[[1, 2, 0], ["category", "target", "amount"]].to_parquet(
        parquet_path, index=False
    )
    frame.assign(amount=frame["amount"].astype(str)).loc[
        [1, 0, 2], ["amount", "target", "category"]
    ].to_json(
        json_path, orient="records"
    )

    hashes = []
    for path in (csv_path, xlsx_path, parquet_path, json_path):
        loaded = load_table(path)
        hashes.append(
            meta.compute_meta_features(
                loaded.drop(columns="target"), loaded["target"], "binary"
            )["dataset_hash"]
        )
    assert len(set(hashes)) == 1


def test_autopilot_memory_round_trip_and_leave_one_dataset_out(tmp_path):
    database = tmp_path / "autopilot_memory.db"
    current = _metadata("current")
    same = _metadata("current")
    neighbors = []
    for index in range(3):
        neighbor = _metadata(f"neighbor-{index}")
        neighbor["features"][0] += 100 * (index + 1)
        neighbors.append(neighbor)
    other_task = _metadata("other-task", "multiclass")
    records = [{
        "model_family": "logistic_regression",
        "cv_score": 0.83,
        "best_parameters": {"C": 1.5, "class_weight": "balanced"},
    }]
    meta.save_autopilot_run(current, records, database)
    meta.save_autopilot_run(same, records, database)
    for neighbor in neighbors:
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
    assert len(rows) == 6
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
    assert [item["dataset_hash"] for item in nearest] == [
        "neighbor-0", "neighbor-1", "neighbor-2"
    ]
    assert all(math.isfinite(item["distance"]) for item in nearest)
    suggestions = meta.suggest_warm_start(current, "binary", k=3, db_path=database)
    assert suggestions[0]["model_family"] == "logistic_regression"
    assert suggestions[0]["parameters"] == records[0]["best_parameters"]
    assert suggestions[0]["source_dataset_hash"] == "neighbor-0"
    context = meta.retrieve_warm_start_context(current, "binary", db_path=database)
    assert context["reference_count"] == 3
    assert [item["dataset_hash"] for item in context["near_duplicate_datasets"]] == [
        "current"
    ]


def test_warm_start_skips_and_reports_when_fewer_than_three_prior_datasets(
    tmp_path, monkeypatch
):
    database = tmp_path / "autopilot_memory.db"
    monkeypatch.setattr(automl.autopilot_meta, "DEFAULT_MEMORY_DB", database)
    frame = _table()
    prepared = automl.prepare_table(frame, "target")
    train, _ = automl.holdout_split(prepared, seed=0)
    report = inspect_dataset(train, target="target", task="binary")
    X_train, y_train, _ = split_xy(train, report)
    current = meta.compute_meta_features(X_train, y_train, "binary")
    for index in range(2):
        memory_metadata = dict(current, dataset_hash=f"neighbor-{index}")
        memory_metadata["features"] = list(current["features"])
        memory_metadata["features"][1] += 2 * (index + 1)
        meta.save_autopilot_run(
            memory_metadata,
            [{"model_family": "logistic_regression", "cv_score": 0.9,
              "best_parameters": {"C": 1.0, "class_weight": None}}],
            database,
        )

    context = meta.retrieve_warm_start_context(current, "binary", db_path=database)
    assert context["status"] == "skipped"
    assert context["candidate_count"] == 2
    assert context["reference_count"] == 2
    assert context["retrieved_datasets"] == []
    assert "found 2" in context["skip_reason"]
    assert [candidate["status"] for candidate in context["candidate_datasets"]] == [
        "skipped_insufficient_memory", "skipped_insufficient_memory"
    ]
    result = automl.run_automl(
        frame,
        target="target",
        zoo=_zoo(),
        folds=3,
        max_trials=0,
        ensemble=False,
        warm_start=True,
    )
    assert result.details["warm_start"]["status"] == "skipped"
    assert result.details["warm_start"]["candidate_count"] == 2
    assert result.details["warm_start"]["reference_count"] == 2
    assert result.details["warm_start"]["suggestions"] == []
    assert "found 2" in result.details["warm_start"]["skip_reason"]
    assert "Need at least 3 previous same-task datasets" in result.leaderboard.to_text()


def test_near_duplicates_are_excluded_before_minimum_reference_count(tmp_path):
    database = tmp_path / "autopilot_memory.db"
    features = [100.0, 8.0, 4.0, 4.0, 0.1, 0.4, 1.0, 3.0]
    current = _custom_metadata("current", features)
    records = [{
        "model_family": "logistic_regression",
        "cv_score": 0.9,
        "best_parameters": {"C": 1.0},
    }]
    meta.save_autopilot_run(current, records, database)
    meta.save_autopilot_run(
        _custom_metadata("near-copy", features), records, database
    )
    for index in range(2):
        distinct = list(features)
        distinct[1] += 2 * (index + 1)
        meta.save_autopilot_run(
            _custom_metadata(f"distinct-{index}", distinct), records, database
        )

    context = meta.retrieve_warm_start_context(
        current, "binary", db_path=database
    )
    assert context["candidate_count"] == 4
    assert context["reference_count"] == 2
    assert context["status"] == "skipped"
    assert "found 2" in context["skip_reason"]
    assert {
        item["dataset_hash"] for item in context["near_duplicate_datasets"]
    } == {"current", "near-copy"}
    assert all(
        item["status"] == "excluded: near-duplicate"
        and item["distance"] == 0
        for item in context["near_duplicate_datasets"]
    )
    assert {
        item["dataset_hash"] for item in context["candidate_datasets"]
        if item["status"] != "excluded: near-duplicate"
    } == {"distinct-0", "distinct-1"}


def test_warm_start_ignores_and_reports_neighbors_beyond_threshold(tmp_path):
    database = tmp_path / "autopilot_memory.db"
    features = [100.0, 8.0, 4.0, 4.0, 0.1, 0.4, 1.0, 3.0]
    current = _custom_metadata("current", features)
    candidate_features = {
        "close": [100.0, 8.0, 4.0, 4.0, 0.12, 0.4, 1.0, 3.0],
        "far-a": [100.0, 8.0, 4.0, 4.0, 0.8, 0.4, 1.0, 3.0],
        "far-b": [100.0, 8.0, 4.0, 4.0, 0.9, 0.4, 1.0, 3.0],
    }
    for dataset_hash, candidate in candidate_features.items():
        meta.save_autopilot_run(
            _custom_metadata(dataset_hash, candidate),
            [{"model_family": "logistic_regression", "cv_score": 0.9,
              "best_parameters": {"C": 1.0, "class_weight": None}}],
            database,
        )

    context = meta.retrieve_warm_start_context(
        current, "binary", max_distance=0.1, db_path=database
    )
    assert context["status"] == "ready"
    assert [item["dataset_hash"] for item in context["retrieved_datasets"]] == ["close"]
    assert {item["dataset_hash"] for item in context["too_far_datasets"]} == {
        "far-a", "far-b"
    }
    assert len(context["candidate_datasets"]) == 3
    assert all(math.isfinite(item["distance"]) for item in context["candidate_datasets"])
    assert all(item["status"] == "too_far" for item in context["too_far_datasets"])
    assert context["near_duplicate_datasets"] == []
    suggestions = meta.suggest_warm_start(
        current,
        "binary",
        db_path=database,
        max_distance=0.1,
        retrieval_context=context,
    )
    assert [item["source_dataset_hash"] for item in suggestions] == ["close"]


def test_distances_are_finite_and_bounded_with_small_pools(tmp_path):
    target_features = [1_000_000.0, 100.0, 4.0, 8.0, 0.1, 0.4, 1.0, 3.0]
    neighbor_features = [
        [1_000.0, 20.0, 4.0, 8.0, 0.1, 0.4, 1.0, 3.0],
        [1_100.0, 21.0, 4.0, 8.0, 0.1, 0.4, 1.0, 3.0],
    ]
    for pool_size in (1, 2):
        database = tmp_path / f"pool-{pool_size}.db"
        current = _custom_metadata("current", target_features)
        for index in range(pool_size):
            meta.save_autopilot_run(
                _custom_metadata(f"neighbor-{index}", neighbor_features[index]),
                [{"model_family": "logistic_regression", "cv_score": 0.9,
                  "best_parameters": {}}],
                database,
            )
        context = meta.retrieve_warm_start_context(
            current, "binary", db_path=database
        )
        distances = [item["distance"] for item in context["candidate_datasets"]]
        assert context["status"] == "skipped"
        assert all(math.isfinite(distance) and distance < 10 for distance in distances)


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
    assert cli.main([
        "input.csv", "--warm-start", "--warm-start-max-distance", "6.5",
        "--warm-start-near-duplicate-distance", "0.025",
        "--no-report",
        "--out", str(tmp_path / "out"),
    ]) == 0
    assert observed["warm_start"] is True
    assert observed["warm_start_max_distance"] == 6.5
    assert observed["warm_start_near_duplicate_distance"] == 0.025


def test_warm_start_does_not_change_cv_top_three_tuned_models(tmp_path, monkeypatch):
    database = tmp_path / "autopilot_memory.db"
    monkeypatch.setattr(automl.autopilot_meta, "DEFAULT_MEMORY_DB", database)
    frame = _table()
    prepared = automl.prepare_table(frame, "target")
    train, _ = automl.holdout_split(prepared, seed=7)
    report = inspect_dataset(train, target="target", task="binary")
    X_train, y_train, _ = split_xy(train, report)
    metadata = meta.compute_meta_features(X_train, y_train, "binary")
    seed_records = [
        {
            "model_family": "extra_trees",
            "cv_score": 0.99,
            "best_parameters": {
                "n_estimators": 100,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "class_weight": None,
            },
        },
        {
            "model_family": "logistic_regression",
            "cv_score": 0.98,
            "best_parameters": {"C": 1.0, "class_weight": None},
        },
        {
            "model_family": "random_forest",
            "cv_score": 0.97,
            "best_parameters": {
                "n_estimators": 100,
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "class_weight": None,
            },
        },
        {
            "model_family": "catboost",
            "cv_score": 0.96,
            "best_parameters": {
                "learning_rate": 0.1,
                "iterations": 100,
                "depth": 4,
                "l2_leaf_reg": 3.0,
            },
        },
    ]
    for index in range(3):
        memory_metadata = dict(metadata, dataset_hash=f"previous-{index}")
        memory_metadata["features"] = list(metadata["features"])
        memory_metadata["features"][1] += index + 1
        meta.save_autopilot_run(memory_metadata, seed_records)

    scores = {
        "gradient_boosting": 0.9,
        "catboost": 0.8,
        "lightgbm": 0.7,
        "xgboost": 0.6,
        "random_forest": 0.5,
        "extra_trees": 0.4,
        "logistic_regression": 0.3,
    }
    evaluated = []
    tuned_sets = []
    search_results = []

    def fake_cv(model, data, before_fold=None):
        evaluated.append(model.name)
        value = scores[model.name]
        return automl.CVResult(model, [value], [0.5], [], 0.01)

    def fake_tune(defaults, _data, _max_trials, _time_budget, _seed, warm_start_parameters=None):
        tuned_sets.append({
            "models": [result.model.name for result in defaults],
            "warm_parameters": warm_start_parameters or {},
        })
        return []

    monkeypatch.setattr(automl, "cross_validate_model", fake_cv)
    monkeypatch.setattr(automl, "tune_models", fake_tune)
    zoo = automl.model_zoo("binary", seed=7, n_rows=len(X_train))

    for enabled in (False, True):
        search_results.append(
            automl.search_models(
                train,
                "target",
                "binary",
                seed=7,
                folds=3,
                max_trials=1,
                tune_top=3,
                ensemble=False,
                zoo=zoo,
                warm_start=enabled,
            )
        )

    assert tuned_sets[0]["models"] == tuned_sets[1]["models"] == [
        "gradient_boosting", "catboost", "lightgbm"
    ]
    assert tuned_sets[0]["warm_parameters"] == {}
    assert set(tuned_sets[1]["warm_parameters"]) == {"catboost"}
    assert evaluated[:7] == [model.name for model in zoo]
    assert evaluated[7:10] == [
        "extra_trees", "logistic_regression", "random_forest"
    ]
    assert [row.model for row in search_results[0].leaderboard.rows] == [
        row.model for row in search_results[1].leaderboard.rows
    ]


def test_warm_start_suggestion_is_an_early_optuna_trial(tmp_path, monkeypatch):
    database = tmp_path / "autopilot_memory.db"
    monkeypatch.setattr(automl.autopilot_meta, "DEFAULT_MEMORY_DB", database)
    frame = _table()
    prepared = automl.prepare_table(frame, "target")
    train, _ = automl.holdout_split(prepared, seed=0)
    report = inspect_dataset(train, target="target", task="binary")
    X_train, y_train, _ = split_xy(train, report)
    previous = meta.compute_meta_features(X_train, y_train, "binary")
    warm_parameters = {"C": 1.5, "class_weight": "balanced"}
    for index in range(3):
        features = list(previous["features"])
        features[1] += index + 1
        meta.save_autopilot_run(
            dict(
                previous,
                dataset_hash=f"previous-dataset-{index}",
                features=features,
            ),
            [{"model_family": "logistic_regression", "cv_score": 0.9,
              "best_parameters": warm_parameters}],
            database,
        )
    meta.save_autopilot_run(
        dict(previous, dataset_hash="legacy-format-copy"),
        [{"model_family": "logistic_regression", "cv_score": 0.9,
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
    assert evaluated[0] == "logistic_regression"
    assert result.search.tuning[0].model == "logistic_regression"
    warm_trials = result.search.tuning[0].warm_start_trials
    assert len(warm_trials) == 1
    assert warm_trials[0]["parameters"] == warm_parameters
    assert len(result.details["warm_start"]["retrieved_datasets"]) == 3
    assert {
        item["dataset_hash"]
        for item in result.details["warm_start"]["near_duplicate_datasets"]
    } == {"legacy-format-copy"}
    suggestion = result.details["warm_start"]["suggestions"][0]
    assert suggestion["model_family"] == "logistic_regression"
    assert suggestion["enqueued"] and suggestion["used"]
    assert "previous-dataset-" in result.leaderboard.to_text()
    assert result.details["tuning"][0]["warm_start_trials"] == warm_trials
    result.save(tmp_path / "output")
    saved_details = json.loads((tmp_path / "output" / "run.json").read_text(encoding="utf-8"))
    assert saved_details["warm_start"] == result.details["warm_start"]
