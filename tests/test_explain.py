"""Tests for optional AutoPilot model explanations."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from src.autopilot import automl, explain
from src.autopilot.models import ZooModel
import scripts.run_autopilot as cli
from tests.test_models import table


@pytest.fixture(autouse=True)
def isolate_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(
        automl.autopilot_meta, "DEFAULT_MEMORY_DB", tmp_path / "memory.db"
    )


def _run(task: str, *, ensemble: bool = False):
    frame = table(task, n=90, seed=7)
    if task == "regression":
        estimator = ExtraTreesRegressor(n_estimators=8, random_state=4)
    else:
        estimator = ExtraTreesClassifier(n_estimators=8, random_state=4)
    model = ZooModel("extra_trees", "tree", estimator)
    zoo = [model]
    if ensemble:
        linear = (
            ZooModel("ridge", "linear", Ridge())
            if task == "regression"
            else ZooModel(
                "logistic_regression", "linear", LogisticRegression(max_iter=1000)
            )
        )
        zoo.insert(0, linear)
    return automl.run_automl(
        frame,
        "target",
        task=task,
        zoo=zoo,
        folds=3,
        max_trials=0,
        ensemble=ensemble,
        seed=3,
    )


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_tree_explanations_cover_every_task_and_reconcile_mapped_importance(task):
    result = _run(task)

    explanations = explain.compute_explanations(
        result.pipeline,
        result.search.X,
        result.search.y,
        task,
        result.search.target_info["classes"],
        seed=3,
    )

    assert explanations.data["status"] == "completed"
    assert explanations.data["method"] == "TreeExplainer"
    overall = explanations.data["overall"]
    original_total = sum(
        row["importance"] for row in overall["original_columns"]
    )
    engineered_total = sum(
        row["importance"] for row in overall["engineered_features"]
    )
    assert original_total == pytest.approx(engineered_total)
    assert explanations.images["feature_importance.png"].startswith(b"\x89PNG")
    assert explanations.images["shap_summary.png"].startswith(b"\x89PNG")
    if task == "regression":
        assert explanations.data["per_class"] == {}
    else:
        assert set(explanations.data["per_class"]) == {
            str(label) for label in result.search.target_info["classes"]
        }


def test_mapping_covers_missing_indicators_dates_and_text_features():
    rows = 120
    labels = np.tile(["no", "yes"], rows // 2)
    frame = pd.DataFrame(
        {
            "income": np.linspace(20, 200, rows),
            "event_date": pd.date_range("2020-01-01", periods=rows).astype(str),
            "notes": [
                f"urgent refund request order{index}"
                if label == "yes"
                else f"routine account update case{index}"
                for index, label in enumerate(labels)
            ],
            "target": labels,
        }
    )
    frame.loc[::9, "income"] = np.nan
    result = automl.run_automl(
        frame,
        "target",
        task="binary",
        zoo=[
            ZooModel(
                "extra_trees",
                "tree",
                ExtraTreesClassifier(n_estimators=8, random_state=4),
            )
        ],
        folds=3,
        max_trials=0,
        ensemble=False,
        seed=3,
    )
    explanations = explain.compute_explanations(
        result.pipeline,
        result.search.X,
        result.search.y,
        "binary",
        result.search.target_info["classes"],
        seed=3,
    )

    engineered = {
        row["name"] for row in explanations.data["overall"]["engineered_features"]
    }
    originals = {
        row["name"] for row in explanations.data["overall"]["original_columns"]
    }
    assert any("missingindicator" in name for name in engineered)
    assert any("event_date_" in name for name in engineered)
    assert any(name.startswith("notes__") or "notes" in name for name in engineered)
    assert {"income", "event_date", "notes"} <= originals
    assert sum(row["importance"] for row in explanations.data["overall"]["engineered_features"]) == pytest.approx(
        sum(row["importance"] for row in explanations.data["overall"]["original_columns"])
    )


def test_linear_models_use_linear_shap():
    frame = table("binary", n=90, seed=7)
    result = automl.run_automl(
        frame,
        "target",
        task="binary",
        zoo=[
            ZooModel(
                "logistic_regression",
                "linear",
                LogisticRegression(max_iter=1000),
            )
        ],
        folds=3,
        max_trials=0,
        ensemble=False,
        seed=3,
    )

    explanations = explain.compute_explanations(
        result.pipeline,
        result.search.X,
        result.search.y,
        "binary",
        result.search.target_info["classes"],
        seed=3,
    )

    assert explanations.data["status"] == "completed"
    assert explanations.data["method"] == "LinearExplainer"
    assert explanations.data["overall"]["engineered_features"]


def test_ensemble_uses_raw_column_permutation_fallback(monkeypatch):
    monkeypatch.setattr(automl, "clearly_better", lambda *args: True)
    result = _run("binary", ensemble=True)

    explanations = explain.compute_explanations(
        result.pipeline,
        result.search.X,
        result.search.y,
        "binary",
        result.search.target_info["classes"],
        seed=3,
    )

    assert explanations.data["method"] == (
        "permutation importance on a training sample"
    )
    assert explanations.data["scope"] == "training sample"
    assert explanations.data["overall"]["engineered_features"] == []
    assert {
        row["name"] for row in explanations.data["overall"]["original_columns"]
    } == set(result.search.X.columns)
    assert "shap_summary.png" not in explanations.images


def test_explain_row_accepts_raw_row_and_returns_ranked_contributions():
    result = _run("binary")

    contributions = explain.explain_row(
        result.pipeline, result.search.X.iloc[0], background=result.search.X.head(20)
    )

    assert contributions
    assert len(contributions) <= 10
    assert all("name" in item and "contribution" in item for item in contributions)
    assert contributions == sorted(
        contributions,
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )


def test_explanation_worker_completes_under_the_wall_time_budget():
    result = _run("binary")

    explanations = explain.explain_pipeline(
        result.pipeline,
        result.search.X,
        result.search.y,
        "binary",
        result.search.target_info["classes"],
        seed=3,
        time_budget=120,
    )

    assert explanations.data["status"] == "completed"
    assert explanations.data["sample_rows"] == len(result.search.X)


def test_explanation_runs_only_after_the_final_test_score(monkeypatch, tmp_path):
    events = []
    original_score = automl.score_on_test

    def score(pipeline, test, search):
        events.append("test_score")
        return original_score(pipeline, test, search)

    def explain_after_score(pipeline, X, y, task, classes, **kwargs):
        events.append("explain")
        assert len(X) == 72
        assert len(X) == len(y)
        return explain.ExplanationResult(
            {
                "status": "completed",
                "summary": "Top features: x (100%).",
                "overall": {"original_columns": [], "engineered_features": []},
            },
            {"feature_importance.png": b"png"},
        )

    monkeypatch.setattr(automl, "score_on_test", score)
    monkeypatch.setattr(automl.autopilot_explain, "explain_pipeline", explain_after_score)
    result = automl.run_automl(
        table("binary", n=90, seed=7),
        "target",
        task="binary",
        zoo=[ZooModel("extra_trees", "tree", ExtraTreesClassifier(n_estimators=5))],
        folds=3,
        max_trials=0,
        ensemble=False,
        explain=True,
    )

    assert events == ["test_score", "explain"]
    assert "Top features: x (100%)." in result.leaderboard.to_text()
    result.save(tmp_path)
    saved = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert saved["explanation"]["summary"] == "Top features: x (100%)."
    assert (tmp_path / "explanations.json").exists()
    assert (tmp_path / "feature_importance.png").read_bytes() == b"png"


def test_explanation_failure_and_zero_budget_keep_normal_result(monkeypatch):
    original_explain = explain.explain_pipeline

    def fail(*args, **kwargs):
        raise RuntimeError("explanation failed")

    monkeypatch.setattr(automl.autopilot_explain, "explain_pipeline", fail)
    failed = automl.run_automl(
        table("binary", n=90, seed=7),
        "target",
        task="binary",
        zoo=[ZooModel("extra_trees", "tree", ExtraTreesClassifier(n_estimators=5))],
        folds=3,
        max_trials=0,
        ensemble=False,
        explain=True,
    )
    assert failed.details["selected"] == "extra_trees"
    assert failed.details["explanation"]["status"] == "skipped"
    assert "explanation failed" in failed.details["explanation"]["reason"]

    monkeypatch.setattr(automl.autopilot_explain, "explain_pipeline", original_explain)
    skipped = explain.explain_pipeline(
        failed.pipeline,
        failed.search.X,
        failed.search.y,
        "binary",
        failed.search.target_info["classes"],
        time_budget=0,
    )
    assert skipped.data["status"] == "skipped"
    assert "budget is zero" in skipped.data["reason"]


def test_random_target_gets_reliability_warning_and_real_signal_does_not(tmp_path):
    rng = np.random.default_rng(20261226)
    random_frame = pd.DataFrame(
        {
            "x": rng.normal(size=240),
            "z": rng.normal(size=240),
            "target": rng.choice(["no", "yes"], size=240),
        }
    )
    random_result = automl.run_automl(
        random_frame,
        "target",
        task="binary",
        zoo=[
            ZooModel(
                "extra_trees",
                "tree",
                ExtraTreesClassifier(n_estimators=16, random_state=4),
            )
        ],
        folds=3,
        max_trials=0,
        ensemble=False,
        seed=17,
        explain=True,
        explain_time_budget=60,
    )

    warning = random_result.details["explanation"]["reliability_warning"]
    assert "close to chance" in warning
    assert "likely reflect noise" in warning
    assert (
        "No reliable feature effects: model performance is close to chance."
        in random_result.leaderboard.to_text()
    )
    random_result.save(tmp_path / "random")
    saved_run = json.loads((tmp_path / "random" / "run.json").read_text())
    saved_explanation = json.loads(
        (tmp_path / "random" / "explanations.json").read_text()
    )
    assert saved_run["explanation"]["reliability_warning"] == warning
    assert saved_explanation["reliability_warning"] == warning
    assert saved_explanation["validation_importance"]["status"] == "completed"
    assert saved_explanation["summary"] == (
        "No reliable feature effects: model performance is close to chance."
    )
    assert "%" not in saved_explanation["summary"]
    assert saved_explanation["validation_importance"]["reliable"] is False
    assert all(
        item["reliable"] is False
        and item["importance"] == 0
        and item["share_percent"] == 0
        and "observed_mean_importance" in item
        for item in saved_explanation["validation_importance"]["original_columns"]
    )

    signal_rng = np.random.default_rng(123)
    signal = signal_rng.normal(size=400)
    signal_frame = pd.DataFrame(
        {
            "signal": signal,
            "noise": signal_rng.normal(size=400),
            "target": np.where(signal > 0, "yes", "no"),
        }
    )
    signal_result = automl.run_automl(
        signal_frame,
        "target",
        task="binary",
        keep_columns=["signal"],
        zoo=[
            ZooModel(
                "extra_trees",
                "tree",
                ExtraTreesClassifier(n_estimators=24, random_state=4),
            )
        ],
        folds=3,
        max_trials=0,
        ensemble=False,
        seed=17,
        explain=True,
        explain_time_budget=60,
    )

    assert "reliability_warning" not in signal_result.details["explanation"]
    signal_validation = signal_result.details["explanation"]["validation_importance"]
    assert any(item["reliable"] for item in signal_validation["original_columns"])
    assert (
        "Top features (validation importance)"
        in signal_result.details["explanation"]["summary"]
    )
    assert "%" in signal_result.details["explanation"]["summary"]


def test_good_auc_on_imbalanced_data_suppresses_balanced_accuracy_warning():
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    labels = np.r_[np.zeros(90, dtype=int), np.ones(10, dtype=int)]
    positive_scores = np.r_[np.linspace(0.01, 0.08, 90), np.linspace(0.09, 0.2, 10)]
    probabilities = np.column_stack([1 - positive_scores, positive_scores])
    auc = roc_auc_score(labels, probabilities[:, 1])
    balanced_accuracy = balanced_accuracy_score(labels, probabilities.argmax(axis=1))
    assert auc > 0.9
    assert balanced_accuracy == pytest.approx(0.5)

    warning = explain._reliability_warning(
        "binary",
        {
            "cv": {"roc_auc": auc, "balanced_accuracy": balanced_accuracy},
            "test": {"roc_auc": auc, "balanced_accuracy": balanced_accuracy},
        },
        class_count=2,
    )

    assert warning is None


def test_multiclass_reliability_uses_weighted_ovr_auc():
    from sklearn.metrics import roc_auc_score

    labels = np.repeat([0, 1, 2], [70, 20, 10])
    probabilities = np.zeros((len(labels), 3), dtype=float)
    probabilities[np.arange(len(labels)), labels] = 0.8
    probabilities += 0.1
    probabilities /= probabilities.sum(axis=1, keepdims=True)

    auc = automl._classification_roc_auc("multiclass", labels, probabilities)

    assert auc == pytest.approx(
        roc_auc_score(labels, probabilities, multi_class="ovr", average="weighted")
    )
    assert explain._reliability_warning(
        "multiclass",
        {
            "cv": {"roc_auc": auc, "balanced_accuracy": 0.3},
            "test": {"roc_auc": auc, "balanced_accuracy": 0.3},
        },
        class_count=3,
    ) is None
    fallback_warning = explain._reliability_warning(
        "multiclass",
        {
            "cv": {"roc_auc": None, "balanced_accuracy": 0.35},
            "test": {"roc_auc": None, "balanced_accuracy": 0.35},
        },
        class_count=3,
    )
    assert fallback_warning is not None


def test_regression_reliability_uses_r2_from_cv_or_test():
    warning = explain._reliability_warning(
        "regression",
        {"cv": {"r2": 0.2}, "test": {"r2": 0.09}},
        class_count=0,
    )
    assert warning is not None and "close to chance" in warning
    assert explain._reliability_warning(
        "regression",
        {"cv": {"r2": 0.2}, "test": {"r2": 0.1}},
        class_count=0,
    ) is None


def test_validation_importance_is_near_zero_for_random_row_identifier():
    rng = np.random.default_rng(44)
    rows = 180
    frame = pd.DataFrame(
        {
            "row_id": np.arange(rows),
            "noise": rng.normal(size=rows),
            "target": rng.choice(["no", "yes"], size=rows),
        }
    )
    result = automl.run_automl(
        frame,
        "target",
        task="binary",
        keep_columns=["row_id"],
        zoo=[
            ZooModel(
                "extra_trees",
                "tree",
                ExtraTreesClassifier(n_estimators=20, random_state=4),
            )
        ],
        folds=3,
        max_trials=0,
        ensemble=False,
        seed=8,
    )

    validation = explain._validation_importance(
        automl.final_pipeline(result.search.report, result.search.chosen),
        result.search.X,
        result.search.y,
        "binary",
        result.search.cv_splits,
        seed=8,
    )
    row_id_importance = next(
        item["importance"]
        for item in validation["original_columns"]
        if item["name"] == "row_id"
    )

    assert result.search.report.column("row_id").action == "use"
    assert validation["status"] == "completed"
    assert validation["folds"] == 3
    assert abs(row_id_importance) < 0.1
    assert validation["reliable_features"] == 0
    assert explain._summary(
        {
            "method": "TreeExplainer",
            "overall": {"original_columns": []},
            "validation_importance": validation,
        }
    ) == "No feature has a reliable effect on predictions."


def test_diabetes_real_signal_retains_reliable_percentages():
    from sklearn.datasets import load_diabetes

    frame = load_diabetes(as_frame=True).frame
    result = automl.run_automl(
        frame,
        "target",
        task="regression",
        zoo=[ZooModel("ridge", "linear", Ridge())],
        folds=5,
        max_trials=0,
        ensemble=False,
        seed=11,
    )

    validation = explain._validation_importance(
        automl.final_pipeline(result.search.report, result.search.chosen),
        result.search.X,
        result.search.y,
        "regression",
        result.search.cv_splits,
        seed=11,
    )
    summary = explain._summary(
        {
            "method": "LinearExplainer",
            "overall": {"original_columns": []},
            "validation_importance": validation,
        }
    )

    assert validation["reliable_features"] > 0
    assert "Top features (validation importance)" in summary
    assert "%" in summary
    for item in validation["original_columns"]:
        assert item["reliability_threshold"] == pytest.approx(
            3 * item["std"] / np.sqrt(validation["folds"])
        )


def test_validation_importance_timeout_is_reported_without_losing_training_result(
    monkeypatch,
):
    training = explain.ExplanationResult(
        {
            "status": "completed",
            "summary": "Top features (TreeExplainer): signal (100%).",
            "overall": {"original_columns": []},
            "method": "TreeExplainer",
        }
    )

    def run_stage(target, args, time_budget):
        assert args
        assert time_budget is None or time_budget > 0
        if target is explain._explanation_worker:
            return "ok", training
        return "timeout", None

    monkeypatch.setattr(explain, "_run_worker", run_stage)
    result = explain.explain_pipeline(
        Pipeline([("model", ExtraTreesClassifier(n_estimators=2))]),
        pd.DataFrame({"signal": [0.0, 1.0]}),
        np.array([0, 1]),
        "binary",
        ["no", "yes"],
        time_budget=1,
        validation_pipeline=Pipeline(
            [("model", ExtraTreesClassifier(n_estimators=2))]
        ),
        cv_splits=[],
    )

    assert result.data["status"] == "completed"
    assert result.data["validation_importance"]["status"] == "skipped"
    assert "time budget exhausted" in result.data["validation_importance"]["reason"]
    assert "Validation importance skipped" in result.to_text()


def test_validation_importance_does_not_emit_nested_loky_warnings(capfd):
    frame = table("binary", n=120, seed=32)
    result = automl.run_automl(
        frame,
        "target",
        task="binary",
        zoo=[
            ZooModel(
                "random_forest",
                "tree",
                RandomForestClassifier(n_estimators=8, random_state=3, n_jobs=4),
            )
        ],
        folds=3,
        max_trials=0,
        ensemble=False,
        seed=5,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        explained = explain.explain_pipeline(
            result.pipeline,
            result.search.X,
            result.search.y,
            "binary",
            result.search.target_info["classes"],
            seed=5,
            time_budget=60,
            validation_pipeline=automl.final_pipeline(
                result.search.report, result.search.chosen
            ),
            cv_splits=result.search.cv_splits,
        )
    output = capfd.readouterr()
    loky_message = "Loky-backed parallel loops cannot be called in a multiprocessing"

    assert explained.data["validation_importance"]["status"] == "completed"
    assert loky_message not in output.out + output.err
    assert not any(loky_message in str(item.message) for item in caught)


def test_cli_explanations_are_on_by_default_and_can_be_disabled(monkeypatch, tmp_path):
    observed = []

    class FakeResult:
        details = {"warnings": [], "columns_dropped": {}}
        leaderboard = type("Board", (), {"to_text": lambda self: "LEADERBOARD"})()

        def save(self, _folder):
            return []

    monkeypatch.setattr(cli, "load_table", lambda _path: table("binary", n=90))
    monkeypatch.setattr(
        cli,
        "run_automl",
        lambda *args, **kwargs: (observed.append(kwargs), FakeResult())[1],
    )
    assert cli.main(
        ["data.csv", "--no-report", "--out", str(tmp_path / "default")]
    ) == 0
    assert observed[-1]["explain"] is True
    assert observed[-1]["explain_time_budget"] == 120

    assert cli.main(
        [
            "data.csv",
            "--no-explain",
            "--no-report",
            "--out",
            str(tmp_path / "disabled"),
        ]
    ) == 0
    assert observed[-1]["explain"] is False
