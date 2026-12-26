"""Tests for optional AutoPilot model explanations."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge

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
    assert cli.main(["data.csv", "--out", str(tmp_path / "default")]) == 0
    assert observed[-1]["explain"] is True
    assert observed[-1]["explain_time_budget"] == 120

    assert cli.main(
        ["data.csv", "--no-explain", "--out", str(tmp_path / "disabled")]
    ) == 0
    assert observed[-1]["explain"] is False
