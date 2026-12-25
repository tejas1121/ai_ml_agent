"""Tests for the optional, training-CV-only AutoPilot planner."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.autopilot import automl, planner
from src.autopilot.models import CVResult, ZooModel
from src.llm import LLMResult
from tests.test_models import fold_data, small_zoo, table


class MockLLM:
    model = "mock-planner"
    seed = 41

    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return LLMResult(value, 12, 8, 0.01, False)


def proposal(action, hypothesis="This change should improve cross-validation."):
    return json.dumps({"hypothesis": hypothesis, "action": action})


def candidates():
    data = fold_data("binary", folds=3)
    logistic = ZooModel(
        "logistic_regression", "linear", LogisticRegression(max_iter=1000)
    )
    forest = small_zoo("binary")[1]

    def result(model, score):
        return CVResult(
            model,
            [score, score, score],
            [score, score, score],
            [np.zeros((2, 2)) for _ in range(3)],
            0.01,
        )

    initial = result(logistic, 0.6)
    better = result(forest, 0.8)
    return data, [logistic], initial, {
        logistic.name: initial,
        forest.name: better,
    }


def execute(client, *, margin=0.002, iterations=1):
    data, selected, initial, results = candidates()
    return planner.run_planner(
        data,
        selected,
        initial,
        results,
        "test leaderboard summary",
        [],
        warm_start_enabled=False,
        iterations=iterations,
        time_budget=None,
        improvement_margin=margin,
        allow_ensemble=False,
        client=client,
    )


def test_accepts_an_improving_change_model_action():
    client = MockLLM([proposal({"type": "change_model", "family": "extra_trees"})])

    outcome = execute(client)

    assert outcome.details["improved"]
    assert outcome.models[0].name == "extra_trees"
    assert outcome.details["attempts"][0]["status"] == "accepted"
    assert client.calls[0][1] == {
        "temperature": 0.2,
        "max_tokens": 1500,
        "run_id": client.calls[0][1]["run_id"],
        "seed": 41,
    }
    prompt = client.calls[0][0][1]["content"]
    assert "DATASET REPORT" in prompt
    assert "test leaderboard summary" in prompt


def test_rejects_an_action_below_the_improvement_margin():
    data, selected, initial, results = candidates()
    result = results["extra_trees"]
    result.scores = [0.601, 0.601, 0.601]
    client = MockLLM([proposal({"type": "change_model", "family": "extra_trees"})])

    outcome = planner.run_planner(
        data,
        selected,
        initial,
        results,
        "",
        [],
        warm_start_enabled=False,
        iterations=1,
        time_budget=None,
        improvement_margin=0.002,
        allow_ensemble=False,
        client=client,
    )

    assert not outcome.details["improved"]
    assert outcome.models[0].name == "logistic_regression"
    assert outcome.details["attempts"][0]["status"] == "rejected"


def test_repairs_an_invalid_action_before_accepting_valid_action():
    client = MockLLM(
        [
            proposal({"type": "change_model", "family": "not_available"}),
            proposal({"type": "change_model", "family": "extra_trees"}),
        ]
    )

    outcome = execute(client)

    assert outcome.details["improved"]
    assert [attempt["status"] for attempt in outcome.details["attempts"]] == [
        "invalid_action",
        "accepted",
    ]
    assert outcome.details["attempts"][1]["repair"]
    assert "repair_error" in client.calls[1][0][1]["content"]
    assert outcome.details["reliability"]["repair_rate"] == 0.5


@pytest.mark.parametrize(
    "message",
    [
        "Could not connect to Ollama at localhost",
        "Ollama returned HTTP 404 for 'missing-model': model not found",
    ],
)
def test_unavailable_ollama_skips_without_changing_the_starting_result(message):
    client = MockLLM([RuntimeError(message)])

    outcome = execute(client)

    assert outcome.details["status"] == "skipped"
    assert not outcome.details["improved"]
    assert outcome.models[0].name == "logistic_regression"
    assert "Ollama" in outcome.details["reason"]


@pytest.fixture
def isolated_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(
        automl.autopilot_meta, "DEFAULT_MEMORY_DB", tmp_path / "autopilot_memory.db"
    )
    monkeypatch.setattr(automl.autopilot_meta, "save_autopilot_run", lambda *args: "test-run")


def test_planner_off_preserves_results(isolated_memory):
    data = table("binary")
    options = {
        "zoo": small_zoo("binary"),
        "folds": 3,
        "max_trials": 0,
        "ensemble": False,
    }

    before = automl.run_automl(data, "target", **options)
    after = automl.run_automl(data, "target", planner=False, **options)

    assert before.details["selected"] == after.details["selected"]
    assert before.details["cv"] == after.details["cv"]
    assert before.details["test"] == after.details["test"]
    assert "planner" not in after.details
    pd.testing.assert_frame_equal(
        before.leaderboard.to_frame().drop(columns="fit_seconds"),
        after.leaderboard.to_frame().drop(columns="fit_seconds"),
    )


def test_planner_uses_training_folds_and_scores_test_once_at_the_end(
    isolated_memory, monkeypatch
):
    events = []
    client = MockLLM(
        [
            proposal(
                {
                    "type": "change_features",
                    "family": "extra_trees",
                    "changes": {"interactions": False},
                }
            )
        ]
    )
    monkeypatch.setattr(planner, "LLMClient", lambda: client)
    original_cv = planner.cross_validate_model

    def track_cv(model, data, before_fold=None):
        events.append(("planner_cv", len(data.X)))
        return original_cv(model, data, before_fold)

    monkeypatch.setattr(planner, "cross_validate_model", track_cv)
    original_score = automl.score_on_test

    def track_test(pipeline, test, search):
        events.append(("test", len(test)))
        return original_score(pipeline, test, search)

    monkeypatch.setattr(automl, "score_on_test", track_test)

    result = automl.run_automl(
        table("binary"),
        "target",
        seed=3,
        zoo=small_zoo("binary"),
        folds=3,
        max_trials=0,
        ensemble=False,
        planner=True,
        planner_iterations=1,
        planner_time_budget=None,
    )

    assert events[0][0] == "planner_cv"
    assert events[-1][0] == "test"
    assert [event[0] for event in events].count("test") == 1
    assert events[0][1] + events[-1][1] == len(table("binary"))
    assert result.details["planner"]["attempts"]
    assert "Planner status:" in result.leaderboard.to_text()
