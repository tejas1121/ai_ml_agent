"""Tests for Optuna tuning: limits, stop reasons, reproducibility and search spaces."""

from __future__ import annotations

import optuna
import numpy as np
import pytest
from sklearn.base import clone

from src.autopilot import tuning
from src.autopilot.models import LARGE_TABLE_ROWS, cross_validate_model, model_zoo
from src.autopilot.tuning import (
    TIME_BUDGET,
    TRIAL_LIMIT,
    suggest_parameters,
    tune_model,
    tune_models,
    tuning_summary,
)
from tests.test_models import TASKS, fold_data, small_zoo


@pytest.mark.parametrize("task", TASKS)
def test_search_spaces_give_valid_settings(task):
    data = fold_data(task)
    y = data.y[data.splits[0][0]]
    for n_rows in (0, LARGE_TABLE_ROWS + 1):
        for model in model_zoo(task, n_rows=n_rows):
            trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()
            parameters = suggest_parameters(model.name, trial, model.estimator)
            parameters.update({k: 5 for k in ("iterations", "n_estimators", "max_iter")
                               if k in parameters})
            X = data.matrices(model.config)[0][0]
            clone(model.estimator).set_params(**parameters).fit(X, y)
    with pytest.raises(ValueError, match="No search space"):
        suggest_parameters("unknown", trial, model.estimator)


@pytest.mark.parametrize("task", TASKS)
def test_tuning_never_ends_below_the_default_and_repeats(task):
    data = fold_data(task)
    metric = data.report.task == "regression"
    default = cross_validate_model(small_zoo(task)[0], data)
    first, second = (tune_model(default, data, 5, None, seed=3) for _ in range(2))
    assert first.best.mean <= default.mean if metric else first.best.mean >= default.mean
    assert first.best_parameters == second.best_parameters
    assert first.best.scores == second.best.scores
    assert (first.trials, first.stopped_by) == (5, TRIAL_LIMIT)
    if first.improved:
        used = first.best.model.estimator.get_params()
        assert all(used[k] == v for k, v in first.best_parameters.items())


def test_time_budget_stops_tuning_and_is_reported():
    data = fold_data("binary")
    defaults = [cross_validate_model(m, data) for m in small_zoo("binary")]
    results = tune_models(defaults, data, max_trials=100_000, time_budget=1.0)
    assert [r.stopped_by for r in results] == [TIME_BUDGET, TIME_BUDGET]
    assert sum(r.seconds for r in results) < 6
    text = tuning_summary(results, 100_000, 1.0)
    assert "stopped by the TIME BUDGET" in text and "reproducible from its seed" not in text


def test_no_time_left_keeps_the_default():
    data = fold_data("binary")
    default = cross_validate_model(small_zoo("binary")[0], data)
    result = tune_model(default, data, 5, 0.0)
    assert result.best is default and result.trials == 0 and not result.improved


def test_failed_trials_are_counted_and_survived(monkeypatch):
    data = fold_data("binary")
    default = cross_validate_model(small_zoo("binary")[0], data)
    monkeypatch.setattr(tuning, "suggest_parameters", lambda *args: {"C": -1.0})
    result = tune_model(default, data, 3, None)
    assert result.best is default
    assert (result.trials, result.failed_trials, result.stopped_by) == (3, 3, TRIAL_LIMIT)
    assert "3 failed" in tuning_summary([result], 3, None)


def test_summary_texts():
    assert "skipped" in tuning_summary([], 0, None)
    data = fold_data("binary")
    default = cross_validate_model(small_zoo("binary")[0], data)
    text = tuning_summary([tune_model(default, data, 1, None)], 1, None)
    assert "stopped by the TRIAL LIMIT" in text and "no time limit" in text


def test_tuning_does_not_change_the_default_model():
    data = fold_data("regression")
    model = small_zoo("regression")[0]
    default = cross_validate_model(model, data)
    before = list(default.scores)
    tune_model(default, data, 3, None)
    assert model.estimator.alpha == 1.0
    np.testing.assert_array_equal(default.scores, before)
