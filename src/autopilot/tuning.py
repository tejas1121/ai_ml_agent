"""Optuna tuning of zoo models, using cross-validation on the training split only."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any

import optuna
from sklearn.base import clone

from src.autopilot.models import TASK_METRICS, CVResult, FoldData, ZooModel, cross_validate_model

TRIAL_LIMIT = "trial limit"
TIME_BUDGET = "time budget"


def suggest_parameters(name: str, trial: optuna.Trial, estimator: Any) -> dict[str, Any]:
    """Sample settings for one zoo model."""
    settings = estimator.get_params()

    def rate() -> float:
        return trial.suggest_float("learning_rate", 0.01, 0.3, log=True)

    if name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if name == "logistic_regression":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
    if name in {"random_forest", "extra_trees"}:
        chosen = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20, log=True),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.6, 1.0]),
        }
        if "class_weight" in settings:
            chosen["class_weight"] = trial.suggest_categorical("class_weight", [None, "balanced"])
        return chosen
    if name == "gradient_boosting" and "max_iter" in settings:  # histogram version
        return {
            "learning_rate": rate(),
            "max_iter": trial.suggest_int("max_iter", 50, 400, step=50),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 63, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 60, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10, log=True),
        }
    if name == "gradient_boosting":
        return {
            "learning_rate": rate(),
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    if name == "xgboost":
        return {
            "learning_rate": rate(),
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20, log=True),
        }
    if name == "lightgbm":
        return {
            "learning_rate": rate(),
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 60, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20, log=True),
        }
    if name == "catboost":
        return {
            "learning_rate": rate(),
            "iterations": trial.suggest_int("iterations", 100, 600, step=50),
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 20, log=True),
        }
    raise ValueError(f"No search space for model {name!r}")


@dataclass
class TuningResult:
    """Outcome of tuning one model; ``best`` is the default if no trial beat it."""

    model: str
    best: CVResult
    improved: bool
    trials: int                       # finished trials, not counting the default settings
    failed_trials: int
    stopped_by: str                   # TRIAL_LIMIT or TIME_BUDGET
    seconds: float
    best_parameters: dict[str, Any] = field(default_factory=dict)


def tune_model(
    default: CVResult, data: FoldData, max_trials: int, seconds: float | None, seed: int = 0
) -> TuningResult:
    """Search settings for one model, starting from its default CV result.

    ``seconds=None`` means no time limit, so the result depends only on the
    seed. When time runs out, the current fit finishes and its trial is dropped.
    """
    metric = TASK_METRICS[data.report.task][0]
    start = time.perf_counter()
    state = {"best": default, "parameters": {}}

    def check_time() -> None:
        if seconds is not None and time.perf_counter() - start >= seconds:
            study.stop()
            raise optuna.TrialPruned("time budget used up")

    def objective(trial: optuna.Trial) -> float:
        check_time()
        parameters = suggest_parameters(default.model.name, trial, default.model.estimator)
        estimator = clone(default.model.estimator).set_params(**parameters)
        result = cross_validate_model(replace(default.model, estimator=estimator), data, check_time)
        if metric.best_first(result.mean) < metric.best_first(state["best"].mean):
            state.update(best=result, parameters=parameters)
        return result.mean

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize" if metric.higher_is_better else "minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=max_trials, catch=(Exception,))
    states = [trial.state for trial in study.trials]
    failed = states.count(optuna.trial.TrialState.FAIL)
    finished = states.count(optuna.trial.TrialState.COMPLETE) + failed
    return TuningResult(
        default.model.name, state["best"], state["best"] is not default, finished, failed,
        TRIAL_LIMIT if finished >= max_trials else TIME_BUDGET,
        time.perf_counter() - start, state["parameters"],
    )


def tune_models(
    defaults: list[CVResult], data: FoldData, max_trials: int = 30,
    time_budget: float | None = 300, seed: int = 0,
) -> list[TuningResult]:
    """Tune several models; each gets an equal share of the time that is left."""
    start = time.perf_counter()
    results = []
    for position, default in enumerate(defaults):
        share = None
        if time_budget is not None:
            left = max(0.0, time_budget - (time.perf_counter() - start))
            share = left / (len(defaults) - position)
        results.append(tune_model(default, data, max_trials, share, seed))
    return results


def tuning_summary(results: list[TuningResult], max_trials: int,
                   time_budget: float | None) -> str:
    """Say plainly what stopped tuning and whether the run can be repeated exactly."""
    if not results:
        return "Tuning: skipped (max trials is 0). The run is reproducible from its seed."
    limit = "no time limit" if time_budget is None else f"time budget {time_budget:g} s"
    lines = [f"Tuning: at most {max_trials} trials per model, {limit}"]
    for r in results:
        failed = f", {r.failed_trials} failed" if r.failed_trials else ""
        outcome = "improved on the default" if r.improved else "kept the default"
        lines.append(f"  {r.model}: stopped by the {r.stopped_by.upper()} after {r.trials} "
                     f"trials{failed} ({r.seconds:.0f} s), {outcome}")
    if all(r.stopped_by == TRIAL_LIMIT for r in results):
        lines.append("Tuning was stopped by the TRIAL LIMIT: the run is reproducible from its seed.")
    else:
        lines.append("Tuning was stopped by the TIME BUDGET: a rerun may finish a different number "
                     "of trials. For an exact repeat, lower --max-trials or use --time-budget 0 "
                     "(no time limit).")
    return "\n".join(lines)
