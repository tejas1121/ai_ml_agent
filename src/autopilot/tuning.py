"""Optuna tuning of zoo models, using cross-validation on the training split only."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, Sequence

import optuna
from sklearn.base import clone

from src.autopilot.models import TASK_METRICS, CVResult, FoldData, ZooModel, cross_validate_model

TRIAL_LIMIT = "trial limit"
TIME_BUDGET = "time budget"


class ParameterTrial(Protocol):
    """The subset of Optuna's trial API used to describe a search space."""

    def suggest_float(
        self, name: str, low: float, high: float, *, step: float | None = None,
        log: bool = False,
    ) -> float: ...

    def suggest_int(
        self, name: str, low: int, high: int, *, step: int = 1, log: bool = False
    ) -> int: ...

    def suggest_categorical(self, name: str, choices: Sequence[Any]) -> Any: ...


class _ParameterSpaceRecorder:
    """Record the exact distributions declared by ``suggest_parameters``."""

    def __init__(self) -> None:
        self.fields: dict[str, dict[str, Any]] = {}

    def suggest_float(
        self, name: str, low: float, high: float, *, step: float | None = None,
        log: bool = False,
    ) -> float:
        self.fields[name] = {
            "type": "number",
            "low": low,
            "high": high,
            "step": step,
            "log": log,
        }
        return low

    def suggest_int(
        self, name: str, low: int, high: int, *, step: int = 1, log: bool = False
    ) -> int:
        self.fields[name] = {
            "type": "integer",
            "low": low,
            "high": high,
            "step": step,
            "log": log,
        }
        return low

    def suggest_categorical(self, name: str, choices: Sequence[Any]) -> Any:
        values = list(choices)
        self.fields[name] = {"type": "categorical", "choices": values}
        return values[0]


def parameter_space(name: str, estimator: Any) -> dict[str, dict[str, Any]]:
    """Return parameter distributions from the same declarations Optuna uses."""
    recorder = _ParameterSpaceRecorder()
    declared = suggest_parameters(name, recorder, estimator)
    for field_name, value in declared.items():
        if field_name not in recorder.fields:
            recorder.fields[field_name] = {"type": "constant", "value": value}
    return recorder.fields


def _matching_choice(value: Any, choices: Sequence[Any]) -> tuple[bool, Any]:
    """Find the declared choice equal to ``value``, keeping its declared type.

    ``1 == 1.0 == True`` in Python, but scikit-learn reads ``max_features=1`` as
    one feature and ``1.0`` as all of them, so the declared value must be used.
    """
    for choice in choices:
        if isinstance(value, bool) == isinstance(choice, bool) and value == choice:
            return True, choice
    return False, value


def normalize_search_parameters(
    name: str, estimator: Any, parameters: dict[str, Any], *, snap: bool = False
) -> dict[str, Any]:
    """Coerce values to their declared types and optionally project them into Optuna's space."""
    spaces = parameter_space(name, estimator)
    normalized = dict(parameters)
    for field_name, spec in spaces.items():
        if field_name not in normalized:
            continue
        if spec["type"] in {"categorical", "constant"}:
            choices = spec["choices"] if spec["type"] == "categorical" else [spec["value"]]
            _, normalized[field_name] = _matching_choice(normalized[field_name], choices)
            continue
        value = normalized[field_name]
        if isinstance(value, bool):
            continue
        if isinstance(value, str):
            try:
                value = float(value.strip())
            except ValueError:
                continue
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            continue

        low, high = spec["low"], spec["high"]
        if spec["type"] == "integer":
            if snap:
                step = spec["step"]
                bounded = min(max(float(value), low), high)
                step_index = round((bounded - low) / step)
                max_index = (high - low) // step
                normalized[field_name] = int(
                    low + min(max(step_index, 0), max_index) * step
                )
            elif float(value).is_integer():
                normalized[field_name] = int(value)
        elif snap:
            bounded = min(max(float(value), low), high)
            step = spec["step"]
            if step is not None:
                bounded = low + round((bounded - low) / step) * step
                bounded = min(max(bounded, low), high)
            normalized[field_name] = float(bounded)
        else:
            normalized[field_name] = float(value)
    return normalized


def describe_parameter_space(name: str, estimator: Any) -> dict[str, str]:
    """Render concise, concrete allowed values for planner prompts and errors."""
    descriptions = {}
    for field_name, spec in parameter_space(name, estimator).items():
        if spec["type"] == "categorical":
            value = f"one of {spec['choices']!r}"
        elif spec["type"] == "constant":
            value = f"exactly {spec['value']!r}"
        elif spec["type"] == "integer":
            value = f"integer between {spec['low']} and {spec['high']}"
            if spec["step"] > 1:
                value += f", step {spec['step']}"
        else:
            value = f"number between {spec['low']:g} and {spec['high']:g}"
        descriptions[f"{name}.{field_name}"] = value
    return descriptions


def validate_search_parameters(
    name: str,
    estimator: Any,
    parameters: dict[str, Any],
    *,
    allow_partial: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Validate planner values and return actionable, field-specific errors."""
    normalized = normalize_search_parameters(name, estimator, parameters)
    spaces = parameter_space(name, estimator)
    if allow_partial and not normalized:
        return False, "At least one search-space parameter must be provided.", normalized
    errors = []
    for field_name, spec in spaces.items():
        if field_name not in normalized:
            if not allow_partial:
                errors.append(f"{field_name} is required")
            continue
        value = normalized[field_name]
        original = parameters[field_name]
        if spec["type"] == "integer":
            requirement = (
                f"an integer between {spec['low']} and {spec['high']}"
                + (f" in steps of {spec['step']}" if spec["step"] > 1 else "")
            )
            valid = (
                type(value) is int
                and spec["low"] <= value <= spec["high"]
                and (value - spec["low"]) % spec["step"] == 0
            )
        elif spec["type"] == "number":
            requirement = f"a number between {spec['low']:g} and {spec['high']:g}"
            valid = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and spec["low"] <= value <= spec["high"]
            )
        elif spec["type"] == "categorical":
            requirement = f"one of {spec['choices']!r}"
            valid, _ = _matching_choice(value, spec["choices"])
        else:
            requirement = f"exactly {spec['value']!r}"
            valid, _ = _matching_choice(value, [spec["value"]])
        if not valid:
            errors.append(f"{field_name} must be {requirement}; you gave {original!r}")

    unknown = sorted(set(parameters) - set(spaces))
    if unknown:
        message = f"Unknown parameter(s): {unknown!r}"
        if allow_partial:
            message += f"; allowed parameter names: {sorted(spaces)!r}"
        errors.append(message)
    return not errors, "; ".join(errors), normalized


def merge_search_parameters(
    name: str, estimator: Any, parameters: dict[str, Any]
) -> tuple[bool, str, dict[str, Any]]:
    """Validate a partial update and merge it over the estimator's actual values."""
    valid, reason, normalized = validate_search_parameters(
        name, estimator, parameters, allow_partial=True
    )
    if not valid:
        return False, reason, {}

    current = estimator.get_params(deep=False)
    merged = {
        field_name: current[field_name]
        for field_name in parameter_space(name, estimator)
    }
    merged.update(normalized)
    return True, "", merged


def suggest_parameters(
    name: str, trial: ParameterTrial, estimator: Any
) -> dict[str, Any]:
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
    warm_start_trials: list[dict[str, Any]] = field(default_factory=list)
    warm_start_count: int = 0
    trial_history: list[dict[str, Any]] = field(default_factory=list)


def validate_warm_start_parameters(
    name: str, estimator: Any, parameters: dict[str, Any]
) -> tuple[bool, str]:
    """Check that saved settings fit today's Optuna search space and estimator."""
    valid, reason, normalized = validate_search_parameters(name, estimator, parameters)
    if not valid:
        return False, reason
    try:
        sampled = suggest_parameters(
            name, optuna.trial.FixedTrial(normalized), estimator
        )
        clone(estimator).set_params(**sampled)
    except (AssertionError, KeyError, TypeError, ValueError) as error:
        return False, f"{type(error).__name__}: {error}"
    if sampled != normalized or set(sampled) != set(normalized):
        return False, "saved parameters do not match the current search space"
    return True, ""


def tune_model(
    default: CVResult, data: FoldData, max_trials: int, seconds: float | None, seed: int = 0,
    warm_start_parameters: list[dict[str, Any]] | None = None,
) -> TuningResult:
    """Search settings for one model, starting from its default CV result.

    ``seconds=None`` means no time limit, so the result depends only on the
    seed. When time runs out, the current fit finishes and its trial is dropped.
    """
    metric = TASK_METRICS[data.report.task][0]
    start = time.perf_counter()
    state = {"best": default, "parameters": {}}
    trial_history = [{
        "trial": 0,
        "parameters": {},
        "cv_score": float(default.mean),
    }]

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
        trial_history.append({
            "trial": int(trial.number) + 1,
            "parameters": dict(parameters),
            "cv_score": float(result.mean),
        })
        return result.mean

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize" if metric.higher_is_better else "minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    warm_starts = warm_start_parameters or []
    for warm_start in warm_starts:
        study.enqueue_trial(
            warm_start["parameters"],
            user_attrs={
                "warm_start_id": warm_start["suggestion_id"],
                "warm_start_parameters": warm_start["parameters"],
            },
        )
    target_trials = max_trials + len(warm_starts)
    study.optimize(objective, n_trials=target_trials, catch=(Exception,))
    states = [trial.state for trial in study.trials]
    failed = states.count(optuna.trial.TrialState.FAIL)
    finished = states.count(optuna.trial.TrialState.COMPLETE) + failed
    completed_warm_starts = [
        {
            "suggestion_id": trial.user_attrs["warm_start_id"],
            "parameters": trial.user_attrs["warm_start_parameters"],
            "trial_parameters": trial.params,
        }
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
        and "warm_start_id" in trial.user_attrs
    ]
    return TuningResult(
        default.model.name, state["best"], state["best"] is not default, finished, failed,
        TRIAL_LIMIT if finished >= target_trials else TIME_BUDGET,
        time.perf_counter() - start, state["parameters"], completed_warm_starts,
        len(warm_starts),
        trial_history,
    )


def tune_models(
    defaults: list[CVResult], data: FoldData, max_trials: int = 30,
    time_budget: float | None = 300, seed: int = 0,
    warm_start_parameters: dict[str, list[dict[str, Any]]] | None = None,
) -> list[TuningResult]:
    """Tune several models; each gets an equal share of the time that is left."""
    start = time.perf_counter()
    results = []
    for position, default in enumerate(defaults):
        share = None
        if time_budget is not None:
            left = max(0.0, time_budget - (time.perf_counter() - start))
            share = left / (len(defaults) - position)
        results.append(
            tune_model(
                default,
                data,
                max_trials,
                share,
                seed,
                (warm_start_parameters or {}).get(default.model.name),
            )
        )
    return results


def tuning_summary(results: list[TuningResult], max_trials: int,
                   time_budget: float | None) -> str:
    """Say plainly what stopped tuning and whether the run can be repeated exactly."""
    if not results:
        return "Tuning: skipped (max trials is 0). The run is reproducible from its seed."
    limit = "no time limit" if time_budget is None else f"time budget {time_budget:g} s"
    warm_start_count = max((result.warm_start_count for result in results), default=0)
    trial_limit = f"at most {max_trials} trials per model"
    if warm_start_count:
        trial_limit += f", plus up to {warm_start_count} warm-start trials"
    lines = [f"Tuning: {trial_limit}, {limit}"]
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
