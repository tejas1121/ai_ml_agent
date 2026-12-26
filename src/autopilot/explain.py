"""Training-sample global and local explanations for fitted AutoPilot pipelines."""

from __future__ import annotations

import math
import multiprocessing
import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from src.autopilot.models import TASK_METRICS, predict_scores

DEFAULT_TIME_BUDGET = 120.0
MAX_SAMPLE_ROWS = 1000
MAX_BACKGROUND_ROWS = 100
MAX_PLOT_FEATURES = 20
PERMUTATION_REPEATS = 5

_TREE_ESTIMATORS = (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
_LINEAR_ESTIMATORS = (LogisticRegression, Ridge)


@dataclass
class ExplanationResult:
    """Serializable explanation data plus generated image contents."""

    data: dict[str, Any]
    images: dict[str, bytes] = field(default_factory=dict)

    def to_text(self) -> str:
        return str(self.data.get("summary", ""))


def _sample_rows(
    X: pd.DataFrame, y: np.ndarray, seed: int, limit: int
) -> tuple[pd.DataFrame, np.ndarray]:
    if len(X) <= limit:
        return X.reset_index(drop=True), np.asarray(y)
    indices = np.sort(np.random.default_rng(seed).choice(len(X), limit, replace=False))
    return X.iloc[indices].reset_index(drop=True), np.asarray(y)[indices]


def _feature_names(features: Any, width: int) -> list[str]:
    try:
        names = [str(name) for name in features.get_feature_names_out()]
    except (AttributeError, TypeError, ValueError):
        names = []
    if len(names) != width:
        return [f"feature_{index}" for index in range(width)]
    return names


def _is_tree_estimator(estimator: Any) -> bool:
    module = type(estimator).__module__.split(".", 1)[0]
    return isinstance(estimator, _TREE_ESTIMATORS) or module in {
        "catboost",
        "lightgbm",
        "xgboost",
    }


def _source_columns(pipeline: Pipeline) -> list[str]:
    return [name for name, _, _ in pipeline.named_steps["clean"].columns]


def _feature_sources(pipeline: Pipeline, names: list[str]) -> list[list[str]]:
    """Map each transformed feature to its contributing raw input columns."""
    preprocessor = pipeline.named_steps["features"]
    sources: list[list[str]] = [[] for _ in names]
    output_indices = getattr(preprocessor, "output_indices_", {})
    for transformer_name, transformer, columns in preprocessor.transformers_:
        if transformer_name == "remainder" or transformer == "drop":
            continue
        output_slice = output_indices.get(transformer_name)
        if not isinstance(output_slice, slice):
            continue
        input_columns = [columns] if isinstance(columns, str) else list(columns)
        positions = range(output_slice.start or 0, output_slice.stop or 0)
        if transformer_name == "interactions":
            combine = getattr(transformer, "named_steps", {}).get("combine")
            pairs = getattr(combine, "pairs_", [])
            for position, pair in zip(positions, pairs):
                left, right, _ = pair
                if left < len(input_columns) and right < len(input_columns):
                    sources[position] = list(
                        dict.fromkeys((str(input_columns[left]), str(input_columns[right])))
                    )
            continue

        one_source = (
            [str(input_columns[0])]
            if len(input_columns) == 1
            else None
        )
        for position in positions:
            if position >= len(names):
                break
            feature_name = names[position]
            local_name = feature_name.split("__", 1)[-1]
            if one_source is not None:
                sources[position] = one_source
                continue
            matches = [
                str(column)
                for column in input_columns
                if local_name == str(column)
                or local_name.startswith(str(column) + "_")
                or local_name.startswith(str(column) + " ")
                or local_name == "missingindicator_" + str(column)
            ]
            if matches:
                sources[position] = [max(matches, key=len)]
            else:
                sources[position] = [str(column) for column in input_columns]
    return sources


def _importance_entries(
    names: list[str],
    values: np.ndarray,
    sources: list[list[str]],
    all_columns: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    feature_values = np.mean(np.abs(values), axis=0)
    original_values = {column: 0.0 for column in all_columns}
    for feature_value, feature_sources in zip(feature_values, sources):
        targets = feature_sources or []
        if not targets:
            continue
        share = float(feature_value) / len(targets)
        for column in targets:
            original_values[column] = original_values.get(column, 0.0) + share
    engineered = [
        {"name": name, "importance": float(value)}
        for name, value in zip(names, feature_values)
    ]
    return (
        _ranked_entries(original_values),
        sorted(engineered, key=lambda entry: entry["importance"], reverse=True),
    )


def _ranked_entries(values: dict[str, float]) -> list[dict[str, Any]]:
    total = sum(max(value, 0.0) for value in values.values())
    return [
        {
            "name": name,
            "importance": float(value),
            "share_percent": 100.0 * max(value, 0.0) / total if total else 0.0,
        }
        for name, value in sorted(values.items(), key=lambda item: item[1], reverse=True)
    ]


def _normalise_shap_values(raw_values: Any, rows: int, features: int) -> np.ndarray:
    if hasattr(raw_values, "values"):
        raw_values = raw_values.values
    if isinstance(raw_values, list):
        values = np.stack([np.asarray(item) for item in raw_values], axis=-1)
    else:
        values = np.asarray(raw_values)
    if values.ndim == 2:
        values = values[:, :, np.newaxis]
    if values.ndim != 3:
        raise ValueError(f"Unexpected SHAP values shape {values.shape}.")
    if values.shape[:2] != (rows, features):
        if values.shape[1:] == (rows, features):
            values = np.transpose(values, (1, 2, 0))
        else:
            raise ValueError(f"Unexpected SHAP values shape {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("SHAP returned non-finite values.")
    return values.astype(float, copy=False)


def _make_plot(
    entries: list[dict[str, Any]], *, title: str, values_key: str = "importance"
) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = entries[:MAX_PLOT_FEATURES]
    figure, axis = plt.subplots(figsize=(9, max(3.0, 0.32 * len(selected))))
    if selected:
        labels = [str(item["name"]) for item in reversed(selected)]
        values = [float(item[values_key]) for item in reversed(selected)]
        axis.barh(labels, values, color="#4472C4")
    axis.set_title(title)
    axis.set_xlabel("Mean absolute contribution" if values_key == "importance" else values_key)
    figure.tight_layout()
    image = BytesIO()
    figure.savefig(image, format="png", dpi=140)
    plt.close(figure)
    return image.getvalue()


def _shap_explanations(
    pipeline: Pipeline,
    X: pd.DataFrame,
    task: str,
    class_labels: list[Any] | None,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, list[str], list[list[str]]]:
    import shap

    estimator = pipeline.named_steps["model"]
    if _is_tree_estimator(estimator):
        method = "TreeExplainer"
    elif isinstance(estimator, _LINEAR_ESTIMATORS):
        method = "LinearExplainer"
    else:
        raise TypeError(f"SHAP is not supported for {type(estimator).__name__}.")

    transformed = pipeline.named_steps["features"].transform(
        pipeline.named_steps["clean"].transform(X)
    )
    transformed = np.asarray(transformed, dtype=float)
    names = _feature_names(pipeline.named_steps["features"], transformed.shape[1])
    background_size = min(len(transformed), MAX_BACKGROUND_ROWS)
    background_indices = np.sort(
        np.random.default_rng(seed).choice(len(transformed), background_size, replace=False)
    )
    background = transformed[background_indices]
    if method == "TreeExplainer":
        explainer = shap.TreeExplainer(estimator)
    else:
        explainer = shap.LinearExplainer(estimator, background)
    explanation = explainer(transformed)
    values = _normalise_shap_values(
        explanation.values, len(transformed), transformed.shape[1]
    )
    sources = _feature_sources(pipeline, names)
    original_columns = _source_columns(pipeline)
    class_results: dict[str, Any] = {}
    output_count = values.shape[2]
    for output_index in range(output_count):
        label = (
            str(class_labels[output_index])
            if task != "regression"
            and class_labels is not None
            and output_index < len(class_labels)
            else str(output_index)
        )
        if (
            task == "binary"
            and output_count == 1
            and class_labels is not None
            and len(class_labels) == 2
        ):
            label = str(class_labels[1])
        original, engineered = _importance_entries(
            names, values[:, :, output_index], sources, original_columns
        )
        class_results[label] = {
            "original_columns": original,
            "engineered_features": engineered,
        }
    if (
        task == "binary"
        and output_count == 1
        and class_labels is not None
        and len(class_labels) == 2
    ):
        class_results[str(class_labels[0])] = class_results[str(class_labels[1])]

    overall_values = np.mean(np.abs(values), axis=2)
    original, engineered = _importance_entries(
        names, overall_values, sources, original_columns
    )
    result = {
        "method": method,
        "scope": "training sample",
        "overall": {
            "original_columns": original,
            "engineered_features": engineered,
        },
        "per_class": class_results if task != "regression" else {},
    }
    return result, values, transformed, names, sources


def _permutation_explanations(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    task: str,
    seed: int,
) -> dict[str, Any]:
    metric, _ = TASK_METRICS[task]

    def score(estimator: Any, rows: pd.DataFrame, labels: np.ndarray) -> float:
        predictions = predict_scores(estimator, rows, task)
        value = metric.score(labels, predictions)
        return value if metric.higher_is_better else -value

    result = permutation_importance(
        pipeline,
        X,
        y,
        scoring=score,
        n_repeats=PERMUTATION_REPEATS,
        random_state=seed,
    )
    entries = [
        {
            "name": str(column),
            "importance": float(value),
            "std": float(deviation),
            "share_percent": 0.0,
        }
        for column, value, deviation in zip(
            X.columns, result.importances_mean, result.importances_std
        )
    ]
    total = sum(max(item["importance"], 0.0) for item in entries)
    has_positive_importance = total > 0
    if not has_positive_importance:
        total = sum(abs(item["importance"]) for item in entries)
    for item in entries:
        item["share_percent"] = (
            100.0
            * (
                max(item["importance"], 0.0)
                if has_positive_importance
                else abs(item["importance"])
            )
            / total
            if total
            else 0.0
        )
    entries.sort(key=lambda item: item["importance"], reverse=True)
    return {
        "method": "permutation importance on a training sample",
        "scope": "training sample",
        "overall": {"original_columns": entries, "engineered_features": []},
        "per_class": {},
    }


def _summary(data: dict[str, Any]) -> str:
    if data.get("reliability_warning"):
        return "No reliable feature effects: model performance is close to chance."

    validation = data.get("validation_importance", {})
    validation_entries = validation.get("original_columns", [])
    use_validation = (
        validation.get("status") == "completed"
    )
    reliable_entries = [
        item
        for item in validation_entries
        if item.get("reliable") and item.get("importance", 0.0) > 0
    ]
    if use_validation and not reliable_entries:
        summary = "No feature has a reliable effect on predictions."
        warning = data.get("reliability_warning")
        if warning:
            summary += f" Warning: {warning}"
        return summary
    entries = (
        reliable_entries[:5]
        if use_validation
        else data.get("overall", {}).get("original_columns", [])[:5]
    )
    if not entries:
        summary = (
            "Feature explanations unavailable: "
            f"{data.get('reason', 'no feature importances')}"
        )
    else:
        top = ", ".join(
            f"{item['name']} ({item['share_percent']:.0f}%)" for item in entries
        )
        scope = (
            "validation importance"
            if use_validation
            else data.get("method", "training importance")
        )
        summary = f"Top features ({scope}): {top}."

    warning = data.get("reliability_warning")
    if warning:
        summary += f" Warning: {warning}"
    if validation.get("status") == "skipped":
        summary += (
            " Validation importance skipped: "
            f"{validation.get('reason', 'time budget exhausted')}."
        )
    return summary


def _reliability_warning(
    task: str,
    performance: dict[str, dict[str, float | None]] | None,
    class_count: int,
) -> str | None:
    if performance is None:
        return None
    if task == "regression":
        r2_values = [
            values["r2"]
            for values in performance.values()
            if values.get("r2") is not None
        ]
        if any(value < 0.1 for value in r2_values):
            return (
                "Model performance is close to chance; feature importances "
                "likely reflect noise."
            )
        return None

    auc_values = [
        values["roc_auc"]
        for values in performance.values()
        if values.get("roc_auc") is not None
    ]
    if auc_values:
        near_chance = any(value < 0.6 for value in auc_values)
    else:
        balanced_values = [
            values["balanced_accuracy"]
            for values in performance.values()
            if values.get("balanced_accuracy") is not None
        ]
        chance = 1.0 / max(class_count, 1)
        near_chance = any(value <= chance + 0.05 for value in balanced_values)
    if near_chance:
        return (
            "Model performance is close to chance; feature importances "
            "likely reflect noise."
        )
    return None


def _validation_importance(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    task: str,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    deadline: float | None = None,
) -> dict[str, Any]:
    metric, _ = TASK_METRICS[task]
    rng = np.random.default_rng(seed)
    fold_drops: dict[str, list[float]] = {str(column): [] for column in X.columns}
    completed_folds = 0

    def time_expired() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def skipped() -> dict[str, Any]:
        return {
            "status": "skipped",
            "scope": "CV validation folds",
            "reason": "Explanation time budget exhausted during validation importance.",
            "completed_folds": completed_folds,
        }

    for train_indices, valid_indices in cv_splits:
        if time_expired():
            return skipped()
        fold_pipeline = clone(pipeline)
        _set_n_jobs_one(fold_pipeline)
        fitted = fold_pipeline.fit(X.iloc[train_indices], y[train_indices])
        if time_expired():
            return skipped()
        valid_X = X.iloc[valid_indices]
        valid_y = y[valid_indices]

        def score(rows: pd.DataFrame) -> float:
            predictions = predict_scores(fitted, rows, task)
            value = metric.score(valid_y, predictions)
            return value if metric.higher_is_better else -value

        baseline = score(valid_X)
        for column in X.columns:
            repeat_drops = []
            for _ in range(PERMUTATION_REPEATS):
                if time_expired():
                    return skipped()
                permuted = valid_X.copy()
                permuted[column] = rng.permutation(valid_X[column].to_numpy())
                repeat_drops.append(baseline - score(permuted))
            fold_drops[str(column)].append(float(np.mean(repeat_drops)))
        completed_folds += 1

    entries = []
    for column, fold_values in fold_drops.items():
        fold_count = len(fold_values)
        mean_importance = float(np.mean(fold_values))
        std = (
            float(np.std(fold_values, ddof=1))
            if fold_count > 1
            else 0.0
        )
        threshold = (
            3.0 * std / math.sqrt(fold_count)
            if fold_count > 1
            else None
        )
        reliable = threshold is not None and mean_importance > threshold
        entries.append(
            {
                "name": column,
                "observed_mean_importance": mean_importance,
                "importance": mean_importance if reliable else 0.0,
                "std": std,
                "reliability_threshold": threshold,
                "reliable": reliable,
                "share_percent": 0.0,
            }
        )
    total = sum(item["importance"] for item in entries)
    if total:
        for item in entries:
            item["share_percent"] = (
                100.0 * item["importance"] / total
                if item["reliable"]
                else 0.0
            )
    entries.sort(key=lambda item: item["importance"], reverse=True)
    return {
        "status": "completed",
        "scope": "CV validation folds",
        "metric": metric.name,
        "folds": completed_folds,
        "reliable_features": sum(item["reliable"] for item in entries),
        "original_columns": entries,
    }


def _set_n_jobs_one(estimator: Any, seen: set[int] | None = None) -> None:
    """Disable nested joblib pools throughout a cloned estimator pipeline."""
    visited = set() if seen is None else seen
    identity = id(estimator)
    if identity in visited:
        return
    visited.add(identity)
    if isinstance(estimator, dict):
        children = estimator.values()
    elif isinstance(estimator, (list, tuple, set)):
        children = estimator
    else:
        get_params = getattr(estimator, "get_params", None)
        if get_params is None:
            return
        params = get_params(deep=False)
        if "n_jobs" in params:
            estimator.set_params(n_jobs=1)
            params["n_jobs"] = 1
        children = params.values()
    for child in children:
        _set_n_jobs_one(child, visited)


def _apply_reliability(
    result: ExplanationResult,
    task: str,
    performance: dict[str, dict[str, float | None]] | None,
    class_count: int,
) -> None:
    if performance is not None:
        result.data["reliability_metrics"] = performance
    warning = _reliability_warning(task, performance, class_count)
    if warning:
        result.data["reliability_warning"] = warning
        result.data["summary"] = _summary(result.data)


def _apply_validation_result(
    result: ExplanationResult, validation: dict[str, Any]
) -> ExplanationResult:
    if result.data.get("reliability_warning") and validation.get("status") == "completed":
        validation["reliable"] = False
        validation["reliability_reason"] = (
            "Model performance is close to chance; feature importances likely reflect noise."
        )
        validation["reliable_features"] = 0
        for item in validation.get("original_columns", []):
            item["reliable"] = False
            item["importance"] = 0.0
            item["share_percent"] = 0.0
    elif validation.get("status") == "completed":
        validation["reliable"] = validation.get("reliable_features", 0) > 0
    result.data["validation_importance"] = validation
    result.data["summary"] = _summary(result.data)
    return result


def compute_explanations(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    task: str,
    class_labels: list[Any] | None = None,
    seed: int = 0,
    *,
    performance: dict[str, dict[str, float | None]] | None = None,
    validation_pipeline: Pipeline | None = None,
    cv_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
    deadline: float | None = None,
) -> ExplanationResult:
    """Compute global training-only importances and render requested figures."""
    sample_X, sample_y = _sample_rows(X, y, seed, MAX_SAMPLE_ROWS)
    images: dict[str, bytes] = {}
    shap_values = None
    transformed = None
    feature_names: list[str] = []
    data: dict[str, Any]
    try:
        data, shap_values, transformed, feature_names, _ = _shap_explanations(
            pipeline, sample_X, task, class_labels, seed
        )
        if data["method"] == "TreeExplainer":
            images["shap_summary.png"] = _make_shap_plot(
                shap_values, transformed, feature_names
            )
    except Exception as error:
        data = _permutation_explanations(pipeline, sample_X, sample_y, task, seed)
        data["fallback_reason"] = f"{type(error).__name__}: {error}"

    original = data["overall"]["original_columns"]
    images["feature_importance.png"] = _make_plot(
        original, title="Global feature importance"
    )
    data["status"] = "completed"
    data["sample_rows"] = len(sample_X)
    data["summary"] = _summary(data)
    result = ExplanationResult(data, images)
    _apply_reliability(result, task, performance, len(class_labels or []))
    if validation_pipeline is not None and cv_splits is not None:
        try:
            validation = _validation_importance(
                validation_pipeline,
                X,
                np.asarray(y),
                task,
                cv_splits,
                seed,
                deadline,
            )
        except Exception as error:
            validation = {
                "status": "skipped",
                "scope": "CV validation folds",
                "reason": f"{type(error).__name__}: {error}",
                "completed_folds": 0,
            }
        _apply_validation_result(result, validation)
    return result


def _make_shap_plot(
    values: np.ndarray, features: np.ndarray, names: list[str]
) -> bytes:
    import matplotlib
    import shap

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_values = values[:, :, 0] if values.shape[2] == 1 else [
        values[:, :, index] for index in range(values.shape[2])
    ]
    shap.summary_plot(
        plot_values,
        features,
        feature_names=names,
        max_display=MAX_PLOT_FEATURES,
        show=False,
    )
    image = BytesIO()
    plt.gcf().set_size_inches(10, 7)
    plt.gcf().tight_layout()
    plt.savefig(image, format="png", dpi=140, bbox_inches="tight")
    plt.close(plt.gcf())
    return image.getvalue()


def _explanation_worker(
    connection: Any,
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    task: str,
    class_labels: list[Any] | None,
    seed: int,
    performance: dict[str, dict[str, float | None]] | None,
) -> None:
    try:
        result = compute_explanations(
            pipeline, X, y, task, class_labels, seed, performance=performance
        )
        connection.send(("ok", result))
    except Exception as error:
        connection.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


def _validation_worker(
    connection: Any,
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    task: str,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    deadline: float | None,
) -> None:
    try:
        result = _validation_importance(
            pipeline, X, y, task, cv_splits, seed, deadline
        )
        connection.send(("ok", result))
    except Exception as error:
        connection.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


def _run_worker(
    target: Any,
    args: tuple[Any, ...],
    time_budget: float | None,
) -> tuple[str, Any]:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=target, args=(sender, *args), daemon=True)
    started = time.monotonic()
    try:
        process.start()
        sender.close()
        while process.is_alive():
            remaining = (
                None
                if time_budget is None
                else time_budget - (time.monotonic() - started)
            )
            if remaining is not None and remaining <= 0:
                process.terminate()
                process.join()
                return "timeout", None
            if receiver.poll(0.05 if remaining is None else min(0.05, remaining)):
                break
        if receiver.poll():
            status, payload = receiver.recv()
            process.join()
            if (
                time_budget is not None
                and time.monotonic() - started > time_budget
            ):
                return "timeout", None
            return status, payload
        process.join()
        return "error", (
            "worker exited without a result "
            f"(exit code {process.exitcode})"
        )
    except Exception as error:
        if process.is_alive():
            process.terminate()
            process.join()
        return "error", f"{type(error).__name__}: {error}"
    finally:
        receiver.close()
        try:
            sender.close()
        except OSError:
            pass


def explain_pipeline(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    task: str,
    class_labels: list[Any] | None = None,
    *,
    seed: int = 0,
    time_budget: float | None = DEFAULT_TIME_BUDGET,
    performance: dict[str, dict[str, float | None]] | None = None,
    validation_pipeline: Pipeline | None = None,
    cv_splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> ExplanationResult:
    """Run explanation work with a hard process-level wall-time limit."""
    if time_budget is not None and time_budget < 0:
        raise ValueError("time_budget must be non-negative or None.")
    if time_budget == 0:
        return _skipped("Explanation time budget is zero.")

    started = time.monotonic()
    status, payload = _run_worker(
        _explanation_worker,
        (pipeline, X, np.asarray(y), task, class_labels, seed, performance),
        time_budget,
    )
    if status != "ok":
        if status == "timeout":
            return _skipped(
                f"Explanation exceeded the {time_budget:g}-second time budget."
            )
        return _skipped(f"Explanation failed: {payload}")

    result: ExplanationResult = payload
    if validation_pipeline is None or cv_splits is None:
        return result
    remaining = (
        None
        if time_budget is None
        else time_budget - (time.monotonic() - started)
    )
    if remaining is not None and remaining <= 0:
        return _apply_validation_result(
            result,
            {
                "status": "skipped",
                "scope": "CV validation folds",
                "reason": "Explanation time budget exhausted before validation importance.",
                "completed_folds": 0,
            },
        )
    deadline = None if remaining is None else time.monotonic() + remaining
    validation_status, validation = _run_worker(
        _validation_worker,
        (
            validation_pipeline,
            X,
            np.asarray(y),
            task,
            cv_splits,
            seed,
            deadline,
        ),
        remaining,
    )
    if validation_status == "timeout":
        validation = {
            "status": "skipped",
            "scope": "CV validation folds",
            "reason": "Explanation time budget exhausted during validation importance.",
            "completed_folds": 0,
        }
    elif validation_status != "ok":
        validation = {
            "status": "skipped",
            "scope": "CV validation folds",
            "reason": f"Validation importance failed: {validation}",
            "completed_folds": 0,
        }
    return _apply_validation_result(result, validation)


def _skipped(reason: str) -> ExplanationResult:
    return ExplanationResult(
        {"status": "skipped", "reason": reason, "summary": f"Explanations skipped: {reason}"}
    )


def _model_and_features(
    pipeline: Pipeline, raw: pd.DataFrame
) -> tuple[Any, np.ndarray, list[str], list[list[str]]]:
    steps = pipeline.named_steps
    if "features" not in steps or "model" not in steps:
        raise ValueError("Expected a fitted AutoPilot pipeline.")
    transformed = steps["features"].transform(steps["clean"].transform(raw))
    transformed = np.asarray(transformed, dtype=float)
    names = _feature_names(steps["features"], transformed.shape[1])
    return steps["model"], transformed, names, _feature_sources(pipeline, names)


def explain_row(
    pipeline: Pipeline,
    raw_row: pd.DataFrame | pd.Series,
    background: pd.DataFrame | None = None,
    *,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Return local contributions for one raw row, ranked by absolute size.

    Pass training rows as ``background`` for reference-based SHAP explanations.
    Without them, TreeExplainer uses its path-dependent reference, linear SHAP
    uses a zero-valued transformed reference, and model-agnostic fallback uses
    a missing-value raw row.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least one.")
    row = raw_row.to_frame().T if isinstance(raw_row, pd.Series) else raw_row.copy()
    if len(row) != 1:
        raise ValueError("raw_row must contain exactly one row.")
    full_model = pipeline.named_steps["model"]
    is_ensemble = not isinstance(full_model, Pipeline)
    if is_ensemble:
        estimator = full_model
        transformed = np.empty((1, 0))
        names: list[str] = []
        sources: list[list[str]] = []
    else:
        estimator, transformed, names, sources = _model_and_features(pipeline, row)
    is_regression = (
        getattr(estimator, "_estimator_type", None) == "regressor"
        or getattr(estimator, "task", None) == "regression"
    )

    method = "TreeExplainer" if _is_tree_estimator(estimator) else "LinearExplainer"
    fallback_reason = ""
    feature_rows: list[dict[str, Any]] = []
    if not is_ensemble and (
        _is_tree_estimator(estimator) or isinstance(estimator, _LINEAR_ESTIMATORS)
    ):
        try:
            import shap

            if _is_tree_estimator(estimator):
                explainer = shap.TreeExplainer(estimator)
            else:
                if background is None:
                    reference = np.zeros((1, transformed.shape[1]), dtype=float)
                else:
                    _, reference, _, _ = _model_and_features(pipeline, background)
                    reference = reference[:MAX_BACKGROUND_ROWS]
                explainer = shap.LinearExplainer(estimator, reference)
            local_values = _normalise_shap_values(
                explainer(transformed).values, 1, transformed.shape[1]
            )[0]
            output_index = 0
            if (
                not is_regression
                and local_values.ndim > 1
                and local_values.shape[1] > 1
            ):
                predicted_class = estimator.predict(transformed)[0]
                classes = np.asarray(getattr(estimator, "classes_", []))
                matching = np.flatnonzero(classes == predicted_class)
                output_index = int(matching[0]) if len(matching) else 0
            contributions = (
                local_values
                if local_values.ndim == 1
                else local_values[:, output_index]
            )
            feature_rows = [
                {"name": name, "importance": float(value), "sources": source}
                for name, value, source in zip(names, contributions, sources)
            ]
        except Exception as error:
            fallback_reason = f"{type(error).__name__}: {error}"
            feature_rows = []

    if not feature_rows:
        method = "single-feature raw-column ablation"

        def prediction_value(raw: pd.DataFrame) -> float:
            if not is_regression and hasattr(pipeline, "predict_proba"):
                probabilities = np.asarray(pipeline.predict_proba(raw))
                predicted_class = int(np.asarray(pipeline.predict(raw)).reshape(-1)[0])
                column = min(max(predicted_class, 0), probabilities.shape[1] - 1)
                return float(probabilities[0, column])
            return float(np.asarray(pipeline.predict(raw)).reshape(-1)[0])

        base_row = row.copy()
        for column in base_row.columns:
            base_row.loc[:, column] = np.nan
        baseline_value = prediction_value(base_row)
        feature_rows = []
        for column in row.columns:
            changed = base_row.copy()
            changed.loc[:, column] = row.iloc[0][column]
            value = prediction_value(changed) - baseline_value
            feature_rows.append(
                {"name": str(column), "importance": value, "sources": [str(column)]}
            )

    original_values: dict[str, float] = {}
    for feature in feature_rows:
        feature_sources = feature["sources"]
        if not feature_sources:
            continue
        divided = feature["importance"] / len(feature_sources)
        for source in feature_sources:
            original_values[source] = original_values.get(source, 0.0) + divided
    ranked = sorted(
        (
            {
                "name": name,
                "contribution": value,
                "method": method,
                **({"fallback_reason": fallback_reason} if fallback_reason else {}),
            }
            for name, value in original_values.items()
        ),
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )
    return ranked[:top_k]
