"""Task-aware model zoo, metrics, fold-wise evaluation, ensemble and leaderboard.

Evaluation fits everything that is learnt (cleaning, encoding, target-based
features, scaling and the model) on the training part of each fold. The fitted
preprocessing output is kept in ``FoldData`` so that many models can be scored
without repeating it.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, clone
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

from src.autopilot.clean import RemovedRows, TableCleaner
from src.autopilot.features import FeatureConfig
from src.autopilot.inspect import DatasetReport
from src.autopilot.pipeline import build_pipeline, make_cv

N_JOBS = min(6, os.cpu_count() or 1)   # the v1 setting, or fewer on small machines
LARGE_TABLE_ROWS = 20_000              # above this, use histogram gradient boosting
MIN_IMPROVEMENT = 0.001                # an ensemble must beat the best model by this much


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Metric:
    """A score computed from class probabilities or regression predictions."""

    name: str
    higher_is_better: bool
    score: Callable[[np.ndarray, np.ndarray], float]

    def best_first(self, value: float) -> float:
        """Sort key that puts the best score first."""
        return -value if self.higher_is_better else value


ROC_AUC = Metric("roc_auc", True, lambda y, p: roc_auc_score(y, p[:, 1]))
MACRO_F1 = Metric("f1_macro", True, lambda y, p: f1_score(y, p.argmax(axis=1), average="macro"))
BALANCED_ACCURACY = Metric(
    "balanced_accuracy", True, lambda y, p: balanced_accuracy_score(y, p.argmax(axis=1))
)
RMSE = Metric("rmse", False, root_mean_squared_error)
R2 = Metric("r2", True, r2_score)

# The first metric selects models; the second is only reported.
TASK_METRICS: dict[str, tuple[Metric, Metric]] = {
    "binary": (ROC_AUC, BALANCED_ACCURACY),
    "multiclass": (MACRO_F1, BALANCED_ACCURACY),
    "regression": (RMSE, R2),
}


def clearly_better(new: float, old: float, metric: Metric) -> bool:
    """Tell whether ``new`` beats ``old`` by the margin (relative for error metrics)."""
    if metric.higher_is_better:
        return new > old + MIN_IMPROVEMENT
    return new < old * (1 - MIN_IMPROVEMENT)


# --------------------------------------------------------------------------
# Zoo
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ZooModel:
    """A named candidate; ``family`` decides scaling through ``FeatureConfig``."""

    name: str
    family: str  # "linear" or "tree"
    estimator: Any
    feature_config: FeatureConfig | None = None

    @property
    def config(self) -> FeatureConfig:
        return self.feature_config or FeatureConfig.for_family(self.family)


def model_zoo(task: str, seed: int = 0, n_rows: int = 0) -> list[ZooModel]:
    """Return seven unfitted candidates for the task.

    The six v1 classifiers and XGBoost keep the settings of ``src/zoo.py``.
    Regression uses the matching regressors, with ridge for logistic regression.
    """
    if task not in TASK_METRICS:
        raise ValueError(f"task must be one of {sorted(TASK_METRICS)}")
    regression = task == "regression"

    def pick(classifier: Any, regressor: Any) -> Any:
        return regressor if regression else classifier

    boosting = pick(GradientBoostingClassifier, GradientBoostingRegressor)
    if n_rows > LARGE_TABLE_ROWS:
        boosting = pick(HistGradientBoostingClassifier, HistGradientBoostingRegressor)
    forest = {"random_state": seed, "n_jobs": N_JOBS}
    xgboost_extra = {} if regression else {
        "eval_metric": "logloss" if task == "binary" else "mlogloss"
    }
    linear = (ZooModel("ridge", "linear", Ridge(random_state=seed)) if regression else
              ZooModel("logistic_regression", "linear",
                       LogisticRegression(max_iter=1000, random_state=seed)))
    return [
        linear,
        ZooModel("random_forest", "tree",
                 pick(RandomForestClassifier, RandomForestRegressor)(**forest)),
        ZooModel("extra_trees", "tree", pick(ExtraTreesClassifier, ExtraTreesRegressor)(**forest)),
        ZooModel("gradient_boosting", "tree", boosting(random_state=seed)),
        ZooModel("xgboost", "tree", pick(XGBClassifier, XGBRegressor)(**forest, **xgboost_extra)),
        ZooModel("lightgbm", "tree",
                 pick(LGBMClassifier, LGBMRegressor)(**forest, verbosity=-1)),
        ZooModel("catboost", "tree", pick(CatBoostClassifier, CatBoostRegressor)(
            random_seed=seed, verbose=False, thread_count=N_JOBS, allow_writing_files=False)),
    ]


# --------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------
def predict_scores(model: Any, X: Any, task: str) -> np.ndarray:
    """Class probabilities for classification, plain predictions for regression."""
    return np.ravel(model.predict(X)) if task == "regression" else model.predict_proba(X)


class FoldData:
    """Preprocessed train/validation matrices for each fold and feature setting.

    For every fold, a fresh cleaning and feature pipeline is fitted on that
    fold's training rows only, including the steps that look at the target
    (interaction choice and target encoding).
    """

    def __init__(self, report: DatasetReport, X: pd.DataFrame, y: np.ndarray,
                 folds: int = 5, seed: int = 0):
        self.report, self.X, self.y = report, X, y
        self.splits = list(make_cv(report.task, folds, seed).split(X, y))
        self._cache: dict[FeatureConfig, list[tuple[np.ndarray, np.ndarray]]] = {}

    def matrices(self, config: FeatureConfig) -> list[tuple[np.ndarray, np.ndarray]]:
        if config not in self._cache:
            self._cache[config] = [
                self._prepare(config, train, valid) for train, valid in self.splits
            ]
        return self._cache[config]

    def _prepare(self, config: FeatureConfig, train: np.ndarray,
                 valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        features = build_pipeline(self.report, config=config)
        fitted = features.fit_transform(self.X.iloc[train], self.y[train])
        return fitted, features.transform(self.X.iloc[valid])


@dataclass
class CVResult:
    """Fold scores and out-of-fold predictions for one configured model."""

    model: ZooModel
    scores: list[float]
    secondary: list[float]
    predictions: list[np.ndarray]
    fit_seconds: float  # mean time to fit the model on one fold

    @property
    def mean(self) -> float:
        return float(np.mean(self.scores))

    @property
    def std(self) -> float:
        return float(np.std(self.scores))


def cross_validate_model(
    model: ZooModel, data: FoldData, before_fold: Callable[[], None] | None = None
) -> CVResult:
    """Score a model on every fold. ``before_fold`` may raise to stop early."""
    task = data.report.task
    predictions, seconds = [], []
    for (X_train, X_valid), (train, _) in zip(data.matrices(model.config), data.splits):
        if before_fold is not None:
            before_fold()
        estimator = clone(model.estimator)
        start = time.perf_counter()
        estimator.fit(X_train, data.y[train])
        seconds.append(time.perf_counter() - start)
        predictions.append(predict_scores(estimator, X_valid, task))
    return _score_folds(model, data, predictions, float(np.mean(seconds)))


def _score_folds(model: ZooModel, data: FoldData, predictions: list[np.ndarray],
                 seconds: float) -> CVResult:
    primary, secondary = TASK_METRICS[data.report.task]
    truth = [data.y[valid] for _, valid in data.splits]
    result = CVResult(
        model,
        [float(primary.score(y, p)) for y, p in zip(truth, predictions)],
        [float(secondary.score(y, p)) for y, p in zip(truth, predictions)],
        predictions, seconds,
    )
    if not np.isfinite(result.mean):
        raise ValueError("cross-validation score is not finite")
    return result


# --------------------------------------------------------------------------
# Ensemble and final pipeline
# --------------------------------------------------------------------------
class AveragingEnsemble(BaseEstimator):
    """Average the predictions of several (name, pipeline) members."""

    def __init__(self, members: list[tuple[str, Any]], task: str = "binary"):
        self.members = members
        self.task = task

    def fit(self, X, y):
        self.fitted_ = [(name, clone(member).fit(X, y)) for name, member in self.members]
        if self.task != "regression":
            self.classes_ = np.unique(y)
        return self

    def _average(self, X) -> np.ndarray:
        return np.mean([predict_scores(m, X, self.task) for _, m in self.fitted_], axis=0)

    def predict_proba(self, X):
        if self.task == "regression":
            raise AttributeError("predict_proba is not available for regression")
        return self._average(X)

    def predict(self, X):
        average = self._average(X)
        return average if self.task == "regression" else self.classes_[average.argmax(axis=1)]


def average_results(results: list[CVResult], data: FoldData) -> CVResult:
    """Score the averaged out-of-fold predictions of several models."""
    predictions = [np.mean(fold, axis=0) for fold in zip(*(r.predictions for r in results))]
    name = "ensemble(" + " + ".join(r.model.name for r in results) + ")"
    return _score_folds(ZooModel(name, "ensemble", None), data, predictions,
                        sum(r.fit_seconds for r in results))


def final_pipeline(report: DatasetReport, models: list[ZooModel]) -> Pipeline:
    """Unfitted raw-row pipeline for one model, or an averaging ensemble of several."""
    if len(models) == 1:
        return build_pipeline(report, clone(models[0].estimator), models[0].config)
    members = [(m.name, build_pipeline(report, clone(m.estimator), m.config)[1:]) for m in models]
    return Pipeline([("clean", TableCleaner.from_report(report)),
                     ("model", AveragingEnsemble(members, report.task))])


# --------------------------------------------------------------------------
# Leaderboard
# --------------------------------------------------------------------------
@dataclass
class LeaderboardRow:
    """One candidate. Test scores exist only for the selected model."""

    model: str
    stage: str = "default"            # default | tuned | ensemble
    status: str = "ok"                # ok | failed
    cv_mean: float | None = None
    cv_std: float | None = None
    default_cv_mean: float | None = None
    cv_secondary: float | None = None
    fit_seconds: float | None = None
    trials: int = 0
    selected: bool = False
    test_score: float | None = None
    test_secondary: float | None = None
    error: str = ""


@dataclass
class Leaderboard:
    """Ranked candidates plus the facts needed to read them."""

    task: str
    rows: list[LeaderboardRow] = field(default_factory=list)
    removed: RemovedRows = field(default_factory=RemovedRows)
    tuning_summary: str = "Tuning: not run."

    def __post_init__(self) -> None:
        self.metric, self.secondary = TASK_METRICS[self.task]

    def ranked(self) -> list[LeaderboardRow]:
        return sorted(self.rows, key=lambda r: (
            r.cv_mean is None, 0.0 if r.cv_mean is None else self.metric.best_first(r.cv_mean)
        ))

    def to_frame(self) -> pd.DataFrame:
        frame = pd.DataFrame([vars(row) for row in self.ranked()])
        frame.insert(0, "rank", range(1, len(frame) + 1))
        frame.insert(2, "metric", self.metric.name)
        frame.insert(3, "secondary_metric", self.secondary.name)
        return frame

    def to_csv(self, path: str | Path) -> None:
        self.to_frame().to_csv(path, index=False)

    def to_text(self) -> str:
        def number(value: float | None) -> str:
            return "-" if value is None else f"{value:.4g}" if abs(value) >= 100 else f"{value:.4f}"

        better = "higher" if self.metric.higher_is_better else "lower"
        rows = self.ranked()
        width = max([len(r.model) for r in rows] + [5])
        lines = [
            f"LEADERBOARD ({self.task}; {self.metric.name}, {better} is better)",
            f"   {'model':<{width}}  {'stage':<8}  {'CV mean':>9}  {'CV std':>8}  "
            f"{'CV ' + self.secondary.name:>20}  {'fit s':>6}  {'test':>9}",
        ]
        for row in rows:
            mark = "* " if row.selected else "  "
            if row.status != "ok":
                lines.append(f"{mark} {row.model:<{width}}  FAILED: {row.error}")
                continue
            lines.append(
                f"{mark} {row.model:<{width}}  {row.stage:<8}  {number(row.cv_mean):>9}  "
                f"{number(row.cv_std):>8}  {number(row.cv_secondary):>20}  "
                f"{row.fit_seconds:>6.2f}  {number(row.test_score):>9}"
            )
        chosen = next((r for r in rows if r.selected), None)
        if chosen is not None and chosen.test_score is not None:
            lines += ["", f"Selected: {chosen.model}. Test {self.metric.name} "
                          f"{number(chosen.test_score)}, {self.secondary.name} "
                          f"{number(chosen.test_secondary)} (scored once)."]
        return "\n".join(lines + ["", self.tuning_summary, "", self.removed.to_text()])
