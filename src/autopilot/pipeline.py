"""Build, evaluate, export and reload one scikit-learn Pipeline per dataset.

The pipeline is ``clean -> features -> model`` and takes *raw* table rows, so
cross-validation refits every learnt step on each training fold, and the
exported file can score new rows exactly as they appear in the source table.
"""

from __future__ import annotations

import json
import platform
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.autopilot.clean import TableCleaner, build_preprocessor
from src.autopilot.features import FeatureConfig
from src.autopilot.inspect import DatasetReport

FORMAT_VERSION = 1


def build_pipeline(
    report: DatasetReport,
    model: Any | None = None,
    config: FeatureConfig | None = None,
) -> Pipeline:
    """Return an unfitted Pipeline from raw feature rows to predictions.

    Fit it on the rows returned by ``split_xy``. Without a ``model`` it ends
    after feature engineering. ``config`` defaults to all engineered features
    without scaling; use ``FeatureConfig.for_family("linear")`` for models that
    need scaling.
    """
    steps: list[tuple[str, Any]] = [
        ("clean", TableCleaner.from_report(report)),
        ("features", build_preprocessor(report, config=config or FeatureConfig())),
    ]
    if model is not None:
        steps.append(("model", model))
    return Pipeline(steps)


def make_cv(task: str, folds: int = 5, seed: int = 0) -> KFold | StratifiedKFold:
    """Shuffled K-fold, stratified by class for classification."""
    splitter = KFold if task == "regression" else StratifiedKFold
    return splitter(folds, shuffle=True, random_state=seed)


def evaluate_pipeline(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    task: str,
    folds: int = 5,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Cross-validate with the metrics for the task; higher is better for r2 and AUC."""
    cv = make_cv(task, folds, seed)
    if task == "regression":
        scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error"}
    else:
        scoring = {"roc_auc": "roc_auc" if task == "binary" else "roc_auc_ovr_weighted",
                   "balanced_accuracy": "balanced_accuracy"}
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, error_score="raise")
    return {name: -scores[f"test_{name}"] if name == "rmse" else scores[f"test_{name}"]
            for name in scoring}


def data_fingerprint(X: pd.DataFrame, y: np.ndarray) -> str:
    """Order-sensitive hash of the training data, to check a rerun used the same rows."""
    frame = X.astype(str).assign(__target__=np.asarray(y).astype(str))
    return joblib.hash(pd.util.hash_pandas_object(frame, index=False).to_numpy(), hash_name="sha1")


def _versions() -> dict[str, str]:
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__}


@dataclass
class PipelineBundle:
    """A fitted pipeline together with what is needed to use and reproduce it."""

    pipeline: Pipeline
    metadata: dict[str, Any]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict raw rows; classification returns the original class labels."""
        predicted = np.ravel(self.pipeline.predict(df))  # CatBoost returns a column for multiclass
        classes = self.metadata["classes"]
        return predicted if classes is None else np.array(classes)[predicted.astype(int)]

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return one probability column per original class label."""
        classes = self.metadata["classes"]
        if classes is None:
            raise ValueError("predict_proba is only available for classification.")
        columns = [classes[int(i)] for i in self.pipeline.classes_]
        return pd.DataFrame(self.pipeline.predict_proba(df), columns=columns, index=df.index)


def save_pipeline(
    path: str | Path,
    pipeline: Pipeline,
    report: DatasetReport,
    target_info: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    config: FeatureConfig | dict[str, FeatureConfig] | None = None,
    scores: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write a fitted pipeline to ``path`` (.joblib) plus a readable .json description.

    ``X`` and ``y`` are the training data from ``split_xy``. For an ensemble,
    ``config`` maps each member to its own settings. Returns both paths.
    """
    path = Path(path)
    if path.suffix != ".joblib":
        raise ValueError("Pipeline path must end in .joblib")
    config = config or FeatureConfig()
    settings = (config.to_dict() if isinstance(config, FeatureConfig)
                else {name: member.to_dict() for name, member in config.items()})
    steps = pipeline.named_steps
    members = (dict(steps["model"].fitted_) if "features" not in steps
               else {None: pipeline})
    engineered = {name: [str(n) for n in member.named_steps["features"].get_feature_names_out()]
                  for name, member in members.items()}
    metadata = {
        "format_version": FORMAT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": report.target,
        "task": report.task,
        "classes": target_info["classes"],
        "columns": [{"name": n, "kind": k, "dayfirst": d}
                    for n, k, d in pipeline.named_steps["clean"].columns],
        "dropped_columns": {c.name: c.reason for c in report.dropped()},
        "feature_config": settings,
        "engineered_features": engineered.get(None, engineered),
        "model": repr(pipeline.named_steps["model"]) if "model" in pipeline.named_steps else None,
        "cv_scores": {k: [float(v) for v in values] for k, values in (scores or {}).items()},
        "n_training_rows": int(len(X)),
        "training_data_sha1": data_fingerprint(X, y),
        "versions": _versions(),
    }
    description = json.dumps(metadata, indent=2, ensure_ascii=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, path)
    json_path = path.with_suffix(".json")
    json_path.write_text(description, encoding="utf-8")
    return path, json_path


def load_pipeline(path: str | Path) -> PipelineBundle:
    """Reload an exported pipeline.

    Joblib files can run code when opened: only load files you created or trust.
    """
    payload = joblib.load(path)
    if not isinstance(payload, dict) or set(payload) != {"pipeline", "metadata"}:
        raise ValueError(f"{path} is not an AutoPilot pipeline file.")
    metadata = payload["metadata"]
    if metadata["format_version"] != FORMAT_VERSION:
        raise ValueError(f"Unsupported pipeline format {metadata['format_version']}.")
    current = _versions()
    changed = [f"{name} {old} -> {current[name]}" for name, old in metadata["versions"].items()
               if name != "python" and current[name] != old]
    if changed:
        warnings.warn("Library versions differ from when the pipeline was saved: "
                      + ", ".join(changed), stacklevel=2)
    return PipelineBundle(payload["pipeline"], metadata)
