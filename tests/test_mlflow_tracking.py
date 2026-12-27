from __future__ import annotations

import json
import os
from types import SimpleNamespace

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from mlflow.tracking import MlflowClient

from src.autopilot import run_automl
from src.autopilot.mlflow_tracking import is_mlflow_enabled, log_run


def _result() -> SimpleNamespace:
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", LogisticRegression()),
        ]
    )
    details = {
        "seed": 7,
        "target": "target",
        "task": "binary",
        "search_options": {"max_trials": 1, "warm_start": False},
        "cv": {"roc_auc": 0.81, "balanced_accuracy": 0.73},
        "test": {"roc_auc": 0.79, "balanced_accuracy": 0.71},
    }
    return SimpleNamespace(pipeline=pipeline, details=details)


def test_mlflow_tracking_disabled_does_not_write_metadata(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOPILOT_MLFLOW_TRACKING_URI", raising=False)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    assert is_mlflow_enabled() is False
    assert log_run(run_dir, _result(), dataset_name="customers.csv") is None
    assert not (run_dir / "mlflow.json").exists()


def test_mlflow_tracking_enabled_with_temporary_sqlite(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "pipeline.json").write_text(
        json.dumps({"training_data_sha1": "abc123"}),
        encoding="utf-8",
    )
    (run_dir / "leaderboard.csv").write_text("model,score\nlinear,0.8\n", encoding="utf-8")
    (run_dir / "run.json").write_text(json.dumps(_result().details), encoding="utf-8")

    result = _result()
    result.pipeline.fit([[0.0], [1.0]], [0, 1])

    metadata = log_run(
        run_dir,
        result,
        dataset_name="customers.csv",
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
    )

    assert metadata is not None
    assert metadata["run_id"]
    assert metadata["registered_model_name"] == "autopilot-customers"
    assert metadata["registered_model_version"]
    assert json.loads((run_dir / "mlflow.json").read_text(encoding="utf-8")) == metadata


def test_real_autopilot_pipeline_registers_and_loads(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")

    rng = np.random.default_rng(17)
    frame = pd.DataFrame(
        {
            "x1": rng.normal(size=60),
            "x2": rng.normal(size=60),
        }
    )
    frame["target"] = 2.0 * frame["x1"] - frame["x2"] + rng.normal(scale=0.2, size=60)

    result = run_automl(
        frame,
        "target",
        "regression",
        seed=0,
        max_trials=1,
        time_budget=5,
        explain=False,
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    result.save(run_dir)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    metadata = log_run(
        run_dir,
        result,
        dataset_name="03_regression_diabetes.csv",
        tracking_uri=tracking_uri,
    )

    assert metadata is not None
    assert (run_dir / "mlflow.json").is_file()
    assert metadata["registered_model_version"]
    assert metadata["registered_model_name"] == "autopilot-03_regression_diabetes"

    client = MlflowClient(tracking_uri=tracking_uri)
    version = client.get_model_version(
        metadata["registered_model_name"],
        metadata["registered_model_version"],
    )
    assert version.name == metadata["registered_model_name"]

    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    loaded = mlflow.sklearn.load_model(
        f"models:/{metadata['registered_model_name']}/{metadata['registered_model_version']}"
    )
    predictions = loaded.predict(frame[["x1", "x2"]].iloc[:5])
    assert len(predictions) == 5
