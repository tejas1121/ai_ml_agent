from __future__ import annotations

import json
from types import SimpleNamespace

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
