"""Optional MLflow tracking for completed AutoPilot runs."""

from __future__ import annotations

import json
import os
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACKING_URI = "sqlite:///runtime/mlflow.db"
EXPERIMENT_NAME = "autopilot"


def resolve_tracking_uri(tracking_uri: str) -> str:
    if tracking_uri.startswith("sqlite:///runtime/"):
        relative = tracking_uri[len("sqlite:///"):]
        path = Path(relative)
        path = PROJECT_ROOT / path
        return f"sqlite:///{path.as_posix()}"
    return tracking_uri


def resolve_artifact_location() -> str:
    return (PROJECT_ROOT / "runtime" / "mlartifacts").as_uri()


def is_mlflow_enabled(tracking_uri: str | None = None) -> bool:
    return bool(tracking_uri or os.getenv("AUTOPILOT_MLFLOW_TRACKING_URI"))


def _skops_trusted_types(pipeline: Any) -> list[str] | None:
    """Return safe skops trusted types, or None if model logging should be skipped."""
    try:
        import skops.io

        buffer = BytesIO()
        skops.io.dump(pipeline, buffer)
        untrusted = skops.io.get_untrusted_types(data=buffer.getvalue())
    except Exception as error:
        warnings.warn(
            f"MLflow model logging skipped: could not inspect pipeline types: {error}",
            RuntimeWarning,
        )
        return None

    unsafe = [
        type_name
        for type_name in untrusted
        if not (
            type_name.startswith("src.autopilot.")
            or type_name.startswith("sklearn.")
            or type_name.startswith("numpy.")
            or type_name.startswith("scipy.")
        )
    ]
    if unsafe:
        warnings.warn(
            "MLflow model logging skipped: pipeline contains untrusted types outside "
            f"src.autopilot.*, sklearn.*, numpy.*, and scipy.*: {unsafe}",
            RuntimeWarning,
        )
        return None
    return list(untrusted)


def log_run(
    run_dir: str | Path,
    result: Any,
    *,
    dataset_name: str,
    tracking_uri: str | None = None,
) -> dict[str, Any] | None:
    """Log a completed AutoPilot run, warning and returning None on failure."""
    if not is_mlflow_enabled(tracking_uri):
        return None

    run_dir = Path(run_dir)
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        uri = resolve_tracking_uri(
            tracking_uri or os.getenv("AUTOPILOT_MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
        )
        mlflow.set_tracking_uri(uri)

        client = MlflowClient(tracking_uri=uri)
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        if experiment is None:
            experiment_id = client.create_experiment(
                EXPERIMENT_NAME,
                artifact_location=resolve_artifact_location(),
            )
        else:
            experiment_id = experiment.experiment_id

        details = result.details
        search_options = details.get("search_options") or {}
        data_hash = ""
        pipeline_path = run_dir / "pipeline.json"
        if pipeline_path.is_file():
            pipeline_metadata = json.loads(pipeline_path.read_text(encoding="utf-8"))
            data_hash = str(pipeline_metadata.get("training_data_sha1", ""))

        dataset_stem = Path(dataset_name).stem or "dataset"
        model_name = f"autopilot-{dataset_stem}"
        mlflow_params = {
            "seed": int(details.get("seed", 0)),
            "max_trials": int(search_options.get("max_trials", 0)),
            "task": str(details.get("task", "")),
            "target": str(details.get("target", "")),
            "options": json.dumps(search_options, sort_keys=True, default=str),
        }

        metrics: dict[str, float] = {}
        for section in ("cv", "test"):
            values = details.get(section) or {}
            if isinstance(values, dict):
                for name, value in values.items():
                    if isinstance(value, (int, float)):
                        metrics[f"{section}_{name}"] = float(value)

        tags = {
            "task": str(details.get("task", "")),
            "target": str(details.get("target", "")),
            "seed": str(details.get("seed", 0)),
            "data_hash": data_hash,
        }

        with mlflow.start_run(experiment_id=experiment_id) as active_run:
            mlflow.log_params(mlflow_params)
            mlflow.log_metrics(metrics)
            mlflow.set_tags(tags)

            for filename in ("report.html", "leaderboard.csv", "run.json"):
                artifact = run_dir / filename
                if artifact.is_file():
                    mlflow.log_artifact(str(artifact), artifact_path="artifacts")

            trusted_types = _skops_trusted_types(result.pipeline)
            model_info = None
            if trusted_types is not None:
                model_info = mlflow.sklearn.log_model(
                    result.pipeline,
                    name="model",
                    registered_model_name=model_name,
                    serialization_format="skops",
                    skops_trusted_types=trusted_types,
                    metadata={"data_hash": data_hash},
                )

        registered_version = getattr(model_info, "registered_model_version", None)
        metadata = {
            "run_id": active_run.info.run_id,
            "registered_model_name": model_name,
            "registered_model_version": (
                str(registered_version) if registered_version is not None else None
            ),
        }
        (run_dir / "mlflow.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return metadata
    except Exception as error:  # noqa: BLE001 - tracking must never fail the run
        warnings.warn(
            f"MLflow tracking failed; the AutoPilot run will continue normally: {error}",
            RuntimeWarning,
        )
        return None
