"""Process-safe worker entry point and raw table helpers for the API.

Keep this module free of side effects and heavy imports at import time so
``uvicorn --reload`` and Windows ``spawn`` workers start cleanly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.autopilot.api.security import short_error
from src.autopilot.api.store import update_job, utc_now


def read_table_for_predict(path: Path):
    """Read raw rows for prediction without dropping empty rows or needing 2+ columns."""
    import pandas as pd

    from src.autopilot.inspect import _read_csv_robust, normalize_frame

    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        df = _read_csv_robust(path)
    elif suffix in {".xlsx", ".xlsm"}:
        df = pd.read_excel(path, sheet_name=0)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported file type {suffix!r}.")
    if df.empty or df.shape[1] == 0:
        raise ValueError("Uploaded file contains no rows to predict.")
    return normalize_frame(df, drop_empty_rows=False)


def execute_job(
    job_id: str,
    db_path: str,
    dataset_path: str,
    source_file_name: str,
    output_dir: str,
    options: dict[str, Any],
) -> None:
    """Run AutoPilot end-to-end using the same code path as ``scripts/run_autopilot.py``."""
    db = Path(db_path)
    out = Path(output_dir)
    update_job(
        db,
        job_id,
        status="running",
        stage="inspect",
        started_utc=utc_now(),
        error=None,
    )
    try:
        from src.autopilot import load_table, run_automl
        from src.autopilot.report import build_report

        def on_stage(stage: str) -> None:
            update_job(db, job_id, stage=stage)

        df = load_table(dataset_path)
        result = run_automl(
            df,
            options.get("target"),
            options.get("task"),
            seed=int(options["seed"]),
            max_trials=int(options["max_trials"]),
            time_budget=options.get("time_budget"),
            explain=True,
            warm_start=bool(options.get("warm_start", False)),
            planner=bool(options.get("planner", False)),
            on_stage=on_stage,
        )
        result.details["source_file_name"] = source_file_name
        result.save(out)

        use_llm_report = bool(options.get("llm_report", False))
        on_stage("llm report" if use_llm_report else "report")
        build_report(out, llm_report=use_llm_report)

        from src.autopilot.mlflow_tracking import log_run

        log_run(
            out,
            result,
            dataset_name=source_file_name,
        )

        update_job(
            db,
            job_id,
            status="succeeded",
            stage=None,
            finished_utc=utc_now(),
            error=None,
        )
    except Exception as error:  # noqa: BLE001 - worker must record failure cleanly
        update_job(
            db,
            job_id,
            status="failed",
            finished_utc=utc_now(),
            error=short_error(error),
        )
