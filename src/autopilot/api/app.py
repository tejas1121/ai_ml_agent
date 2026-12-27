"""FastAPI application exposing AutoPilot under ``/api``."""

from __future__ import annotations

import csv
import io
import json
import multiprocessing
import platform
import threading
import uuid
from concurrent.futures import CancelledError, Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import fastapi
import httpx
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from src.autopilot import (
    build_quality_report,
    detect_target,
    detect_task_type,
    load_pipeline,
    load_table,
)
from src.autopilot.api.config import Settings, get_settings
from src.autopilot.api.runner import execute_job, read_table_for_predict
from src.autopilot.api.schemas import (
    ColumnPreview,
    DatasetPreviewResponse,
    HealthResponse,
    JobCreateRequest,
    JobResponse,
    JobResultsResponse,
    OllamaStatus,
)
from src.autopilot.api.security import (
    ensure_within,
    guard_api_output_dir,
    parse_uuid,
    sanitize_json_value,
    save_upload_stream,
    short_error,
    validate_and_sanitize_filename,
)
from src.autopilot.api.store import (
    create_dataset,
    create_job,
    get_dataset,
    get_job,
    init_db,
    list_jobs,
    mark_unfinished_interrupted,
    update_job,
    utc_now,
)
from src.autopilot.automl import prepare_table
from src.autopilot.explain import _reliability_warning
from src.autopilot.inspect import infer_columns
from src.autopilot.report import _summary_warning, deduplicate_run_warnings


def _check_ollama(url: str) -> OllamaStatus:
    try:
        response = httpx.get(f"{url}/api/tags", timeout=1.0)
        return OllamaStatus(reachable=response.status_code == 200, url=url)
    except httpx.HTTPError:
        return OllamaStatus(reachable=False, url=url)


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "fastapi": fastapi.__version__,
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    }


def _read_json_file(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path.name}.")
    return data


def _read_leaderboard_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            row: dict[str, Any] = {}
            for key, value in raw_row.items():
                if value is None or value == "":
                    row[key] = None
                elif key in {"rank", "trials"}:
                    try:
                        row[key] = int(float(value))
                    except ValueError:
                        row[key] = value
                elif key == "selected":
                    row[key] = str(value).strip().casefold() in {"true", "1"}
                elif key in {
                    "cv_mean",
                    "cv_std",
                    "default_cv_mean",
                    "cv_secondary",
                    "fit_seconds",
                    "test_score",
                    "test_secondary",
                }:
                    try:
                        row[key] = sanitize_json_value(float(value))
                    except ValueError:
                        row[key] = None
                else:
                    row[key] = value
            rows.append(row)
    return rows


def _require_succeeded_job(settings: Settings, job_id: str) -> tuple[dict[str, Any], Path]:
    safe_id = parse_uuid(job_id, "Job")
    job = get_job(settings.db_path, safe_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "succeeded":
        raise HTTPException(
            status_code=409,
            detail=f"Job is {job['status']}; results are only available after it succeeds.",
        )
    out_dir = ensure_within(Path(job["output_dir"]), settings.results_dir)
    return job, out_dir


def _job_main_metric(settings: Settings, job: dict[str, Any]) -> dict[str, Any] | None:
    if job.get("status") != "succeeded":
        return None
    try:
        out_dir = ensure_within(Path(job["output_dir"]), settings.results_dir)
        run_path = ensure_within(out_dir / "run.json", settings.results_dir)
        if not run_path.is_file():
            return None
        run_data = _read_json_file(run_path)
    except Exception:  # noqa: BLE001 - list view should stay resilient
        return None
    metric_name = run_data.get("selection_metric")
    test_scores = run_data.get("test")
    if not metric_name or not isinstance(test_scores, dict):
        return None
    return {
        "name": str(metric_name),
        "value": sanitize_json_value(test_scores.get(metric_name)),
    }


def _job_response(settings: Settings, job: dict[str, Any]) -> JobResponse:
    return JobResponse(**job, main_metric=_job_main_metric(settings, job))


def _compute_reliability(
    run_data: dict[str, Any], explanations: dict[str, Any] | None
) -> dict[str, Any]:
    task = str(run_data.get("task") or "")
    classes = run_data.get("classes")
    class_count = len(classes) if isinstance(classes, list) and classes else 2
    performance = None
    if isinstance(explanations, dict):
        performance = explanations.get("reliability_metrics")
    if performance is None:
        cv_scores = run_data.get("cv") if isinstance(run_data.get("cv"), dict) else {}
        test_scores = run_data.get("test") if isinstance(run_data.get("test"), dict) else {}
        performance = {"cv": cv_scores, "test": test_scores}
    warning = _reliability_warning(task, performance, class_count)
    run_with_explanation = dict(run_data)
    if explanations is not None:
        run_with_explanation["explanation"] = explanations
    summary_warning = _summary_warning(run_with_explanation)
    message = summary_warning or warning
    return {"near_chance": bool(message), "message": message or None}


def _build_preview(df: pd.DataFrame, dataset_id: str, filename: str) -> DatasetPreviewResponse:
    # Preview only: do NOT call inspect_dataset (it runs a target-based leakage screen).
    infos = infer_columns(df)
    usable = [
        col for col in df.columns if infos[col].kind in {"numeric", "boolean", "categorical"}
    ]
    target_result = detect_target(df, user_target=None, candidate_columns=usable)
    target_name = target_result.target
    task_result = detect_task_type(
        df[target_name], user_task=None, column_kind=infos[target_name].kind
    )
    quality = build_quality_report(df, target_name, task_result.task_type)
    warnings = list(
        dict.fromkeys([*target_result.warnings, *task_result.warnings, *quality.warnings])
    )
    columns = [
        ColumnPreview(
            name=info.name,
            kind=info.kind,
            dtype=info.dtype,
            missing_frac=float(info.missing_frac),
            n_unique=int(info.n_unique),
            examples=[str(v) for v in info.examples[:5]],
        )
        for info in infos.values()
    ]
    return DatasetPreviewResponse(
        dataset_id=dataset_id,
        filename=filename,
        rows=int(len(df)),
        columns=columns,
        suggested_target=target_name,
        task=task_result.task_type,
        confidence=float(target_result.confidence),
        confidence_level=target_result.confidence_level,
        needs_confirmation=bool(target_result.needs_confirmation),
        quality_warnings=warnings,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build a configured FastAPI app instance."""
    cfg = settings or get_settings()
    cfg.ensure_safe_results_dir()

    pool_lock = threading.Lock()
    state: dict[str, Any] = {"executor": None, "shutting_down": False}

    def _new_executor() -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=cfg.max_workers,
            mp_context=multiprocessing.get_context("spawn"),
        )

    def _get_executor() -> ProcessPoolExecutor:
        with pool_lock:
            executor = state["executor"]
            if executor is None or getattr(executor, "_broken", False):
                if executor is not None:
                    executor.shutdown(wait=False, cancel_futures=False)
                executor = _new_executor()
                state["executor"] = executor
            return executor

    def _recreate_executor() -> None:
        with pool_lock:
            if state["shutting_down"]:
                return
            old = state["executor"]
            if old is not None:
                old.shutdown(wait=False, cancel_futures=False)
            state["executor"] = _new_executor()

    def _make_done_callback(job_id: str):
        def _on_done(future: Future[Any]) -> None:
            try:
                future.result()
            except (CancelledError, KeyboardInterrupt, SystemExit):
                update_job(
                    cfg.db_path,
                    job_id,
                    status="interrupted",
                    finished_utc=utc_now(),
                    error="Server shut down before job completed.",
                    only_if_active=True,
                )
            except BrokenProcessPool:
                if state["shutting_down"]:
                    update_job(
                        cfg.db_path,
                        job_id,
                        status="interrupted",
                        finished_utc=utc_now(),
                        error="Server shut down before job completed.",
                        only_if_active=True,
                    )
                else:
                    update_job(
                        cfg.db_path,
                        job_id,
                        status="failed",
                        finished_utc=utc_now(),
                        error="Worker process crashed unexpectedly.",
                        only_if_active=True,
                    )
                    _recreate_executor()
            except BaseException as error:  # noqa: BLE001 - prevent Thread-1 traceback on shutdown
                is_shutdown = state["shutting_down"]
                update_job(
                    cfg.db_path,
                    job_id,
                    status="interrupted" if is_shutdown else "failed",
                    finished_utc=utc_now(),
                    error=(
                        "Server shut down before job completed."
                        if is_shutdown
                        else short_error(error)
                    ),
                    only_if_active=True,
                )
            else:
                # Guard against silent exit that left status running/queued.
                update_job(
                    cfg.db_path,
                    job_id,
                    status="failed",
                    finished_utc=utc_now(),
                    error="Worker finished without recording a final status.",
                    only_if_active=True,
                )

        return _on_done

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        cfg.upload_dir.mkdir(parents=True, exist_ok=True)
        cfg.results_dir.mkdir(parents=True, exist_ok=True)
        init_db(cfg.db_path)
        mark_unfinished_interrupted(cfg.db_path)
        state["shutting_down"] = False
        if not cfg.in_process:
            with pool_lock:
                state["executor"] = _new_executor()
        try:
            yield
        finally:
            state["shutting_down"] = True
            with pool_lock:
                executor = state["executor"]
                state["executor"] = None
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            mark_unfinished_interrupted(cfg.db_path)

    app = FastAPI(
        title="TabAgent AutoPilot API",
        version="0.1.0",
        docs_url="/docs",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, _exc: Exception):
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            versions=_runtime_versions(),
            ollama=_check_ollama(cfg.ollama_url),
        )

    @app.post("/api/datasets", response_model=DatasetPreviewResponse, status_code=201)
    async def upload_dataset(file: UploadFile = File(...)) -> DatasetPreviewResponse:
        safe_name, extension = validate_and_sanitize_filename(file.filename)
        dataset_id = str(uuid.uuid4())
        stored_path = ensure_within(
            cfg.upload_dir / f"{dataset_id}{extension}", cfg.upload_dir
        )
        size_bytes = await save_upload_stream(file, stored_path, cfg.max_upload_bytes)
        try:
            df = load_table(stored_path)
            if df.empty:
                raise ValueError("Uploaded dataset contains no usable rows.")
            preview = _build_preview(df, dataset_id, safe_name)
        except Exception as error:  # noqa: BLE001 - return clean 400 on corrupt/unusable file
            stored_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail=f"Could not read dataset: {short_error(error)}",
            ) from error

        create_dataset(
            cfg.db_path,
            dataset_id=dataset_id,
            filename=safe_name,
            stored_path=stored_path,
            extension=extension,
            size_bytes=size_bytes,
            columns=[col.name for col in preview.columns],
        )
        return preview

    @app.post("/api/jobs", response_model=JobResponse, status_code=202)
    def start_job(payload: JobCreateRequest) -> JobResponse:
        dataset_id = parse_uuid(payload.dataset_id, "Dataset")
        dataset = get_dataset(cfg.db_path, dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        if payload.target is not None and payload.target not in dataset["columns"]:
            raise HTTPException(
                status_code=400,
                detail=f"Target column {payload.target!r} not found in dataset.",
            )

        dataset_path = ensure_within(Path(dataset["stored_path"]), cfg.upload_dir)
        if not dataset_path.is_file():
            raise HTTPException(status_code=404, detail="Uploaded dataset file is missing.")

        try:
            prepare_table(
                load_table(dataset_path),
                target=payload.target,
                task=payload.task,
            )
        except (ValueError, KeyError, TypeError) as error:
            raise HTTPException(status_code=400, detail=short_error(error)) from error

        job_id = str(uuid.uuid4())
        output_dir = ensure_within(cfg.results_dir / job_id, cfg.results_dir)
        guard_api_output_dir(output_dir, cfg.project_root)

        options = {
            "target": payload.target,
            "task": payload.task,
            "max_trials": payload.max_trials,
            "time_budget": payload.time_budget,
            "seed": payload.seed,
            "warm_start": payload.warm_start,
            "planner": payload.planner,
            "llm_report": payload.llm_report,
        }
        job = create_job(
            cfg.db_path,
            job_id=job_id,
            dataset_id=dataset_id,
            source_file_name=dataset["filename"],
            options=options,
            output_dir=output_dir,
        )

        args = (
            job_id,
            str(cfg.db_path),
            str(dataset_path),
            dataset["filename"],
            str(output_dir),
            options,
        )
        if cfg.in_process:
            execute_job(*args)
            refreshed = get_job(cfg.db_path, job_id)
            return _job_response(cfg, refreshed or job)

        try:
            executor = _get_executor()
            future = executor.submit(execute_job, *args)
        except BrokenProcessPool:
            _recreate_executor()
            executor = _get_executor()
            future = executor.submit(execute_job, *args)
        except Exception as error:  # noqa: BLE001 - never leave job stuck queued
            update_job(
                cfg.db_path,
                job_id,
                status="failed",
                finished_utc=utc_now(),
                error=short_error(error),
            )
            raise HTTPException(
                status_code=500, detail="Could not schedule job."
            ) from error
        future.add_done_callback(_make_done_callback(job_id))
        return JobResponse(**job)

    @app.get("/api/jobs", response_model=list[JobResponse])
    def get_all_jobs() -> list[JobResponse]:
        return [_job_response(cfg, job) for job in list_jobs(cfg.db_path)]

    @app.get("/api/jobs/{job_id}", response_model=JobResponse)
    def get_single_job(job_id: str) -> JobResponse:
        safe_id = parse_uuid(job_id, "Job")
        job = get_job(cfg.db_path, safe_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return _job_response(cfg, job)

    @app.get("/api/jobs/{job_id}/results", response_model=JobResultsResponse)
    def get_job_results(job_id: str) -> JobResultsResponse:
        job, out_dir = _require_succeeded_job(cfg, job_id)
        run_path = ensure_within(out_dir / "run.json", cfg.results_dir)
        if not run_path.is_file():
            raise HTTPException(status_code=404, detail="Run results not found.")
        run_data = _read_json_file(run_path)

        explanations_path = ensure_within(out_dir / "explanations.json", cfg.results_dir)
        if explanations_path.is_file():
            explanations = _read_json_file(explanations_path)
        else:
            explanations = run_data.get("explanation")

        leaderboard = _read_leaderboard_rows(
            ensure_within(out_dir / "leaderboard.csv", cfg.results_dir)
        )
        metrics = {
            "selection_metric": run_data.get("selection_metric"),
            "cv": run_data.get("cv"),
            "test": run_data.get("test"),
        }
        payload = {
            "job_id": job["job_id"],
            "source_file_name": run_data.get("source_file_name") or job["source_file_name"],
            "target": run_data.get("target"),
            "task": run_data.get("task"),
            "selected": run_data.get("selected"),
            "metrics": metrics,
            "reliability": _compute_reliability(run_data, explanations),
            "leaderboard": leaderboard,
            "tuning": run_data.get("tuning") or [],
            "ensemble": run_data.get("ensemble"),
            "explanations": explanations,
            "warnings": deduplicate_run_warnings(run_data),
            "dropped_columns": run_data.get("columns_dropped") or {},
            "rows_received": run_data.get("rows_received"),
            "train_rows": run_data.get("train_rows"),
            "test_rows": run_data.get("test_rows"),
            "seconds": run_data.get("seconds"),
            "reproducible_from_seed": run_data.get("reproducible_from_seed"),
            "planner": (
                run_data.get("planner")
                if isinstance(run_data.get("planner"), dict)
                else None
            ),
            "warm_start": (
                run_data.get("warm_start")
                if isinstance(run_data.get("warm_start"), dict)
                else None
            ),
            "llm_report": None,
            "mlflow_run_id": None,
            "mlflow_model_name": None,
            "mlflow_model_version": None,
        }
        mlflow_status_path = ensure_within(out_dir / "mlflow.json", cfg.results_dir)
        if mlflow_status_path.is_file():
            try:
                mlflow_status = _read_json_file(mlflow_status_path)
                if isinstance(mlflow_status, dict):
                    payload["mlflow_run_id"] = mlflow_status.get("run_id")
                    payload["mlflow_model_name"] = mlflow_status.get("registered_model_name")
                    payload["mlflow_model_version"] = mlflow_status.get(
                        "registered_model_version"
                    )
            except (OSError, json.JSONDecodeError, ValueError):
                pass
        report_status_path = ensure_within(
            out_dir / "report_status.json", cfg.results_dir
        )
        if report_status_path.is_file():
            try:
                report_status = _read_json_file(report_status_path)
                if (
                    isinstance(report_status, dict)
                    and "requested" in report_status
                    and "used" in report_status
                ):
                    payload["llm_report"] = sanitize_json_value(
                        {
                            "requested": bool(report_status.get("requested")),
                            "used": bool(report_status.get("used")),
                            "fallback_reason": report_status.get("fallback_reason"),
                        }
                    )
            except (OSError, json.JSONDecodeError, ValueError):
                payload["llm_report"] = None
        return JobResultsResponse(**sanitize_json_value(payload))

    @app.get("/api/jobs/{job_id}/report")
    def get_job_report(job_id: str) -> FileResponse:
        _job, out_dir = _require_succeeded_job(cfg, job_id)
        report_path = ensure_within(out_dir / "report.html", cfg.results_dir)
        if not report_path.is_file():
            raise HTTPException(status_code=404, detail="Report file not found.")
        return FileResponse(report_path, media_type="text/html; charset=utf-8")

    @app.get("/api/jobs/{job_id}/model")
    def download_job_model(job_id: str) -> FileResponse:
        job, out_dir = _require_succeeded_job(cfg, job_id)
        model_path = ensure_within(out_dir / "pipeline.joblib", cfg.results_dir)
        if not model_path.is_file():
            raise HTTPException(status_code=404, detail="Model file not found.")
        return FileResponse(
            model_path,
            media_type="application/octet-stream",
            filename=f"pipeline_{job['job_id']}.joblib",
        )

    @app.post("/api/jobs/{job_id}/predict")
    async def predict_with_job(
        job_id: str, file: UploadFile = File(...)
    ) -> StreamingResponse:
        job, out_dir = _require_succeeded_job(cfg, job_id)
        model_path = ensure_within(out_dir / "pipeline.joblib", cfg.results_dir)
        meta_path = ensure_within(out_dir / "pipeline.json", cfg.results_dir)
        if not model_path.is_file() or not meta_path.is_file():
            raise HTTPException(status_code=404, detail="Model artifacts not found.")

        _safe_name, extension = validate_and_sanitize_filename(file.filename)
        temp_path = ensure_within(
            cfg.upload_dir / f"predict_{uuid.uuid4()}{extension}", cfg.upload_dir
        )
        await save_upload_stream(file, temp_path, cfg.max_upload_bytes)
        try:
            df = read_table_for_predict(temp_path)
        except Exception as error:  # noqa: BLE001 - clean 400 for corrupt/unusable file
            raise HTTPException(
                status_code=400,
                detail=f"Could not read prediction file: {short_error(error)}",
            ) from error
        finally:
            temp_path.unlink(missing_ok=True)

        metadata = _read_json_file(meta_path)
        required_columns = [col["name"] for col in metadata.get("columns", [])]
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required column(s): {', '.join(missing)}.",
            )

        # Only ever load pipeline.joblib created by this server inside cfg.results_dir.
        bundle = load_pipeline(model_path)
        target_col = metadata.get("target")
        features = df.drop(columns=[target_col], errors="ignore")
        features = features[required_columns]

        try:
            predictions = bundle.predict(features)
            out_df = df.copy()
            out_df["prediction"] = predictions
            if metadata.get("classes") is not None:
                probs = bundle.predict_proba(features)
                for class_label in probs.columns:
                    out_df[f"prob_{class_label}"] = probs[class_label].to_numpy()
        except Exception as error:  # noqa: BLE001 - return clean error without traceback
            raise HTTPException(
                status_code=400,
                detail=f"Prediction failed: {short_error(error)}",
            ) from error

        buffer = io.StringIO()
        out_df.to_csv(buffer, index=False)
        return StreamingResponse(
            iter([buffer.getvalue()]),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="predictions_{job["job_id"]}.csv"'
            },
        )

    dist_dir = cfg.frontend_dist_dir.resolve()
    index_file = dist_dir / "index.html"
    if dist_dir.is_dir() and index_file.is_file():

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            clean_path = full_path.lstrip("/")
            if (
                clean_path == "api"
                or clean_path.startswith("api/")
                or clean_path in {"docs", "docs/", "redoc", "redoc/", "openapi.json"}
                or clean_path.startswith("docs/")
                or clean_path.startswith("redoc/")
            ):
                raise HTTPException(status_code=404, detail="Not found.")

            if clean_path:
                candidate = ensure_within(dist_dir / clean_path, dist_dir)
                if candidate.is_file():
                    return FileResponse(candidate)
                if clean_path.startswith("assets/") or Path(clean_path).suffix:
                    raise HTTPException(status_code=404, detail="Asset not found.")

            return FileResponse(index_file, media_type="text/html; charset=utf-8")

    return app


app = create_app()
