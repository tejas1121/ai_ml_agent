"""Pydantic schemas for the AutoPilot FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskLiteral = Literal["binary", "multiclass", "regression"]
JobStatusLiteral = Literal["queued", "running", "succeeded", "failed", "interrupted"]


class OllamaStatus(BaseModel):
    reachable: bool
    url: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    versions: dict[str, str]
    ollama: OllamaStatus


class ColumnPreview(BaseModel):
    name: str
    kind: str
    dtype: str
    missing_frac: float
    n_unique: int
    examples: list[str]


class DatasetPreviewResponse(BaseModel):
    dataset_id: str
    filename: str
    rows: int
    columns: list[ColumnPreview]
    suggested_target: str
    task: TaskLiteral
    confidence: float
    confidence_level: Literal["high", "medium", "low"]
    needs_confirmation: bool
    quality_warnings: list[str]


class JobCreateRequest(BaseModel):
    dataset_id: str
    target: str | None = None
    task: TaskLiteral | None = None
    max_trials: int = Field(default=30, ge=1, le=200)
    time_budget: float | None = Field(default=300.0, ge=10.0, le=3600.0)
    seed: int = Field(default=0, ge=0)
    warm_start: bool = False
    planner: bool = False
    llm_report: bool = False


class MainMetric(BaseModel):
    name: str
    value: float | None = None


class ReliabilityStatus(BaseModel):
    near_chance: bool
    message: str | None = None


class JobResponse(BaseModel):
    job_id: str
    dataset_id: str
    source_file_name: str
    status: JobStatusLiteral
    stage: str | None = None
    options: dict[str, Any]
    main_metric: MainMetric | None = None
    created_utc: str
    started_utc: str | None = None
    finished_utc: str | None = None
    error: str | None = None


class JobResultsResponse(BaseModel):
    job_id: str
    source_file_name: str | None = None
    target: str | None = None
    task: str | None = None
    selected: str | None = None
    metrics: dict[str, Any]
    reliability: ReliabilityStatus
    leaderboard: list[dict[str, Any]]
    tuning: list[dict[str, Any]]
    ensemble: str | None = None
    explanations: dict[str, Any] | None = None
    warnings: list[str]
    dropped_columns: dict[str, str]
    rows_received: int | None = None
    train_rows: int | None = None
    test_rows: int | None = None
    seconds: float | None = None
    reproducible_from_seed: bool | None = None
    planner: dict[str, Any] | None = None
    warm_start: dict[str, Any] | None = None
    llm_report: dict[str, Any] | None = None
    mlflow_run_id: str | None = None
    mlflow_model_name: str | None = None
    mlflow_model_version: str | None = None
