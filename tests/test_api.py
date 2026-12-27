"""Tests for the FastAPI AutoPilot backend under ``src.autopilot.api``."""

from __future__ import annotations

import csv
import io
import json
import math
import time
from pathlib import Path
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.autopilot import automl
from src.autopilot.api.app import create_app
from src.autopilot.api.config import Settings
from src.autopilot.api.security import sanitize_json_value
from src.autopilot.api.store import create_dataset, create_job, get_job, init_db


def _make_settings(tmp_path: Path, *, max_upload_mb: float = 5.0, in_process: bool = True) -> Settings:
    return Settings(
        upload_dir=tmp_path / "uploads",
        results_dir=tmp_path / "results" / "demo" / "api",
        db_path=tmp_path / "api.db",
        max_upload_mb=max_upload_mb,
        max_workers=1,
        ollama_url="http://127.0.0.1:19999",
        cors_origins=["http://localhost:5173"],
        in_process=in_process,
        project_root=tmp_path,
    )


def _classification_csv(n: int = 60, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = np.where(x1 + 0.5 * x2 + rng.normal(scale=0.3, size=n) > 0, "yes", "no")
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    return df.to_csv(index=False).encode("utf-8")


def _regression_csv(n: int = 60, seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 3.0 * x1 - 2.0 * x2 + rng.normal(scale=0.2, size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    return df.to_csv(index=False).encode("utf-8")


@pytest.fixture(autouse=True)
def isolate_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        automl.autopilot_meta, "DEFAULT_MEMORY_DB", tmp_path / "autopilot_memory.db"
    )


def test_health_endpoint_reports_versions_and_unreachable_ollama(tmp_path, monkeypatch):
    def _fail_get(*_args, **_kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("src.autopilot.api.app.httpx.get", _fail_get)
    settings = _make_settings(tmp_path)
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "python" in body["versions"]
    assert "fastapi" in body["versions"]
    assert "scikit-learn" in body["versions"]
    assert body["ollama"]["reachable"] is False


def test_upload_valid_and_invalid_files(tmp_path):
    settings = _make_settings(tmp_path, max_upload_mb=0.01)
    with TestClient(create_app(settings)) as client:
        # Valid CSV upload returns preview metadata.
        ok = client.post(
            "/api/datasets",
            files={"file": ("sample.csv", _classification_csv(50), "text/csv")},
        )
        assert ok.status_code == 201
        preview = ok.json()
        assert preview["rows"] == 50
        assert preview["suggested_target"] == "target"
        assert preview["task"] == "binary"
        assert "confidence" in preview
        assert "needs_confirmation" in preview
        assert "quality_warnings" in preview
        assert [c["name"] for c in preview["columns"]] == ["x1", "x2", "target"]

        # Bad extension (including .xls since xlrd is not installed).
        for bad_name in ("malware.exe", "legacy.xls", "notes.txt"):
            bad = client.post(
                "/api/datasets",
                files={"file": (bad_name, b"a,b\n1,2\n", "application/octet-stream")},
            )
            assert bad.status_code == 400, bad_name

        # Too large.
        big = b"x1,target\n" + (b"1.0,yes\n" * 2000)
        too_big = client.post(
            "/api/datasets",
            files={"file": ("big.csv", big, "text/csv")},
        )
        assert too_big.status_code == 413

        # Empty (0 bytes).
        empty = client.post(
            "/api/datasets",
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        assert empty.status_code == 400

        # Header-only CSV (no usable rows).
        header_only = client.post(
            "/api/datasets",
            files={"file": ("header.csv", b"x1,target\n", "text/csv")},
        )
        assert header_only.status_code == 400

        # Path traversal filenames.
        for hostile in ("../../evil.csv", "..\\evil.csv", "sub/dir.csv"):
            trav = client.post(
                "/api/datasets",
                files={"file": (hostile, b"x1,target\n1,yes\n", "text/csv")},
            )
            assert trav.status_code == 400, hostile


def test_job_option_validation_bounds(tmp_path):
    settings = _make_settings(tmp_path)
    with TestClient(create_app(settings)) as client:
        upload = client.post(
            "/api/datasets",
            files={"file": ("sample.csv", _classification_csv(50), "text/csv")},
        )
        dataset_id = upload.json()["dataset_id"]

        for bad_payload in (
            {"dataset_id": dataset_id, "max_trials": -1},
            {"dataset_id": dataset_id, "max_trials": 0},
            {"dataset_id": dataset_id, "max_trials": 201},
            {"dataset_id": dataset_id, "max_trials": 10.5},
            {"dataset_id": dataset_id, "time_budget": 0},
            {"dataset_id": dataset_id, "time_budget": -5},
            {"dataset_id": dataset_id, "time_budget": 9.0},
            {"dataset_id": dataset_id, "time_budget": 3601.0},
            {"dataset_id": dataset_id, "seed": -1},
        ):
            res = client.post("/api/jobs", json=bad_payload)
            assert res.status_code == 422, bad_payload


def test_invalid_target_or_task_override_rejected_with_400(tmp_path):
    settings = _make_settings(tmp_path)
    with TestClient(create_app(settings)) as client:
        # Target 'target' is non-numeric text ('yes'/'no'), invalid for regression.
        upload = client.post(
            "/api/datasets",
            files={"file": ("clf.csv", _classification_csv(50), "text/csv")},
        )
        dataset_id = upload.json()["dataset_id"]

        bad_target = client.post(
            "/api/jobs",
            json={"dataset_id": dataset_id, "target": "no_such_col", "max_trials": 5},
        )
        assert bad_target.status_code == 400
        assert "no_such_col" in bad_target.json()["detail"]

        bad_task = client.post(
            "/api/jobs",
            json={
                "dataset_id": dataset_id,
                "target": "target",
                "task": "regression",
                "max_trials": 5,
            },
        )
        assert bad_task.status_code == 400
        assert "regression" in bad_task.json()["detail"].lower()


def test_results_reliability_and_jobs_list_main_metric(tmp_path):
    settings = _make_settings(tmp_path)
    init_db(settings.db_path)
    ds_id = "33333333-3333-4333-8333-333333333333"
    job_id = "44444444-4444-4444-8444-444444444444"
    out_dir = settings.results_dir / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    create_dataset(
        settings.db_path,
        dataset_id=ds_id,
        filename="noisy.csv",
        stored_path=settings.upload_dir / f"{ds_id}.csv",
        extension=".csv",
        size_bytes=10,
        columns=["x1", "target"],
    )
    create_job(
        settings.db_path,
        job_id=job_id,
        dataset_id=ds_id,
        source_file_name="noisy.csv",
        options={"max_trials": 1},
        output_dir=out_dir,
    )
    from src.autopilot.api.store import update_job, utc_now

    update_job(settings.db_path, job_id, status="succeeded", finished_utc=utc_now())
    informative_age_warning = (
        "Column 'age' is 40% missing; missing-value indicators will be added."
    )
    run_payload = {
        "source_file_name": "noisy.csv",
        "target": "target",
        "task": "regression",
        "selected": "ridge",
        "selection_metric": "rmse",
        "cv": {"rmse": 10.0, "r2": 0.05},
        "test": {"rmse": 11.25, "r2": 0.02},
        "tuning": [],
        "warnings": [],
        "columns_dropped": {},
    }
    (out_dir / "run.json").write_text(json.dumps(run_payload), encoding="utf-8")

    with TestClient(create_app(settings)) as client:
        jobs = client.get("/api/jobs").json()
        entry = next(item for item in jobs if item["job_id"] == job_id)
        assert entry["main_metric"] == {"name": "rmse", "value": 11.25}

        results = client.get(f"/api/jobs/{job_id}/results").json()
        assert results["reliability"]["near_chance"] is True
        assert "close to chance" in results["reliability"]["message"]


def test_results_include_planner_warm_start_and_llm_report_status(tmp_path):
    settings = _make_settings(tmp_path)
    init_db(settings.db_path)
    ds_id = "55555555-5555-4555-8555-555555555555"
    job_id = "66666666-6666-4666-8666-666666666666"
    out_dir = settings.results_dir / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    create_dataset(
        settings.db_path,
        dataset_id=ds_id,
        filename="agent.csv",
        stored_path=settings.upload_dir / f"{ds_id}.csv",
        extension=".csv",
        size_bytes=10,
        columns=["x", "target"],
    )
    create_job(
        settings.db_path,
        job_id=job_id,
        dataset_id=ds_id,
        source_file_name="agent.csv",
        options={"max_trials": 1, "planner": True, "warm_start": True, "llm_report": True},
        output_dir=out_dir,
    )
    from src.autopilot.api.store import update_job, utc_now

    update_job(settings.db_path, job_id, status="succeeded", finished_utc=utc_now())
    run_payload = {
        "source_file_name": "agent.csv",
        "target": "target",
        "task": "binary",
        "selected": "ridge",
        "selection_metric": "roc_auc",
        "cv": {"roc_auc": 0.75, "std": 0.03, "balanced_accuracy": 0.70},
        "test": {"roc_auc": 0.72, "balanced_accuracy": 0.68},
        "tuning": [],
        "warnings": [],
        "columns_dropped": {},
        "planner": {
            "enabled": True,
            "status": "completed",
            "improved": True,
            "starting_cv_score": 0.75,
            "final_cv_score": 0.77,
            "selection_metric": "roc_auc",
            "attempts": [
                {
                    "iteration": 1,
                    "proposal": {"action": "change_model", "model": "extra_trees"},
                    "action": {"action": "change_model", "model": "extra_trees"},
                    "cv_score": 0.77,
                    "accepted": True,
                    "status": "accepted",
                },
                {
                    "iteration": 2,
                    "action": {"action": "change_model", "model": "extra_trees"},
                    "cv_score": 0.77,
                    "accepted": False,
                    "status": "duplicate",
                    "duplicate_of": "the iteration 1 proposal",
                    "no_op": True,
                },
            ],
            "reliability": {
                "attempts": 2,
                "no_op_candidates": 1,
                "no_op_rate": 0.5,
                "duplicate_proposals": 1,
                "duplicate_rate": 0.5,
            },
        },
        "warm_start": {
            "enabled": True,
            "status": "ready",
            "reference_count": 3,
            "retrieved_datasets": [{"dataset_hash": "abc", "distance": 1.2}],
            "skip_reason": "",
        },
    }
    (out_dir / "run.json").write_text(json.dumps(run_payload), encoding="utf-8")
    (out_dir / "report_status.json").write_text(
        json.dumps(
            {
                "requested": True,
                "used": False,
                "fallback_reason": (
                    "The AI-written summary was not used because it contained a number "
                    "that could not be verified against the results."
                ),
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "mlflow.json").write_text(
        json.dumps(
            {
                "run_id": "mlflow-run-123",
                "registered_model_name": "autopilot-agent",
                "registered_model_version": "4",
            }
        ),
        encoding="utf-8",
    )

    with TestClient(create_app(settings)) as client:
        results = client.get(f"/api/jobs/{job_id}/results").json()

    assert results["planner"]["status"] == "completed"
    assert results["planner"]["improved"] is True
    assert results["planner"]["attempts"][0]["accepted"] is True
    assert results["planner"]["attempts"][1]["status"] == "duplicate"
    assert results["mlflow_run_id"] == "mlflow-run-123"
    assert results["mlflow_model_name"] == "autopilot-agent"
    assert results["mlflow_model_version"] == "4"
    assert results["planner"]["attempts"][1]["duplicate_of"] == "the iteration 1 proposal"
    assert results["planner"]["reliability"] == run_payload["planner"]["reliability"]
    assert results["warm_start"]["status"] == "ready"
    assert results["warm_start"]["retrieved_datasets"][0]["distance"] == 1.2
    assert results["llm_report"]["requested"] is True
    assert results["llm_report"]["used"] is False
    assert "could not be verified" in results["llm_report"]["fallback_reason"]


def test_results_deduplicate_and_reword_leakage_warnings(tmp_path):
    settings = _make_settings(tmp_path)
    init_db(settings.db_path)
    ds_id = "99999999-9999-4999-8999-999999999999"
    job_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    out_dir = settings.results_dir / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    create_dataset(
        settings.db_path,
        dataset_id=ds_id,
        filename="warnings.csv",
        stored_path=settings.upload_dir / f"{ds_id}.csv",
        extension=".csv",
        size_bytes=10,
        columns=["age", "target"],
    )
    create_job(
        settings.db_path,
        job_id=job_id,
        dataset_id=ds_id,
        source_file_name="warnings.csv",
        options={"max_trials": 1},
        output_dir=out_dir,
    )
    from src.autopilot.api.store import update_job, utc_now

    update_job(settings.db_path, job_id, status="succeeded", finished_utc=utc_now())
    leakage = (
        "Column 'churned_flag' predicts the target almost perfectly on its own "
        "(score 1.000). It was dropped as likely leakage; "
        "pass keep_columns=['churned_flag'] if it is a genuine feature."
    )
    informative_age_warning = (
        "Column 'age' is 40% missing; missing-value indicators will be added."
    )
    run_payload = {
        "source_file_name": "warnings.csv",
        "target": "target",
        "task": "binary",
        "selected": "ridge",
        "selection_metric": "roc_auc",
        "cv": {"roc_auc": 0.7},
        "test": {"roc_auc": 0.68},
        "tuning": [],
        "warnings": [
            leakage,
            informative_age_warning,
            "Column 'age' is 40% missing.",
        ],
        "columns_dropped": {},
        "dataset_report": {
            "quality_report": {
                "missing_percent_by_column": {"age": 40.0},
                "warnings": ["Column 'age' is 40% missing."],
            }
        },
    }
    (out_dir / "run.json").write_text(json.dumps(run_payload), encoding="utf-8")

    with TestClient(create_app(settings)) as client:
        results = client.get(f"/api/jobs/{job_id}/results").json()

    assert len(results["warnings"]) == 2
    leakage_warnings = [
        warning for warning in results["warnings"] if "target leakage" in warning
    ]
    age_warnings = [
        warning for warning in results["warnings"] if "age" in warning and "missing" in warning
    ]
    assert len(leakage_warnings) == 1
    assert "keep_columns" not in leakage_warnings[0]
    assert age_warnings == [informative_age_warning]


def test_results_llm_report_is_null_without_report_status(tmp_path):
    settings = _make_settings(tmp_path)
    init_db(settings.db_path)
    ds_id = "77777777-7777-4777-8777-777777777777"
    job_id = "88888888-8888-4888-8888-888888888888"
    out_dir = settings.results_dir / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    create_dataset(
        settings.db_path,
        dataset_id=ds_id,
        filename="older.csv",
        stored_path=settings.upload_dir / f"{ds_id}.csv",
        extension=".csv",
        size_bytes=10,
        columns=["x", "target"],
    )
    create_job(
        settings.db_path,
        job_id=job_id,
        dataset_id=ds_id,
        source_file_name="older.csv",
        options={"max_trials": 1},
        output_dir=out_dir,
    )
    from src.autopilot.api.store import update_job, utc_now

    update_job(settings.db_path, job_id, status="succeeded", finished_utc=utc_now())
    (out_dir / "run.json").write_text(
        json.dumps(
            {
                "source_file_name": "older.csv",
                "target": "target",
                "task": "binary",
                "selected": "ridge",
                "selection_metric": "roc_auc",
                "cv": {"roc_auc": 0.7},
                "test": {"roc_auc": 0.68},
                "tuning": [],
                "warnings": [],
                "columns_dropped": {},
            }
        ),
        encoding="utf-8",
    )

    with TestClient(create_app(settings)) as client:
        results = client.get(f"/api/jobs/{job_id}/results").json()

    assert results["llm_report"] is None
    assert results["planner"] is None
    assert results["warm_start"] is None


def test_done_callback_handles_keyboard_interrupt_as_interrupted(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path, in_process=False)

    class _InterruptExecutor:
        def __init__(self):
            self._broken = False
            self.shutdown_args = None

        def submit(self, _fn, *_args):
            future: Future[None] = Future()
            future.set_exception(KeyboardInterrupt("ctrl+c"))
            return future

        def shutdown(self, **kwargs):
            self.shutdown_args = kwargs

    executors: list[_InterruptExecutor] = []

    def _factory(*_args, **_kwargs):
        ex = _InterruptExecutor()
        executors.append(ex)
        return ex

    monkeypatch.setattr("src.autopilot.api.app.ProcessPoolExecutor", _factory)

    with TestClient(create_app(settings)) as client:
        upload = client.post(
            "/api/datasets",
            files={"file": ("interrupt.csv", _classification_csv(40), "text/csv")},
        )
        dataset_id = upload.json()["dataset_id"]

        res = client.post("/api/jobs", json={"dataset_id": dataset_id, "max_trials": 1})
        assert res.status_code == 202
        job = get_job(settings.db_path, res.json()["job_id"])
        assert job is not None
        assert job["status"] == "interrupted"
        assert "shut down" in (job["error"] or "").lower()
        assert len(executors) == 1

    assert executors[0].shutdown_args == {"wait": False, "cancel_futures": True}


def test_unknown_and_invalid_ids_return_404(tmp_path):
    settings = _make_settings(tmp_path)
    unknown = "00000000-0000-4000-8000-000000000000"
    with TestClient(create_app(settings)) as client:
        for job_id in (unknown, "not-a-uuid"):
            assert client.get(f"/api/jobs/{job_id}").status_code == 404
            assert client.get(f"/api/jobs/{job_id}/results").status_code == 404
            assert client.get(f"/api/jobs/{job_id}/report").status_code == 404
            assert client.get(f"/api/jobs/{job_id}/model").status_code == 404
            pred = client.post(
                f"/api/jobs/{job_id}/predict",
                files={"file": ("rows.csv", b"x1,x2\n0.1,0.2\n", "text/csv")},
            )
            assert pred.status_code == 404
        start = client.post("/api/jobs", json={"dataset_id": unknown, "max_trials": 1})
        assert start.status_code == 404


def test_full_lifecycle_classification_in_process(tmp_path):
    settings = _make_settings(tmp_path, in_process=True)
    with TestClient(create_app(settings)) as client:
        upload = client.post(
            "/api/datasets",
            files={"file": ("clf.csv", _classification_csv(60), "text/csv")},
        )
        assert upload.status_code == 201
        dataset_id = upload.json()["dataset_id"]

        start = client.post(
            "/api/jobs",
            json={
                "dataset_id": dataset_id,
                "target": "target",
                "task": "binary",
                "max_trials": 1,
                "time_budget": 30,
                "seed": 0,
            },
        )
        assert start.status_code == 202
        job = start.json()
        job_id = job["job_id"]
        assert job["status"] == "succeeded", job

        listed = client.get("/api/jobs").json()
        assert any(item["job_id"] == job_id for item in listed)

        fetched = client.get(f"/api/jobs/{job_id}")
        assert fetched.status_code == 200
        assert fetched.json()["started_utc"] is not None
        assert fetched.json()["finished_utc"] is not None

        results = client.get(f"/api/jobs/{job_id}/results")
        assert results.status_code == 200
        data = results.json()
        assert data["task"] == "binary"
        assert data["metrics"]["selection_metric"] == "roc_auc"
        assert len(data["leaderboard"]) >= 1
        assert "ensemble" in data
        assert "warnings" in data
        assert "dropped_columns" in data
        # Must be strict JSON without NaN/Infinity tokens.
        json.loads(results.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

        report = client.get(f"/api/jobs/{job_id}/report")
        assert report.status_code == 200
        assert "<!doctype html>" in report.text

        model = client.get(f"/api/jobs/{job_id}/model")
        assert model.status_code == 200
        assert len(model.content) > 0

        # Predict: includes target (ignored) and extra column (ignored).
        pred_input = "x1,x2,target,extra_col\n1.5,0.5,yes,foo\n-1.5,-0.5,no,bar\n"
        pred = client.post(
            f"/api/jobs/{job_id}/predict",
            files={"file": ("new.csv", pred_input.encode("utf-8"), "text/csv")},
        )
        assert pred.status_code == 200
        rows = list(csv.DictReader(io.StringIO(pred.text)))
        assert len(rows) == 2
        assert "extra_col" in rows[0]
        assert "prediction" in rows[0]
        assert "prob_no" in rows[0]
        assert "prob_yes" in rows[0]

        # Predict with missing required column -> 400.
        missing = client.post(
            f"/api/jobs/{job_id}/predict",
            files={"file": ("bad.csv", b"x1\n1.0\n2.0\n", "text/csv")},
        )
        assert missing.status_code == 400
        assert "x2" in missing.json()["detail"]


def test_full_lifecycle_regression_in_process(tmp_path):
    settings = _make_settings(tmp_path, in_process=True)
    with TestClient(create_app(settings)) as client:
        upload = client.post(
            "/api/datasets",
            files={"file": ("reg.csv", _regression_csv(60), "text/csv")},
        )
        assert upload.status_code == 201
        dataset_id = upload.json()["dataset_id"]

        start = client.post(
            "/api/jobs",
            json={
                "dataset_id": dataset_id,
                "task": "regression",
                "max_trials": 1,
                "time_budget": 30,
                "seed": 0,
            },
        )
        assert start.status_code == 202
        job_id = start.json()["job_id"]
        assert start.json()["status"] == "succeeded", start.json()

        results = client.get(f"/api/jobs/{job_id}/results")
        assert results.status_code == 200
        assert results.json()["metrics"]["selection_metric"] == "rmse"

        pred = client.post(
            f"/api/jobs/{job_id}/predict",
            files={"file": ("new.csv", b"x1,x2\n1.0,0.0\n-1.0,1.0\n", "text/csv")},
        )
        assert pred.status_code == 200
        rows = list(csv.DictReader(io.StringIO(pred.text)))
        assert len(rows) == 2
        assert "prediction" in rows[0]
        assert not any(key.startswith("prob_") for key in rows[0])


def test_real_process_pool_lifecycle(tmp_path):
    settings = _make_settings(tmp_path, in_process=False)
    with TestClient(create_app(settings)) as client:
        upload = client.post(
            "/api/datasets",
            files={"file": ("pool.csv", _classification_csv(30), "text/csv")},
        )
        assert upload.status_code == 201
        dataset_id = upload.json()["dataset_id"]

        start = client.post(
            "/api/jobs",
            json={
                "dataset_id": dataset_id,
                "max_trials": 1,
                "time_budget": 10,
                "seed": 0,
            },
        )
        assert start.status_code == 202
        job_id = start.json()["job_id"]

        deadline = time.monotonic() + 60.0
        status = start.json()["status"]
        while status in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(0.2)
            status = client.get(f"/api/jobs/{job_id}").json()["status"]

        assert status == "succeeded", client.get(f"/api/jobs/{job_id}").json()
        assert client.get(f"/api/jobs/{job_id}/results").status_code == 200


def test_restart_marks_unfinished_jobs_interrupted(tmp_path):
    settings = _make_settings(tmp_path)
    init_db(settings.db_path)
    ds_id = "11111111-1111-4111-8111-111111111111"
    job_id = "22222222-2222-4222-8222-222222222222"
    create_dataset(
        settings.db_path,
        dataset_id=ds_id,
        filename="a.csv",
        stored_path=settings.upload_dir / f"{ds_id}.csv",
        extension=".csv",
        size_bytes=10,
        columns=["x1", "target"],
    )
    create_job(
        settings.db_path,
        job_id=job_id,
        dataset_id=ds_id,
        source_file_name="a.csv",
        options={"max_trials": 1},
        output_dir=settings.results_dir / job_id,
    )

    with TestClient(create_app(settings)) as client:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        assert res.json()["status"] == "interrupted"
        assert res.json()["finished_utc"] is not None


def test_broken_process_pool_marks_job_failed_and_recreates_pool(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path, in_process=False)

    class _FakeExecutor:
        def __init__(self, should_crash: bool):
            self.should_crash = should_crash
            self._broken = False
            self.shutdown_called = False

        def submit(self, _fn, *args):
            future: Future[None] = Future()
            if self.should_crash:
                self._broken = True
                future.set_exception(BrokenProcessPool("simulated crash"))
            else:
                job_id, db_path = args[0], Path(args[1])
                from src.autopilot.api.store import update_job, utc_now

                update_job(
                    db_path,
                    job_id,
                    status="succeeded",
                    finished_utc=utc_now(),
                )
                future.set_result(None)
            return future

        def shutdown(self, **_kwargs):
            self.shutdown_called = True

    created: list[_FakeExecutor] = []

    def _factory(*_args, **_kwargs):
        executor = _FakeExecutor(should_crash=len(created) == 0)
        created.append(executor)
        return executor

    monkeypatch.setattr("src.autopilot.api.app.ProcessPoolExecutor", _factory)

    with TestClient(create_app(settings)) as client:
        upload = client.post(
            "/api/datasets",
            files={"file": ("crash.csv", _classification_csv(40), "text/csv")},
        )
        dataset_id = upload.json()["dataset_id"]

        first = client.post("/api/jobs", json={"dataset_id": dataset_id, "max_trials": 1})
        assert first.status_code == 202
        first_job = get_job(settings.db_path, first.json()["job_id"])
        assert first_job is not None and first_job["status"] == "failed"
        assert "crashed" in (first_job["error"] or "").lower()
        assert len(created) >= 2

        second = client.post("/api/jobs", json={"dataset_id": dataset_id, "max_trials": 1})
        assert second.status_code == 202
        second_job = get_job(settings.db_path, second.json()["job_id"])
        assert second_job is not None and second_job["status"] == "succeeded"


def test_sanitize_json_value_converts_non_finite_to_none():
    cleaned = sanitize_json_value(
        {
            "a": float("nan"),
            "b": float("inf"),
            "c": [float("-inf"), 1.25],
            "ok": True,
        }
    )
    assert cleaned == {"a": None, "b": None, "c": [None, 1.25], "ok": True}
    assert math.isfinite(cleaned["c"][1])


def test_one_port_serving_frontend_dist(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(
        "<!doctype html><html><body>AutoPilot SPA</body></html>",
        encoding="utf-8",
    )
    (dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    settings = Settings(
        upload_dir=tmp_path / "uploads",
        results_dir=tmp_path / "results" / "demo" / "api",
        db_path=tmp_path / "api.db",
        max_upload_mb=5.0,
        max_workers=1,
        ollama_url="http://127.0.0.1:19999",
        cors_origins=["http://localhost:5173"],
        in_process=True,
        frontend_dist_dir=dist,
        project_root=tmp_path,
    )

    with TestClient(create_app(settings)) as client:
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert "AutoPilot SPA" in root_res.text

        runs_res = client.get("/runs")
        assert runs_res.status_code == 200
        assert "AutoPilot SPA" in runs_res.text

        job_res = client.get("/jobs/22222222-2222-4222-8222-222222222222")
        assert job_res.status_code == 200
        assert "AutoPilot SPA" in job_res.text

        asset_res = client.get("/assets/app.js")
        assert asset_res.status_code == 200
        assert "console.log('ok');" in asset_res.text

        missing_asset = client.get("/assets/missing.js")
        assert missing_asset.status_code == 404
        assert "AutoPilot SPA" not in missing_asset.text

        health_res = client.get("/api/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"

        api_404 = client.get("/api/does-not-exist")
        assert api_404.status_code == 404

        openapi_res = client.get("/openapi.json")
        assert openapi_res.status_code == 200
        assert "paths" in openapi_res.json()

        docs_res = client.get("/docs")
        assert docs_res.status_code == 200
        assert "swagger-ui" in docs_res.text.lower()

        redoc_res = client.get("/redoc")
        assert redoc_res.status_code == 200
        assert "redoc" in redoc_res.text.lower()


def test_process_pool_uses_spawn_context(tmp_path, monkeypatch):
    settings = _make_settings(tmp_path, in_process=False)
    captured_kwargs: list[dict[str, object]] = []

    class _DummyExecutor:
        def __init__(self):
            self._broken = False

        def submit(self, _fn, *_args):
            future: Future[None] = Future()
            future.set_result(None)
            return future

        def shutdown(self, **_kwargs):
            return None

    def _factory(*_args, **kwargs):
        captured_kwargs.append(kwargs)
        return _DummyExecutor()

    monkeypatch.setattr("src.autopilot.api.app.ProcessPoolExecutor", _factory)

    with TestClient(create_app(settings)) as client:
        upload = client.post(
            "/api/datasets",
            files={"file": ("spawn.csv", _classification_csv(40), "text/csv")},
        )
        dataset_id = upload.json()["dataset_id"]
        res = client.post("/api/jobs", json={"dataset_id": dataset_id, "max_trials": 1})
        assert res.status_code == 202

    assert len(captured_kwargs) == 1
    mp_context = captured_kwargs[0].get("mp_context")
    assert mp_context is not None
    assert mp_context.get_start_method() == "spawn"
