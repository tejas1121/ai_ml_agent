"""SQLite persistence for uploaded datasets and AutoPilot jobs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_UNSET: Any = object()


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(db_path: Path) -> None:
    """Create API metadata tables if they do not already exist."""
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    dataset_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    columns_json TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL,
                    source_file_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT,
                    options_json TEXT NOT NULL,
                    output_dir TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    started_utc TEXT,
                    finished_utc TEXT,
                    error TEXT,
                    FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id)
                )
                """
            )


def mark_unfinished_interrupted(db_path: Path) -> int:
    """Mark queued or running jobs as interrupted after a server restart."""
    with closing(_connect(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """
                UPDATE jobs
                SET status = 'interrupted',
                    finished_utc = ?,
                    error = COALESCE(error, 'Server restarted before job completed.')
                WHERE status IN ('queued', 'running')
                """,
                (utc_now(),),
            )
            return int(cursor.rowcount)


def create_dataset(
    db_path: Path,
    *,
    dataset_id: str,
    filename: str,
    stored_path: Path,
    extension: str,
    size_bytes: int,
    columns: list[str],
) -> dict[str, Any]:
    """Persist metadata for an uploaded dataset."""
    created = utc_now()
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    dataset_id, filename, stored_path, extension,
                    size_bytes, columns_json, created_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    filename,
                    str(stored_path),
                    extension,
                    size_bytes,
                    json.dumps(columns, ensure_ascii=False),
                    created,
                ),
            )
    return {
        "dataset_id": dataset_id,
        "filename": filename,
        "stored_path": str(stored_path),
        "extension": extension,
        "size_bytes": size_bytes,
        "columns": columns,
        "created_utc": created,
    }


def get_dataset(db_path: Path, dataset_id: str) -> dict[str, Any] | None:
    """Fetch a dataset record by ID, or None if not found."""
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()
    if row is None:
        return None
    return {
        "dataset_id": row["dataset_id"],
        "filename": row["filename"],
        "stored_path": row["stored_path"],
        "extension": row["extension"],
        "size_bytes": row["size_bytes"],
        "columns": json.loads(row["columns_json"]),
        "created_utc": row["created_utc"],
    }


def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "job_id": row["job_id"],
        "dataset_id": row["dataset_id"],
        "source_file_name": row["source_file_name"],
        "status": row["status"],
        "stage": row["stage"],
        "options": json.loads(row["options_json"]),
        "output_dir": row["output_dir"],
        "created_utc": row["created_utc"],
        "started_utc": row["started_utc"],
        "finished_utc": row["finished_utc"],
        "error": row["error"],
    }


def create_job(
    db_path: Path,
    *,
    job_id: str,
    dataset_id: str,
    source_file_name: str,
    options: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Persist a new queued job."""
    created = utc_now()
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, dataset_id, source_file_name, status, stage,
                    options_json, output_dir, created_utc
                )
                VALUES (?, ?, ?, 'queued', NULL, ?, ?, ?)
                """,
                (
                    job_id,
                    dataset_id,
                    source_file_name,
                    json.dumps(options, ensure_ascii=False),
                    str(output_dir),
                    created,
                ),
            )
    return {
        "job_id": job_id,
        "dataset_id": dataset_id,
        "source_file_name": source_file_name,
        "status": "queued",
        "stage": None,
        "options": options,
        "output_dir": str(output_dir),
        "created_utc": created,
        "started_utc": None,
        "finished_utc": None,
        "error": None,
    }


def get_job(db_path: Path, job_id: str) -> dict[str, Any] | None:
    """Fetch a job record by ID, or None if not found."""
    with closing(_connect(db_path)) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    return _row_to_job(row) if row is not None else None


def list_jobs(db_path: Path) -> list[dict[str, Any]]:
    """Return all jobs ordered newest first."""
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_utc DESC, rowid DESC"
        ).fetchall()
    return [_row_to_job(row) for row in rows]


def update_job(
    db_path: Path,
    job_id: str,
    *,
    status: str | Any = _UNSET,
    stage: str | None | Any = _UNSET,
    started_utc: str | None | Any = _UNSET,
    finished_utc: str | None | Any = _UNSET,
    error: str | None | Any = _UNSET,
    only_if_active: bool = False,
) -> None:
    """Update selected fields on a job record."""
    updates: list[str] = []
    params: list[Any] = []
    for column, value in (
        ("status", status),
        ("stage", stage),
        ("started_utc", started_utc),
        ("finished_utc", finished_utc),
        ("error", error),
    ):
        if value is not _UNSET:
            updates.append(f"{column} = ?")
            params.append(value)
    if not updates:
        return
    params.append(job_id)
    where = "WHERE job_id = ?"
    if only_if_active:
        where += " AND status IN ('queued', 'running')"
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(f"UPDATE jobs SET {', '.join(updates)} {where}", params)
