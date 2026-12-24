from __future__ import annotations

from pathlib import Path

import pytest

from src.output_safety import guard_output_path


def test_existing_trace_requires_explicit_overwrite(tmp_path: Path) -> None:
    project_root = tmp_path
    trace = project_root / "results" / "traces" / "existing.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_text("frozen\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="--allow-overwrite"):
        guard_output_path(trace, project_root=project_root)

    guard_output_path(trace, project_root=project_root, allow_overwrite=True)


def test_existing_frozen_result_requires_explicit_overwrite(tmp_path: Path) -> None:
    project_root = tmp_path
    result = project_root / "results" / "agent_results.csv"
    result.parent.mkdir(parents=True)
    result.write_text("frozen\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="--allow-overwrite"):
        guard_output_path(result, project_root=project_root)


def test_new_trace_target_is_allowed(tmp_path: Path) -> None:
    trace = tmp_path / "results" / "traces" / "new.jsonl"

    guard_output_path(trace, project_root=tmp_path)
