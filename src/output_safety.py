"""Guards for writing over frozen experiment outputs."""

from __future__ import annotations

from pathlib import Path

FROZEN_RESULT_FILES = (
    Path("results/agent_results.csv"),
    Path("results/baselines.csv"),
    Path("results/zoo_results.csv"),
    Path("results/memory_pool.db"),
)
FROZEN_TRACE_DIRECTORIES = (
    Path("results/traces"),
    Path("results/zoo_traces"),
)


def guard_output_path(
    path: str | Path,
    *,
    project_root: Path,
    allow_overwrite: bool = False,
) -> None:
    """Reject writes to an existing frozen result unless explicitly allowed."""
    target = Path(path)
    if not target.is_absolute():
        target = project_root / target
    target = target.resolve()
    if not target.exists() or allow_overwrite:
        return

    frozen_files = {
        (project_root / frozen_file).resolve()
        for frozen_file in FROZEN_RESULT_FILES
    }
    protected_directories = [
        (project_root / directory).resolve()
        for directory in FROZEN_TRACE_DIRECTORIES
    ]
    is_frozen_trace = any(
        _is_within(target, directory) for directory in protected_directories
    )
    if target in frozen_files or is_frozen_trace:
        raise FileExistsError(
            f"Refusing to overwrite frozen result {target}; "
            "pass --allow-overwrite to replace it."
        )


def _is_within(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False
