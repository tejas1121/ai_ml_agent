"""Security, validation, and JSON-safety helpers for the AutoPilot API."""

from __future__ import annotations

import math
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException, UploadFile

from src.output_safety import guard_output_path

# .xls is intentionally excluded because xlrd is not installed in .venv.
ALLOWED_EXTENSIONS = frozenset({".csv", ".tsv", ".xlsx", ".xlsm", ".parquet", ".json"})
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_SAFE_STEM = re.compile(r"[^\w.-]+")
_UPLOAD_CHUNK_BYTES = 1024 * 1024


def parse_uuid(value: str, label: str = "Resource") -> str:
    """Validate canonical UUID syntax; raise 404 so invalid IDs match unknown IDs."""
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError, TypeError) as error:
        raise HTTPException(status_code=404, detail=f"{label} not found.") from error
    if str(parsed) != value.lower():
        raise HTTPException(status_code=404, detail=f"{label} not found.")
    return str(parsed)


def validate_and_sanitize_filename(filename: str | None) -> tuple[str, str]:
    """Validate extension and reject traversal before returning ``(safe_name, ext)``."""
    if not filename or not filename.strip():
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")
    if "\x00" in filename or _CONTROL_CHARS.search(filename):
        raise HTTPException(status_code=400, detail="Invalid characters in filename.")
    if ".." in filename or "/" in filename or "\\" in filename or ":" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename (path traversal is not allowed).")

    raw_name = filename.strip()
    suffix = Path(raw_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type {suffix or '(none)'!r}. Allowed: {allowed}.",
        )

    stem = _SAFE_STEM.sub("_", Path(raw_name).stem).strip("._") or "dataset"
    stem = stem[:100]
    return f"{stem}{suffix}", suffix


def ensure_within(path: Path, base_dir: Path) -> Path:
    """Return resolved ``path`` if it lies strictly within ``base_dir``."""
    resolved_base = base_dir.resolve()
    resolved_path = path.resolve()
    try:
        resolved_path.relative_to(resolved_base)
    except ValueError as error:
        raise HTTPException(status_code=400, detail="Invalid file path.") from error
    if resolved_path == resolved_base:
        raise HTTPException(status_code=400, detail="Invalid file path.")
    return resolved_path


def guard_api_output_dir(path: Path, project_root: Path) -> Path:
    """Verify an API job output directory cannot touch frozen Stage I results."""
    root = project_root.resolve()
    results_root = (root / "results").resolve()
    demo_root = (results_root / "demo").resolve()
    resolved = path.resolve()
    if resolved.is_relative_to(results_root) and not resolved.is_relative_to(demo_root):
        raise ValueError(
            "Refusing to write API output into frozen results/; use results/demo/."
        )
    guard_output_path(resolved, project_root=root, allow_overwrite=False)
    return resolved


async def save_upload_stream(
    upload: UploadFile,
    dest_path: Path,
    max_bytes: int,
) -> int:
    """Stream an upload to ``dest_path`` with hard size and empty-file checks."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    try:
        with dest_path.open("wb") as handle:
            while True:
                chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the maximum allowed size ({max_bytes / (1024 * 1024):.1f} MB).",
                    )
                handle.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        return total
    except Exception:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise


def short_error(error: BaseException | str, limit: int = 300) -> str:
    """Return a concise single-line error message without a stack trace."""
    if isinstance(error, BaseException):
        message = f"{type(error).__name__}: {error}"
    else:
        message = str(error)
    first_line = message.splitlines()[0].strip() if message.strip() else "Unexpected error."
    if len(first_line) > limit:
        return first_line[: limit - 3] + "..."
    return first_line


def sanitize_json_value(value: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to ``None`` and unwrap scalars."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(item) for item in value]
    # Avoid importing numpy at module import unless present on the object.
    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            return sanitize_json_value(item_method())
        except (ValueError, TypeError):
            pass
    tolist_method = getattr(value, "tolist", None)
    if callable(tolist_method):
        try:
            return sanitize_json_value(tolist_method())
        except (ValueError, TypeError):
            pass
    return str(value)
