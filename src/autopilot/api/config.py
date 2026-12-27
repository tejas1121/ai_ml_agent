"""Environment-driven settings for the AutoPilot FastAPI backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Configuration loaded from ``AUTOPILOT_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="AUTOPILOT_",
        env_file=".env",
        extra="ignore",
    )

    upload_dir: Path = PROJECT_ROOT / "runtime" / "uploads"
    results_dir: Path = PROJECT_ROOT / "results" / "demo" / "api"
    db_path: Path = PROJECT_ROOT / "runtime" / "autopilot_api.db"
    max_upload_mb: float = Field(default=50.0, gt=0)
    max_workers: int = Field(default=1, ge=1)
    ollama_url: str = "http://localhost:11434"
    mlflow_tracking_uri: str | None = None
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173"]
    )
    in_process: bool = False
    frontend_dist_dir: Path = PROJECT_ROOT / "frontend" / "dist"
    project_root: Path = PROJECT_ROOT

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> list[str]:
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                if not isinstance(parsed, list):
                    raise ValueError("cors_origins JSON value must be a list.")
                return [str(origin).strip() for origin in parsed if str(origin).strip()]
            return [origin.strip() for origin in raw.split(",") if origin.strip()]
        if isinstance(value, list):
            return [str(origin).strip() for origin in value if str(origin).strip()]
        raise ValueError("cors_origins must be a list or comma-separated string.")

    @field_validator("ollama_url")
    @classmethod
    def _normalize_ollama_url(cls, value: str) -> str:
        return value.strip().rstrip("/")

    @field_validator("upload_dir", "results_dir", "db_path", "frontend_dist_dir", mode="after")
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        if not value.is_absolute():
            return (PROJECT_ROOT / value).resolve()
        return value.resolve()

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    def ensure_safe_results_dir(self) -> None:
        """Refuse writing API outputs into frozen ``results/`` directories."""
        root = self.project_root.resolve()
        results_root = (root / "results").resolve()
        demo_root = (results_root / "demo").resolve()
        target = self.results_dir.resolve()
        if target.is_relative_to(results_root) and not target.is_relative_to(demo_root):
            raise ValueError(
                "AUTOPILOT_RESULTS_DIR cannot point to frozen results/; "
                "use results/demo/ or a directory outside results/."
            )


def get_settings() -> Settings:
    """Create a Settings instance from the current environment."""
    return Settings()
