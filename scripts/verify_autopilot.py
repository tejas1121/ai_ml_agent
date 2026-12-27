"""Verify AutoPilot detection and quality reporting on offline datasets."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from sklearn.datasets import (
    fetch_california_housing,
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_wine,
    get_data_home,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.autopilot import (  # noqa: E402
    DatasetReport,
    build_preprocessor,
    inspect_dataset,
    load_table,
    prepare_xy,
)

DATA_DIR = PROJECT_ROOT / "tests" / "data"
CREDIT_G_CACHE = (
    PROJECT_ROOT
    / "data"
    / "openml"
    / "org"
    / "openml"
    / "www"
    / "datasets"
    / "31"
)


@dataclass(frozen=True)
class Case:
    name: str
    expected_target: str
    expected_task: str
    load: Callable[[], pd.DataFrame | None]
    expects_leakage: bool = False
    expects_crash: bool = False


@dataclass
class Result:
    case: Case
    detected_target: str = "not run"
    detected_task: str = "not run"
    column_types: str = "not run"
    warning_count: int = 0
    top_quality_warnings: str = "none"
    leakage_flags: list[str] | None = None
    cleaning_summary: str = "not run"
    crashed: bool = False
    skipped: bool = False
    notes: str = ""
    mismatch: bool = False


def _sklearn_frame(loader: Callable[..., object]) -> pd.DataFrame:
    return loader(as_frame=True).frame  # type: ignore[attr-defined]


def _load_credit_g() -> pd.DataFrame | None:
    description_path = CREDIT_G_CACHE / "description.xml"
    parquet_path = CREDIT_G_CACHE / "dataset_31.pq"
    if not description_path.is_file() or not parquet_path.is_file():
        return None
    root = ET.parse(description_path).getroot()
    dataset_name = next(
        (node.text for node in root.iter() if node.tag.endswith("name")),
        None,
    )
    if dataset_name != "credit-g":
        return None
    return pd.read_parquet(parquet_path)


def _load_california_housing() -> pd.DataFrame | None:
    try:
        return fetch_california_housing(
            as_frame=True,
            download_if_missing=False,
            data_home=get_data_home(),
        ).frame
    except OSError:
        return None


def _messy_frame() -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    row_count = 120
    target = np.where(np.arange(row_count) % 2, "yes", "no")
    income = rng.normal(55_000, 12_000, row_count)
    income[:48] = np.nan
    mixed = [
        f"{index}.5" if index % 3 == 0 else ("unknown" if index % 3 == 1 else "high")
        for index in range(row_count)
    ]
    frame = pd.DataFrame(
        {
            "income": income,
            "mixed_value": mixed,
            "constant": ["fixed"] * row_count,
            "record_id": np.arange(10_000, 10_000 + row_count),
            "event_date": pd.date_range("2024-01-01", periods=row_count).strftime(
                "%Y-%m-%d"
            ),
            "customer_notes": [
                f"Customer feedback about service quality and account {index % 4}."
                for index in range(row_count)
            ],
            "empty_column": [np.nan] * row_count,
            "leaky_copy": target,
            "target": target,
        }
    )
    return pd.concat([frame, frame.iloc[:3]], ignore_index=True)


def _format_frame() -> pd.DataFrame:
    rng = np.random.default_rng(31)
    row_count = 48
    return pd.DataFrame(
        {
            "signal": rng.normal(size=row_count),
            "segment": rng.choice(["north", "south", "east", "west"], row_count),
            "target": rng.choice(["no", "yes"], row_count),
        }
    )


def _write_text_if_changed(path: Path, content: str) -> None:
    normalized = content.replace("\r\n", "\n")
    if path.is_file() and path.read_text(encoding="utf-8").replace("\r\n", "\n") == normalized:
        return
    path.write_text(normalized, encoding="utf-8", newline="\n")


def _write_frame_if_changed(path: Path, frame: pd.DataFrame, fmt: str) -> None:
    if path.is_file():
        try:
            if fmt == "excel":
                existing = pd.read_excel(path)
            elif fmt == "parquet":
                existing = pd.read_parquet(path)
            else:
                raise ValueError(f"Unsupported frame format: {fmt}")
            pd.testing.assert_frame_equal(existing, frame, check_dtype=False)
            return
        except Exception:  # noqa: BLE001 - rewrite corrupt or changed fixtures
            pass
    if fmt == "excel":
        frame.to_excel(path, index=False)
    elif fmt == "parquet":
        frame.to_parquet(path, index=False)


def _generate_upload_fixtures() -> dict[str, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    messy_path = DATA_DIR / "messy_synthetic.csv"
    _write_text_if_changed(messy_path, _messy_frame().to_csv(index=False))

    sample = _format_frame()
    paths = {
        "format CSV": DATA_DIR / "format_sample.csv",
        "format Excel": DATA_DIR / "format_sample.xlsx",
        "format Parquet": DATA_DIR / "format_sample.parquet",
        "format JSON": DATA_DIR / "format_sample.json",
    }
    _write_text_if_changed(paths["format CSV"], sample.to_csv(index=False))
    _write_frame_if_changed(paths["format Excel"], sample, "excel")
    _write_frame_if_changed(paths["format Parquet"], sample, "parquet")
    _write_text_if_changed(
        paths["format JSON"], sample.to_json(orient="records", indent=2)
    )

    empty_path = DATA_DIR / "empty.csv"
    _write_text_if_changed(empty_path, "feature,target\n")
    paths["messy synthetic"] = messy_path
    paths["empty CSV"] = empty_path
    return paths


def _format_value(value: str) -> str:
    return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _verify(case: Case) -> Result:
    result = Result(case=case, leakage_flags=[])
    try:
        frame = case.load()
        if frame is None:
            result.skipped = True
            result.notes = "Skipped: not present in the offline cache."
            return result
        report: DatasetReport = inspect_dataset(frame)
        quality = report.quality_report
        result.detected_target = report.target
        result.detected_task = report.task
        result.column_types = ", ".join(
            f"{column.name}:{column.kind}" for column in report.columns
        )
        result.warning_count = len(report.warnings) + (
            len(quality.warnings) if quality is not None else 0
        )
        if quality is not None:
            result.top_quality_warnings = "; ".join(quality.warnings[:3]) or "none"
        result.leakage_flags = [
            column.name
            for column in report.columns
            if "leakage" in column.reason.lower()
        ]
        features, labels, _ = prepare_xy(frame, report)
        if set(result.leakage_flags).intersection(features.columns):
            raise AssertionError("A flagged leakage column remained in model features.")
        transformed = build_preprocessor(report).fit_transform(features, labels)
        result.cleaning_summary = (
            f"passed ({len(features)} rows, {transformed.shape[1]} model features)"
        )
        if report.target != case.expected_target:
            result.notes = (
                f"**MISMATCH** expected target {case.expected_target!r}, "
                f"detected {report.target!r}."
            )
        if report.task != case.expected_task:
            prefix = f"{result.notes} " if result.notes else ""
            result.notes = (
                f"{prefix}**MISMATCH** expected task {case.expected_task!r}, "
                f"detected {report.task!r}."
            )
        if bool(result.leakage_flags) != case.expects_leakage:
            prefix = f"{result.notes} " if result.notes else ""
            result.notes = (
                f"{prefix}**MISMATCH** expected leakage flag "
                f"{'yes' if case.expects_leakage else 'no'}."
            )
        result.mismatch = "**MISMATCH**" in result.notes
    except Exception as error:
        result.crashed = True
        result.notes = f"{type(error).__name__}: {error}"
        if case.expects_crash:
            result.notes = f"Expected empty-input refusal. {result.notes}"
        else:
            result.notes = f"**MISMATCH** unexpected crash. {result.notes}"
            result.mismatch = True
    if case.expects_crash != result.crashed:
        result.mismatch = True
        prefix = f"{result.notes} " if result.notes else ""
        result.notes = f"{prefix}**MISMATCH** crash expectation differed."
    return result


def main() -> int:
    fixture_paths = _generate_upload_fixtures()
    cases = [
        Case(
            "breast cancer",
            "target",
            "binary",
            lambda: _sklearn_frame(load_breast_cancer),
        ),
        Case("credit-g (OpenML cache)", "class", "binary", _load_credit_g),
        Case("iris", "target", "multiclass", lambda: _sklearn_frame(load_iris)),
        Case("wine", "target", "multiclass", lambda: _sklearn_frame(load_wine)),
        Case("diabetes regression", "target", "regression", lambda: _sklearn_frame(load_diabetes)),
        Case("California housing", "MedHouseVal", "regression", _load_california_housing),
        Case(
            "messy synthetic",
            "target",
            "binary",
            lambda: load_table(fixture_paths["messy synthetic"]),
            expects_leakage=True,
        ),
        *[
            Case(
                name,
                "target",
                "binary",
                lambda path=path: load_table(path),
            )
            for name, path in fixture_paths.items()
            if name.startswith("format ")
        ],
        Case(
            "empty CSV",
            "not applicable",
            "not applicable",
            lambda: load_table(fixture_paths["empty CSV"]),
            expects_crash=True,
        ),
    ]
    results = [_verify(case) for case in cases]
    mismatches = sum(result.mismatch for result in results)

    for result in results:
        leakage = ", ".join(result.leakage_flags or []) or "none"
        print(
            f"{result.case.name}: target={result.detected_target}; "
            f"task={result.detected_task}; column_types=[{result.column_types}]; "
            f"warnings={result.warning_count}; "
            f"top_quality_warnings=[{result.top_quality_warnings}]; "
            f"cleaning={result.cleaning_summary}; "
            f"leakage_flags=[{leakage}]; crashed={'yes' if result.crashed else 'no'}"
        )
        if result.notes:
            print(f"  notes: {result.notes}")
    print(
        f"\nAutoPilot verification: {len(results) - mismatches}/{len(results)} "
        f"cases matched; {mismatches} mismatches."
    )
    print(f"Generated upload fixtures: {DATA_DIR}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
