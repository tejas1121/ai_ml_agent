"""Data-quality diagnostics for AutoPilot tables."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import pandas as pd

from src.autopilot.target import TaskType, class_labels_as_strings

OUTLIER_SAMPLE_ROWS = 200_000
OUTLIER_SAMPLE_SEED = 0
NEAR_CONSTANT_RATIO = 0.99
HIGH_CARDINALITY_RATIO = 0.50


@dataclass
class QualityReport:
    """Data-quality measurements and warnings for a tabular dataset."""

    missing_percent_by_column: dict[str, float]
    overall_missing_percent: float
    duplicate_rows: int
    duplicate_percent: float
    outliers_by_column: dict[str, dict[str, float | int]]
    constant_columns: list[str]
    near_constant_columns: list[str]
    high_cardinality_categorical_columns: list[str]
    id_like_columns: list[str]
    free_text_columns: list[str]
    class_counts: dict[str, int] | None
    minority_percent: float | None
    target_skewness: float | None
    outlier_sampled: bool
    outlier_sample_size: int
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_text(self) -> str:
        """Return a compact quality profile suitable for an LLM prompt."""
        lines = [
            "DATA QUALITY",
            f"Missing: {self.overall_missing_percent:.1f}% of cells overall.",
            f"Duplicates: {self.duplicate_rows} rows ({self.duplicate_percent:.1f}%).",
        ]
        if self.outlier_sampled:
            lines.append(
                f"Outliers use a fixed-seed sample of {self.outlier_sample_size:,} rows "
                f"(seed {OUTLIER_SAMPLE_SEED})."
            )
        if self.outliers_by_column:
            summary = ", ".join(
                f"{name}: {values['count']} ({values['percent']:.1f}%)"
                for name, values in self.outliers_by_column.items()
            )
            lines.append(f"IQR outliers: {summary}.")
        if self.constant_columns:
            lines.append(f"Constant columns: {', '.join(self.constant_columns)}.")
        if self.near_constant_columns:
            lines.append(f"Near-constant columns: {', '.join(self.near_constant_columns)}.")
        if self.high_cardinality_categorical_columns:
            lines.append(
                "High-cardinality categorical: "
                f"{', '.join(self.high_cardinality_categorical_columns)}."
            )
        if self.id_like_columns:
            lines.append(f"ID-like columns: {', '.join(self.id_like_columns)}.")
        if self.free_text_columns:
            lines.append(f"Free-text columns: {', '.join(self.free_text_columns)}.")
        if self.class_counts is not None:
            lines.append(
                f"Classes: {self.class_counts}; minority {self.minority_percent:.1f}%."
            )
        if self.target_skewness is not None:
            lines.append(f"Target skewness: {self.target_skewness:.3g}.")
        lines.extend(f"Warning: {warning}" for warning in self.warnings)

        text = ""
        for line in lines:
            separator = "\n" if text else ""
            if len(text) + len(separator) + len(line) <= 1500:
                text += separator + line
                continue
            suffix = "\n..." if text else "..."
            available = 1500 - len(text) - len(suffix)
            if available > 0:
                text += suffix
            else:
                text = text[: 1500 - len("...")] + "..."
            break
        return text


def build_quality_report(
    df: pd.DataFrame,
    target_col: str,
    task_type: TaskType,
) -> QualityReport:
    """Measure missingness, duplicates, feature anomalies, and target balance."""
    from src.autopilot.inspect import (
        ID_NAME,
        _snake,
        infer_columns,
        parse_datetime,
        parse_numeric,
    )

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("Column names must be unique before building a quality report.")
    if target_col not in df.columns:
        raise KeyError(f"Target column {target_col!r} not found.")
    if task_type not in {"binary", "multiclass", "regression"}:
        raise ValueError("task_type must be 'binary', 'multiclass' or 'regression'.")

    n_rows, n_columns = df.shape
    missing_counts = df.isna().sum()
    missing_percent_by_column = {
        str(column): float(missing_counts[column] / n_rows * 100) if n_rows else 0.0
        for column in df.columns
    }
    total_cells = n_rows * n_columns
    overall_missing_percent = (
        float(missing_counts.sum() / total_cells * 100) if total_cells else 0.0
    )
    duplicate_rows = int(df.duplicated().sum())
    duplicate_percent = float(duplicate_rows / n_rows * 100) if n_rows else 0.0

    outlier_sampled = n_rows > OUTLIER_SAMPLE_ROWS
    outlier_frame = (
        df.sample(n=OUTLIER_SAMPLE_ROWS, random_state=OUTLIER_SAMPLE_SEED)
        if outlier_sampled
        else df
    )
    outliers_by_column: dict[str, dict[str, float | int]] = {}
    constant_columns: list[str] = []
    near_constant_columns: list[str] = []
    high_cardinality_categorical_columns: list[str] = []
    id_like_columns: list[str] = []
    free_text_columns: list[str] = []

    infos = infer_columns(df)
    for column in df.columns:
        if column == target_col:
            continue
        series = df[column]
        info = infos[column]
        is_id_like = info.kind == "id" or bool(ID_NAME.search(_snake(str(column))))
        if is_id_like:
            id_like_columns.append(str(column))
        if info.kind == "text" and not is_id_like:
            free_text_columns.append(str(column))
        if info.kind == "constant":
            constant_columns.append(str(column))
        elif info.kind != "empty" and n_rows:
            value_counts = series.value_counts(dropna=True)
            if not value_counts.empty and value_counts.iloc[0] / n_rows >= NEAR_CONSTANT_RATIO:
                near_constant_columns.append(str(column))

        if info.kind == "categorical" and not is_id_like:
            non_null_count = int(series.notna().sum())
            unique_ratio = info.n_unique / non_null_count if non_null_count else 0.0
            if unique_ratio > HIGH_CARDINALITY_RATIO:
                high_cardinality_categorical_columns.append(str(column))

        if info.kind != "numeric":
            continue
        values = parse_numeric(outlier_frame[column]).dropna()
        if values.empty:
            continue
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        outlier_count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
        outliers_by_column[str(column)] = {
            "count": outlier_count,
            "percent": float(outlier_count / len(values) * 100),
            "n_values": int(len(values)),
        }

    target = df[target_col].dropna()
    class_counts: dict[str, int] | None = None
    minority_percent: float | None = None
    target_skewness: float | None = None
    if task_type == "regression":
        numeric_target = parse_numeric(target).dropna()
        if len(numeric_target) >= 3:
            skewness = float(numeric_target.skew())
            if math.isfinite(skewness):
                target_skewness = skewness
    elif not target.empty:
        counts = class_labels_as_strings(target).value_counts()
        class_counts = {str(label): int(count) for label, count in counts.items()}
        minority_percent = float(counts.min() / counts.sum() * 100)

    high_missing_warnings = [
        (column, percent)
        for column, percent in missing_percent_by_column.items()
        if percent >= 30
    ]
    other_missing_warnings = [
        (column, percent)
        for column, percent in missing_percent_by_column.items()
        if 0 < percent < 30
    ]
    warnings = [
        f"Column {column!r} is {percent:.0f}% missing."
        for column, percent in sorted(
            high_missing_warnings, key=lambda item: item[1], reverse=True
        )
    ]
    if duplicate_rows:
        warnings.append(
            f"{duplicate_rows} exact duplicate row(s) ({duplicate_percent:.1f}%) were found."
        )
    if outlier_sampled:
        warnings.append(
            f"Outlier statistics use a fixed-seed random sample of "
            f"{OUTLIER_SAMPLE_ROWS:,} rows (seed {OUTLIER_SAMPLE_SEED})."
        )
    mild_outlier_rates = [
        float(values["percent"])
        for values in outliers_by_column.values()
        if 0 < float(values["percent"]) <= 5
    ]
    for column, values in outliers_by_column.items():
        if float(values["percent"]) > 5:
            warnings.append(
                f"Column {column!r} has {values['count']} IQR outlier(s) "
                f"({values['percent']:.1f}% of checked values)."
            )
    if mild_outlier_rates:
        warnings.append(
            f"Mild outliers in {len(mild_outlier_rates)} columns "
            f"(max {max(mild_outlier_rates):.1f}%)."
        )
    warnings.extend(
        f"Column {column!r} is {percent:.0f}% missing."
        for column, percent in other_missing_warnings
    )
    for column in constant_columns:
        warnings.append(f"Column {column!r} is constant.")
    for column in near_constant_columns:
        warnings.append(f"Column {column!r} has one value in at least 99% of rows.")
    for column in high_cardinality_categorical_columns:
        warnings.append(f"Column {column!r} is a high-cardinality categorical feature.")
    if minority_percent is not None and minority_percent < 10:
        warnings.append(
            f"The minority class is {minority_percent:.1f}% of non-missing target values."
        )
    if target_skewness is not None and abs(target_skewness) > 2:
        warnings.append(f"The regression target is highly skewed ({target_skewness:.2f}).")
    for column, info in infos.items():
        if column == target_col or info.kind != "datetime":
            continue
        dates = parse_datetime(df[column], info.dayfirst).dropna()
        if dates.empty:
            continue
        unique_count = dates.nunique()
        unique_ratio = unique_count / len(dates)
        if unique_count == len(dates):
            warnings.append(
                f"Date/datetime column {column!r} has a unique value per row and "
                "may act like a row ID or leak time order."
            )
            continue
        if len(dates) < 20 or unique_ratio < 0.98:
            continue
        unique_dates = dates.drop_duplicates().sort_values()
        spacing = unique_dates.diff().dropna().dt.total_seconds()
        mean_spacing = float(spacing.mean()) if not spacing.empty else 0.0
        if mean_spacing > 0 and float(spacing.std(ddof=0)) / mean_spacing <= 0.1:
            warnings.append(
                f"Date/datetime column {column!r} is near-unique and evenly spaced; "
                "it may act like a row ID or leak time order."
            )

    return QualityReport(
        missing_percent_by_column=missing_percent_by_column,
        overall_missing_percent=overall_missing_percent,
        duplicate_rows=duplicate_rows,
        duplicate_percent=duplicate_percent,
        outliers_by_column=outliers_by_column,
        constant_columns=constant_columns,
        near_constant_columns=near_constant_columns,
        high_cardinality_categorical_columns=high_cardinality_categorical_columns,
        id_like_columns=id_like_columns,
        free_text_columns=free_text_columns,
        class_counts=class_counts,
        minority_percent=minority_percent,
        target_skewness=target_skewness,
        outlier_sampled=outlier_sampled,
        outlier_sample_size=len(outlier_frame),
        warnings=warnings,
    )
