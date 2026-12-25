"""Target-column and task-type detection for AutoPilot."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import pandas as pd

TaskType = Literal["binary", "multiclass", "regression"]
ConfidenceLevel = Literal["high", "medium", "low"]

TARGET_HINTS = (
    "target", "label", "class", "y", "outcome", "result", "churn", "default",
    "survived", "fraud", "is_fraud", "diagnosis", "price", "salary", "sales",
    "response", "status", "category", "output", "revenue", "progression",
    "target_value",
)
# Often targets, but just as often ordinary features ("amount", "credit_score"),
# so they get full weight only in the last column.
AMBIGUOUS_TARGET_HINTS = ("value", "amount", "cost", "score", "rating")
# A continuous last column outranks text categories (7) and other continuous
# columns, but not a low-cardinality integer column (8), which looks like labels.
CONTINUOUS_LAST_SCORE = 7.5
ID_NAME = re.compile(
    r"(?:^|_)(id|uuid|guid|index|idx|serial|key|row|rowid|record|identifier)(?:$|_)"
)
MAX_CLASSES = 100


@dataclass(frozen=True)
class TargetCandidate:
    """A possible target and the signals contributing to its score."""

    column: str
    score: float
    reasons: tuple[str, ...]


@dataclass
class TargetResult:
    """The selected target, confidence, alternatives, and validation warnings."""

    target: str
    confidence: float
    reason: str
    alternatives: list[TargetCandidate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_count: int = 0
    confidence_level: ConfidenceLevel = "low"
    needs_confirmation: bool = False


@dataclass
class TaskTypeResult:
    """The inferred or user-selected task type and its explanation."""

    task_type: TaskType
    reason: str
    warnings: list[str] = field(default_factory=list)


def class_labels_as_strings(series: pd.Series) -> pd.Series:
    """Render integer-valued numeric classes without a trailing decimal."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype(str)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all() and bool(
        np.all(np.isclose(numeric.to_numpy(dtype=float), np.round(numeric)))
    ):
        return numeric.map(lambda value: str(int(value)))
    return series.astype(str)


def _snake(name: str) -> str:
    """Normalize a column name into lowercase underscore-separated tokens."""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _numbers_if_numeric_text(series: pd.Series) -> pd.Series:
    """Return text such as "$1,200" as numbers; leave any other column unchanged."""
    from src.autopilot.inspect import NUMERIC_PARSE_MIN, parse_numeric

    is_text = pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype)
    present = series.notna()
    if not is_text or not present.any():
        return series
    parsed = parse_numeric(series)
    return parsed if parsed[present].notna().mean() >= NUMERIC_PARSE_MIN else series


def _name_hint(name: str, is_last: bool = False) -> tuple[str | None, str | None]:
    """Return a matching target hint and its match strength.

    Ambiguous hints never match part of a word. Outside the last column they
    must be the whole name, and then count only as a token match.
    """
    normalized = _snake(name)
    tokens = normalized.split("_")
    for hint in TARGET_HINTS:
        hint_normalized = _snake(hint)
        if normalized == hint_normalized:
            return hint, "exact"
    for hint in TARGET_HINTS:
        hint_normalized = _snake(hint)
        if hint_normalized in tokens:
            return hint, "token"
        if len(hint_normalized) > 2 and hint_normalized in normalized:
            return hint, "partial"
    for hint in AMBIGUOUS_TARGET_HINTS:
        if normalized == hint:
            return hint, "exact" if is_last else "token"
        if is_last and hint in tokens:
            return hint, "token"
    return None, None


def is_sequential_integers(values: pd.Series) -> bool:
    """Tell whether distinct whole numbers run almost without gaps, like row numbers."""
    numbers = np.sort(values.dropna().astype(float).unique())
    if len(numbers) < 2 or not np.all(np.isclose(numbers, np.round(numbers))):
        return False
    return bool(np.mean(np.diff(numbers) == 1) >= 0.9)


def _is_id_like(name: str, series: pd.Series, has_target_hint: bool) -> bool:
    """Identify named IDs and otherwise unhinted columns unique on every row."""
    if ID_NAME.search(_snake(name)):
        return True
    series = _numbers_if_numeric_text(series)
    non_null = series.dropna()
    if has_target_hint or len(non_null) < 2:
        return False
    if non_null.nunique() / len(non_null) < 0.98:
        return False
    if pd.api.types.is_numeric_dtype(series.dtype):
        # measurements such as prices are often all different without being IDs
        return is_sequential_integers(non_null)
    return True


def _candidate(
    name: str,
    position: int,
    n_columns: int,
    series: pd.Series,
    any_hint: bool,
) -> TargetCandidate:
    """Score one candidate using its name, values, and position.

    ``any_hint`` says whether some column's name suggests a target. If none
    does, position is the best evidence there is, so a continuous last column
    is scored as a likely regression target instead of being penalized.
    """
    series = _numbers_if_numeric_text(series)
    is_last = position == n_columns - 1
    hint, strength = _name_hint(name, is_last)
    is_id = _is_id_like(name, series, hint is not None)
    reasons: list[str] = []
    score = 0.0
    if hint is not None and strength is not None:
        points = {"exact": 10.0, "token": 5.0, "partial": 3.0}[strength]
        score += points
        reasons.append(f"column name {strength}-matches target hint '{hint}'")
    else:
        likeness, likeness_reasons = _target_likeness(series)
        if (is_last and not any_hint and not is_id and series.notna().any()
                and pd.api.types.is_numeric_dtype(series.dtype)
                and likeness + 2.0 < CONTINUOUS_LAST_SCORE):
            likeness = CONTINUOUS_LAST_SCORE - 2.0
            likeness_reasons = ["continuous last column, likely a regression target"]
        score += likeness
        reasons.extend(likeness_reasons)
    if is_id:
        score -= 8.0
        reasons.append("ID-like column penalty")
    if is_last:
        score += 2.0
        reasons.append("last-column bonus")
    return TargetCandidate(name, score, tuple(reasons))


def _target_likeness(series: pd.Series) -> tuple[float, list[str]]:
    """Score classification-like columns above continuous, high-unique data."""
    non_null = series.dropna()
    if non_null.empty:
        return -8.0, ["no non-missing values"]

    n_unique = int(non_null.nunique())
    unique_ratio = n_unique / len(non_null)
    if pd.api.types.is_numeric_dtype(series.dtype):
        numeric = pd.to_numeric(non_null, errors="coerce")
        integer_like = numeric.notna().all() and bool(
            np.all(np.isclose(numeric.to_numpy(dtype=float), np.round(numeric)))
        )
        if integer_like and n_unique <= 20:
            return 8.0, ["low-cardinality integer target-like values"]
        if unique_ratio > 0.5 or n_unique > MAX_CLASSES:
            return -6.0, ["continuous or high-unique numeric penalty"]
        return 2.0, ["low-cardinality numeric values"]

    text = non_null.astype(str)
    average_length = float(text.str.len().mean())
    average_words = float(text.str.split().str.len().mean())
    if average_length >= 25 and average_words >= 3:
        return -8.0, ["free-text column penalty"]
    if n_unique <= MAX_CLASSES and unique_ratio <= 0.5:
        return 7.0, ["low-cardinality categorical target-like values"]
    if unique_ratio >= 0.9:
        return -6.0, ["high-unique categorical penalty"]
    return 1.0, ["categorical values"]


def detect_target(
    df: pd.DataFrame,
    user_target: str | None = None,
    *,
    candidate_columns: Sequence[str] | None = None,
) -> TargetResult:
    """Choose a target column and explain the choice.

    ID-like columns are excluded from automatic selection. A hinted constant
    column remains eligible so task validation can report the unusable target
    instead of silently choosing a different column. An explicit ``user_target``
    is validated and honored. This function never mutates ``df``.

    ``candidate_columns`` is an internal integration hook used by
    ``inspect_dataset`` to retain its existing exclusion of unusable columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("Column names must be unique before detecting a target.")
    if df.empty or len(df.columns) == 0:
        raise ValueError("Cannot detect a target in an empty DataFrame.")

    positions = {str(name): position for position, name in enumerate(df.columns)}
    if user_target is not None:
        if user_target not in df.columns:
            raise KeyError(
                f"Target column {user_target!r} not found. "
                f"Columns: {list(df.columns)}"
            )
        series = df[user_target]
        is_identifier = _is_id_like(
            user_target, series, _hint_at(df, positions[str(user_target)]) is not None
        )
        warnings: list[str] = []
        if is_identifier:
            warnings.append(
                f"Chosen target {user_target!r} appears ID-like; verify it is a meaningful label."
            )
        missing_count = int(series.isna().sum())
        if missing_count:
            warnings.append(
                f"Target {user_target!r} has {missing_count} missing value(s); "
                "they will be dropped before modelling."
            )
        alternatives = _rank_alternatives(
            df,
            excluded={user_target},
            candidate_columns=candidate_columns,
        )
        return TargetResult(
            target=user_target,
            confidence=1.0,
            reason="chosen by user",
            alternatives=alternatives[:3],
            warnings=warnings,
            missing_count=missing_count,
            confidence_level="high",
            needs_confirmation=False,
        )

    allowed = set(candidate_columns) if candidate_columns is not None else set(df.columns)
    any_hint = _any_hint(df)
    ranked: list[TargetCandidate] = []
    selectable: list[TargetCandidate] = []
    ignored_ids: list[str] = []
    for position, column in enumerate(df.columns):
        name = str(column)
        has_hint = _hint_at(df, position) is not None
        if column not in allowed and not has_hint:
            continue
        series = df.iloc[:, position]
        non_null = series.dropna()
        if (non_null.empty or non_null.nunique() <= 1) and not has_hint:
            continue
        candidate = _candidate(name, position, len(df.columns), series, any_hint)
        ranked.append(candidate)
        if _is_id_like(name, series, has_hint):
            ignored_ids.append(name)
            continue
        selectable.append(candidate)

    if not selectable:
        detail = f" ID-like columns were excluded: {ignored_ids}." if ignored_ids else ""
        raise ValueError(
            "No suitable target candidate was found; pass user_target explicitly."
            + detail
        )
    ranked.sort(key=lambda item: (item.score, positions[item.column]), reverse=True)
    selectable.sort(key=lambda item: (item.score, positions[item.column]), reverse=True)
    selected = selectable[0]
    chosen_series = df[selected.column]
    warnings = []
    if ignored_ids:
        warnings.append(f"Excluded ID-like target candidates: {ignored_ids}.")
    missing_count = int(chosen_series.isna().sum())
    if missing_count:
        warnings.append(
            f"Target {selected.column!r} has {missing_count} missing value(s); "
            "they will be dropped before modelling."
        )
    other_scores = [candidate.score for candidate in ranked if candidate != selected]
    top_two_close = bool(
        other_scores and selected.score - max(other_scores) <= 2.0
    )
    selected_is_last = positions[selected.column] == len(df.columns) - 1
    hint, strength = _name_hint(selected.column, selected_is_last)
    has_name_hint = hint is not None
    needs_confirmation = not has_name_hint or top_two_close
    if not has_name_hint:
        confidence_level: ConfidenceLevel = "low"
    elif needs_confirmation:
        confidence_level = "medium"
    elif strength == "exact":
        confidence_level = "high"
    else:
        confidence_level = "medium"
    confidence = min(0.99, max(0.05, selected.score / 10.0))
    if confidence_level == "low":
        confidence = min(confidence, 0.5)
    elif confidence_level == "medium":
        confidence = min(confidence, 0.75)
    return TargetResult(
        target=selected.column,
        confidence=confidence,
        reason="; ".join(selected.reasons),
        alternatives=[candidate for candidate in ranked if candidate != selected][:3],
        warnings=warnings,
        missing_count=missing_count,
        confidence_level=confidence_level,
        needs_confirmation=needs_confirmation,
    )


def _hint_at(df: pd.DataFrame, position: int) -> str | None:
    """Return the target hint matched by the column at ``position``, if any."""
    return _name_hint(str(df.columns[position]), position == len(df.columns) - 1)[0]


def _any_hint(df: pd.DataFrame) -> bool:
    """Tell whether any column name, identifiers aside, suggests a target."""
    return any(
        _hint_at(df, position) is not None and not ID_NAME.search(_snake(column))
        for position, column in enumerate(df.columns)
    )


def _rank_alternatives(
    df: pd.DataFrame,
    excluded: set[str],
    candidate_columns: Sequence[str] | None,
) -> list[TargetCandidate]:
    """Rank non-selected columns for a user-selected target."""
    allowed = set(candidate_columns) if candidate_columns is not None else set(df.columns)
    any_hint = _any_hint(df)
    ranked: list[TargetCandidate] = []
    for position, column in enumerate(df.columns):
        name = str(column)
        if name in excluded or column not in allowed:
            continue
        series = df.iloc[:, position]
        non_null = series.dropna()
        has_hint = _hint_at(df, position) is not None
        if (non_null.empty or non_null.nunique() <= 1) and not has_hint:
            continue
        ranked.append(_candidate(name, position, len(df.columns), series, any_hint))
    ranked.sort(
        key=lambda item: (item.score, list(map(str, df.columns)).index(item.column)),
        reverse=True,
    )
    return ranked


def detect_task_type(
    series: pd.Series,
    user_task: TaskType | None = None,
    *,
    column_kind: str | None = None,
) -> TaskTypeResult:
    """Infer a task type from target values, or honor a validated override.

    Two distinct values are binary classification. Non-numeric labels are
    multiclass classification when they contain more than two values. Numeric
    targets with many or non-integer values are regression; low-cardinality
    integer targets are treated as discrete classes.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    series = _numbers_if_numeric_text(series)
    non_null = series.dropna()
    if non_null.empty:
        raise ValueError(f"Target {series.name!r} has no non-null values.")
    n_unique = int(non_null.nunique())
    if n_unique < 2:
        raise ValueError(
            f"Target {series.name!r} has only one class; cannot train."
        )

    allowed_tasks = {"binary", "multiclass", "regression"}
    if user_task is not None and user_task not in allowed_tasks:
        raise ValueError("task must be 'binary', 'multiclass' or 'regression'")
    if user_task == "binary" and n_unique != 2:
        raise ValueError(f"task='binary' but the target has {n_unique} classes.")

    warnings: list[str] = []
    if user_task is not None:
        task = user_task
        reason = "chosen by user"
    elif n_unique == 2:
        task = "binary"
        reason = "two distinct target values"
    else:
        is_boolean = pd.api.types.is_bool_dtype(series.dtype) or column_kind == "boolean"
        is_categorical = (
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
            or isinstance(series.dtype, pd.CategoricalDtype)
        )
        if is_boolean or is_categorical:
            task = "multiclass"
            reason = f"{n_unique} distinct categorical target values"
        else:
            numeric = pd.to_numeric(non_null, errors="coerce")
            if numeric.notna().all():
                integer_like = bool(np.all(np.isclose(numeric, np.round(numeric))))
                if not integer_like or n_unique > 20:
                    task = "regression"
                    reason = (
                        f"numeric target with {n_unique} distinct values"
                        if integer_like
                        else "numeric target has non-integer values"
                    )
                else:
                    task = "multiclass"
                    unique_ratio = n_unique / len(non_null)
                    reason = (
                        f"integer target with {n_unique} classes and "
                        f"{unique_ratio:.1%} unique ratio"
                    )
            elif column_kind == "numeric":
                raise ValueError(
                    f"Target {series.name!r} is marked numeric but contains "
                    "non-numeric values."
                )
            else:
                task = "multiclass"
                reason = f"{n_unique} distinct target values"

        if task == "multiclass" and n_unique > MAX_CLASSES:
            raise ValueError(
                f"Target {series.name!r} has {n_unique} categories; more than "
                f"{MAX_CLASSES} is not supported for classification."
            )

    if task == "multiclass":
        counts = non_null.value_counts(dropna=True)
        rare_classes = counts[counts < 2]
        if not rare_classes.empty:
            warnings.append(
                f"{len(rare_classes)} multiclass label(s) have fewer than "
                "2 samples; evaluation splits may be unreliable."
            )
    return TaskTypeResult(task, reason, warnings)
