"""Tests for AutoPilot target and task detection."""

import numpy as np
import pandas as pd
import pytest

from src.autopilot import (
    detect_target,
    detect_task_type,
    inspect_dataset,
    prepare_xy,
)
from src.autopilot.inspect import detect_task, infer_column, suggest_target


def test_detect_binary_target_by_name_not_position() -> None:
    frame = pd.DataFrame(
        {
            "target": ["no", "yes", "no", "yes"],
            "feature": [1, 1, 2, 2],
            "row_id": [10, 11, 12, 13],
        }
    )

    detected = detect_target(frame)
    task = detect_task_type(frame[detected.target])

    assert detected.target == "target"
    assert detected.confidence > 0
    assert task.task_type == "binary"
    assert "name exact-matches" in detected.reason
    assert any(item.column == "feature" for item in detected.alternatives)
    assert all(item.reasons for item in detected.alternatives)


def test_constant_named_target_is_selected_then_rejected_clearly() -> None:
    frame = pd.DataFrame(
        {
            "feature": np.linspace(0.0, 1.0, 30),
            "target": ["only class"] * 30,
        }
    )

    detected = detect_target(frame)

    assert detected.target == "target"
    with pytest.raises(
        ValueError,
        match=r"Target 'target' has only one class; cannot train\.",
    ):
        inspect_dataset(frame)


def test_target_likeness_prefers_unhinted_class_and_ranks_alternatives() -> None:
    from sklearn.datasets import load_wine

    wine = load_wine(as_frame=True)
    frame = wine.frame.rename(columns={"target": "cultivar"})
    columns = list(frame.columns)
    columns.remove("cultivar")
    frame = frame[columns[:5] + ["cultivar"] + columns[5:]]

    detected = detect_target(frame)
    explicit = detect_target(frame, user_target="proline")

    assert detected.target == "cultivar"
    assert detected.confidence_level == "low"
    assert detected.needs_confirmation is True
    cultivar = next(item for item in explicit.alternatives if item.column == "cultivar")
    assert cultivar.score > 0
    assert explicit.confidence_level == "high"
    assert explicit.needs_confirmation is False


def test_close_target_scores_require_confirmation() -> None:
    frame = pd.DataFrame(
        {
            "feature": [1, 2, 3, 4],
            "outcome": ["a", "b", "a", "b"],
            "label": ["x", "y", "x", "y"],
        }
    )

    detected = detect_target(frame)

    assert detected.confidence_level == "medium"
    assert detected.needs_confirmation is True


def test_legacy_detection_wrappers_keep_tuple_returns() -> None:
    frame = pd.DataFrame(
        {
            "target": ["no", "yes", "no", "yes"],
            "feature": [1, 1, 2, 2],
            "record_id": [10, 11, 12, 13],
        }
    )
    infos = {column: infer_column(frame[column]) for column in frame.columns}

    suggested, reason = suggest_target(frame, infos)
    task, task_reason = detect_task(frame["target"], infos["target"])

    assert suggested == "target"
    assert isinstance(reason, str) and reason
    assert task == "binary"
    assert isinstance(task_reason, str) and task_reason


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["cat", "dog", "bird", "cat", "dog", "bird"], "multiclass"),
        ([0, 1, 2, 0, 1, 2], "multiclass"),
    ],
)
def test_detect_multiclass_string_and_integer_labels(values, expected) -> None:
    result = detect_task_type(pd.Series(values, name="label"))

    assert result.task_type == expected


def test_detect_regression_with_many_numeric_values() -> None:
    result = detect_task_type(pd.Series(np.linspace(0.0, 10.0, 30), name="price"))

    assert result.task_type == "regression"


def test_user_target_and_task_overrides_are_honored() -> None:
    frame = pd.DataFrame(
        {
            "feature": [1, 2, 3],
            "id": [101, 102, 103],
            "chosen": [1, 2, 3],
        }
    )
    target = detect_target(frame, user_target="id")
    task = detect_task_type(
        pd.Series([1, 2, 3], name="rating"),
        user_task="regression",
    )

    assert target.target == "id"
    assert target.confidence == 1.0
    assert any("ID-like" in warning for warning in target.warnings)
    assert task.task_type == "regression"
    assert task.reason == "chosen by user"


def test_auto_detection_excludes_id_columns() -> None:
    frame = pd.DataFrame(
        {
            "record_id": range(6),
            "outcome": ["no", "yes", "no", "yes", "no", "yes"],
        }
    )

    result = detect_target(frame)

    assert result.target == "outcome"
    assert any("record_id" in warning for warning in result.warnings)


def test_missing_target_warns_and_prepare_xy_drops_rows() -> None:
    frame = pd.DataFrame(
        {
            "feature": list(range(13)),
            "target": ["no", "yes"] * 6 + [None],
        }
    )
    result = detect_target(frame, user_target="target")
    report = inspect_dataset(frame, target="target")
    features, labels, _ = prepare_xy(frame, report)

    assert result.missing_count == 1
    assert any("missing value" in warning for warning in result.warnings)
    assert report.missing_target_rows == 1
    assert len(features) == len(labels) == 12


def test_single_class_target_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="only one class; cannot train"):
        detect_task_type(pd.Series(["same", "same"], name="target"))


def test_multiclass_singleton_class_warns() -> None:
    result = detect_task_type(
        pd.Series(["common", "common", "other", "other", "rare"], name="target")
    )

    assert result.task_type == "multiclass"
    assert any("fewer than 2 samples" in warning for warning in result.warnings)


def test_unknown_user_target_is_rejected() -> None:
    with pytest.raises(KeyError, match="not found"):
        detect_target(pd.DataFrame({"value": [0, 1]}), user_target="missing")
