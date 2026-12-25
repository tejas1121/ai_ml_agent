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
from src.autopilot.inspect import detect_task, infer_column, parse_numeric, suggest_target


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


# Regression targets and ambiguous names -------------------------------------
def _measurements(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({"width": rng.normal(size=n), "depth": rng.normal(size=n).round(1)})


@pytest.mark.parametrize("name", ["progression", "zz"])
def test_diabetes_selects_its_last_column_as_regression(name) -> None:
    from sklearn.datasets import load_diabetes

    frame = load_diabetes(as_frame=True).frame.rename(columns={"target": name})
    report = inspect_dataset(frame)

    assert (report.target, report.task) == (name, "regression")
    assert detect_target(frame).needs_confirmation is (name == "zz")


def test_wine_cultivar_in_the_middle_beats_continuous_last_column() -> None:
    from sklearn.datasets import load_wine

    frame = load_wine(as_frame=True).frame
    frame.insert(5, "cultivar", frame.pop("target"))
    report = inspect_dataset(frame)

    assert (report.target, report.task) == ("cultivar", "multiclass")


@pytest.mark.parametrize("kind", ["unique decimals", "repeated decimals", "unique whole numbers"])
def test_unhinted_continuous_last_column_is_the_regression_target(kind) -> None:
    frame = _measurements()
    rng = np.random.default_rng(1)
    frame["city"] = rng.choice(["Pune", "Nashik", "Mumbai"], len(frame))
    frame["zz"] = {
        "unique decimals": rng.normal(size=len(frame)),
        "repeated decimals": rng.normal(size=len(frame)).round(1),
        "unique whole numbers": rng.permutation(np.arange(len(frame)) * 37),
    }[kind]

    detected = detect_target(frame)

    assert detected.target == "zz"
    assert detected.confidence_level == "low" and detected.needs_confirmation is True
    assert "continuous last column" in detected.reason
    assert inspect_dataset(frame).task == "regression"


def test_row_number_in_the_last_column_is_not_a_target() -> None:
    frame = _measurements().assign(zz=range(200))

    assert detect_target(frame).target != "zz"


@pytest.mark.parametrize(
    "name",
    ["price", "value", "amount", "cost", "salary", "revenue", "sales", "score", "rating",
     "progression", "target_value", "y"],
)
def test_common_regression_names_are_recognized_in_the_last_column(name) -> None:
    frame = _measurements()
    frame[name] = np.random.default_rng(2).normal(size=len(frame))

    detected = detect_target(frame)

    assert detected.target == name
    assert detected.confidence_level == "high" and detected.needs_confirmation is False


@pytest.mark.parametrize("feature", ["amount", "credit_score", "value"])
def test_ambiguous_feature_name_does_not_beat_a_named_class(feature) -> None:
    frame = _measurements()
    frame.insert(0, feature, np.random.default_rng(3).normal(size=len(frame)))
    frame["is_churned"] = [0, 1] * 100

    assert detect_target(frame).target == "is_churned"


# Targets stored as text -------------------------------------------------------
def test_currency_words_and_styles_parse_as_numbers() -> None:
    text = ["$1,200.50", "₹1,20,000/-", "Rs. 45,000", "rs 300", "INR 75", "80 USD", "-Rs. 5",
            "(€2.5)", "12%"]
    expected = [1200.5, 120000, 45000, 300, 75, 80, -5, -2.5, 12]

    assert parse_numeric(pd.Series(text)).tolist() == expected
    assert parse_numeric(pd.Series(["RS123", "Rs.", "EURO", "blue"])).isna().all()


@pytest.mark.parametrize("style", ["${:,.2f}", "₹{:,.0f}/-", "Rs. {:,.0f}", "{:.1f}%"])
@pytest.mark.parametrize("name", ["zz", "price"])
def test_numeric_text_target_is_regression(style, name) -> None:
    amounts = np.random.default_rng(4).uniform(1_000, 9_000, 200)
    frame = _measurements().assign(**{name: [style.format(v) for v in amounts]})

    for report in (inspect_dataset(frame), inspect_dataset(frame, target=name)):
        assert (report.target, report.task) == (name, "regression")
    _, y, _ = prepare_xy(frame, report)
    np.testing.assert_allclose(y, amounts, atol=0.51)


def test_unreadable_currency_targets_are_reported_and_dropped() -> None:
    frame = _measurements().assign(price=[f"${v:,}" for v in range(1_000, 5_000, 20)])
    frame.loc[[3, 7], "price"] = "call us"
    frame.loc[9, "price"] = None
    report = inspect_dataset(frame)

    assert report.task == "regression" and report.missing_target_rows == 3
    assert any("2 target value(s)" in warning for warning in report.warnings)
    assert len(prepare_xy(frame, report)[1]) == 197


def test_number_labels_stored_as_text_stay_classes() -> None:
    assert detect_task_type(pd.Series(["1", "2", "3"] * 20)).task_type == "multiclass"
    assert detect_task_type(pd.Series(["0", "1"] * 20)).task_type == "binary"
