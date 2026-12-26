from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.autopilot import automl, build_quality_report, inspect_dataset
from src.autopilot.models import ZooModel


def test_missing_duplicates_outliers_constants_and_target_exclusion() -> None:
    frame = pd.DataFrame(
        {
            "income": [0, 1, 2, 3, 4, None, None, None, None, 100],
            "constant": ["same"] * 10,
            "target": ["no", "yes"] * 5,
        }
    )

    report = build_quality_report(frame, "target", "binary")

    assert report.missing_percent_by_column["income"] == 40.0
    assert report.overall_missing_percent == 40.0 / 3
    assert report.duplicate_rows == 2
    assert report.outliers_by_column["income"]["count"] == 1
    assert report.constant_columns == ["constant"]
    assert "target" not in report.outliers_by_column
    assert "target" not in report.constant_columns
    assert any("income" in warning and "40% missing" in warning for warning in report.warnings)
    assert report.to_dict()["overall_missing_percent"] == report.overall_missing_percent
    assert len(report.to_text()) <= 1500


def test_duplicate_rows_and_near_constant_columns() -> None:
    frame = pd.DataFrame(
        {
            "near": ["common"] * 199 + ["rare"],
            "measurement": np.random.default_rng(42).normal(size=200),
            "target": ["a", "b"] * 100,
        }
    )
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    report = build_quality_report(frame, "target", "binary")

    assert report.duplicate_rows == 1
    assert np.isclose(report.duplicate_percent, 100 / 201)
    assert report.near_constant_columns == ["near"]


def test_high_cardinality_categorical_excludes_id_like_columns() -> None:
    frame = pd.DataFrame(
        {
            "category": [f"item-{index % 5}" for index in range(8)],
            "record_id": [f"id-{index}" for index in range(8)],
            "target": ["no", "yes"] * 4,
        }
    )

    report = build_quality_report(frame, "target", "binary")

    assert report.high_cardinality_categorical_columns == ["category"]


def test_empty_column_and_all_categorical_data() -> None:
    frame = pd.DataFrame(
        {
            "empty": [None] * 6,
            "color": ["red", "blue", "green", "red", "blue", "green"],
            "target": ["no", "yes"] * 3,
        }
    )

    report = build_quality_report(frame, "target", "binary")

    assert report.missing_percent_by_column["empty"] == 100.0
    assert report.constant_columns == []
    assert report.outliers_by_column == {}
    assert report.high_cardinality_categorical_columns == []
    assert report.class_counts == {"no": 3, "yes": 3}
    assert report.minority_percent == 50.0


def test_all_numeric_no_missing_and_binary_target() -> None:
    frame = pd.DataFrame(
        {
            "measurement": np.linspace(0.0, 1.0, 20),
            "target": [0, 1] * 10,
        }
    )

    report = build_quality_report(frame, "target", "binary")

    assert all(percent == 0 for percent in report.missing_percent_by_column.values())
    assert report.overall_missing_percent == 0
    assert report.outlier_sampled is False
    assert report.outlier_sample_size == len(frame)
    assert "measurement" in report.outliers_by_column
    assert "target" not in report.outliers_by_column
    assert report.class_counts == {"0": 10, "1": 10}
    assert report.minority_percent == 50.0


def test_multiclass_counts() -> None:
    frame = pd.DataFrame(
        {
            "feature": ["x", "y", "x", "y", "z", "z"],
            "target": ["a", "a", "a", "b", "b", "c"],
        }
    )

    report = build_quality_report(frame, "target", "multiclass")

    assert report.class_counts == {"a": 3, "b": 2, "c": 1}
    assert np.isclose(report.minority_percent, 100 / 6)


def test_regression_target_skewness_and_target_feature_exclusion() -> None:
    frame = pd.DataFrame(
        {
            "feature": np.arange(20, dtype=float),
            "target": [0.0] * 19 + [100.0],
        }
    )

    report = build_quality_report(frame, "target", "regression")

    assert report.class_counts is None
    assert report.minority_percent is None
    assert report.target_skewness is not None and report.target_skewness > 2
    assert "target" not in report.outliers_by_column
    assert "target" not in report.constant_columns
    assert "target" not in report.high_cardinality_categorical_columns


def test_inspection_exposes_quality_report_and_serializes_it() -> None:
    frame = pd.DataFrame(
        {
            "feature": [0, 1, 2, 3, 4, 5],
            "target": ["no", "yes"] * 3,
        }
    )

    report = inspect_dataset(frame, target="target")

    assert report.quality_report is not None
    assert report.quality_report.class_counts == {"no": 3, "yes": 3}
    assert report.to_dict()["quality_report"]["class_counts"] == {
        "no": 3,
        "yes": 3,
    }
    assert "DATA QUALITY" in report.to_text()


def test_large_dataset_outlier_checks_use_fixed_seed_sample() -> None:
    row_count = 200_001
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "measurement": rng.normal(size=row_count),
            "target": np.tile(["a", "b"], row_count // 2 + 1)[:row_count],
        }
    )

    report = build_quality_report(frame, "target", "binary")
    sampled = frame.sample(n=200_000, random_state=0)
    values = sampled["measurement"]
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    expected_count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())

    assert report.outlier_sampled is True
    assert report.outlier_sample_size == 200_000
    assert report.outliers_by_column["measurement"]["n_values"] == 200_000
    assert report.outliers_by_column["measurement"]["count"] == expected_count
    assert any("fixed-seed random sample" in warning for warning in report.warnings)
    assert "seed 0" in report.to_text()


def test_outlier_warnings_are_summarized_and_severe_columns_are_individual() -> None:
    base = np.linspace(-1.0, 1.0, 97)
    frame_data = {
        f"mild_{index}": np.concatenate([base, np.full(5, 100.0)])
        for index in range(27)
    }
    frame_data["severe"] = np.concatenate([base[:96], np.full(6, 100.0)])
    frame_data["target"] = ["no", "yes"] * 51
    report = build_quality_report(pd.DataFrame(frame_data), "target", "binary")

    mild_warnings = [warning for warning in report.warnings if "Mild outliers in" in warning]
    assert len(mild_warnings) == 1
    assert "27 columns" in mild_warnings[0]
    assert "max 4.9%" in mild_warnings[0]
    assert any("Column 'severe'" in warning for warning in report.warnings)
    assert not any("Column 'mild_" in warning for warning in report.warnings)


def test_quality_report_lists_id_and_free_text_columns_as_information() -> None:
    frame = pd.DataFrame(
        {
            "customer_id": [
                f"Customer account identifier reference number {index}"
                for index in range(30)
            ],
            "notes": [
                f"Customer feedback about their recent account service {index}."
                for index in range(30)
            ],
            "target": ["no", "yes"] * 15,
        }
    )

    report = build_quality_report(frame, "target", "binary")

    assert report.id_like_columns == ["customer_id"]
    assert "customer_id" not in report.free_text_columns
    assert report.free_text_columns == ["notes"]
    assert "ID-like columns: customer_id" in report.to_text()
    assert "Free-text columns: notes" in report.to_text()
    assert "Free-text columns: customer_id" not in report.to_text()
    assert not any("customer_id" in warning or "notes" in warning for warning in report.warnings)


def test_unique_and_evenly_spaced_datetime_warnings_do_not_drop_columns() -> None:
    row_count = 300
    dates = pd.date_range("2025-01-01", periods=row_count)
    near_unique_dates = dates.to_list()
    near_unique_dates[150] = near_unique_dates[149]
    frame = pd.DataFrame(
        {
            "signup_date": dates.astype(str),
            "event_date": pd.Series(near_unique_dates).astype(str),
            "target": ["no", "yes"] * (row_count // 2),
        }
    )

    report = inspect_dataset(frame, target="target")
    warnings = report.quality_report.warnings

    assert any(
        "signup_date" in warning and "unique value per row" in warning
        for warning in warnings
    )
    assert any(
        "event_date" in warning and "near-unique and evenly spaced" in warning
        for warning in warnings
    )
    assert report.column("signup_date").action == "use"
    assert report.column("event_date").action == "use"


def test_datetime_quality_warning_is_exposed_in_run_warnings(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        automl.autopilot_meta, "DEFAULT_MEMORY_DB", tmp_path / "memory.db"
    )
    row_count = 120
    rng = np.random.default_rng(77)
    frame = pd.DataFrame(
        {
            "signup_date": pd.date_range("2024-01-01", periods=row_count).astype(str),
            "signal": rng.normal(size=row_count),
            "target": ["no", "yes"] * (row_count // 2),
        }
    )

    result = automl.run_automl(
        frame,
        "target",
        task="binary",
        zoo=[
            ZooModel(
                "logistic_regression",
                "linear",
                LogisticRegression(max_iter=500),
            )
        ],
        folds=3,
        max_trials=0,
        ensemble=False,
        explain=False,
    )

    assert (
        "Date/datetime column 'signup_date' has a unique value per row and may act "
        "like a row ID or leak time order."
    ) in result.details["warnings"]


def test_float_classification_labels_are_rendered_as_integers() -> None:
    frame = pd.DataFrame(
        {
            "feature": np.arange(13),
            "target": [0.0, 1.0] * 6 + [np.nan],
        }
    )

    from src.autopilot import inspect_dataset

    report = inspect_dataset(frame)

    assert report.target_summary["counts"] == {"0": 6, "1": 6}
    assert report.quality_report.class_counts == {"0": 6, "1": 6}


def test_inspection_warnings_prioritize_leakage_missingness_then_duplicates() -> None:
    rng = np.random.default_rng(17)
    frame = pd.DataFrame(
        {
            "feature": rng.normal(size=40),
            "missing_feature": [np.nan] * 16 + list(rng.normal(size=24)),
            "leaky": ["yes", "no"] * 20,
            "target": ["yes", "no"] * 20,
        }
    )
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    from src.autopilot import inspect_dataset

    report = inspect_dataset(frame)
    leakage_index = next(i for i, warning in enumerate(report.warnings) if "leakage" in warning)
    missing_index = next(i for i, warning in enumerate(report.warnings) if "missing" in warning.lower())
    duplicate_index = next(i for i, warning in enumerate(report.warnings) if "duplicate" in warning.lower())

    assert leakage_index < missing_index < duplicate_index
