"""Tests for the raw-row pipeline: leakage, robustness, export and reload."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier

import scripts.export_pipeline as cli
from scripts.test_autopilot import messy_frame
from src.autopilot import (
    FeatureConfig,
    TableCleaner,
    build_pipeline,
    build_preprocessor,
    evaluate_pipeline,
    inspect_dataset,
    load_pipeline,
    prepare_xy,
    save_pipeline,
    split_xy,
)

LINEAR = FeatureConfig.for_family("linear")


@pytest.fixture(scope="module")
def messy():
    df = messy_frame()
    report = inspect_dataset(df, target="Churn")
    X, y, info = split_xy(df, report)
    pipeline = build_pipeline(report, LogisticRegression(max_iter=2000), LINEAR).fit(X, y)
    return df, report, X, y, info, pipeline


# cleaning ------------------------------------------------------------------
def test_split_plus_cleaner_equals_prepare_xy(messy):
    df, report, X, y, _, _ = messy
    X_ready, y_ready, _ = prepare_xy(df, report)
    pd.testing.assert_frame_equal(TableCleaner.from_report(report).fit_transform(X), X_ready)
    assert (y == y_ready).all()
    assert X["Income"].iloc[0].startswith("$") and X_ready["Income"].dtype == float


def test_cleaner_keeps_every_row_and_handles_unseen_values(messy):
    df, report, X, _, _, _ = messy
    cleaner = TableCleaner.from_report(report).fit(X)
    new = X.head(3).copy()
    new.index = [10, 20, 30]
    new.loc[10] = np.nan
    new.loc[20, ["Plan", "Has Card", "Income"]] = ["BASIC", "maybe", "inf"]
    new.loc[30, "Plan"] = " Platinum "
    out = cleaner.transform(new.assign(extra=1))
    assert out.index.tolist() == [10, 20, 30] and "extra" not in out
    assert out.loc[20, "Plan"] == "Basic" and out.loc[30, "Plan"] == "Platinum"
    assert np.isnan(out.loc[20, "Has Card"]) and np.isnan(out.loc[20, "Income"])


def test_missing_required_column_is_a_clear_error(messy):
    _, _, X, _, _, pipeline = messy
    with pytest.raises(ValueError, match=r"missing required column.*Tenure"):
        pipeline.predict(X.drop(columns="Tenure"))


def test_identifier_is_dropped_despite_duplicate_rows():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"customer_id": [f"C{i}" for i in range(200)],
                       "number": range(5000, 5200),
                       "x": rng.normal(size=200), "target": rng.integers(0, 2, 200)})
    df = pd.concat([df, df.head(40)], ignore_index=True)
    report = inspect_dataset(df, target="target")
    assert report.features() == ["x"]
    assert "customer_id" in report.quality_report.id_like_columns


def test_day_first_is_recorded_and_used_for_a_single_row(messy):
    _, report, X, _, _, _ = messy
    assert report.column("Signup Date").dayfirst is True
    row = X.head(1).assign(**{"Signup Date": "02/03/2021"})
    cleaned = TableCleaner.from_report(report).fit(X).transform(row)
    assert cleaned["Signup Date"].iloc[0] == pd.Timestamp("2021-03-02")


def test_ambiguous_dates_warn():
    n = 60
    df = pd.DataFrame({"d": [f"{i % 9 + 1:02d}/{i % 7 + 2:02d}/2021" for i in range(n)],
                       "x": range(n), "target": [0, 1] * (n // 2)})
    report = inspect_dataset(df, target="target")
    assert any("day/month or month/day" in w for w in report.warnings)


# leakage -------------------------------------------------------------------
def test_random_target_scores_like_chance():
    """With a random target, any AUC clearly above 0.5 would mean leakage."""
    rng = np.random.default_rng(3)
    n = 1500
    df = pd.DataFrame({
        "city": rng.choice([f"c{i}" for i in range(300)], n),  # target-encoded
        "when": pd.date_range("2020-01-01", periods=n).strftime("%d/%m/%Y"),
        **{f"x{i}": rng.normal(size=n) for i in range(6)},
        "target": rng.integers(0, 2, n),
    })
    report = inspect_dataset(df, target="target")
    assert report.column("city").high_cardinality
    X, y, _ = split_xy(df, report)
    pipeline = build_pipeline(report, LogisticRegression(max_iter=2000), LINEAR)
    assert abs(evaluate_pipeline(pipeline, X, y, "binary")["roc_auc"].mean() - 0.5) < 0.06


def test_learnt_values_come_from_training_rows_only(messy):
    _, report, X, y, _, _ = messy
    train = np.arange(200)
    pipeline = build_pipeline(report, config=LINEAR).fit(X.iloc[train], y[train])
    imputer = pipeline.named_steps["features"].named_transformers_["numeric"].named_steps["impute"]
    age = report.features("numeric").index("Age")
    ages = X["Age"].astype(float)
    assert imputer.statistics_[age] == ages.iloc[train].median()
    onehot = pipeline.named_steps["features"].named_transformers_["categorical"]
    # a level that occurs only in unseen rows must not have become a feature
    unseen = X.iloc[200:205].assign(Plan="OnlyInTest")
    assert np.isfinite(pipeline.transform(unseen)).all()
    assert not any("OnlyInTest" in str(c) for c in onehot.named_steps["onehot"].categories_[0])


# robustness ----------------------------------------------------------------
@pytest.mark.parametrize("config", [FeatureConfig(), LINEAR, FeatureConfig.basic()])
def test_output_is_finite_with_matching_unique_names(messy, config):
    _, report, X, y, _, _ = messy
    pipeline = build_pipeline(report, config=config).fit(X, y)
    names = pipeline[-1].get_feature_names_out()
    out = pipeline.transform(X)
    assert out.shape == (len(X), len(names)) and len(set(names)) == len(names)
    assert np.isfinite(out).all()


def test_default_preprocessor_has_no_engineered_extras(messy):
    df, report, *_ = messy
    X, y, _ = prepare_xy(df, report)
    names = build_preprocessor(report).fit(X, y).get_feature_names_out()
    assert not any(key in n for n in names for key in ("_sin", "frequency", "elapsed", " * "))


def test_all_missing_row_and_all_missing_fold_column():
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({
        "num": rng.normal(size=n), "late": np.r_[np.full(60, np.nan), rng.normal(size=60)],
        "when": np.r_[np.full(60, None), pd.date_range("2020-01-01", periods=60).astype(str)],
        "note": ["" if i < 60 else f"customer wrote message number {i} today" for i in range(n)],
        "target": [0, 1] * 60,
    })
    report = inspect_dataset(df, target="target")
    assert set(report.features()) == {"num", "late", "when", "note"}
    X, y, _ = split_xy(df, report)
    for config in (FeatureConfig(), LINEAR):
        # the first 60 rows have no value at all in three of the four columns
        pipeline = build_pipeline(report, DecisionTreeClassifier(random_state=0), config)
        pipeline.fit(X.iloc[:60], y[:60])
        assert len(pipeline.predict(X.iloc[60:])) == 60
        blank = pd.DataFrame([[None] * X.shape[1]], columns=X.columns)
        assert len(pipeline.predict(blank)) == 1


def test_nested_json_infinity_and_pandas_dtypes():
    n = 60
    df = pd.DataFrame({
        "tags": [["a", "b"] if i % 2 else {"k": 1} for i in range(n)],
        "big": np.r_[np.inf, np.arange(n - 1) * 1.5],
        "whole": pd.array([None, *([1, 2, 3] * n)[: n - 1]], dtype="Int64"),
        "level": pd.Categorical((["low", "HIGH", "?"] * n)[:n]),
        "target": (["x", "y", "z"] * n)[1: n + 1],
        "flag": pd.array([None, *([True, False, False, True] * n)[: n - 1]], dtype="boolean"),
    })
    df["target"] = np.random.default_rng(0).permutation(df["target"])
    report = inspect_dataset(df, target="target")
    X, y, _ = split_xy(df, report)
    out = build_pipeline(report, config=LINEAR).fit(X, y).transform(X)
    assert set(report.features()) == {"tags", "big", "whole", "level", "flag"}
    assert np.isfinite(out).all()


# export --------------------------------------------------------------------
def test_export_and_reload(messy, tmp_path):
    df, report, X, y, info, pipeline = messy
    scores = {"roc_auc": np.array([0.7, 0.8])}
    path, description = save_pipeline(tmp_path / "new" / "m.joblib", pipeline, report, info, X, y,
                                      LINEAR, scores)
    bundle = load_pipeline(path)
    # the original raw table, still containing IDs, the target and leaky columns
    predicted = bundle.predict(df)
    assert len(predicted) == len(df) and set(predicted) == {"Yes", "No"}
    probabilities = bundle.predict_proba(df)
    assert list(probabilities.columns) == ["No", "Yes"]
    assert np.allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(bundle.pipeline.predict_proba(X), pipeline.predict_proba(X))
    meta = json.loads(description.read_text(encoding="utf-8"))
    assert meta["classes"] == ["No", "Yes"] and meta["cv_scores"]["roc_auc"] == [0.7, 0.8]
    assert "Churn Flag" in meta["dropped_columns"]
    with pytest.raises(ValueError, match="joblib"):
        save_pipeline(tmp_path / "m.pkl", pipeline, report, info, X, y)


def test_one_row_scores_the_same_as_in_a_batch(messy):
    _, _, X, _, _, pipeline = messy
    batch = pipeline.predict_proba(X.head(5))
    single = np.vstack([pipeline.predict_proba(X.iloc[[i]]) for i in range(5)])
    np.testing.assert_allclose(single, batch)


def test_refitting_is_deterministic(messy, tmp_path):
    df, report, X, y, info, pipeline = messy
    again = build_pipeline(report, LogisticRegression(max_iter=2000), LINEAR).fit(X, y)
    np.testing.assert_array_equal(pipeline.predict_proba(X), again.predict_proba(X))
    metas = [json.loads(save_pipeline(tmp_path / f"{i}.joblib", p, report, info, X, y, LINEAR)[1]
                        .read_text(encoding="utf-8")) for i, p in enumerate((pipeline, again))]
    assert metas[0]["training_data_sha1"] == metas[1]["training_data_sha1"]


def test_regression_bundle_and_version_warning(tmp_path):
    import joblib

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    df["price"] = df["a"] * 3 + rng.normal(0, 0.5, 100)
    report = inspect_dataset(df, target="price")
    X, y, info = split_xy(df, report)
    path, _ = save_pipeline(tmp_path / "r.joblib", build_pipeline(report, Ridge(), LINEAR).fit(X, y),
                            report, info, X, y, LINEAR)
    bundle = load_pipeline(path)
    assert np.corrcoef(bundle.predict(df), y)[0, 1] > 0.9
    with pytest.raises(ValueError, match="only available for classification"):
        bundle.predict_proba(df)
    payload = joblib.load(path)
    payload["metadata"]["versions"]["pandas"] = "0.1"
    joblib.dump(payload, path)
    with pytest.warns(UserWarning, match="pandas 0.1"):
        load_pipeline(path)
    joblib.dump([1], path)
    with pytest.raises(ValueError, match="not an AutoPilot pipeline"):
        load_pipeline(path)


def test_command_line_export(tmp_path, capsys):
    source = tmp_path / "churn.csv"
    messy_frame(200).to_csv(source, index=False)
    out = tmp_path / "churn.joblib"
    assert cli.main([str(source), "--target", "Churn", "--family", "linear", "--out", str(out)]) == 0
    assert out.exists() and out.with_suffix(".json").exists()
    assert "identical predictions: yes" in capsys.readouterr().out


def test_command_line_refuses_frozen_results():
    with pytest.raises(SystemExit, match="frozen"):
        cli.check_output_path((cli.PROJECT_ROOT / "results" / "x.joblib").resolve())
    cli.check_output_path((cli.PROJECT_ROOT / "results" / "demo" / "x.joblib").resolve())
    cli.check_output_path(Path.home() / "x.joblib")
