"""Tests for the Phase 3 feature-engineering, encoding and scaling transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from src.autopilot.features import (
    ROBUST_CLIP,
    ColumnScaler,
    DateFeatures,
    FeatureConfig,
    FrequencyEncoder,
    NumericInteractions,
    SafeTfidfVectorizer,
    TextStatistics,
)
from src.autopilot.inspect import infer_dayfirst, parse_datetime


def as_frame(transformer, X) -> pd.DataFrame:
    return pd.DataFrame(transformer.transform(X), columns=transformer.get_feature_names_out())


# dates ---------------------------------------------------------------------
def test_one_column_never_mixes_day_month_conventions():
    dates = pd.Series(["31/01/2020", "01/02/2020", "13/02/2020"])
    assert infer_dayfirst(dates)
    assert parse_datetime(dates).dt.month.tolist() == [1, 2, 2]
    american = pd.Series(["01/31/2020", "02/01/2020"])
    assert not infer_dayfirst(american)
    assert parse_datetime(american).dt.month.tolist() == [1, 2]


def test_iso_dates_ignore_dayfirst():
    iso = pd.Series(["2020-02-03", "2020-12-01"])
    assert parse_datetime(iso, dayfirst=True).dt.month.tolist() == [2, 12]


def test_mixed_timezones_become_naive_utc():
    parsed = parse_datetime(pd.Series(["2020-01-01T00:00:00+05:30", "2020-01-02", None]))
    assert parsed.dt.tz is None
    assert parsed[0] == pd.Timestamp("2019-12-31 18:30")
    assert parsed[1] == pd.Timestamp("2020-01-02") and pd.isna(parsed[2])
    aware = pd.Series(pd.date_range("2020-01-01", periods=2, tz="Asia/Kolkata"))
    assert parse_datetime(aware).dt.tz is None


def test_date_features_values():
    X = pd.DataFrame({
        "start": pd.to_datetime(["2020-01-04", "2020-12-07", None]),
        "end": pd.to_datetime(["2020-01-14", "2020-12-08", "2021-01-01"]),
    })
    out = as_frame(DateFeatures(extras=True).fit(X), X)
    assert out["start_is_weekend"].tolist()[:2] == [1.0, 0.0]
    assert out["start_elapsed_days"].tolist()[:2] == [0.0, 338.0]
    assert out["days_start_to_end"].tolist()[:2] == [10.0, 1.0]
    assert out["start_month_cos"][1] == pytest.approx(1.0)
    assert out.filter(like="start_").iloc[2].isna().all()


def test_constant_date_parts_are_dropped_but_never_all():
    X = pd.DataFrame({"d": pd.date_range("2020-01-01", periods=40)})
    names = DateFeatures(extras=True).fit(X).get_feature_names_out()
    assert "d_hour" not in names and "d_month" in names
    empty = pd.DataFrame({"d": pd.to_datetime([None, None])})
    assert DateFeatures(extras=True).fit(empty).transform(empty).shape == (2, 1)


def test_elapsed_days_use_training_reference():
    train = pd.DataFrame({"d": pd.to_datetime(["2020-01-01", "2020-01-11"])})
    new = pd.DataFrame({"d": pd.to_datetime(["2019-12-31"])})
    assert as_frame(DateFeatures(extras=True).fit(train), new)["d_elapsed_days"][0] == -1


# text ----------------------------------------------------------------------
def test_tfidf_survives_a_fold_without_words():
    vectorizer = SafeTfidfVectorizer()
    assert vectorizer.fit_transform(pd.Series(["", "a", "!"])).shape == (3, 0)
    assert vectorizer.transform(pd.Series(["real words"])).shape == (1, 0)
    assert len(vectorizer.get_feature_names_out()) == 0
    assert clone(vectorizer).fit(["good words"]).transform(["good"]).shape[1] > 0


def test_text_statistics():
    X = pd.DataFrame({"t": ["AB 12!", "", None]})
    out = as_frame(TextStatistics().fit(X), X)
    assert out["t_log_words"][0] == pytest.approx(np.log1p(2))
    assert out["t_digit_share"][0] == pytest.approx(2 / 6)
    assert out["t_upper_share"][0] == pytest.approx(2 / 6)
    assert out["t_exclaim_question"][0] == 1
    assert (out.iloc[1:] == 0).all().all()


# categories ----------------------------------------------------------------
def test_frequency_encoder_unseen_is_zero():
    encoder = FrequencyEncoder().fit(pd.DataFrame({"c": ["a", "a", "a", "b"]}))
    assert encoder.transform(pd.DataFrame({"c": ["a", "b", "new"]})).ravel().tolist() == [0.75, 0.25, 0]


# scaling -------------------------------------------------------------------
def test_auto_scaler_chooses_per_column():
    rng = np.random.default_rng(0)
    normal = rng.normal(50, 10, 500)
    skewed = rng.lognormal(0, 1, 500)
    high, both = normal.copy(), normal.copy()
    high[:8] = 9_000_000
    both[:4], both[4:8] = 9_000_000, -9_000_000
    X = np.column_stack([normal, skewed, np.ones(500), high, both])
    scaler = ColumnScaler("auto").fit(X)
    assert scaler.methods_[:3] == ["standard", "power", "standard"]
    assert scaler.methods_[4] == "robust"
    out = scaler.transform(X)
    assert np.isfinite(out).all() and np.abs(out).max() <= ROBUST_CLIP
    # ordinary rows are not squashed by the outliers, whichever method was picked
    assert (out[8:, 3:].std(axis=0) > 0.3).all()


def test_scaler_options_and_empty_input():
    X = np.random.default_rng(0).normal(size=(50, 2))
    assert np.allclose(ColumnScaler("standard").fit_transform(X), StandardScaler().fit_transform(X))
    assert ColumnScaler("minmax").fit(X).transform(X * 10).max() == pytest.approx(1)
    assert ColumnScaler("auto").fit_transform(np.empty((5, 0))).shape == (5, 0)
    with pytest.raises(ValueError, match="method must be"):
        ColumnScaler("nope").fit(X)


# interactions --------------------------------------------------------------
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_interactions_find_a_product(task):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
    signal = (X["a"] * X["b"]).to_numpy()
    y = {"binary": (signal > 0).astype(int),
         "multiclass": np.digitize(signal, [-0.3, 0.3]), "regression": signal}[task]
    names = NumericInteractions(task).fit(X, y).get_feature_names_out(X.columns)
    assert names[0] == "a * b"


def test_interactions_ignore_noise():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 8))
    assert NumericInteractions("binary").fit(X, rng.integers(0, 2, 500)).pairs_ == []


def test_ratio_is_limited_to_training_range():
    rng = np.random.default_rng(2)
    X = rng.uniform(1, 10, size=(400, 2))
    model = NumericInteractions("regression").fit(X, X[:, 0] / X[:, 1])
    assert (0, 1, "/") in model.pairs_
    out = model.transform(np.array([[5.0, 1e-8], [5.0, 0.0]]))
    assert np.isfinite(out).all() and out.max() <= 100


def test_config_presets():
    assert FeatureConfig.for_family("tree").scale is False
    assert FeatureConfig.for_family("linear", interactions=False).scale == "auto"
    assert not FeatureConfig.basic().date_extras
    with pytest.raises(ValueError):
        FeatureConfig.for_family("other")
