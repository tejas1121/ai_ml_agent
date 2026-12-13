"""Turn an inspected dataset into model-ready X, y and a preprocessing pipeline.

Two kinds of cleaning happen here, and the split between them is deliberate:

1. ``prepare_xy`` does *row-wise* fixes that use no statistics from the data:
   parse "$1,200" as 1200, map yes/no to 1/0, parse dates, drop rows without a
   target, drop exact duplicates and drop columns the report marked as unusable.
   These are safe to do once, before any train/test split.

2. ``build_preprocessor`` returns an *unfitted* scikit-learn ColumnTransformer
   for everything that learns from data: medians for imputation, category
   levels, target encodings, text vocabularies and scaling. Because it is
   fitted inside each cross-validation fold, nothing from the validation or
   test rows leaks into training.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

from src.autopilot.inspect import (
    BOOL_TOKENS,
    RARE_CLASS_ROWS,
    DatasetReport,
    normalize_frame,
    parse_datetime,
    parse_numeric,
    target_as_model_input,
)

MISSING_CATEGORY = "__missing__"


# --------------------------------------------------------------------------
# Step 1: deterministic, row-wise preparation
# --------------------------------------------------------------------------
def _merge_case_variants(s: pd.Series) -> pd.Series:
    """Treat 'Basic', 'basic' and 'BASIC ' as one category (most common spelling wins)."""
    text = s.map(lambda v: np.nan if pd.isna(v) else str(v).strip())
    folded = text.str.casefold()
    canonical = text.groupby(folded).agg(lambda g: g.value_counts().index[0])
    return folded.map(canonical).astype(object)


# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def prepare_xy(
    df: pd.DataFrame,
    report: DatasetReport,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Return features X, encoded target y and a description of the target.

    For classification ``y`` holds integers 0..k-1 and ``target_info['classes']``
    maps them back to the original labels. For regression ``y`` is float.
    """
    df = normalize_frame(df)
    tinfo = report.column(report.target)
    y_raw = target_as_model_input(df[report.target], tinfo, report.task)

    keep = y_raw.notna()
    notes: list[str] = []
    if (~keep).any():
        notes.append(f"dropped {int((~keep).sum())} rows with missing target")
    df, y_raw = df[keep], y_raw[keep]

    if drop_duplicates:
        dup = df.duplicated()
        if dup.any():
            notes.append(f"dropped {int(dup.sum())} exact duplicate rows")
            df, y_raw = df[~dup], y_raw[~dup]

    if report.task != "regression":
        counts = y_raw.astype(str).value_counts()
        rare = counts[counts < RARE_CLASS_ROWS].index
        if len(rare):
            mask = ~y_raw.astype(str).isin(rare)
            notes.append(f"dropped {int((~mask).sum())} rows from {len(rare)} rare class(es)")
            df, y_raw = df[mask], y_raw[mask]

    X = pd.DataFrame(index=df.index)
    for name in report.features():
        info = report.column(name)
        s = df[name]
        if info.kind == "numeric":
            X[name] = parse_numeric(s)
        elif info.kind == "boolean":
            X[name] = s.map(lambda v: np.nan if pd.isna(v) else float(BOOL_TOKENS[str(v).strip().lower()]))
        elif info.kind == "datetime":
            X[name] = parse_datetime(s)
        elif info.kind == "text":
            X[name] = s.map(lambda v: "" if pd.isna(v) else str(v))
        else:  # categorical (including user-kept IDs)
            X[name] = _merge_case_variants(s)
    X = X.reset_index(drop=True)

    if report.task == "regression":
        y = y_raw.to_numpy(dtype=float)
        info_out: dict[str, Any] = {"task": "regression", "classes": None}
    else:
        labels = y_raw if tinfo.kind == "numeric" else y_raw.astype(str)
        classes = sorted(pd.unique(labels), key=lambda v: (str(type(v)), v))
        lookup = {c: i for i, c in enumerate(classes)}
        y = labels.map(lookup).to_numpy(dtype=int)
        info_out = {"task": report.task, "classes": [c.item() if hasattr(c, "item") else c for c in classes]}
    info_out["n_rows"] = int(len(X))
    info_out["notes"] = notes
    return X, y, info_out


# --------------------------------------------------------------------------
# Step 2: learnable preprocessing (fitted inside CV folds)
# --------------------------------------------------------------------------
class DateFeatures(BaseEstimator, TransformerMixin):
    """Expand datetime columns into year, month, day, weekday and hour."""

    PARTS = ("year", "month", "day", "dayofweek", "hour")

    def fit(self, X, y=None):
        self.columns_ = list(X.columns) if hasattr(X, "columns") else [f"date{i}" for i in range(X.shape[1])]
        return self

    def transform(self, X):
        frame = pd.DataFrame(X, columns=self.columns_) if not hasattr(X, "columns") else X
        out = []
        for col in self.columns_:
            d = parse_datetime(frame[col])
            for part in self.PARTS:
                out.append(getattr(d.dt, part).astype(float).to_numpy())
        return np.column_stack(out) if out else np.empty((len(frame), 0))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_{p}" for c in self.columns_ for p in self.PARTS], dtype=object)


def _to_object(X):
    """Make categorical input a uniform object array with np.nan for missing."""
    frame = pd.DataFrame(X)
    return frame.astype(object).where(frame.notna(), np.nan).to_numpy()


def build_preprocessor(
    report: DatasetReport,
    scale: bool = False,
    text_max_features: int = 50,
) -> ColumnTransformer:
    """Unfitted ColumnTransformer covering every feature kind in the report.

    ``scale=True`` adds standardisation, which linear models and neural nets
    need and tree models ignore.
    """
    scaler = [("scale", StandardScaler())] if scale else []
    target_type = "continuous" if report.task == "regression" else report.task
    parts: list[tuple[str, Any, Any]] = []

    numeric = report.features("numeric")
    if numeric:
        parts.append(("numeric", Pipeline(
            [("impute", SimpleImputer(strategy="median", add_indicator=True))] + scaler
        ), numeric))

    boolean = report.features("boolean")
    if boolean:
        parts.append(("boolean", SimpleImputer(strategy="most_frequent"), boolean))

    dates = report.features("datetime")
    if dates:
        parts.append(("datetime", Pipeline(
            [("expand", DateFeatures()), ("impute", SimpleImputer(strategy="median", add_indicator=True,
                                                                  keep_empty_features=True))] + scaler
        ), dates))

    categorical = report.features("categorical")
    low = [c for c in categorical if not report.column(c).high_cardinality]
    high = [c for c in categorical if report.column(c).high_cardinality]
    # TargetEncoder cross-fits internally so a row never sees its own target
    encoder_cv = (KFold(5, shuffle=True, random_state=0) if report.task == "regression"
                  else StratifiedKFold(5, shuffle=True, random_state=0))
    to_object = FunctionTransformer(_to_object, feature_names_out="one-to-one")
    if low:
        parts.append(("categorical", Pipeline([
            ("as_object", to_object),
            ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                                     sparse_output=False)),
        ]), low))
    if high:
        parts.append(("high_card", Pipeline([
            ("as_object", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
            ("target_encode", TargetEncoder(target_type=target_type, cv=encoder_cv)),
        ] + scaler), high))

    for col in report.features("text"):
        parts.append((f"text_{col}", TfidfVectorizer(
            max_features=text_max_features, min_df=1, ngram_range=(1, 2),
            sublinear_tf=True, strip_accents="unicode",
        ), col))

    if not parts:
        raise ValueError("The report has no usable feature columns.")
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)
