"""Turn an inspected dataset into model-ready X, y and a preprocessing pipeline.

Two kinds of cleaning happen here, and the split between them is deliberate:

1. ``split_xy`` picks the usable rows and columns (no missing targets, exact
   duplicates or rare classes) and encodes the target. ``TableCleaner`` then
   does *row-wise* fixes: parse "$1,200" as 1200, map yes/no to 1/0, parse
   dates. ``prepare_xy`` is the two together. The exported pipeline contains
   its own ``TableCleaner``, so it accepts raw rows directly.

2. ``build_preprocessor`` returns an *unfitted* scikit-learn ColumnTransformer
   for everything that learns from data: medians for imputation, category
   levels, target encodings, text vocabularies and scaling. Because it is
   fitted inside each cross-validation fold, nothing from the validation or
   test rows leaks into training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, TargetEncoder

from src.autopilot.features import (
    ColumnScaler,
    DateFeatures,
    FeatureConfig,
    FrequencyEncoder,
    NumericInteractions,
    SafeTfidfVectorizer,
    TextStatistics,
)
from src.autopilot.inspect import (
    BOOL_TOKENS,
    RARE_CLASS_ROWS,
    ColumnInfo,
    DatasetReport,
    normalize_frame,
    parse_datetime,
    parse_numeric,
    target_as_model_input,
)
from src.autopilot.target import class_labels_as_strings

MISSING_CATEGORY = "__missing__"


# --------------------------------------------------------------------------
# Step 1: deterministic, row-wise preparation
# --------------------------------------------------------------------------
def _category_text(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return trimmed category labels and their case-insensitive keys."""
    text = s.map(lambda v: np.nan if pd.isna(v) else str(v).strip()).astype(object)
    return text, text.map(lambda v: np.nan if pd.isna(v) else v.casefold()).astype(object)


class TableCleaner(BaseEstimator, TransformerMixin):
    """Turn raw table rows into typed feature columns, one output row per input row.

    ``columns`` lists ``(name, kind, dayfirst)`` for each feature, normally from
    ``TableCleaner.from_report(report)``. The only thing learnt in ``fit`` is
    the usual spelling of each category, so 'Basic', 'basic' and 'BASIC ' become
    one level. Unreadable values become missing, and extra columns are ignored.
    """

    def __init__(self, columns: list[tuple[str, str, bool | None]]):
        self.columns = columns

    @classmethod
    def from_report(cls, report: DatasetReport) -> TableCleaner:
        infos = [report.column(name) for name in report.features()]
        return cls([(info.name, info.kind, info.dayfirst) for info in infos])

    def _raw(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TableCleaner needs a pandas DataFrame with named columns.")
        frame = normalize_frame(X, drop_empty_rows=False)
        missing = [name for name, _, _ in self.columns if name not in frame.columns]
        if missing:
            raise ValueError(f"Input is missing required column(s): {missing}")
        return frame

    def fit(self, X, y=None):
        frame = self._raw(X)
        self.spellings_: dict[str, dict[str, str]] = {}
        for name, kind, _ in self.columns:
            if kind == "categorical":
                text, key = _category_text(frame[name])
                self.spellings_[name] = {
                    k: group.value_counts().index[0] for k, group in text.groupby(key)
                }
        return self

    def transform(self, X):
        frame = self._raw(X)
        out: dict[str, pd.Series] = {}
        for name, kind, dayfirst in self.columns:
            s = frame[name]
            if kind == "numeric":
                out[name] = parse_numeric(s)
            elif kind == "boolean":
                out[name] = s.map(
                    lambda v: np.nan if pd.isna(v) else BOOL_TOKENS.get(str(v).strip().lower(), np.nan)
                ).astype(float)
            elif kind == "datetime":
                out[name] = parse_datetime(s, dayfirst)
            elif kind == "text":
                out[name] = s.map(lambda v: "" if pd.isna(v) else str(v)).astype(object)
            else:  # categorical (including user-kept IDs)
                text, key = _category_text(s)
                out[name] = key.map(self.spellings_[name]).astype(object).where(
                    key.isin(self.spellings_[name].keys()), text
                )
        return pd.DataFrame(out, index=frame.index)

    def get_feature_names_out(self, input_features=None):
        return np.array([name for name, _, _ in self.columns], dtype=object)


@dataclass
class RemovedRows:
    """How many rows were left out of modelling, and why."""

    empty: int = 0
    missing_target: int = 0
    unreadable_target: int = 0
    duplicates: int = 0
    small_classes: dict[str, int] = field(default_factory=dict)  # label -> rows

    @property
    def total(self) -> int:
        return (self.empty + self.missing_target + self.unreadable_target + self.duplicates
                + sum(self.small_classes.values()))

    def to_text(self) -> str:
        classes = ", ".join(f"{label!r} ({n} rows)" for label, n in self.small_classes.items())
        return "\n".join([
            f"Rows removed before the split: {self.total}",
            f"  completely empty rows   : {self.empty}",
            f"  missing target          : {self.missing_target}",
            f"  unreadable target       : {self.unreadable_target}",
            f"  exact duplicate rows    : {self.duplicates}",
            f"  classes too small       : {classes or 'none'}",
        ])


def drop_unusable_rows(
    df: pd.DataFrame,
    target: str,
    labels: pd.Series,
    task: str,
    drop_duplicates: bool = True,
    min_class_rows: int = RARE_CLASS_ROWS,
) -> tuple[pd.DataFrame, pd.Series, RemovedRows]:
    """Drop rows without a usable target, exact duplicates and very small classes.

    ``labels`` is the parsed target from ``target_as_model_input``. Everything
    that is dropped is counted in the returned ``RemovedRows``.
    """
    removed = RemovedRows(empty=int(df.attrs.get("empty_rows_dropped", 0)))
    keep = labels.notna()
    removed.missing_target = int(df[target].isna().sum())
    removed.unreadable_target = int((~keep).sum()) - removed.missing_target
    df, labels = df[keep], labels[keep]
    if drop_duplicates:
        # compare parsed targets, so "Yes" and "yes " do not hide a duplicate
        duplicate = df.assign(**{target: labels}).duplicated()
        removed.duplicates = int(duplicate.sum())
        df, labels = df[~duplicate], labels[~duplicate]
    if task != "regression":
        counts = class_labels_as_strings(labels).value_counts()
        removed.small_classes = {
            str(label): int(n) for label, n in counts.items() if n < min_class_rows
        }
        if removed.small_classes:
            large = ~class_labels_as_strings(labels).isin(removed.small_classes)
            df, labels = df[large], labels[large]
    return df, labels, removed


def class_values(labels: pd.Series, info: ColumnInfo) -> pd.Series:
    """Return class labels in the form used for ``target_info['classes']``."""
    return labels if info.kind == "numeric" else labels.astype(str)


def encode_target(labels: pd.Series, classes: list[Any]) -> np.ndarray:
    """Encode class labels as their position in ``classes``."""
    codes = labels.map({label: i for i, label in enumerate(classes)})
    if codes.isna().any():
        raise ValueError(f"Unknown class label(s): {sorted(map(str, labels[codes.isna()].unique()))}")
    return codes.to_numpy(dtype=int)


def split_xy(
    df: pd.DataFrame,
    report: DatasetReport,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Return *raw* feature rows, encoded target y and a description of the target.

    For classification ``y`` holds integers 0..k-1 and ``target_info['classes']``
    maps them back to the original labels. For regression ``y`` is float.
    """
    df = normalize_frame(df)
    tinfo = report.column(report.target)
    y_raw = target_as_model_input(df[report.target], tinfo, report.task)

    df, y_raw, removed = drop_unusable_rows(
        df, report.target, y_raw, report.task, drop_duplicates
    )
    notes: list[str] = []
    if removed.missing_target or removed.unreadable_target:
        notes.append(f"dropped {removed.missing_target + removed.unreadable_target} rows with missing target")
    if removed.duplicates:
        notes.append(f"dropped {removed.duplicates} exact duplicate rows")
    if removed.small_classes:
        notes.append(f"dropped {sum(removed.small_classes.values())} rows from "
                     f"{len(removed.small_classes)} rare class(es): {', '.join(removed.small_classes)}")

    X = df[report.features()].reset_index(drop=True)

    if report.task == "regression":
        y = y_raw.to_numpy(dtype=float)
        info_out: dict[str, Any] = {"task": "regression", "classes": None}
    else:
        labels = class_values(y_raw, tinfo)
        classes = sorted(pd.unique(labels), key=lambda v: (str(type(v)), v))
        y = encode_target(labels, classes)
        info_out = {"task": report.task, "classes": [c.item() if hasattr(c, "item") else c for c in classes]}
    info_out["n_rows"] = int(len(X))
    info_out["notes"] = notes
    return X, y, info_out


def prepare_xy(
    df: pd.DataFrame,
    report: DatasetReport,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Like ``split_xy``, but with the features already cleaned and typed."""
    X, y, info = split_xy(df, report, drop_duplicates)
    return TableCleaner.from_report(report).fit_transform(X), y, info


# --------------------------------------------------------------------------
# Step 2: learnable preprocessing (fitted inside CV folds)
# --------------------------------------------------------------------------
def _to_object(X):
    """Make categorical input a uniform object array with np.nan for missing."""
    frame = pd.DataFrame(X)
    return frame.astype(object).where(frame.notna(), np.nan).to_numpy()


def build_preprocessor(
    report: DatasetReport,
    scale: bool | str = False,
    text_max_features: int = 50,
    config: FeatureConfig | None = None,
) -> ColumnTransformer:
    """Unfitted ColumnTransformer covering every feature kind in the report.

    ``scale`` adds scaling, which linear models and neural nets need and tree
    models ignore: ``True`` standardises, and ``"auto"``, ``"standard"``,
    ``"robust"`` or ``"minmax"`` select a ``ColumnScaler`` method. Without a
    ``config`` only cleaning and encoding are done; pass a ``FeatureConfig`` to
    add engineered date, text, frequency and interaction features (its own
    ``scale`` and ``text_max_features`` then apply).
    """
    if config is None:
        config = FeatureConfig.basic(scale, text_max_features)
    method = "standard" if config.scale is True else config.scale
    scaler = [("scale", ColumnScaler(method))] if method else []
    target_type = "continuous" if report.task == "regression" else report.task
    parts: list[tuple[str, Any, Any]] = []

    numeric = report.features("numeric")
    if numeric:
        parts.append(("numeric", Pipeline(
            [("impute", SimpleImputer(strategy="median", add_indicator=True))] + scaler
        ), numeric))
    if len(numeric) >= 2 and config.interactions:
        parts.append(("interactions", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("combine", NumericInteractions(report.task, max_new=config.max_interactions)),
        ] + scaler), numeric))

    boolean = report.features("boolean")
    if boolean:
        parts.append(("boolean", SimpleImputer(strategy="most_frequent"), boolean))

    dates = report.features("datetime")
    if dates:
        parts.append(("datetime", Pipeline([
            ("expand", DateFeatures(extras=config.date_extras)),
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ] + scaler), dates))

    categorical = report.features("categorical")
    low = [c for c in categorical if not report.column(c).high_cardinality]
    high = [c for c in categorical if report.column(c).high_cardinality]

    def category_steps() -> list[tuple[str, Any]]:
        return [
            ("as_object", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
        ]

    if low:
        parts.append(("categorical", Pipeline(category_steps() + [
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5,
                                     sparse_output=False)),
        ]), low))
    if high:
        # TargetEncoder cross-fits internally so a row never sees its own target
        encoder_cv = (KFold(5, shuffle=True, random_state=0) if report.task == "regression"
                      else StratifiedKFold(5, shuffle=True, random_state=0))
        parts.append(("high_card", Pipeline(category_steps() + [
            ("target_encode", TargetEncoder(target_type=target_type, cv=encoder_cv)),
        ] + scaler), high))
        if config.frequency_encoding:
            parts.append(("frequency", Pipeline(
                category_steps() + [("share", FrequencyEncoder())] + scaler
            ), high))

    text = report.features("text")
    for col in text:
        parts.append((f"text_{col}", SafeTfidfVectorizer(
            max_features=config.text_max_features, min_df=1, ngram_range=(1, 2),
            sublinear_tf=True, strip_accents="unicode",
        ), col))
    if text and config.text_statistics:
        parts.append(("text_statistics", Pipeline(
            [("measure", TextStatistics())] + scaler
        ), text))

    if not parts:
        raise ValueError("The report has no usable feature columns.")
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0)
