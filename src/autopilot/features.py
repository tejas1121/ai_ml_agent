"""Feature-engineering, encoding and scaling transformers for AutoPilot.

Everything here is a scikit-learn transformer that learns only in ``fit``.
Placed inside a Pipeline, each one is refitted on the training part of every
cross-validation fold, so nothing is learnt from validation or test rows.
``clean.build_preprocessor`` decides which of them a dataset needs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, RobustScaler, StandardScaler

from src.autopilot.inspect import parse_datetime

SKEW_LIMIT = 1.0              # |skewness| above this gets a Yeo-Johnson transform
TAIL_LIMIT = 3.0              # std this many times larger than the IQR implies = outliers
ROBUST_CLIP = 10.0            # robust-scaled values are limited to +/- this many IQRs
INTERACTION_SAMPLE_ROWS = 20_000
REDUNDANT_CORRELATION = 0.95  # skip an interaction this similar to one already chosen
SCALE_METHODS = ("auto", "standard", "robust", "minmax")


@dataclass(frozen=True)
class FeatureConfig:
    """Which engineered features to build. Stored with every exported pipeline."""

    scale: bool | str = False         # False | True (= "standard") | one of SCALE_METHODS
    text_max_features: int = 50
    date_extras: bool = True          # cyclical parts, weekend flag, elapsed days, durations
    text_statistics: bool = True      # length, word count, digit share, ...
    frequency_encoding: bool = True   # extra column for high-cardinality categories
    interactions: bool = True         # supervised products, ratios, sums, differences
    max_interactions: int = 8

    @classmethod
    def basic(cls, scale: bool | str = False, text_max_features: int = 50) -> FeatureConfig:
        """Cleaning and encoding only, with no engineered extras."""
        return cls(scale, text_max_features, False, False, False, False)

    @classmethod
    def for_family(cls, family: str, **changes: Any) -> FeatureConfig:
        """Preset for ``"tree"`` (no scaling) or ``"linear"`` (linear, SVM, k-NN, neural)."""
        if family not in {"tree", "linear"}:
            raise ValueError("family must be 'tree' or 'linear'.")
        return cls(**{"scale": "auto" if family == "linear" else False, **changes})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_frame(X: Any) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, pd.Series):
        return X.to_frame()
    return pd.DataFrame(X)


def _names(transformer: Any, input_features: Any) -> list[str]:
    if input_features is not None:
        return [str(name) for name in input_features]
    return [str(name) for name in transformer.columns_]


# --------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------
class DateFeatures(BaseEstimator, TransformerMixin):
    """Expand datetime columns into numeric parts.

    Always: year, month, day, weekday and hour. With ``extras=True`` also
    sine/cosine versions of the repeating parts (so December is next to
    January), a weekend flag, days elapsed since the earliest *training* date,
    and the number of days between every pair of date columns. Parts that never
    vary in training, such as the hour of date-only columns, are left out.
    """

    PARTS = ("year", "month", "day", "dayofweek", "hour")
    PERIODS = {"month": 12, "dayofweek": 7, "hour": 24}
    MAX_DURATION_COLUMNS = 4

    def __init__(self, extras: bool = False):
        self.extras = extras

    def fit(self, X, y=None):
        frame = _as_frame(X)
        self.columns_ = list(frame.columns)
        self.reference_ = {c: parse_datetime(frame[c]).min() for c in self.columns_}
        expanded = self._expand(frame)
        if self.extras:
            varying = [c for c in expanded if expanded[c].nunique(dropna=False) > 1]
            # keep one column so later steps never receive an empty matrix
            self.output_ = varying or list(expanded.columns[:1])
        else:
            self.output_ = list(expanded.columns)
        return self

    def _expand(self, frame: pd.DataFrame) -> pd.DataFrame:
        out: dict[str, np.ndarray] = {}
        dates = {c: parse_datetime(frame[c]) for c in self.columns_}
        for name, d in dates.items():
            for part in self.PARTS:
                out[f"{name}_{part}"] = getattr(d.dt, part).astype(float).to_numpy()
            if not self.extras:
                continue
            for part, period in self.PERIODS.items():
                angle = 2 * np.pi * out[f"{name}_{part}"] / period
                out[f"{name}_{part}_sin"] = np.sin(angle)
                out[f"{name}_{part}_cos"] = np.cos(angle)
            weekday = out[f"{name}_dayofweek"]
            out[f"{name}_is_weekend"] = np.where(np.isnan(weekday), np.nan, weekday >= 5)
            elapsed = (d - self.reference_[name]).dt.total_seconds() / 86_400
            out[f"{name}_elapsed_days"] = elapsed.to_numpy(dtype=float)
        if self.extras:
            for a, b in combinations(self.columns_[: self.MAX_DURATION_COLUMNS], 2):
                days = (dates[b] - dates[a]).dt.total_seconds() / 86_400
                out[f"days_{a}_to_{b}"] = days.to_numpy(dtype=float)
        return pd.DataFrame(out, index=frame.index)

    def transform(self, X):
        return self._expand(_as_frame(X))[self.output_].to_numpy(dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.output_, dtype=object)


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------
class SafeTfidfVectorizer(TfidfVectorizer):
    """TF-IDF that yields zero columns, not a crash, when a fold has no usable words."""

    def fit_transform(self, raw_documents, y=None):
        documents = list(raw_documents)
        try:
            result = super().fit_transform(documents, y)
        except ValueError as error:
            if "empty vocabulary" not in str(error):
                raise
            self.empty_ = True
            return csr_matrix((len(documents), 0))
        self.empty_ = False
        return result

    def fit(self, raw_documents, y=None):
        self.fit_transform(raw_documents, y)
        return self

    def transform(self, raw_documents):
        if getattr(self, "empty_", False):
            return csr_matrix((len(raw_documents), 0))
        return super().transform(raw_documents)

    def get_feature_names_out(self, input_features=None):
        if getattr(self, "empty_", False):
            return np.array([], dtype=object)
        return super().get_feature_names_out(input_features)


class TextStatistics(BaseEstimator, TransformerMixin):
    """Simple measurements of each text column that TF-IDF does not capture."""

    STATS = ("log_chars", "log_words", "avg_word_length", "digit_share", "upper_share",
             "exclaim_question")

    def fit(self, X, y=None):
        self.columns_ = list(_as_frame(X).columns)
        return self

    def transform(self, X):
        frame = _as_frame(X)
        out = []
        for col in frame.columns:
            text = frame[col].fillna("").astype(str)
            chars = text.str.len().to_numpy(dtype=float)
            words = text.str.split().str.len().to_numpy(dtype=float)
            safe_chars = np.maximum(chars, 1)
            out += [
                np.log1p(chars),
                np.log1p(words),
                text.str.count(r"\S").to_numpy(dtype=float) / np.maximum(words, 1),
                text.str.count(r"\d").to_numpy(dtype=float) / safe_chars,
                text.map(lambda t: sum(ch.isupper() for ch in t)).to_numpy(dtype=float) / safe_chars,
                text.str.count(r"[!?]").to_numpy(dtype=float),
            ]
        return np.column_stack(out)

    def get_feature_names_out(self, input_features=None):
        return np.array(
            [f"{c}_{s}" for c in _names(self, input_features) for s in self.STATS], dtype=object
        )


# --------------------------------------------------------------------------
# Categories
# --------------------------------------------------------------------------
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category by its share of the training rows (unseen -> 0)."""

    def fit(self, X, y=None):
        frame = _as_frame(X)
        self.columns_ = list(frame.columns)
        self.shares_ = [frame[c].value_counts(normalize=True).to_dict() for c in self.columns_]
        return self

    def transform(self, X):
        frame = _as_frame(X)
        return np.column_stack([
            frame.iloc[:, i].map(shares).astype(float).fillna(0.0).to_numpy()
            for i, shares in enumerate(self.shares_)
        ])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_frequency" for c in _names(self, input_features)], dtype=object)


# --------------------------------------------------------------------------
# Scaling
# --------------------------------------------------------------------------
class ColumnScaler(BaseEstimator, TransformerMixin):
    """Scale numeric columns; ``method="auto"`` picks a scaler for each column.

    Automatic choice, made from training rows only:

    * well-behaved columns are standardised to mean 0 and variance 1;
    * skewed or outlier-dominated columns get a Yeo-Johnson transform if that
      makes them well-behaved;
    * otherwise they get median/IQR scaling limited to +/- ``ROBUST_CLIP``.
    """

    def __init__(self, method: str = "auto"):
        self.method = method

    @staticmethod
    def _well_behaved(x: np.ndarray) -> bool:
        skew = pd.Series(x.ravel()).skew()
        if np.isfinite(skew) and abs(skew) > SKEW_LIMIT:
            return False
        q1, q3 = np.percentile(x, [25, 75])
        # outliers on both sides cancel out in the skewness but still inflate the std
        return q3 <= q1 or x.std() <= TAIL_LIMIT * (q3 - q1) / 1.349

    def _fit_column(self, x: np.ndarray) -> tuple[str, Any]:
        if self.method == "standard":
            return "standard", StandardScaler().fit(x)
        if self.method == "minmax":
            return "minmax", MinMaxScaler(clip=True).fit(x)
        if self.method == "robust":
            return "robust", self._robust(x)
        if len(np.unique(x)) > 2 and not self._well_behaved(x):
            with np.errstate(all="ignore"):
                power = PowerTransformer("yeo-johnson").fit(x)
                transformed = power.transform(x)
            if (np.isfinite(transformed).all() and transformed.std() > 1e-6
                    and self._well_behaved(transformed)):
                return "power", power
            return "robust", self._robust(x)
        return "standard", StandardScaler().fit(x)

    @staticmethod
    def _robust(x: np.ndarray) -> Any:
        q1, q3 = np.percentile(x, [25, 75])
        # an IQR of zero (mostly one value) would leave the column unscaled
        return RobustScaler().fit(x) if q3 > q1 else StandardScaler().fit(x)

    def fit(self, X, y=None):
        if self.method not in SCALE_METHODS:
            raise ValueError(f"method must be one of {SCALE_METHODS}, got {self.method!r}.")
        values = np.asarray(X, dtype=float)
        self.columns_ = [f"x{i}" for i in range(values.shape[1])]
        fitted = [self._fit_column(values[:, [i]]) for i in range(values.shape[1])]
        self.methods_ = [name for name, _ in fitted]
        self.scalers_ = [scaler for _, scaler in fitted]
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        out = np.empty_like(values)
        for i, (name, scaler) in enumerate(zip(self.methods_, self.scalers_)):
            column = scaler.transform(values[:, [i]]).ravel()
            out[:, i] = np.clip(column, -ROBUST_CLIP, ROBUST_CLIP) if name == "robust" else column
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(_names(self, input_features), dtype=object)


# --------------------------------------------------------------------------
# Interactions
# --------------------------------------------------------------------------
class NumericInteractions(BaseEstimator, TransformerMixin):
    """Add the few numeric column pairs that say more together than apart.

    Products, ratios, sums and differences of the strongest ``max_base``
    columns are scored against the target with a rank-based R^2 (squared
    Spearman correlation for regression, between-class share of rank variance
    for classification). A pair is kept only if it beats both of its parents by
    a margin that grows for small samples. Because this uses the target, it
    must run inside cross-validation, which the pipeline guarantees.
    """

    OPERATIONS = ("*", "/", "+", "-")

    def __init__(self, task: str = "binary", max_base: int = 10, max_new: int = 8,
                 min_gain: float = 0.02):
        self.task = task
        self.max_base = max_base
        self.max_new = max_new
        self.min_gain = min_gain

    @staticmethod
    def _combine(a: np.ndarray, b: np.ndarray, op: str) -> np.ndarray:
        if op == "*":
            return a * b
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        return np.divide(a, b, out=np.zeros_like(a), where=np.abs(b) > 1e-9)

    def _score(self, ranks: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Rank-based R^2 of every column of centred ``ranks`` against ``y``."""
        total = (ranks ** 2).sum(axis=0)
        if self.task == "regression":
            target = pd.Series(y).rank().to_numpy()
            target = target - target.mean()
            explained = (ranks.T @ target) ** 2 / max(float(target @ target), 1e-12)
        else:
            explained = np.zeros(ranks.shape[1])
            for label in np.unique(y):
                member = y == label
                explained += member.sum() * ranks[member].mean(axis=0) ** 2
        return np.divide(explained, total, out=np.zeros_like(total), where=total > 0)

    @staticmethod
    def _ranks(values: np.ndarray) -> np.ndarray:
        ranks = pd.DataFrame(values).rank().to_numpy()
        return ranks - ranks.mean(axis=0)

    def fit(self, X, y):
        values, y = np.asarray(X, dtype=float), np.asarray(y)
        self.columns_ = [f"x{i}" for i in range(values.shape[1])]
        self.pairs_: list[tuple[int, int, str]] = []
        self.limits_: list[tuple[float, float]] = []
        full = values
        if len(values) > INTERACTION_SAMPLE_ROWS:
            rows = np.random.default_rng(0).choice(len(values), INTERACTION_SAMPLE_ROWS, replace=False)
            values, y = values[rows], y[rows]
        n, n_columns = values.shape
        if n_columns < 2 or n < 20:
            return self

        single = self._score(self._ranks(values), y)
        base = sorted(np.argsort(-single, kind="stable")[: self.max_base].tolist())
        candidates = [
            (i, j, op) for a, b in combinations(base, 2) for op in self.OPERATIONS
            for i, j in (((a, b), (b, a)) if op == "/" else ((a, b),))
        ]
        ranks = self._ranks(np.column_stack(
            [self._combine(values[:, i], values[:, j], op) for i, j, op in candidates]
        ))
        parents = np.array([max(single[i], single[j]) for i, j, _ in candidates])
        gains = self._score(ranks, y) - parents
        classes = 2 if self.task == "regression" else len(np.unique(y))
        threshold = max(self.min_gain, 10 * (classes - 1) / n)

        norms = np.sqrt((ranks ** 2).sum(axis=0))
        chosen: list[int] = []
        for k in np.argsort(-gains, kind="stable"):
            if gains[k] < threshold or len(chosen) >= self.max_new:
                break
            similarity = [abs(ranks[:, k] @ ranks[:, c]) / (norms[k] * norms[c]) for c in chosen]
            if not similarity or max(similarity) < REDUNDANT_CORRELATION:
                chosen.append(int(k))
        for k in chosen:
            i, j, op = candidates[k]
            column = self._combine(full[:, i], full[:, j], op)
            self.pairs_.append((i, j, op))
            self.limits_.append((float(column.min()), float(column.max())))
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        out = np.empty((len(values), len(self.pairs_)))
        for k, ((i, j, op), (low, high)) in enumerate(zip(self.pairs_, self.limits_)):
            # limit to the training range: a ratio can explode on a tiny denominator
            out[:, k] = np.clip(self._combine(values[:, i], values[:, j], op), low, high)
        return out

    def get_feature_names_out(self, input_features=None):
        names = _names(self, input_features)
        return np.array([f"{names[i]} {op} {names[j]}" for i, j, op in self.pairs_], dtype=object)
