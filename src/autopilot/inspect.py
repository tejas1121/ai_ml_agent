"""Load any tabular file and work out what is in it.

This module only *looks* at the data. It does not learn anything from it that
could leak into model evaluation: every check here is either row-by-row
(e.g. parsing "$1,200" as 1200) or a dataset-level diagnostic that is reported
to the user (e.g. "this column predicts the target perfectly"). All statistics
that a model would use (medians, category levels, target encodings) are learnt
later inside the cross-validated preprocessing pipeline in ``clean.py``.
"""

from __future__ import annotations

import csv
import io
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

import numpy as np
import pandas as pd
from src.autopilot.target import (
    ID_NAME,
    class_labels_as_strings,
    detect_target,
    detect_task_type,
    is_sequential_integers,
)

if TYPE_CHECKING:
    from src.autopilot.quality import QualityReport

# --------------------------------------------------------------------------
# Tunable thresholds (kept together so they are easy to explain and change)
# --------------------------------------------------------------------------
MISSING_TOKENS = {
    "", "?", "na", "n/a", "nan", "null", "none", "-", "--", "missing", "#n/a",
    "#na", "nil", "undefined", "not available",
}
BOOL_TOKENS = {
    "true": 1, "false": 0, "yes": 1, "no": 0, "y": 1, "n": 0, "t": 1, "f": 0,
    "1": 1, "0": 0, "1.0": 1, "0.0": 0,
}
NUMERIC_PARSE_MIN = 0.95      # share of non-missing values that must parse as numbers
DATE_PARSE_MIN = 0.90         # share that must parse as dates
DROP_MISSING_FRAC = 0.60      # drop a feature with at least this much missing data
HIGH_CARDINALITY = 20         # categorical levels above this use target encoding
ID_UNIQUE_MIN = 0.95          # unique ratio above which a short string column is an ID
TEXT_MIN_CHARS = 25           # average length for a column to count as free text
TEXT_MIN_WORDS = 3.0
LEAK_SCORE = 0.99             # single-column predictiveness above this is suspicious
RARE_CLASS_ROWS = 5           # classes with fewer rows cannot be stratified in 5-fold CV
LEAK_SAMPLE_ROWS = 50_000

CURRENCY = re.compile(r"[\s,$€£₹¥]")
# "Rs" needs a dot or space after it, so that codes such as "RS123" stay text
CURRENCY_WORD = re.compile(
    r"^([-+]?)\s*(?:rs(?:\.\s*|\s+)|(?:inr|usd|eur|gbp)\s*)|\s*(?:inr|usd|eur|gbp|/-)$", re.IGNORECASE
)
NUMERIC_DATE = re.compile(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}\b")
DATE_LIKE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{1,2}:\d{2}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}")


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------
@dataclass
class ColumnInfo:
    name: str
    kind: str                  # numeric | boolean | categorical | datetime | text | id | constant | empty
    dtype: str
    missing_frac: float
    n_unique: int
    action: str = "use"        # use | drop | target
    reason: str = ""
    examples: list[str] = field(default_factory=list)
    high_cardinality: bool = False
    needs_numeric_parse: bool = False
    dayfirst: bool | None = None  # datetime text only: True = dd/mm, False = mm/dd


@dataclass
class DatasetReport:
    n_rows: int
    n_cols: int
    target: str
    task: str                  # binary | multiclass | regression
    columns: list[ColumnInfo]
    target_summary: dict[str, Any]
    duplicate_rows: int
    conflicting_duplicates: int
    missing_target_rows: int
    warnings: list[str]
    task_reason: str = ""
    target_reason: str = ""
    quality_report: QualityReport | None = None

    # convenient views -------------------------------------------------
    def features(self, kind: str | None = None) -> list[str]:
        return [
            c.name for c in self.columns
            if c.action == "use" and (kind is None or c.kind == kind)
        ]

    def dropped(self) -> list[ColumnInfo]:
        return [c for c in self.columns if c.action == "drop"]

    def column(self, name: str) -> ColumnInfo:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_text(self) -> str:
        lines = [
            "DATASET REPORT",
            "=" * 60,
            f"Rows x columns : {self.n_rows} x {self.n_cols}",
            f"Target         : {self.target}  ({self.target_reason})",
            f"Task           : {self.task}  ({self.task_reason})",
        ]
        ts = self.target_summary
        if self.task == "regression":
            lines.append(
                f"Target range   : min {ts['min']:.4g}, median {ts['median']:.4g}, "
                f"max {ts['max']:.4g}"
            )
        else:
            counts = ", ".join(f"{k}: {v}" for k, v in ts["counts"].items())
            lines.append(f"Classes        : {ts['n_classes']} -> {counts}")
        lines.append(
            f"Duplicates     : {self.duplicate_rows} exact duplicate rows, "
            f"{self.conflicting_duplicates} with conflicting targets"
        )
        lines.append(f"Missing target : {self.missing_target_rows} rows (dropped)")
        lines += ["", "COLUMNS", "-" * 60]
        width = max(len(c.name) for c in self.columns) if self.columns else 10
        width = min(max(width, 8), 28)
        for c in self.columns:
            flag = "" if c.action == "use" else f"  [{c.action.upper()}: {c.reason}]"
            extra = " high-cardinality" if c.high_cardinality and c.action == "use" else ""
            lines.append(
                f"{c.name[:width]:<{width}}  {c.kind:<11} missing {c.missing_frac:6.1%}  "
                f"unique {c.n_unique:<6}{extra}{flag}"
            )
        used = self.features()
        lines += ["", f"Features used  : {len(used)}"]
        for kind in ("numeric", "boolean", "datetime", "categorical", "text"):
            names = self.features(kind)
            if names:
                lines.append(f"  {kind:<12}: {', '.join(names)}")
        if self.warnings:
            lines += ["", "WARNINGS", "-" * 60]
            lines += [f"! {w}" for w in self.warnings]
        if self.quality_report is not None:
            lines += ["", self.quality_report.to_text()]
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _snake(name: str) -> str:
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _clean_column_names(columns: Iterable[Any]) -> list[str]:
    out: list[str] = []
    seen: dict[str, int] = {}
    for i, col in enumerate(columns):
        name = str(col).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{i}"
        base = name
        if base in seen:
            seen[base] += 1
            name = f"{base}_{seen[base]}"
        else:
            seen[base] = 0
        out.append(name)
    return out


def _tidy_cell(value: Any) -> Any:
    """Trim text and turn nested JSON values, which cannot be compared, into text."""
    if isinstance(value, (list, dict, set, np.ndarray)):
        return str(value)
    return value.strip() if isinstance(value, str) else value


def normalize_frame(df: pd.DataFrame, drop_empty_rows: bool = True) -> pd.DataFrame:
    """Row-wise clean-up: tidy names, trim strings, unify missing-value tokens.

    Prediction code passes ``drop_empty_rows=False`` so that every input row
    gets an output row and the index is left alone.
    """
    df = df.copy()
    df.columns = _clean_column_names(df.columns)
    for col in df.columns:
        s = df[col]
        if (s.dtype == object or pd.api.types.is_string_dtype(s)
                or isinstance(s.dtype, pd.CategoricalDtype)):
            s = s.astype(object)
            mask = s.notna()
            stripped = s[mask].map(_tidy_cell)
            missing = stripped.map(lambda v: isinstance(v, str) and v.lower() in MISSING_TOKENS)
            stripped[missing] = np.nan
            s.loc[mask] = stripped
            df[col] = s
    if not drop_empty_rows:
        return df
    n_rows, already_dropped = len(df), df.attrs.get("empty_rows_dropped", 0)
    df = df.dropna(how="all").reset_index(drop=True)
    # remembered so that later reports can count rows removed while loading
    df.attrs["empty_rows_dropped"] = already_dropped + n_rows - len(df)
    return df


def _read_csv_robust(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    text = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:  # pragma: no cover - latin-1 always decodes
        raise ValueError(f"Could not decode {path}")
    sample = text[:20_000]
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    return pd.read_csv(io.StringIO(text), sep=delimiter, low_memory=False)


def load_table(path: str | Path, sheet: str | int | None = None) -> pd.DataFrame:
    """Read CSV/TSV/TXT, Excel or Parquet into a normalised DataFrame."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv", ".txt", ".data"}:
        df = _read_csv_robust(path)
    elif suffix in {".xlsx", ".xlsm", ".xls"}:
        df = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported file type {suffix!r}; use CSV, Excel, Parquet or JSON.")
    if df.shape[1] < 2:
        raise ValueError(
            "The file has fewer than 2 columns after reading. Check the delimiter "
            "or that the file is a table with a header row."
        )
    return normalize_frame(df)


# --------------------------------------------------------------------------
# Column type inference
# --------------------------------------------------------------------------
def parse_numeric(series: pd.Series) -> pd.Series:
    """Parse numbers written as text: '1,200', '$5', '12%', '(3.5)', 'Rs. 7/-'.

    Infinite values become missing: no quantile, imputer or model accepts them.
    """
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.astype(float).replace([np.inf, -np.inf], np.nan)

    def one(v: Any) -> float:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
            return float(v)
        t = str(v).strip()
        neg = t.startswith("(") and t.endswith(")")
        t = CURRENCY_WORD.sub(r"\1", t.strip("()"))
        t = CURRENCY.sub("", t).rstrip("%")
        try:
            x = float(t)
        except ValueError:
            return np.nan
        return -x if neg else x

    return series.map(one).astype(float).replace([np.inf, -np.inf], np.nan)


def _date_order_evidence(series: pd.Series) -> tuple[int, int, int]:
    """Count numeric dates that must be dd/mm, must be mm/dd, or could be either."""
    parts = series.dropna().astype(str).str.extract(NUMERIC_DATE).dropna().astype(int)
    first, second = parts[0], parts[1]
    day_first = int(((first > 12) & (second <= 12)).sum())
    month_first = int(((second > 12) & (first <= 12)).sum())
    either = int(((first <= 12) & (second <= 12) & (first != second)).sum())
    return day_first, month_first, either


def infer_dayfirst(series: pd.Series) -> bool:
    """Decide one day/month order for a whole column of dates written as text."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return False
    day_first, month_first, _ = _date_order_evidence(series)
    return day_first > month_first


def parse_datetime(series: pd.Series, dayfirst: bool | None = None) -> pd.Series:
    """Parse dates into timezone-free timestamps (values with an offset become UTC).

    ``dayfirst`` fixes how 01/02/2020 is read. When omitted it is inferred from
    the column, so one column never mixes the two conventions.
    """
    parsed = series
    if not pd.api.types.is_datetime64_any_dtype(series):
        if dayfirst is None:
            dayfirst = infer_dayfirst(series)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(
                series, errors="coerce", format="mixed", dayfirst=dayfirst, utc=True
            )
    if parsed.dt.tz is not None:
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return parsed


def _bool_values(non_null: pd.Series) -> bool:
    vals = {str(v).strip().lower() for v in non_null.unique()}
    return 1 <= len(vals) <= 2 and vals <= set(BOOL_TOKENS)


def infer_column(series: pd.Series) -> ColumnInfo:
    name = str(series.name)
    n = len(series)
    non_null = series.dropna()
    missing = 1 - len(non_null) / n if n else 1.0
    n_unique = int(non_null.nunique())
    examples = [str(v)[:40] for v in non_null.unique()[:3]]
    info = ColumnInfo(name, "categorical", str(series.dtype), float(missing), n_unique, examples=examples)

    if len(non_null) == 0:
        info.kind, info.action, info.reason = "empty", "drop", "no values"
        return info
    if n_unique <= 1:
        info.kind, info.action, info.reason = "constant", "drop", "single value"
        return info
    if pd.api.types.is_bool_dtype(series) or _bool_values(non_null):
        info.kind = "boolean"
        return info
    if pd.api.types.is_datetime64_any_dtype(series):
        info.kind = "datetime"
        return info

    unique_ratio = n_unique / len(non_null)
    name_is_id = bool(ID_NAME.search(_snake(name)))

    numeric = None
    if pd.api.types.is_numeric_dtype(series):
        numeric = parse_numeric(series)
    else:
        parsed = parse_numeric(non_null)
        if parsed.notna().mean() >= NUMERIC_PARSE_MIN:
            numeric = parse_numeric(series)
            info.needs_numeric_parse = True

    if numeric is not None:
        vals = numeric.dropna()
        integer_like = bool(np.all(np.isclose(vals, np.round(vals))))
        if integer_like and len(vals) >= 20 and unique_ratio >= ID_UNIQUE_MIN:
            if name_is_id or is_sequential_integers(vals):
                info.kind, info.action, info.reason = "id", "drop", "identifier (unique per row)"
                return info
        info.kind = "numeric"
        return info

    as_text = non_null.astype(str)
    if as_text.str.contains(DATE_LIKE).mean() >= DATE_PARSE_MIN:
        if parse_datetime(non_null).notna().mean() >= DATE_PARSE_MIN:
            info.kind = "datetime"
            info.dayfirst = infer_dayfirst(non_null)
            return info

    avg_len = as_text.str.len().mean()
    avg_words = as_text.str.split().str.len().mean()
    if avg_len >= TEXT_MIN_CHARS and avg_words >= TEXT_MIN_WORDS:
        info.kind = "text"
        return info
    if len(non_null) >= 20 and unique_ratio >= ID_UNIQUE_MIN and (name_is_id or avg_words <= 1.2):
        info.kind, info.action, info.reason = "id", "drop", "identifier (unique per row)"
        return info
    if unique_ratio >= 0.9 and len(non_null) >= 20:
        info.kind = "text"  # nearly unique short phrases, e.g. names
        return info
    info.kind = "categorical"
    info.high_cardinality = n_unique > HIGH_CARDINALITY
    return info


def infer_columns(df: pd.DataFrame) -> dict[str, ColumnInfo]:
    """Infer every column's kind from distinct rows.

    Exact duplicates are removed before modelling, and counting them would make
    an identifier look non-unique and slip through as a feature.
    """
    distinct = df.drop_duplicates()
    infos = {c: infer_column(distinct[c]) for c in df.columns}
    for name, info in infos.items():
        info.missing_frac = float(df[name].isna().mean()) if len(df) else 1.0
    return infos


# --------------------------------------------------------------------------
# Target and task
# --------------------------------------------------------------------------
def suggest_target(df: pd.DataFrame, infos: dict[str, ColumnInfo]) -> tuple[str, str]:
    usable = [c for c in df.columns if infos[c].kind in {"numeric", "boolean", "categorical"}]
    result = detect_target(df, candidate_columns=usable)
    return result.target, result.reason


def detect_task(y: pd.Series, info: ColumnInfo) -> tuple[str, str]:
    result = detect_task_type(y, column_kind=info.kind)
    return result.task_type, result.reason


def target_as_model_input(y: pd.Series, info: ColumnInfo, task: str) -> pd.Series:
    """Normalise target values (e.g. ' Yes', 'yes' and 'YES' are one class)."""
    if task == "regression":
        return parse_numeric(y)
    if info.kind == "boolean":
        # keep readable labels, but merge spellings such as "Yes", "yes " and "YES"
        raw = y.map(lambda v: np.nan if pd.isna(v) else str(v).strip())
        token = raw.map(lambda v: np.nan if pd.isna(v) else BOOL_TOKENS[v.lower()])
        canonical = {t: raw[token == t].value_counts().index[0] for t in token.dropna().unique()}
        return token.map(lambda t: np.nan if pd.isna(t) else canonical[t])
    if info.kind == "numeric":
        return parse_numeric(y)
    return y.map(lambda v: np.nan if pd.isna(v) else str(v).strip())


# --------------------------------------------------------------------------
# Leakage screen
# --------------------------------------------------------------------------
def _feature_for_check(s: pd.Series, info: ColumnInfo) -> pd.Series:
    if info.kind == "numeric":
        return parse_numeric(s)
    if info.kind == "boolean":
        return s.map(lambda v: np.nan if pd.isna(v) else BOOL_TOKENS[str(v).strip().lower()])
    if info.kind == "datetime":
        return parse_datetime(s, info.dayfirst).map(lambda d: np.nan if pd.isna(d) else float(d.value))
    return s.astype(object)


def _mapping_accuracy(x: pd.Series, y: pd.Series) -> float:
    """Accuracy of predicting y from x by a lookup table (x value -> majority y)."""
    frame = pd.DataFrame({"x": x.fillna("__nan__").astype(str), "y": y.astype(str)})
    counts = frame.groupby(["x", "y"]).size()
    return float(counts.groupby(level=0).max().sum() / len(frame))


def _auc(x: np.ndarray, y01: np.ndarray) -> float:
    ranks = pd.Series(x).rank().to_numpy()
    pos = y01 == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def leakage_score(x: pd.Series, y: pd.Series, info: ColumnInfo, task: str) -> float:
    mask = y.notna()
    x, y = x[mask], y[mask]
    if len(y) < 20:
        return 0.0
    if task == "regression":
        if info.kind in {"numeric", "boolean", "datetime"}:
            xs = pd.to_numeric(x, errors="coerce")
            ok = xs.notna()
            if ok.sum() < 20 or xs[ok].nunique() < 2:
                return 0.0
            return float(abs(xs[ok].corr(y[ok].astype(float), method="spearman")))
        if x.nunique() > 0.5 * len(x):
            return 0.0
        means = y.groupby(x.fillna("__nan__").astype(str)).transform("mean")
        total = ((y - y.mean()) ** 2).sum()
        return float(1 - ((y - means) ** 2).sum() / total) if total > 0 else 0.0
    # classification
    if info.kind in {"numeric", "datetime"} and x.nunique() > 0.5 * len(x):
        xs = pd.to_numeric(x, errors="coerce")
        ok = xs.notna()
        if task == "binary":
            y01 = (y[ok].astype(str) == sorted(y.astype(str).unique())[-1]).to_numpy()
            a = _auc(xs[ok].to_numpy(), y01)
            return max(a, 1 - a)
        binned = pd.qcut(xs[ok], q=20, duplicates="drop")
        return _mapping_accuracy(binned.astype(str), y[ok])
    if x.nunique() > 0.5 * len(x):
        return 0.0
    return _mapping_accuracy(x, y)


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def inspect_dataset(
    df: pd.DataFrame,
    target: str | None = None,
    task: str | None = None,
    drop_columns: Iterable[str] = (),
    keep_columns: Iterable[str] = (),
) -> DatasetReport:
    """Profile a DataFrame and decide how each column should be used.

    ``keep_columns`` overrides automatic drops (e.g. a column wrongly flagged as
    leakage); ``drop_columns`` removes columns the user knows are not features.
    """
    df = normalize_frame(df)  # idempotent; safe if load_table already did it
    keep = set(keep_columns)
    user_drop = set(drop_columns)
    unknown = (keep | user_drop) - set(df.columns)
    if unknown:
        raise KeyError(f"Unknown column(s): {sorted(unknown)}")

    infos = infer_columns(df)
    warn: list[str] = []

    candidate_columns = [
        c for c in df.columns if infos[c].kind in {"numeric", "boolean", "categorical"}
    ]
    target_result = detect_target(
        df,
        user_target=target,
        candidate_columns=candidate_columns if target is None else None,
    )
    target = target_result.target
    target_reason = target_result.reason
    warn.extend(target_result.warnings)
    if target_result.reason != "chosen by user":
        warn.append(f"Target was guessed as {target!r} ({target_reason}). Pass target= to override.")
    tinfo = infos[target]
    task_result = detect_task_type(df[target], user_task=task, column_kind=tinfo.kind)
    task = task_result.task_type
    task_reason = task_result.reason
    warn.extend(task_result.warnings)

    y = target_as_model_input(df[target], tinfo, task)
    if task == "regression" and y.notna().mean() < 0.9:
        raise ValueError(f"Target {target!r} is mostly non-numeric; it cannot be a regression target.")
    missing_target = int(y.isna().sum())
    unreadable = missing_target - int(df[target].isna().sum())
    if unreadable > 0:
        warn.append(
            f"{unreadable} target value(s) in {target!r} could not be read as numbers; "
            "those rows will be dropped before modelling."
        )
    tinfo.action, tinfo.reason = "target", "prediction target"

    # target summary and class warnings
    y_known = y.dropna()
    if task == "regression":
        target_summary = {
            "min": float(y_known.min()), "median": float(y_known.median()),
            "max": float(y_known.max()), "mean": float(y_known.mean()),
            "std": float(y_known.std()),
        }
        skew = float(y_known.skew())
        if abs(skew) > 2:
            warn.append(f"Target is highly skewed (skewness {skew:.1f}); a log transform may help.")
    else:
        vc = class_labels_as_strings(y_known).value_counts()
        if task == "binary" and len(vc) != 2:
            raise ValueError(f"task='binary' but the target has {len(vc)} classes.")
        target_summary = {"n_classes": int(len(vc)), "counts": {str(k): int(v) for k, v in vc.items()}}
        minority = vc.min() / vc.sum()
        if minority < 0.10:
            warn.append(
                f"Classes are imbalanced (smallest class is {minority:.1%} of rows); "
                "ROC-AUC / balanced metrics will be used rather than accuracy."
            )
        rare = vc[vc < RARE_CLASS_ROWS]
        if len(rare):
            warn.append(
                f"{len(rare)} class(es) have fewer than {RARE_CLASS_ROWS} rows "
                f"({', '.join(map(str, rare.index[:5]))}); they will be dropped because "
                "5-fold cross-validation cannot include them in every fold."
            )

    # feature-level decisions
    for name, info in infos.items():
        if name == target:
            continue
        if name in user_drop:
            info.action, info.reason = "drop", "dropped by user"
            continue
        if info.action == "drop" and name in keep and info.kind not in {"empty", "constant"}:
            info.action, info.reason = "use", "kept by user"
            if info.kind == "id":
                info.kind = "categorical"
            continue
        if info.action == "drop":
            continue
        if info.missing_frac >= DROP_MISSING_FRAC and name not in keep:
            info.action, info.reason = "drop", f"{info.missing_frac:.0%} missing"
            continue

    # leakage screen on a sample
    sample = df if len(df) <= LEAK_SAMPLE_ROWS else df.sample(LEAK_SAMPLE_ROWS, random_state=0)
    y_sample = y.loc[sample.index]
    baseline = 0.0
    if task != "regression":
        baseline = float(y_sample.dropna().astype(str).value_counts(normalize=True).max())
    for name, info in infos.items():
        if info.action != "use" or info.kind == "text" or name in keep:
            continue
        x = _feature_for_check(sample[name], info)
        score = leakage_score(x, y_sample, info, task)
        if score >= LEAK_SCORE and baseline < LEAK_SCORE:
            info.action = "drop"
            info.reason = f"possible target leakage (single-column score {score:.3f})"
            warn.append(
                f"Column {name!r} predicts the target almost perfectly on its own "
                f"(score {score:.3f}). It was dropped as likely leakage; pass "
                f"keep_columns=[{name!r}] if it is a genuine feature available at prediction time."
            )

    for info in infos.values():
        if info.action == "use" and info.missing_frac > 0.3:
            warn.append(f"Column {info.name!r} is {info.missing_frac:.0%} missing; missing-value indicators will be added.")

        if info.action == "use" and info.kind == "datetime" and info.dayfirst is not None:
            day_first, month_first, either = _date_order_evidence(df[info.name])
            if either and not day_first and not month_first:
                warn.append(
                    f"Dates in {info.name!r} could be day/month or month/day; they are read as "
                    f"month/day. Set report.column({info.name!r}).dayfirst = True if that is wrong."
                )
            elif day_first and month_first:
                warn.append(
                    f"Column {info.name!r} mixes day/month and month/day dates; ambiguous ones "
                    f"are read as {'day/month' if info.dayfirst else 'month/day'}."
                )

    # duplicates
    duplicate_rows = int(df.duplicated().sum())
    feature_cols = [c for c in df.columns if c != target]
    feat_dups = df.duplicated(subset=feature_cols, keep=False)
    conflicting = 0
    if feat_dups.any():
        grouped = df[feat_dups].assign(_y=y[feat_dups].astype(str)).groupby(feature_cols, dropna=False)["_y"].nunique()
        conflicting = int((grouped > 1).sum())
    if duplicate_rows:
        warn.append(f"{duplicate_rows} exact duplicate rows will be removed before modelling.")
    if conflicting:
        warn.append(f"{conflicting} groups of identical feature rows have different targets (label noise).")

    n_used = sum(1 for i in infos.values() if i.action == "use")
    if n_used == 0:
        raise ValueError("No usable feature columns remain after inspection.")
    n_eff = len(df) - missing_target - duplicate_rows
    if n_eff < 100:
        warn.append(f"Only about {n_eff} usable rows; results will be noisy.")

    def warning_priority(message: str) -> tuple[int, float]:
        lowered = message.lower()
        if "leakage" in lowered or "predicts the target almost perfectly" in lowered:
            return 0, 0.0
        if "missing" in lowered and "%" in lowered:
            percentage = float(re.search(r"(\d+(?:\.\d+)?)%", message).group(1))
            if percentage >= 30:
                return 1, -percentage
        if "duplicate" in lowered:
            return 2, 0.0
        return 3, 0.0

    warn.sort(key=warning_priority)

    from src.autopilot.quality import build_quality_report

    quality_report = build_quality_report(df, target, task)
    return DatasetReport(
        n_rows=int(len(df)), n_cols=int(df.shape[1]), target=target, task=task,
        columns=list(infos.values()), target_summary=target_summary,
        duplicate_rows=duplicate_rows, conflicting_duplicates=conflicting,
        missing_target_rows=missing_target, warnings=warn,
        task_reason=task_reason, target_reason=target_reason,
        quality_report=quality_report,
    )
