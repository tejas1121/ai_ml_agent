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
from typing import Any, Iterable

import numpy as np
import pandas as pd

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
MAX_CLASSES = 100             # more classes than this is not treated as classification
LEAK_SCORE = 0.99             # single-column predictiveness above this is suspicious
RARE_CLASS_ROWS = 5           # classes with fewer rows cannot be stratified in 5-fold CV
LEAK_SAMPLE_ROWS = 50_000

TARGET_HINTS = (
    "target", "label", "class", "y", "outcome", "result", "churn", "default",
    "survived", "fraud", "is_fraud", "diagnosis", "price", "salary", "sales",
    "response", "status", "category", "output",
)
ID_NAME = re.compile(r"(?:^|_)(id|uuid|guid|index|idx|serial|key|row|rowid|record)(?:$|_)")
CURRENCY = re.compile(r"[\s,$€£₹¥]")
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


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise clean-up: tidy names, trim strings, unify missing-value tokens."""
    df = df.copy()
    df.columns = _clean_column_names(df.columns)
    for col in df.columns:
        s = df[col]
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            s = s.astype(object)
            mask = s.notna()
            stripped = s[mask].map(lambda v: v.strip() if isinstance(v, str) else v)
            missing = stripped.map(lambda v: isinstance(v, str) and v.lower() in MISSING_TOKENS)
            stripped[missing] = np.nan
            s.loc[mask] = stripped
            df[col] = s
    # drop rows and columns that are completely empty
    df = df.dropna(how="all")
    return df.reset_index(drop=True)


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
    """Parse numbers written as text: '1,200', '$5', '12%', '(3.5)', ' 7 '."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.astype(float)

    def one(v: Any) -> float:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
            return float(v)
        t = str(v).strip()
        neg = t.startswith("(") and t.endswith(")")
        t = CURRENCY.sub("", t.strip("()")).rstrip("%")
        try:
            x = float(t)
        except ValueError:
            return np.nan
        return -x if neg else x

    return series.map(one).astype(float)


def parse_datetime(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, errors="coerce", format="mixed")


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
        numeric = series.astype(float)
    else:
        parsed = parse_numeric(non_null)
        if parsed.notna().mean() >= NUMERIC_PARSE_MIN:
            numeric = parse_numeric(series)
            info.needs_numeric_parse = True

    if numeric is not None:
        vals = numeric.dropna()
        integer_like = bool(np.all(np.isclose(vals, np.round(vals))))
        if integer_like and len(vals) >= 20 and unique_ratio >= ID_UNIQUE_MIN:
            diffs = np.diff(np.sort(vals.unique()))
            sequential = len(diffs) > 0 and np.mean(diffs == 1) >= 0.9
            if name_is_id or sequential:
                info.kind, info.action, info.reason = "id", "drop", "identifier (unique per row)"
                return info
        info.kind = "numeric"
        return info

    as_text = non_null.astype(str)
    if as_text.str.contains(DATE_LIKE).mean() >= DATE_PARSE_MIN:
        if parse_datetime(non_null).notna().mean() >= DATE_PARSE_MIN:
            info.kind = "datetime"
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


# --------------------------------------------------------------------------
# Target and task
# --------------------------------------------------------------------------
def suggest_target(df: pd.DataFrame, infos: dict[str, ColumnInfo]) -> tuple[str, str]:
    usable = [c for c in df.columns if infos[c].kind in {"numeric", "boolean", "categorical"}]
    by_snake = {_snake(c): c for c in usable}
    for hint in TARGET_HINTS:
        if hint in by_snake:
            return by_snake[hint], f"column name matches '{hint}'"
    for c in usable:
        tokens = _snake(c).split("_")
        for hint in TARGET_HINTS:
            if hint in tokens and len(hint) > 1:
                return c, f"column name contains '{hint}'"
    last = df.columns[-1]
    if last in usable:
        return last, "last column (no name hint found; pass target= to choose)"
    if usable:
        return usable[-1], "last usable column (no name hint found; pass target= to choose)"
    raise ValueError("No column could serve as a target; pass target= explicitly.")


def detect_task(y: pd.Series, info: ColumnInfo) -> tuple[str, str]:
    non_null = y.dropna()
    k = int(non_null.nunique())
    if k < 2:
        raise ValueError(f"Target {y.name!r} has fewer than two distinct values.")
    if info.kind == "boolean" or k == 2:
        return "binary", "two distinct target values"
    if info.kind == "numeric":
        vals = parse_numeric(non_null)
        integer_like = bool(np.all(np.isclose(vals, np.round(vals))))
        if not integer_like:
            return "regression", "target has non-integer numeric values"
        if k > 20:
            return "regression", f"integer target with {k} distinct values"
        return "multiclass", (
            f"integer target with only {k} distinct values; pass task='regression' "
            "if these are quantities rather than categories"
        )
    if k > MAX_CLASSES:
        raise ValueError(
            f"Target {y.name!r} has {k} categories; more than {MAX_CLASSES} is not "
            "supported for classification."
        )
    return "multiclass", f"{k} target categories"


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
        return parse_datetime(s).map(lambda d: np.nan if pd.isna(d) else float(d.value))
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

    infos = {c: infer_column(df[c]) for c in df.columns}
    warn: list[str] = []

    if target is None:
        target, target_reason = suggest_target(df, infos)
        warn.append(f"Target was guessed as {target!r} ({target_reason}). Pass target= to override.")
    else:
        if target not in df.columns:
            raise KeyError(f"Target column {target!r} not found. Columns: {list(df.columns)}")
        target_reason = "chosen by user"
    tinfo = infos[target]
    if tinfo.kind in {"empty", "constant"}:
        raise ValueError(f"Target {target!r} is {tinfo.kind}; it cannot be predicted.")

    if task is None:
        task, task_reason = detect_task(df[target], tinfo)
    else:
        if task not in {"binary", "multiclass", "regression"}:
            raise ValueError("task must be 'binary', 'multiclass' or 'regression'")
        task_reason = "chosen by user"

    y = target_as_model_input(df[target], tinfo, task)
    if task == "regression" and y.notna().mean() < 0.9:
        raise ValueError(f"Target {target!r} is mostly non-numeric; it cannot be a regression target.")
    missing_target = int(y.isna().sum())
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
        vc = y_known.astype(str).value_counts()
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

    return DatasetReport(
        n_rows=int(len(df)), n_cols=int(df.shape[1]), target=target, task=task,
        columns=list(infos.values()), target_summary=target_summary,
        duplicate_rows=duplicate_rows, conflicting_duplicates=conflicting,
        missing_target_rows=missing_target, warnings=warn,
        task_reason=task_reason, target_reason=target_reason,
    )
