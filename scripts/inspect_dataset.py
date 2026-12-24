"""Inspect any tabular file and (optionally) run a quick end-to-end check.

Examples (from the repository root):

    .\\.venv\\Scripts\\python.exe scripts\\inspect_dataset.py my_data.csv
    .\\.venv\\Scripts\\python.exe scripts\\inspect_dataset.py my_data.xlsx --target Churn --check
    .\\.venv\\Scripts\\python.exe scripts\\inspect_dataset.py house.csv --target price --task regression --json-out report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.autopilot import build_preprocessor, inspect_dataset, load_table, prepare_xy  # noqa: E402
from src.output_safety import guard_output_path  # noqa: E402


def quick_check(df, report) -> str:
    """Fit the cleaning pipeline with one default model in 5-fold CV."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
    from sklearn.pipeline import Pipeline

    X, y, info = prepare_xy(df, report)
    if report.task == "regression":
        model = HistGradientBoostingRegressor(random_state=0)
        cv = KFold(5, shuffle=True, random_state=0)
        scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error"}
    else:
        model = HistGradientBoostingClassifier(random_state=0)
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        scoring = {"roc_auc": "roc_auc" if report.task == "binary" else "roc_auc_ovr_weighted",
                   "balanced_accuracy": "balanced_accuracy"}
    pipe = Pipeline([("prep", build_preprocessor(report)), ("model", model)])
    start = time.perf_counter()
    scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, error_score="raise")
    seconds = time.perf_counter() - start
    pipe.fit(X, y)
    n_features = pipe.named_steps["prep"].transform(X.head(5)).shape[1]
    lines = ["", "QUICK CHECK (cleaning pipeline + default gradient boosting, 5-fold CV)", "-" * 60]
    for note in info["notes"]:
        lines.append(f"- {note}")
    lines.append(f"- rows used: {info['n_rows']}, model input features after cleaning: {n_features}")
    for key in scoring:
        vals = scores[f"test_{key}"]
        if key == "rmse":
            vals = -vals
        lines.append(f"- {key}: {vals.mean():.4f} (+/- {vals.std():.4f})")
    lines.append(f"- time: {seconds:.1f} s")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="CSV, TSV, Excel, Parquet or JSON file")
    parser.add_argument("--target", help="target column (guessed if omitted)")
    parser.add_argument("--task", choices=["binary", "multiclass", "regression"])
    parser.add_argument("--sheet", help="Excel sheet name or index")
    parser.add_argument("--drop", nargs="*", default=[], help="columns to exclude")
    parser.add_argument("--keep", nargs="*", default=[], help="columns to keep even if flagged")
    parser.add_argument("--json-out", help="write the report as JSON to this path")
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Allow replacing an existing frozen result or trace.",
    )
    parser.add_argument("--check", action="store_true", help="run a quick 5-fold CV sanity check")
    args = parser.parse_args()

    sheet = int(args.sheet) if args.sheet and args.sheet.isdigit() else args.sheet
    df = load_table(args.path, sheet=sheet)
    report = inspect_dataset(df, target=args.target, task=args.task,
                             drop_columns=args.drop, keep_columns=args.keep)
    print(report.to_text())
    if args.json_out:
        output_path = Path(args.json_out).resolve()
        guard_output_path(
            output_path,
            project_root=PROJECT_ROOT,
            allow_overwrite=args.allow_overwrite,
        )
        output_path.write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")
        print(f"\nReport written to {args.json_out}")
    if args.check:
        print(quick_check(df, report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
