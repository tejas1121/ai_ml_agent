"""Engineer features for any table, compare against basic cleaning, and export a pipeline.

Examples (from the repository root):

    .\\.venv\\Scripts\\python.exe scripts\\export_pipeline.py my_data.csv --target Churn
    .\\.venv\\Scripts\\python.exe scripts\\export_pipeline.py house.csv --target price --family linear

The default output is results/demo/pipelines/<file name>.joblib with a readable
.json next to it. The model here is a plain default; choosing and tuning models
is Phase 4.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402

from src.autopilot import (  # noqa: E402
    FeatureConfig,
    build_pipeline,
    evaluate_pipeline,
    inspect_dataset,
    load_pipeline,
    load_table,
    save_pipeline,
    split_xy,
)


def default_model(task: str, family: str):
    if family == "linear":
        return Ridge() if task == "regression" else LogisticRegression(max_iter=2000)
    if task == "regression":
        return HistGradientBoostingRegressor(random_state=0)
    return HistGradientBoostingClassifier(random_state=0)


MIN_GAIN = 0.001  # engineered features must beat basic ones by more than this


def check_output_path(path: Path) -> None:
    """results/ is the frozen Stage-1 record; only results/demo/ may be written."""
    results = (PROJECT_ROOT / "results").resolve()
    if path.is_relative_to(results) and not path.is_relative_to(results / "demo"):
        raise SystemExit("results/ is frozen; write to results/demo/ or outside results/.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="CSV, TSV, Excel, Parquet or JSON file")
    parser.add_argument("--target", help="target column (guessed if omitted)")
    parser.add_argument("--task", choices=["binary", "multiclass", "regression"])
    parser.add_argument("--drop", nargs="*", default=[], help="columns to exclude")
    parser.add_argument("--keep", nargs="*", default=[], help="columns to keep even if flagged")
    parser.add_argument("--family", choices=["tree", "linear"], default="tree")
    parser.add_argument("--out", type=Path, help="output .joblib file")
    args = parser.parse_args(argv)

    source = Path(args.path)
    out = (args.out or PROJECT_ROOT / "results" / "demo" / "pipelines" / f"{source.stem}.joblib").resolve()
    check_output_path(out)

    df = load_table(source)
    report = inspect_dataset(df, target=args.target, task=args.task,
                             drop_columns=args.drop, keep_columns=args.keep)
    X, y, target_info = split_xy(df, report)
    model = default_model(report.task, args.family)
    engineered = FeatureConfig.for_family(args.family)
    configs = {"basic": FeatureConfig.basic(scale=engineered.scale), "engineered": engineered}

    print(f"Target {report.target!r} ({report.task}), {len(X)} rows, {X.shape[1]} raw features")
    for warning in report.warnings:
        print(f"  ! {warning}")
    results = {}
    for name, config in configs.items():
        results[name] = evaluate_pipeline(build_pipeline(report, clone(model), config), X, y, report.task)
        summary = ", ".join(f"{k} {v.mean():.4f} (+/- {v.std():.4f})" for k, v in results[name].items())
        print(f"  {name:<11} 5-fold CV: {summary}")
    metric = next(iter(results["basic"]))
    # prefer the simpler pipeline unless the engineered features actually help
    gain = results["engineered"][metric].mean() - results["basic"][metric].mean()
    best = "engineered" if gain > MIN_GAIN else "basic"
    print(f"Exporting the {best!r} pipeline (engineered features changed {metric} by {gain:+.4f})")

    pipeline = build_pipeline(report, model, configs[best]).fit(X, y)
    written = save_pipeline(out, pipeline, report, target_info, X, y, configs[best], results[best])
    same = (load_pipeline(out).pipeline.predict(X) == pipeline.predict(X)).all()
    print(f"Reloaded file gives identical predictions: {'yes' if same else 'NO'}")
    for path in written:
        print(f"Wrote {path}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
