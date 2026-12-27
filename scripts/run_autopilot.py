"""Run AutoPilot end to end: clean, engineer features, choose and tune a model, test it once.

Examples (from the repository root):

    .\\.venv\\Scripts\\python.exe scripts\\run_autopilot.py my_data.csv --target churn
    .\\.venv\\Scripts\\python.exe scripts\\run_autopilot.py house.csv --target price --time-budget 120

For benchmark runs that must repeat exactly, let the trial limit end tuning:

    .\\.venv\\Scripts\\python.exe scripts\\run_autopilot.py my_data.csv --max-trials 20 --time-budget 0

Output goes to results/demo/<file name>/ and replaces an earlier run of the same file.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_pipeline import check_output_path  # noqa: E402
from src.autopilot import load_table, run_automl  # noqa: E402
from src.autopilot.report import build_report  # noqa: E402


def _not_negative(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be finite and 0 or more")
    return value


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer 0 or greater") from error
    if value < 0:
        raise argparse.ArgumentTypeError("must be an integer 0 or greater")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="CSV, TSV, Excel, Parquet or JSON file")
    parser.add_argument("--target", help="target column (guessed if omitted)")
    parser.add_argument("--task", choices=["binary", "multiclass", "regression"])
    parser.add_argument("--time-budget", type=_not_negative, default=300,
                        help="seconds for tuning; the model zoo itself always runs in full; "
                             "0 = no limit (default 300)")
    parser.add_argument("--max-trials", type=lambda t: int(_not_negative(t)), default=30,
                        help="tuning trials per model; 0 skips tuning (default 30)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-ensemble", action="store_true", help="only consider single models")
    explanation_group = parser.add_mutually_exclusive_group()
    explanation_group.add_argument(
        "--explain",
        dest="explain",
        action="store_true",
        help="explain the selected pipeline on training rows (default)",
    )
    explanation_group.add_argument(
        "--no-explain",
        dest="explain",
        action="store_false",
        help="skip model explanations",
    )
    parser.set_defaults(explain=True)
    parser.add_argument(
        "--explain-time-budget",
        type=_not_negative,
        default=120.0,
        help="maximum explanation time in seconds; 0 means no limit (default 120)",
    )
    parser.add_argument(
        "--warm-start",
        action="store_true",
        help="use similar prior AutoPilot runs to order models and seed tuning",
    )
    parser.add_argument(
        "--warm-start-max-distance",
        type=_not_negative,
        default=10.0,
        help="maximum z-scored distance for warm-start datasets (default 10)",
    )
    parser.add_argument(
        "--warm-start-near-duplicate-distance",
        type=_not_negative,
        default=0.05,
        help="exclude datasets closer than this distance as near-duplicates (default 0.05)",
    )
    parser.add_argument(
        "--planner",
        action="store_true",
        help="use the local LLM planner to propose training-CV improvements",
    )
    parser.add_argument(
        "--planner-iterations",
        type=_non_negative_int,
        default=6,
        help="maximum structured proposal iterations (default 6)",
    )
    parser.add_argument(
        "--planner-time-budget",
        type=_not_negative,
        default=900.0,
        help="planner wall-time budget in seconds; 0 means no limit (default 900)",
    )
    parser.add_argument(
        "--planner-improvement-margin",
        type=_not_negative,
        default=0.002,
        help="minimum metric-aware CV improvement required for acceptance (default 0.002)",
    )
    parser.add_argument("--drop", nargs="*", default=[], help="columns to exclude")
    parser.add_argument("--keep", nargs="*", default=[], help="columns to keep even if flagged")
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="skip the self-contained HTML run report",
    )
    parser.add_argument(
        "--llm-report",
        action="store_true",
        help="ask the local LLM to rewrite the report summary and limitations",
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="enable optional MLflow tracking (defaults to sqlite:///runtime/mlflow.db)",
    )
    parser.add_argument("--out", type=Path, help="output folder")
    args = parser.parse_args(argv)
    if args.no_report and args.llm_report:
        parser.error("--llm-report cannot be used with --no-report")

    name = re.sub(r"[^\w.-]+", "_", args.path.stem)
    out = (args.out or PROJECT_ROOT / "results" / "demo" / name).resolve()
    check_output_path(out)

    result = run_automl(
        load_table(args.path), args.target, args.task, seed=args.seed,
        max_trials=args.max_trials, time_budget=args.time_budget or None,
        ensemble=not args.no_ensemble, drop_columns=args.drop, keep_columns=args.keep,
        explain=args.explain,
        explain_time_budget=args.explain_time_budget or None,
        warm_start=args.warm_start,
        warm_start_max_distance=args.warm_start_max_distance,
        warm_start_near_duplicate_distance=args.warm_start_near_duplicate_distance,
        planner=args.planner,
        planner_iterations=args.planner_iterations,
        planner_time_budget=args.planner_time_budget or None,
        planner_improvement_margin=args.planner_improvement_margin,
        progress=lambda message: print(message, flush=True),
    )
    result.details["source_file_name"] = args.path.name
    for warning in result.details["warnings"]:
        print(f"  ! {warning}")
    for column, reason in result.details["columns_dropped"].items():
        print(f"  - column {column!r} not used: {reason}")
    print("\n" + result.leaderboard.to_text() + "\n")
    for path in result.save(out):
        print(f"Wrote {path}")
    if not args.no_report:
        report_path = build_report(out, llm_report=args.llm_report)
        print(f"Wrote {report_path}")
    if args.mlflow or os.getenv("AUTOPILOT_MLFLOW_TRACKING_URI"):
        from src.autopilot.mlflow_tracking import log_run

        tracking_uri = (
            os.getenv("AUTOPILOT_MLFLOW_TRACKING_URI")
            or "sqlite:///runtime/mlflow.db"
        )
        log_run(
            out,
            result,
            dataset_name=args.path.name,
            tracking_uri=tracking_uri,
        )
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
