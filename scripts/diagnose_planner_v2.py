"""Diagnose saved Phase 7 planner run details without starting new runs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "benchmarks" / "v2"


def _proposal_signature(proposal: Any) -> str:
    if isinstance(proposal, dict):
        action = proposal.get("action")
        if action is not None:
            return json.dumps(action, sort_keys=True, default=str)
    return json.dumps(proposal, sort_keys=True, default=str)


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _result_runs(
    root: Path,
    result_files: Sequence[Path],
) -> list[tuple[Path | None, str, dict[str, str]]]:
    records: list[tuple[Path | None, str, dict[str, str]]] = []
    for result_file in result_files:
        latest: dict[tuple[str, str, str], dict[str, str]] = {}
        with result_file.open("r", newline="", encoding="utf-8") as csv_file:
            for row in csv.DictReader(csv_file):
                if row.get("method") != "autopilot_planner":
                    continue
                if row.get("status") != "completed":
                    continue
                key = (row.get("dataset", ""), row.get("seed", ""), row["method"])
                latest[key] = row

        for (dataset, seed, _), row in latest.items():
            candidates = (
                result_file.parent / "runs" / result_file.stem / dataset / seed
                / "autopilot_planner" / "run.json",
                root / "runs" / result_file.stem / dataset / seed
                / "autopilot_planner" / "run.json",
                root / "runs" / dataset / seed / "autopilot_planner" / "run.json",
            )
            run_file = next((path for path in candidates if path.is_file()), None)
            records.append((run_file, str(result_file), row))
    return records


def _diagnose_one(
    run_file: Path,
    result_file: str,
    result_row: dict[str, str],
) -> tuple[dict[str, object], str | None]:
    try:
        details = json.loads(run_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return ({
            "dataset": result_row.get("dataset", run_file.parent.parent.name),
            "seed": result_row.get("seed", run_file.parent.name),
            "source_file": result_file,
            "status": "error",
            "reason": f"{type(error).__name__}: {error}",
        }, None)

    planner = details.get("planner")
    if not isinstance(planner, dict):
        warm_start = details.get("warm_start")
        planner = (
            warm_start.get("planner", {})
            if isinstance(warm_start, dict)
            else {}
        )
    attempts = planner.get("attempts", []) if isinstance(planner, dict) else []
    if not isinstance(attempts, list):
        attempts = []

    distinct: dict[str, dict[str, Any]] = {}
    duplicate_count = 0
    for attempt in attempts:
        if not isinstance(attempt, dict):
            continue
        signature = _proposal_signature(attempt.get("action"))
        if signature in distinct:
            duplicate_count += 1
        else:
            distinct[signature] = attempt

    starting_cv = None
    for key in ("starting_cv_score", "best_cv_before_planner"):
        if isinstance(planner, dict) and key in planner:
            starting_cv = planner[key]
            break
        if details.get(key) is not None:
            starting_cv = details[key]
            break

    margin = (
        float(planner.get("improvement_margin", 0.002))
        if isinstance(planner, dict)
        else 0.002
    )
    proposed_cv_scores = [
        float(attempt["cv_score"])
        for attempt in attempts
        if isinstance(attempt, dict)
        and isinstance(attempt.get("cv_score"), (int, float))
    ]
    accepted_improvements = sum(
        bool(attempt.get("accepted"))
        for attempt in attempts
        if isinstance(attempt, dict)
    )
    beat_start = (
        any(score > float(starting_cv) + margin for score in proposed_cv_scores)
        if starting_cv is not None
        else False
    )
    bug = beat_start and accepted_improvements == 0
    dataset = details.get("dataset", result_row.get("dataset", ""))
    seed = details.get("seed", result_row.get("seed", ""))
    planner_model = (
        result_row.get("planner_model")
        or planner.get("llm_model")
        or details.get("planner_model", "")
    )
    attempt_llm_seconds = sum(
        _number(attempt.get("llm_seconds")) or 0.0
        for attempt in attempts
        if isinstance(attempt, dict)
    )
    row: dict[str, object] = {
        "dataset": dataset,
        "seed": seed,
        "source_file": result_file,
        "planner_model": planner_model,
        "status": "diagnosed" if attempts else "no_attempt_details",
        "proposals": len(attempts),
        "distinct_proposals": len(distinct),
        "duplicates": duplicate_count,
        "starting_cv": "" if starting_cv is None else float(starting_cv),
        "best_proposal_cv": max(proposed_cv_scores) if proposed_cv_scores else "",
        "best_cv_delta": (
            max(proposed_cv_scores) - float(starting_cv)
            if proposed_cv_scores and starting_cv is not None
            else ""
        ),
        "proposal_better_than_start": beat_start,
        "accepted_improvements": accepted_improvements,
        "acceptance_margin": margin,
        "required_cv": (
            float(starting_cv) + margin if starting_cv is not None else ""
        ),
        "selected_model": details.get("selected_model", ""),
        "test_auc": result_row.get("test_auc", details.get("test_auc", "")),
        "seconds": result_row.get("seconds", details.get("seconds", "")),
        "planner_seconds": planner.get("seconds", ""),
        "planner_time_budget_seconds": planner.get(
            "time_budget_seconds",
            details.get("planner_time_budget_seconds", ""),
        ),
        "planner_stop_reason": planner.get("stop_reason_code", ""),
        "llm_seconds": (
            result_row.get("planner_llm_seconds") or attempt_llm_seconds
        ),
        "llm_calls": planner.get("llm_calls", ""),
        "bug_better_not_selected": bug,
        "reason": (
            "" if attempts
            else "saved run details predate proposal/history capture"
        ),
    }
    bug_message = None
    if bug:
        bug_message = (
            f"{dataset} seed {seed}: a proposal beat the starting CV but no "
            "proposal was recorded as accepted"
        )
    return row, bug_message


def diagnose_runs(
    root: Path,
    result_files: Sequence[Path] | None = None,
) -> tuple[list[dict[str, object]], list[str]]:
    rows: list[dict[str, object]] = []
    bugs: list[str] = []
    if result_files:
        records = _result_runs(root, result_files)
    else:
        records = [
            (run_file, "", {})
            for run_file in sorted(
                root.glob("runs/**/autopilot_planner/run.json")
            )
        ]

    for run_file, source, result_row in records:
        if run_file is None:
            rows.append({
                "dataset": result_row.get("dataset", ""),
                "seed": result_row.get("seed", ""),
                "source_file": source,
                "planner_model": result_row.get("planner_model", ""),
                "status": "missing_run_details",
                "reason": "no matching planner run.json was found",
            })
            continue
        row, bug = _diagnose_one(run_file, source, result_row)
        rows.append(row)
        if bug:
            bugs.append(bug)
    return rows, bugs


COMPARISON_METRICS = (
    "proposals",
    "distinct_proposals",
    "duplicates",
    "starting_cv",
    "best_proposal_cv",
    "best_cv_delta",
    "accepted_improvements",
    "test_auc",
    "seconds",
    "llm_seconds",
)


def compare_planner_models(
    rows: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        model = str(row.get("planner_model") or "")
        if model:
            grouped[model].append(row)

    comparisons: list[dict[str, object]] = []
    for model, model_rows in sorted(grouped.items()):
        for metric in COMPARISON_METRICS:
            values = [
                value for row in model_rows
                if (value := _number(row.get(metric))) is not None
            ]
            if values:
                comparisons.append({
                    "comparison": "model_mean",
                    "model": model,
                    "metric": metric,
                    "pairs": len(values),
                    "mean_7b": "",
                    "mean_14b": "",
                    "mean_difference_14b_minus_7b": "",
                    "mean": sum(values) / len(values),
                })

    model_7b = next((name for name in grouped if "7b" in name.lower()), None)
    model_14b = next((name for name in grouped if "14b" in name.lower()), None)
    if model_7b is None or model_14b is None:
        return comparisons

    by_pair: dict[tuple[str, str], dict[str, dict[str, object]]] = defaultdict(dict)
    for model, model_rows in ((model_7b, grouped[model_7b]), (model_14b, grouped[model_14b])):
        for row in model_rows:
            by_pair[(str(row.get("dataset", "")), str(row.get("seed", "")))][model] = row

    for metric in COMPARISON_METRICS:
        differences = []
        seven_values = []
        fourteen_values = []
        for paired_rows in by_pair.values():
            row_7b = paired_rows.get(model_7b)
            row_14b = paired_rows.get(model_14b)
            if row_7b is None or row_14b is None:
                continue
            value_7b = _number(row_7b.get(metric))
            value_14b = _number(row_14b.get(metric))
            if value_7b is None or value_14b is None:
                continue
            seven_values.append(value_7b)
            fourteen_values.append(value_14b)
            differences.append(value_14b - value_7b)
        if differences:
            comparisons.append({
                "comparison": "paired_14b_minus_7b",
                "model": f"{model_14b} vs {model_7b}",
                "metric": metric,
                "pairs": len(differences),
                "mean_7b": sum(seven_values) / len(seven_values),
                "mean_14b": sum(fourteen_values) / len(fourteen_values),
                "mean_difference_14b_minus_7b": (
                    sum(differences) / len(differences)
                ),
                "mean": "",
            })
    return comparisons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Benchmark v2 root",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional CSV output path",
    )
    parser.add_argument(
        "--results-file",
        nargs="+",
        type=Path,
        help="Planner result CSVs to join with matching saved run details",
    )
    parser.add_argument(
        "--comparison-output",
        type=Path,
        help="Optional CSV output for model means and paired 7B/14B differences",
    )
    arguments = parser.parse_args(argv)
    root = arguments.root if arguments.root.is_absolute() else PROJECT_ROOT / arguments.root
    result_files = [
        path if path.is_absolute() else PROJECT_ROOT / path
        for path in (arguments.results_file or [])
    ]
    rows, bugs = diagnose_runs(root, result_files or None)
    comparisons = compare_planner_models(rows)

    fieldnames = [
        "dataset",
        "seed",
        "source_file",
        "planner_model",
        "status",
        "proposals",
        "distinct_proposals",
        "duplicates",
        "starting_cv",
        "best_proposal_cv",
        "best_cv_delta",
        "proposal_better_than_start",
        "accepted_improvements",
        "acceptance_margin",
        "required_cv",
        "selected_model",
        "test_auc",
        "seconds",
        "planner_seconds",
        "planner_time_budget_seconds",
        "planner_stop_reason",
        "llm_seconds",
        "llm_calls",
        "bug_better_not_selected",
        "reason",
    ]
    output = arguments.output
    if output is not None:
        if not output.is_absolute():
            output = PROJECT_ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({name: row.get(name, "") for name in fieldnames})

    comparison_output = arguments.comparison_output
    if comparison_output is not None:
        if not comparison_output.is_absolute():
            comparison_output = PROJECT_ROOT / comparison_output
        comparison_output.parent.mkdir(parents=True, exist_ok=True)
        comparison_fields = [
            "comparison",
            "model",
            "metric",
            "pairs",
            "mean_7b",
            "mean_14b",
            "mean_difference_14b_minus_7b",
            "mean",
        ]
        with comparison_output.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=comparison_fields)
            writer.writeheader()
            writer.writerows(comparisons)

    print(
        f"Planner diagnosis: runs={len(rows)} "
        f"missing_attempt_details={sum(row['status'] == 'no_attempt_details' for row in rows)} "
        f"possible_bugs={len(bugs)}"
    )
    for row in comparisons:
        if row["comparison"] == "paired_14b_minus_7b":
            print(
                f"7B vs 14B {row['metric']}: pairs={row['pairs']} "
                f"mean 7B={row['mean_7b']} mean 14B={row['mean_14b']} "
                f"14B-7B={row['mean_difference_14b_minus_7b']}"
            )
    for row in rows:
        print(
            f"{row['dataset']} seed={row['seed']} status={row['status']} "
            f"proposals={row.get('proposals', '')} "
            f"distinct={row.get('distinct_proposals', '')} "
            f"duplicates={row.get('duplicates', '')} "
            f"selected={row.get('selected_model', '')}"
        )
    for bug in bugs:
        print(f"BUG: {bug}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
