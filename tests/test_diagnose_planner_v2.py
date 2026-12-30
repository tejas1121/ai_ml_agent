from __future__ import annotations

import json
import csv
from pathlib import Path

from scripts.diagnose_planner_v2 import compare_planner_models, diagnose_runs


def test_diagnosis_reports_missing_old_details(tmp_path: Path):
    run_file = tmp_path / "runs" / "credit-g" / "0" / "autopilot_planner" / "run.json"
    run_file.parent.mkdir(parents=True)
    run_file.write_text(
        json.dumps({
            "dataset": "credit-g",
            "seed": 0,
            "selected_model": "logistic_regression",
        }),
        encoding="utf-8",
    )

    rows, bugs = diagnose_runs(tmp_path)

    assert rows[0]["status"] == "no_attempt_details"
    assert rows[0]["proposals"] == 0
    assert bugs == []


def test_diagnosis_flags_better_proposal_not_selected(tmp_path: Path):
    run_file = tmp_path / "runs" / "diabetes" / "1" / "autopilot_planner" / "run.json"
    run_file.parent.mkdir(parents=True)
    run_file.write_text(
        json.dumps({
            "dataset": "diabetes",
            "seed": 1,
            "selected_model": "logistic_regression",
            "starting_cv_score": 0.80,
            "planner": {
                "starting_cv_score": 0.80,
                "attempts": [
                    {"action": {"family": "catboost"}, "cv_score": 0.82,
                     "accepted": False, "status": "rejected"},
                ],
            },
        }),
        encoding="utf-8",
    )

    rows, bugs = diagnose_runs(tmp_path)

    assert rows[0]["proposal_better_than_start"] is True
    assert rows[0]["bug_better_not_selected"] is True
    assert bugs


def test_diagnosis_does_not_flag_below_acceptance_margin(tmp_path: Path):
    run_file = tmp_path / "runs" / "diabetes" / "0" / "autopilot_planner" / "run.json"
    run_file.parent.mkdir(parents=True)
    run_file.write_text(
        json.dumps({
            "dataset": "diabetes",
            "seed": 0,
            "selected_model": "logistic",
            "planner": {
                "starting_cv_score": 0.833554817,
                "improvement_margin": 0.002,
                "attempts": [{
                    "action": {"family": "catboost"},
                    "cv_score": 0.835199335,
                    "accepted": False,
                    "status": "rejected",
                }],
            },
        }),
        encoding="utf-8",
    )

    rows, bugs = diagnose_runs(tmp_path)

    assert rows[0]["proposal_better_than_start"] is False
    assert rows[0]["acceptance_margin"] == 0.002
    assert rows[0]["bug_better_not_selected"] is False
    assert bugs == []


def test_diagnosis_pairs_7b_and_14b_using_latest_completed_rows(tmp_path: Path):
    results_files = []
    run_details = {
        "results_planner_check": {
            "model": "qwen2.5-coder:7b",
            "test_auc": 0.75,
            "seconds": 900,
            "attempts": [
                {
                    "action": {"family": "extra_trees"},
                    "cv_score": 0.82,
                    "accepted": True,
                    "llm_seconds": 5,
                },
                {
                    "action": {"family": "extra_trees"},
                    "cv_score": 0.83,
                    "accepted": False,
                    "llm_seconds": 7,
                },
            ],
        },
        "results_planner_14b": {
            "model": "qwen2.5-coder:14b",
            "test_auc": 0.78,
            "seconds": 1400,
            "attempts": [
                {
                    "action": {"family": "random_forest"},
                    "cv_score": 0.84,
                    "accepted": True,
                    "llm_seconds": 20,
                },
            ],
        },
    }

    for stem, details in run_details.items():
        result_file = tmp_path / f"{stem}.csv"
        results_files.append(result_file)
        with result_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "dataset", "seed", "method", "status", "planner_model",
                    "planner_llm_seconds", "test_auc", "seconds",
                ],
            )
            writer.writeheader()
            row = {
                "dataset": "credit-g",
                "seed": 0,
                "method": "autopilot_planner",
                "status": "completed",
                "planner_model": details["model"],
                "planner_llm_seconds": sum(
                    attempt["llm_seconds"] for attempt in details["attempts"]
                ),
                "test_auc": details["test_auc"],
                "seconds": details["seconds"],
            }
            if stem == "results_planner_check":
                writer.writerow({**row, "test_auc": 0.70, "seconds": 800})
            writer.writerow(row)
        run_file = (
            tmp_path / "runs" / stem / "credit-g" / "0"
            / "autopilot_planner" / "run.json"
        )
        run_file.parent.mkdir(parents=True)
        run_file.write_text(
            json.dumps({
                "dataset": "credit-g",
                "seed": 0,
                "selected_model": "extra_trees",
                "planner": {
                    "llm_model": details["model"],
                    "starting_cv_score": 0.80,
                    "improvement_margin": 0.002,
                    "seconds": details["seconds"] / 2,
                    "attempts": details["attempts"],
                },
            }),
            encoding="utf-8",
        )

    rows, bugs = diagnose_runs(tmp_path, results_files)
    comparisons = compare_planner_models(rows)

    assert bugs == []
    assert len(rows) == 2
    seven = next(row for row in rows if row["planner_model"].endswith(":7b"))
    assert seven["test_auc"] == "0.75"
    assert seven["seconds"] == "900"
    assert seven["proposals"] == 2
    assert seven["distinct_proposals"] == 1
    assert seven["duplicates"] == 1
    assert seven["accepted_improvements"] == 1
    assert float(seven["llm_seconds"]) == 12

    paired_auc = next(
        row for row in comparisons
        if row["comparison"] == "paired_14b_minus_7b"
        and row["metric"] == "test_auc"
    )
    assert paired_auc["pairs"] == 1
    assert abs(paired_auc["mean_difference_14b_minus_7b"] - 0.03) < 1e-12
