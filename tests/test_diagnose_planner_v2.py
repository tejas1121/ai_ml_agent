from __future__ import annotations

import json
from pathlib import Path

from scripts.diagnose_planner_v2 import diagnose_runs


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
