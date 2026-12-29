"""Diagnose saved Phase 7 planner run details without starting new runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "benchmarks" / "v2"


def _proposal_signature(proposal: Any) -> str:
    if isinstance(proposal, dict):
        action = proposal.get("action")
        if action is not None:
            return json.dumps(action, sort_keys=True, default=str)
    return json.dumps(proposal, sort_keys=True, default=str)


def diagnose_runs(root: Path) -> tuple[list[dict[str, object]], list[str]]:
    rows: list[dict[str, object]] = []
    bugs: list[str] = []
    for run_file in sorted(root.glob("runs/*/*/autopilot_planner/run.json")):
        try:
            details = json.loads(run_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            rows.append({
                "dataset": run_file.parts[-4],
                "seed": run_file.parts[-3],
                "status": "error",
                "reason": f"{type(error).__name__}: {error}",
            })
            continue

        planner = details.get("planner")
        if not isinstance(planner, dict):
            planner = details.get("warm_start", {}).get("planner", {})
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

        proposed_cv_scores: list[float] = []
        selected_attempt: Any = None
        final_selected = details.get("selected_model", "")
        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            score = attempt.get("cv_score")
            if isinstance(score, (int, float)):
                proposed_cv_scores.append(float(score))
            if attempt.get("accepted"):
                selected_attempt = attempt

        beat_start = (
            any(
                score > float(starting_cv) + margin
                for score in proposed_cv_scores
            )
            if starting_cv is not None
            else False
        )
        selected = final_selected
        bug = False
        if beat_start and not selected_attempt:
            bug = True
            bugs.append(
                f"{details.get('dataset')} seed {details.get('seed')}: "
                "a proposal beat the starting CV but no proposal was recorded as accepted"
            )

        rows.append({
            "dataset": details.get("dataset", run_file.parts[-4]),
            "seed": details.get("seed", run_file.parts[-3]),
            "status": "diagnosed" if attempts else "no_attempt_details",
            "proposals": len(attempts),
            "distinct_proposals": len(distinct),
            "duplicates": duplicate_count,
            "starting_cv": "" if starting_cv is None else float(starting_cv),
            "best_proposal_cv": (
                max(proposed_cv_scores) if proposed_cv_scores else ""
            ),
            "proposal_better_than_start": beat_start,
            "acceptance_margin": margin,
            "required_cv": (
                float(starting_cv) + margin
                if starting_cv is not None
                else ""
            ),
            "selected_model": selected,
            "bug_better_not_selected": bug,
            "reason": (
                "" if attempts
                else "saved run details predate proposal/history capture"
            ),
        })
    return rows, bugs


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
    arguments = parser.parse_args(argv)
    root = arguments.root if arguments.root.is_absolute() else PROJECT_ROOT / arguments.root
    rows, bugs = diagnose_runs(root)

    fieldnames = [
        "dataset",
        "seed",
        "status",
        "proposals",
        "distinct_proposals",
        "duplicates",
        "starting_cv",
        "best_proposal_cv",
        "proposal_better_than_start",
        "acceptance_margin",
        "required_cv",
        "selected_model",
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

    print(
        f"Planner diagnosis: runs={len(rows)} "
        f"missing_attempt_details={sum(row['status'] == 'no_attempt_details' for row in rows)} "
        f"possible_bugs={len(bugs)}"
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
