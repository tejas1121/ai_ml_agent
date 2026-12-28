from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
from scripts import run_benchmark_v2
from scripts.analyze_benchmark_v2 import analyze


def test_runner_resume_skips_only_completed_rows(tmp_path: Path):
    csv_path = tmp_path / "results.csv"
    run_benchmark_v2.RESULT_COLUMNS
    with csv_path.open("w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(
            result_file,
            fieldnames=run_benchmark_v2.RESULT_COLUMNS,
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset": "tiny",
                "seed": 0,
                "method": "autopilot",
                "test_auc": 0.8,
                "cv_auc": 0.75,
                "metric": "roc_auc",
                "selected_model": "logistic",
                "seconds": 1,
                "planner_duplicate_rate": "",
                "status": "completed",
                "error": "",
            }
        )
        writer.writerow(
            {
                "dataset": "tiny",
                "seed": 1,
                "method": "autopilot",
                "test_auc": "",
                "cv_auc": "",
                "metric": "roc_auc",
                "selected_model": "",
                "seconds": 1,
                "planner_duplicate_rate": "",
                "status": "error",
                "error": "Ollama unavailable",
            }
        )

    finished = run_benchmark_v2._read_finished(csv_path)
    assert finished == {("tiny", 0, "autopilot")}


def test_worker_never_passes_stage_i_test_rows_to_search(monkeypatch):
    train = pd.DataFrame({"x": [1, 2, 3, 4]}, index=[10, 11, 12, 13])
    test = pd.DataFrame({"x": [5, 6]}, index=[20, 21])
    y_train = pd.Series([0, 1, 0, 1], index=train.index)
    y_test = pd.Series([0, 1], index=test.index)

    monkeypatch.setattr(
        run_benchmark_v2,
        "load_dataset",
        lambda dataset, seed: (train, test, y_train, y_test),
    )
    monkeypatch.setattr(
        run_benchmark_v2,
        "_load_config",
        lambda: {
            "cv_folds": 5,
            "llm": {"base_url": "http://localhost:11434"},
        },
    )

    seen: dict[str, object] = {}

    class FakeSearch:
        report = type("Report", (), {"task": "binary"})()
        chosen = [type("Model", (), {"name": "logistic_regression"})()]
        chosen_cv = type("CV", (), {"mean": 0.82})()
        planner_details = {"reliability": {"duplicate_rate": 0.0}}
        X = None
        y = None

    def fake_search_models(frame, target, task, **kwargs):
        seen["frame"] = frame.copy()
        seen["target"] = target
        seen["search_kwargs"] = kwargs
        fake = FakeSearch()
        fake.X = frame.drop(columns=[target]).copy()
        fake.y = frame[target].to_numpy()
        return fake

    class FakePipeline:
        def fit(self, X, y):
            seen["fit_ids"] = set(X.index)
            seen["fit_rows"] = len(X)
            return self

    monkeypatch.setattr(
        run_benchmark_v2,
        "search_models",
        fake_search_models,
    )
    monkeypatch.setattr(
        run_benchmark_v2,
        "final_pipeline",
        lambda report, chosen: FakePipeline(),
    )
    monkeypatch.setattr(
        run_benchmark_v2,
        "score_on_test",
        lambda pipeline, test_frame, search: (0.9, 0.8),
    )

    result = run_benchmark_v2._run_worker(
        "tiny",
        0,
        "autopilot",
        max_trials=1,
        time_budget=10,
        seeds=[0],
    )

    assert result["status"] == "completed"
    assert set(seen["frame"].index) == {10, 11, 12, 13}
    assert seen["fit_ids"] == {10, 11, 12, 13}
    assert seen["fit_rows"] == 4
    assert seen["search_kwargs"]["folds"] == 5


def test_analysis_join_handles_partial_results(tmp_path: Path, monkeypatch):
    results = tmp_path / "results.csv"
    pd.DataFrame(
        [
            {
                "dataset": "credit-g",
                "seed": 0,
                "method": "autopilot",
                "test_auc": 0.85,
                "cv_auc": 0.80,
                "metric": "roc_auc",
                "selected_model": "catboost",
                "seconds": 2,
                "planner_duplicate_rate": "",
                "status": "completed",
                "error": "",
            }
        ]
    ).to_csv(results, index=False)

    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    pd.DataFrame(
        [
            {"dataset": "credit-g", "method": "plain", "seed": 0, "test_auc": 0.84},
        ]
    ).to_csv(stage_dir / "agent_results.csv", index=False)
    pd.DataFrame(
        [
            {"dataset": "credit-g", "method": "xgboost_default", "seed": 0, "test_auc": 0.83},
            {"dataset": "credit-g", "method": "autogluon", "seed": 0, "test_auc": 0.82},
        ]
    ).to_csv(stage_dir / "baselines.csv", index=False)
    pd.DataFrame(
        [
            {"dataset": "credit-g", "method": "zoo", "seed": 0, "test_auc": 0.81},
        ]
    ).to_csv(stage_dir / "zoo_results.csv", index=False)
    monkeypatch.setattr(run_benchmark_v2, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        "scripts.analyze_benchmark_v2.FROZEN_DIR",
        stage_dir,
    )

    output = tmp_path / "analysis"
    summary = analyze(results, output)

    joined = pd.read_csv(output / "joined_results.csv")
    assert set(joined["method"]) >= {
        "autopilot",
        "agent_plain",
        "zoo",
        "autogluon",
        "xgboost_default",
    }
    assert summary["included_runs"] == 1


def test_analysis_ranks_use_only_common_dataset_seed_pairs(
    tmp_path: Path,
    monkeypatch,
):
    results = tmp_path / "results.csv"
    pd.DataFrame(
        [
            {
                "dataset": "credit-g",
                "seed": 0,
                "method": "autopilot",
                "test_auc": 0.80,
                "cv_auc": 0.75,
                "metric": "roc_auc",
                "selected_model": "logistic",
                "seconds": 1,
                "planner_duplicate_rate": "",
                "status": "completed",
                "error": "",
            },
            {
                "dataset": "credit-g",
                "seed": 1,
                "method": "autopilot",
                "test_auc": 0.10,
                "cv_auc": 0.10,
                "metric": "roc_auc",
                "selected_model": "logistic",
                "seconds": 1,
                "planner_duplicate_rate": "",
                "status": "completed",
                "error": "",
            },
        ]
    ).to_csv(results, index=False)

    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    pd.DataFrame(
        [
            {"dataset": "credit-g", "method": "plain", "seed": 0, "test_auc": 0.70},
            {"dataset": "credit-g", "method": "plain", "seed": 2, "test_auc": 0.99},
        ]
    ).to_csv(stage_dir / "agent_results.csv", index=False)
    pd.DataFrame(
        columns=["dataset", "seed", "method", "test_auc"]
    ).to_csv(stage_dir / "zoo_results.csv", index=False)
    pd.DataFrame(
        columns=["dataset", "seed", "method", "test_auc"]
    ).to_csv(stage_dir / "baselines.csv", index=False)

    monkeypatch.setattr(
        "scripts.analyze_benchmark_v2.FROZEN_DIR",
        stage_dir,
    )

    output = tmp_path / "analysis"
    summary = analyze(results, output)

    ranks = pd.read_csv(output / "paired_mean_ranks.csv")
    paired_auc = pd.read_csv(output / "paired_mean_auc.csv")
    all_auc = pd.read_csv(output / "all_available_mean_auc.csv")

    assert int(ranks["common_pairs"].iloc[0]) == 1
    autopilot_rank = ranks.loc[
        ranks["method"].eq("autopilot"), "mean_rank"
    ].iloc[0]
    plain_rank = ranks.loc[
        ranks["method"].eq("agent_plain"), "mean_rank"
    ].iloc[0]
    assert autopilot_rank == 1.0
    assert plain_rank == 2.0

    assert (
        paired_auc.loc[
            paired_auc["method"].eq("autopilot"), "mean_test_auc"
        ].iloc[0]
        == 0.80
    )
    assert (
        all_auc.loc[
            all_auc["method"].eq("autopilot"), "mean_test_auc"
        ].iloc[0]
        == 0.45
    )
    assert "- Common (dataset, seed) pairs shared by every method: **1**" in (
        output / "summary.md"
    ).read_text(encoding="utf-8")
