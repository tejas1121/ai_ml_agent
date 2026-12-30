from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from scripts import run_benchmark_v2
from scripts.analyze_benchmark_v2 import analyze


def test_expanded_config_loads_names_and_stage_one_defaults(tmp_path: Path):
    config_path = tmp_path / "benchmark_cc18.yaml"
    config_path.write_text(
        "openml_suite_id: 99\n"
        "datasets:\n"
        "- task_id: 1\n"
        "  dataset_id: 2\n"
        "  name: fake-dataset\n",
        encoding="utf-8",
    )

    config = run_benchmark_v2._load_config(config_path)

    assert config["datasets"] == ["fake-dataset"]
    assert config["seeds"] == [0, 1, 2]
    assert config["test_size"] == 0.2
    assert config["cv_folds"] == 5


def test_legitimate_no_tuned_configs_are_skipped(tmp_path: Path, monkeypatch):
    benchmark_dir = tmp_path / "benchmarks" / "v2"
    benchmark_dir.mkdir(parents=True)
    monkeypatch.setattr(run_benchmark_v2, "OUTPUT_DIR", benchmark_dir)
    config_path = tmp_path / "benchmark_cc18.yaml"
    config_path.write_text(
        "existing_datasets:\n"
        "- heldout\n"
        "- d1\n"
        "datasets:\n"
        "- task_id: 1\n"
        "  dataset_id: 2\n"
        "  name: d2\n",
        encoding="utf-8",
    )

    for dataset in ("d1", "d2"):
        for seed in (0,):
            tuning = []
            memory_models = []
            if dataset == "d1":
                tuning = [{
                    "model": "logistic",
                    "stopped_by": "trial limit",
                    "improved": False,
                    "best_parameters": {},
                }]
            else:
                memory_models = [{
                    "model_family": "logistic",
                    "cv_score": 0.9,
                    "best_parameters": {"C": 1.0},
                }]
            run_file = (
                benchmark_dir / "runs" / dataset / "0"
                / "autopilot" / "run.json"
            )
            run_file.parent.mkdir(parents=True)
            run_file.write_text(
                json.dumps({
                    "meta_features": {
                        "dataset_hash": dataset,
                        "features": [1.0] * 8,
                        "task_type": "binary",
                        "n_classes": 2,
                    },
                    "memory_models": memory_models,
                    "tuning": tuning,
                }),
                encoding="utf-8",
            )

    _, memory_datasets, _, skipped = run_benchmark_v2._prepare_leave_one_out_memory(
        "heldout",
        [0],
        "autopilot_warm",
        config_path,
    )

    assert "d1" not in memory_datasets
    assert "d2" in memory_datasets
    assert len(skipped) == 1
    assert "d1 seed 0" in skipped[0]
    assert "trial limit" in skipped[0]
    assert "no tuning improved" in skipped[0]


def test_memory_uses_per_results_file_run_details_without_overwriting(
    tmp_path: Path,
    monkeypatch,
):
    benchmark_dir = tmp_path / "benchmarks" / "v2"
    benchmark_dir.mkdir(parents=True)
    monkeypatch.setattr(run_benchmark_v2, "OUTPUT_DIR", benchmark_dir)
    datasets = ["heldout", "d1", "d2", "d3", "d4"]
    monkeypatch.setattr(
        run_benchmark_v2,
        "_load_config",
        lambda: {"datasets": datasets},
    )
    source_files = {
        "results_ablation.csv": ["heldout", "d1", "d2"],
        "results_cc18.csv": ["d3", "d4"],
    }
    results_paths = []
    for name, source_datasets in source_files.items():
        results_file = benchmark_dir / name
        results_paths.append(results_file)
        pd.DataFrame(
            [
                {
                    "dataset": dataset,
                    "seed": 0,
                    "method": "autopilot",
                    "test_auc": 0.8,
                    "status": "completed",
                }
                for dataset in source_datasets
            ]
        ).to_csv(results_file, index=False)

    saved_hashes: list[str] = []
    monkeypatch.setattr(
        run_benchmark_v2.autopilot_meta,
        "save_autopilot_run",
        lambda metadata, models, db_path=None: saved_hashes.append(
            metadata["dataset_hash"]
        ),
    )
    for name, source_datasets in source_files.items():
        for dataset in source_datasets:
            run_file = (
                benchmark_dir
                / "runs"
                / Path(name).stem
                / dataset
                / "0"
                / "autopilot"
                / "run.json"
            )
            run_file.parent.mkdir(parents=True)
            run_file.write_text(
                json.dumps({
                    "dataset": dataset,
                    "seed": 0,
                    "method": "autopilot",
                    "results_file_stem": Path(name).stem,
                    "test_auc": 0.8,
                    "meta_features": {
                        "dataset_hash": f"{dataset}-namespaced",
                        "features": [1.0] * 8,
                        "task_type": "binary",
                        "n_classes": 2,
                    },
                    "memory_models": [{
                        "model_family": "logistic",
                        "cv_score": 0.8,
                        "best_parameters": {"C": 1.0},
                    }],
                }),
                encoding="utf-8",
            )

    legacy_run = (
        benchmark_dir / "runs" / "d1" / "0" / "autopilot" / "run.json"
    )
    legacy_run.parent.mkdir(parents=True)
    legacy_run.write_text('{"dataset_hash": "legacy"}', encoding="utf-8")
    legacy_memory = benchmark_dir / "memory" / "heldout" / "memory.db"
    legacy_memory.parent.mkdir(parents=True)
    legacy_memory.write_text("preserve", encoding="utf-8")

    first_path, datasets_in_memory, _, _ = (
        run_benchmark_v2._prepare_leave_one_out_memory(
            "heldout",
            [0],
            memory_results_files=results_paths,
        )
    )
    second_path, _, _, _ = run_benchmark_v2._prepare_leave_one_out_memory(
        "heldout",
        [0],
        memory_results_files=results_paths,
    )

    assert datasets_in_memory == ["d1", "d2", "d3", "d4"]
    assert set(saved_hashes) == {
        "d1-namespaced",
        "d2-namespaced",
        "d3-namespaced",
        "d4-namespaced",
    }
    assert first_path != second_path
    assert "results_ablation" in first_path.parts
    assert legacy_run.read_text(encoding="utf-8") == '{"dataset_hash": "legacy"}'
    assert legacy_memory.read_text(encoding="utf-8") == "preserve"


def test_smoke_results_isolate_run_details(monkeypatch, tmp_path: Path):
    captured = {}

    class Completed:
        stdout = json.dumps({
            "dataset": "tiny",
            "seed": 0,
            "method": "autopilot",
            "status": "completed",
        })
        stderr = ""
        returncode = 0

    def fake_run(command, **kwargs):
        captured["command"] = command
        return Completed()

    monkeypatch.setattr(run_benchmark_v2.subprocess, "run", fake_run)

    memory_sources = [
        tmp_path / "benchmarks" / "v2" / "results_ablation.csv",
        tmp_path / "benchmarks" / "v2" / "results_cc18.csv",
    ]
    run_benchmark_v2._run_subprocess(
        "tiny",
        0,
        "autopilot",
        1,
        900,
        [0],
        1800,
        "configs/benchmark_cc18.yaml",
        tmp_path / "benchmarks" / "v2" / "smoke" / "runs",
        memory_sources,
        "pass-123",
        "qwen2.5-coder:14b",
        1800,
        7200,
    )

    assert "--run-details-dir" in captured["command"]
    index = captured["command"].index("--run-details-dir")
    assert captured["command"][index + 1].replace("\\", "/").endswith(
        "benchmarks/v2/smoke/runs"
    )
    memory_index = captured["command"].index("--memory-results-file")
    assert captured["command"][memory_index + 1:memory_index + 3] == [
        str(path) for path in memory_sources
    ]
    assert captured["command"][
        captured["command"].index("--benchmark-pass-id") + 1
    ] == "pass-123"
    assert captured["command"][
        captured["command"].index("--planner-model") + 1
    ] == "qwen2.5-coder:14b"
    assert captured["command"][
        captured["command"].index("--llm-timeout") + 1
    ] == "1800"
    assert captured["command"][
        captured["command"].index("--planner-time-budget") + 1
    ] == "7200"


def test_planner_time_budget_defaults_to_tuning_budget_or_accepts_override():
    assert run_benchmark_v2._effective_planner_time_budget(900, None) == 900
    assert run_benchmark_v2._effective_planner_time_budget(900, 7200) == 7200
    assert run_benchmark_v2._effective_planner_time_budget(900, 0) is None


def test_run_details_directory_is_scoped_to_results_file(
    tmp_path: Path,
    monkeypatch,
):
    benchmark_dir = tmp_path / "benchmarks" / "v2"
    monkeypatch.setattr(run_benchmark_v2, "OUTPUT_DIR", benchmark_dir)
    ablation = benchmark_dir / "results_ablation.csv"
    cc18 = benchmark_dir / "results_cc18.csv"
    smoke = benchmark_dir / "smoke" / "results.csv"

    assert run_benchmark_v2._run_details_directory(ablation) == (
        benchmark_dir / "runs" / "results_ablation"
    )
    assert run_benchmark_v2._run_details_directory(cc18) == (
        benchmark_dir / "runs" / "results_cc18"
    )
    assert run_benchmark_v2._run_details_directory(ablation) != (
        run_benchmark_v2._run_details_directory(cc18)
    )
    assert run_benchmark_v2._run_details_directory(smoke) == (
        benchmark_dir / "smoke" / "runs" / "results"
    )


def test_expanded_warm_refuses_missing_other_run_details(tmp_path: Path, monkeypatch):
    benchmark_dir = tmp_path / "benchmarks" / "v2"
    benchmark_dir.mkdir(parents=True)
    monkeypatch.setattr(run_benchmark_v2, "OUTPUT_DIR", benchmark_dir)
    config_path = tmp_path / "benchmark_cc18.yaml"
    config_path.write_text(
        "existing_datasets:\n"
        "- original-a\n"
        "- original-b\n"
        "datasets:\n"
        "- task_id: 1\n"
        "  dataset_id: 2\n"
        "  name: new-a\n"
        "- task_id: 3\n"
        "  dataset_id: 4\n"
        "  name: new-b\n",
        encoding="utf-8",
    )

    for dataset in ("original-a", "original-b"):
        for seed in (0, 1, 2):
            run_file = (
                benchmark_dir
                / "runs"
                / dataset
                / str(seed)
                / "autopilot"
                / "run.json"
            )
            run_file.parent.mkdir(parents=True)
            run_file.write_text(
                json.dumps({
                    "meta_features": {
                        "dataset_hash": f"{dataset}-{seed}",
                        "features": [1.0] * 8,
                        "task_type": "binary",
                        "n_classes": 2,
                    },
                    "memory_models": [{
                        "model_family": "logistic",
                        "cv_score": 0.8,
                        "best_parameters": {"C": 1.0},
                    }],
                }),
                encoding="utf-8",
            )

    try:
        run_benchmark_v2._prepare_leave_one_out_memory(
            "new-a",
            [0, 1, 2],
            "autopilot_warm",
            config_path,
        )
    except RuntimeError as error:
        assert "missing saved autopilot run details" in str(error)
    else:
        raise AssertionError("Pass 2 should refuse missing new-dataset run details")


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


def test_planner_run_json_saves_full_planner_details(
    tmp_path: Path,
    monkeypatch,
):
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
    monkeypatch.setattr(run_benchmark_v2, "_check_ollama", lambda config: None)
    output_dir = tmp_path / "benchmarks" / "v2"
    monkeypatch.setattr(run_benchmark_v2, "OUTPUT_DIR", output_dir)

    class FakeSearch:
        report = type("Report", (), {"task": "binary"})()
        chosen = [type("Model", (), {"name": "logistic_regression"})()]
        chosen_cv = type("CV", (), {"mean": 0.82})()
        meta_features = {
            "dataset_hash": "tiny-hash",
            "features": [1.0] * 8,
            "task_type": "binary",
            "n_classes": 2,
        }
        memory_models = [{
            "model_family": "logistic_regression",
            "cv_score": 0.82,
            "best_parameters": {"C": 1.0},
        }]
        warm_start_context = {"retrieved_datasets": [], "status": "disabled"}
        warm_start_suggestions = []
        tuning = [
            type(
                "Tuning",
                (),
                {
                    "model": "logistic",
                    "trials": 20,
                    "improved": True,
                    "best_parameters": {"C": 1.0},
                    "trial_history": [],
                    "stopped_by": "trial limit",
                },
            )()
        ]
        tuning = []
        planner_details = {
            "enabled": True,
            "status": "stopped",
            "reason": "duplicate limit",
            "stop_reason_code": "duplicates",
            "starting_cv_score": 0.82,
            "final_cv_score": 0.82,
            "llm_calls": 3,
            "llm_model": "qwen2.5-coder:14b",
            "llm_timeout_seconds": 1800,
            "time_budget_seconds": 7200,
            "attempts": [{
                "action": {"family": "catboost"},
                "status": "duplicate",
                "accepted": False,
                "cv_score": 0.82,
                "llm_seconds": 2.5,
            }],
            "reliability": {"duplicate_rate": 0.333},
        }
        X = None
        y = None

    captured_search = {}

    def fake_search_models(frame, target, task, **kwargs):
        captured_search.update(kwargs)
        fake = FakeSearch()
        fake.X = frame.drop(columns=[target]).copy()
        fake.y = frame[target].to_numpy()
        return fake

    class FakePipeline:
        def fit(self, X, y):
            return self

    monkeypatch.setattr(run_benchmark_v2, "search_models", fake_search_models)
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
        "autopilot_planner",
        max_trials=1,
        time_budget=10,
        seeds=[0],
        run_details_dir=output_dir / "runs" / "results_cc18",
        benchmark_pass_id="pass-123",
        planner_model="qwen2.5-coder:14b",
        llm_timeout=1800,
        planner_time_budget=7200,
    )

    assert result["status"] == "completed"
    assert result["planner_model"] == "qwen2.5-coder:14b"
    assert result["planner_llm_seconds"] == 2.5
    assert captured_search["planner_model"] == "qwen2.5-coder:14b"
    assert captured_search["planner_llm_timeout"] == 1800
    assert captured_search["time_budget"] == 10
    assert captured_search["planner_time_budget"] == 7200
    assert result["planner_time_budget_seconds"] == 7200
    assert result["planner_stop_reason"] == "duplicates"
    run_file = (
        output_dir
        / "runs"
        / "results_cc18"
        / "tiny"
        / "0"
        / "autopilot_planner"
        / "run.json"
    )
    details = json.loads(run_file.read_text(encoding="utf-8"))
    assert details["results_file_stem"] == "results_cc18"
    assert details["benchmark_pass_id"] == "pass-123"
    assert details["planner"]["enabled"] is True
    assert details["planner"]["attempts"][0]["status"] == "duplicate"
    assert details["planner"]["llm_calls"] == 3
    assert details["planner_model"] == "qwen2.5-coder:14b"
    assert details["llm_timeout_seconds"] == 1800
    assert details["planner_llm_seconds"] == 2.5
    assert details["planner_time_budget_seconds"] == 7200
    assert details["planner_stop_reason"] == "duplicates"


def test_old_pass1_header_is_upgraded_by_name(tmp_path: Path):
    csv_path = tmp_path / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(
            result_file,
            fieldnames=run_benchmark_v2.OLD_RESULT_COLUMNS,
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset": "tiny",
                "seed": 0,
                "method": "autopilot_warm",
                "test_auc": "",
                "cv_auc": "",
                "metric": "roc_auc",
                "selected_model": "",
                "seconds": 1,
                "planner_duplicate_rate": "",
                "status": "failed",
                "error": "old pass-1 failure",
            }
        )

    upgraded = run_benchmark_v2._upgrade_results_header(csv_path)
    assert upgraded is True
    frame = pd.read_csv(csv_path)
    assert list(frame.columns) == list(run_benchmark_v2.RESULT_COLUMNS)
    assert pd.isna(frame.iloc[0]["warm_memory_datasets"])
    assert pd.isna(frame.iloc[0]["warm_start_used"])
    assert frame.iloc[0]["error"] == "old pass-1 failure"
    assert run_benchmark_v2._read_finished(csv_path) == set()


def test_cc18_pass1_header_is_upgraded_and_backed_up(tmp_path: Path):
    csv_path = tmp_path / "results_cc18.csv"
    old_header = (
        "dataset,seed,method,test_auc,cv_auc,metric,selected_model,seconds,"
        "planner_duplicate_rate,warm_memory_datasets,warm_start_used,"
        "tuning_stop_reason,status,error\n"
    )
    old_row = (
        "banknote-authentication,0,autopilot_warm,,,,,1.5,,[],false,"
        "trial limit,failed,old pass-1 failure\n"
    )
    original_content = old_header + old_row
    csv_path.write_text(original_content, encoding="utf-8", newline="")

    assert run_benchmark_v2._upgrade_results_header(csv_path) is True

    with csv_path.open("r", newline="", encoding="utf-8") as result_file:
        reader = csv.DictReader(result_file)
        assert reader.fieldnames == list(run_benchmark_v2.RESULT_COLUMNS)
        row = next(reader)
    assert row["dataset"] == "banknote-authentication"
    assert row["seconds"] == "1.5"
    assert row["tuning_stop_reason"] == "trial limit"
    assert row["error"] == "old pass-1 failure"
    assert row["warm_memory_skipped"] == ""

    backups = list(tmp_path.glob("results_cc18_backup_*.csv"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == original_content


def test_unknown_results_column_is_rejected_without_rewriting(tmp_path: Path):
    csv_path = tmp_path / "results_cc18.csv"
    original_content = (
        ",".join((*run_benchmark_v2.OLD_RESULT_COLUMNS, "unexpected")) + "\n"
        + ",".join(("tiny", "0", "autopilot", "", "", "roc_auc", "", "1", "", "", "", "extra")) + "\n"
    )
    csv_path.write_text(original_content, encoding="utf-8", newline="")

    with pytest.raises(ValueError, match="Unexpected columns"):
        run_benchmark_v2._upgrade_results_header(csv_path)

    assert csv_path.read_text(encoding="utf-8") == original_content
    assert list(tmp_path.glob("results_cc18_backup_*.csv")) == []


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
        meta_features = {
            "dataset_hash": "tiny-hash",
            "features": [1.0] * 8,
            "task_type": "binary",
            "n_classes": 2,
        }
        memory_models = [
            {"model_family": "logistic_regression", "cv_score": 0.82,
             "best_parameters": {"C": 1.0}}
        ]
        warm_start_context = {
            "retrieved_datasets": [],
            "status": "disabled",
        }
        warm_start_suggestions = []
        tuning = []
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


def test_holm_adjusted_anytime_p_values():
    import pandas as pd
    from scripts.analyze_benchmark_v2 import _holm_adjust

    frame = pd.DataFrame({"wilcoxon_p": [0.01, 0.04, 0.20]})
    corrected = _holm_adjust(frame, "wilcoxon_p")

    assert abs(corrected.iloc[0] - 0.03) < 1e-12
    assert abs(corrected.iloc[1] - 0.08) < 1e-12
    assert abs(corrected.iloc[2] - 0.20) < 1e-12


def test_anytime_curves_use_saved_trial_history(tmp_path: Path):
    from scripts.analyze_benchmark_v2 import _paired_anytime

    for method, first_best, second_best in (
        ("autopilot", 0.75, 0.80),
        ("autopilot_warm", 0.78, 0.82),
    ):
        run_file = (
            tmp_path
            / "runs"
            / "credit-g"
            / "0"
            / method
            / "run.json"
        )
        run_file.parent.mkdir(parents=True)
        run_file.write_text(
            json.dumps({
                "dataset": "credit-g",
                "seed": 0,
                "tuning": [
                    {
                        "model": "logistic",
                        "trial_history": [
                            {"trial": 0, "parameters": {}, "cv_score": 0.70},
                            {"trial": 1, "parameters": {"C": 1}, "cv_score": first_best},
                            {"trial": 2, "parameters": {"C": 2}, "cv_score": second_best},
                        ],
                    }
                ],
            }),
            encoding="utf-8",
        )

    comparison, curves = _paired_anytime(
        tmp_path,
        "autopilot_warm",
        "autopilot",
    )

    assert len(curves) == 10
    checkpoint_1 = comparison.loc[comparison["trials"].eq(1)].iloc[0]
    assert checkpoint_1["paired_runs"] == 1
    assert abs(checkpoint_1["mean_difference"] - 0.03) < 1e-12


def test_k_limit_and_shuffle_are_seeded_and_leave_one_out(
    tmp_path: Path,
    monkeypatch,
):
    benchmark_dir = tmp_path / "benchmarks" / "v2"
    benchmark_dir.mkdir(parents=True)
    monkeypatch.setattr(run_benchmark_v2, "OUTPUT_DIR", benchmark_dir)
    monkeypatch.setattr(
        run_benchmark_v2,
        "_load_config",
        lambda: {
            "datasets": [
                "heldout",
                "d1",
                "d2",
                "d3",
                "d4",
            ]
        },
    )

    rerun_rows = [
        {"dataset": dataset, "seed": 0, "method": "autopilot",
         "status": "completed"}
        for dataset in ("d1", "d2", "d3", "d4")
    ]
    pd.DataFrame(rerun_rows).to_csv(
        benchmark_dir / "results_rerun.csv",
        index=False,
    )

    saved: list[dict[str, object]] = []

    def fake_save(metadata, memory_models, db_path=None):
        saved.append({"hash": metadata["dataset_hash"], "db": str(db_path)})
        return len(saved)

    monkeypatch.setattr(
        run_benchmark_v2.autopilot_meta,
        "save_autopilot_run",
        fake_save,
    )

    for dataset in ("d1", "d2", "d3", "d4"):
        run_file = (
            benchmark_dir
            / "runs"
            / dataset
            / "0"
            / "autopilot"
            / "run.json"
        )
        run_file.parent.mkdir(parents=True)
        run_file.write_text(
            json.dumps({
                "meta_features": {
                    "dataset_hash": dataset,
                    "features": [1.0] * 8,
                    "task_type": "binary",
                    "n_classes": 2,
                },
                "memory_models": [{
                    "model_family": "logistic_regression",
                    "cv_score": 0.8,
                    "best_parameters": {"C": 1.0},
                }],
            }),
            encoding="utf-8",
        )

    _, k2_datasets, _, _ = run_benchmark_v2._prepare_leave_one_out_memory(
        "heldout",
        [0],
        "autopilot_warm_k2",
    )
    _, k4_datasets, _, _ = run_benchmark_v2._prepare_leave_one_out_memory(
        "heldout",
        [0],
        "autopilot_warm_k4",
    )

    assert len(k2_datasets) == 2
    assert len(k4_datasets) == 4
    assert "heldout" not in k2_datasets
    assert "heldout" not in k4_datasets

    from src.autopilot import meta

    shuffled_db = tmp_path / "shuffled.db"
    current = {
        "dataset_hash": "heldout",
        "features": [1.0] * 8,
        "task_type": "binary",
        "n_classes": 2,
    }
    for index, dataset in enumerate(("d1", "d2", "d3", "d4"), start=1):
        metadata = dict(current, dataset_hash=dataset)
        metadata["features"] = [float(index)] + [1.0] * 7
        meta.save_autopilot_run(
            metadata,
            [{
                "model_family": "logistic_regression",
                "cv_score": 0.8,
                "best_parameters": {"C": 1.0},
            }],
            shuffled_db,
        )

    first = meta.retrieve_warm_start_context(
        current,
        "binary",
        k=3,
        db_path=shuffled_db,
        neighbor_selection="random",
        neighbor_seed=123,
    )
    second = meta.retrieve_warm_start_context(
        current,
        "binary",
        k=3,
        db_path=shuffled_db,
        neighbor_selection="random",
        neighbor_seed=123,
    )
    assert [
        item["dataset_hash"]
        for item in first["retrieved_datasets"]
    ] == [
        item["dataset_hash"]
        for item in second["retrieved_datasets"]
    ]
    assert "heldout" not in {
        item["dataset_hash"] for item in first["retrieved_datasets"]
    }


def test_leave_one_out_memory_excludes_heldout_and_failed_warm_is_retried(
    tmp_path: Path,
    monkeypatch,
):
    benchmark_dir = tmp_path / "benchmarks" / "v2"
    benchmark_dir.mkdir(parents=True)
    monkeypatch.setattr(run_benchmark_v2, "OUTPUT_DIR", benchmark_dir)
    monkeypatch.setattr(
        run_benchmark_v2,
        "_load_config",
        lambda: {
            "datasets": [
                "credit-g",
                "credit-approval",
                "diabetes",
                "ilpd",
                "wdbc",
                "kc1",
                "phoneme",
                "blood-transfusion-service-center",
            ]
        },
    )

    saved: list[dict[str, object]] = []

    def fake_save(metadata, memory_models, db_path=None):
        saved.append(
            {
                "hash": metadata["dataset_hash"],
                "models": memory_models,
                "db": str(db_path),
            }
        )
        return len(saved)

    monkeypatch.setattr(
        run_benchmark_v2.autopilot_meta,
        "save_autopilot_run",
        fake_save,
    )

    for dataset in (
        "credit-approval",
        "diabetes",
        "ilpd",
    ):
        run_file = benchmark_dir / "runs" / dataset / "0" / "autopilot" / "run.json"
        run_file.parent.mkdir(parents=True)
        run_file.write_text(
            '{"meta_features": {"dataset_hash": "'
            + dataset
            + '-hash", "features": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "task_type": "binary", "n_classes": 2}, '
            '"memory_models": [{"model_family": "logistic_regression", "cv_score": 0.8, "best_parameters": {"C": 1.0}}]}',
            encoding="utf-8",
        )

    rerun_path = benchmark_dir / "results_rerun.csv"
    rerun_rows = [
        {"dataset": dataset, "seed": 0, "method": "autopilot",
         "status": "completed", "test_auc": 0.8, "cv_auc": 0.75,
         "metric": "roc_auc", "selected_model": "logistic",
         "seconds": 1, "planner_duplicate_rate": "",
         "warm_memory_datasets": "", "warm_start_used": "", "error": ""}
        for dataset in ("credit-approval", "diabetes", "ilpd")
    ]
    pd.DataFrame(rerun_rows).to_csv(rerun_path, index=False)

    heldout_file = benchmark_dir / "runs" / "credit-g" / "0" / "autopilot" / "run.json"
    heldout_file.parent.mkdir(parents=True)
    heldout_file.write_text(
        '{"meta_features": {"dataset_hash": "credit-g-hash", "features": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "task_type": "binary", "n_classes": 2}, '
        '"memory_models": [{"model_family": "logistic_regression", "cv_score": 0.9, "best_parameters": {"C": 1.0}}]}',
        encoding="utf-8",
    )

    memory_path, memory_datasets, memory_summary, _ = run_benchmark_v2._prepare_leave_one_out_memory(
        "credit-g",
        [0],
    )
    assert memory_datasets == ["credit-approval", "diabetes", "ilpd"]
    assert memory_summary["tuned_configs"] == 3
    assert all(item["hash"] != "credit-g-hash" for item in saved)

    (benchmark_dir / "runs" / "ilpd" / "0" / "autopilot" / "run.json").unlink()
    (benchmark_dir / "runs" / "credit-g" / "0" / "autopilot" / "run.json").unlink()
    try:
        run_benchmark_v2._prepare_leave_one_out_memory("ilpd", [0])
    except RuntimeError as error:
        assert "Warm-start memory is missing" in str(error)
    else:
        raise AssertionError("Warm memory should refuse a dataset with no entries")

    csv_path = tmp_path / "warm.csv"
    pd.DataFrame(
        [
            {
                "dataset": "credit-g",
                "seed": 0,
                "method": "autopilot_warm",
                "test_auc": "",
                "cv_auc": "",
                "metric": "roc_auc",
                "selected_model": "",
                "seconds": 1,
                "planner_duplicate_rate": "",
                "warm_memory_datasets": "",
                "warm_start_used": "",
                "status": "failed",
                "error": "old failure",
            },
            {
                "dataset": "credit-g",
                "seed": 1,
                "method": "autopilot_warm",
                "test_auc": 0.8,
                "cv_auc": 0.75,
                "metric": "roc_auc",
                "selected_model": "catboost",
                "seconds": 1,
                "planner_duplicate_rate": "",
                "warm_memory_datasets": '["credit-approval"]',
                "warm_start_used": "true",
                "status": "completed",
                "error": "",
            },
        ]
    ).to_csv(csv_path, index=False)
    finished = run_benchmark_v2._read_finished(csv_path)
    assert finished == {("credit-g", 1, "autopilot_warm")}


def test_latest_completed_rows_drive_direct_ablations(
    tmp_path: Path,
    monkeypatch,
):
    results = tmp_path / "results_cc18.csv"
    rows = []
    for seed in (0, 1):
        rows.extend([
            {
                "dataset": "credit-g",
                "seed": seed,
                "method": "autopilot",
                "test_auc": 0.80,
                "cv_auc": 0.75,
                "metric": "roc_auc",
                "selected_model": "plain",
                "seconds": 100,
                "planner_duplicate_rate": "",
                "warm_memory_datasets": "",
                "warm_start_used": "",
                "status": "completed",
                "error": "",
            },
            {
                "dataset": "credit-g",
                "seed": seed,
                "method": "autopilot_warm",
                "test_auc": 0.70,
                "cv_auc": 0.70,
                "metric": "roc_auc",
                "selected_model": "warm-old",
                "seconds": 200,
                "planner_duplicate_rate": "",
                "warm_memory_datasets": "",
                "warm_start_used": "true",
                "status": "completed",
                "error": "",
            },
        ])
    rows.extend([
        {
            "dataset": "credit-g",
            "seed": 0,
            "method": "autopilot_warm",
            "test_auc": 0.85,
            "cv_auc": 0.82,
            "metric": "roc_auc",
            "selected_model": "warm-latest",
            "seconds": 80,
            "planner_duplicate_rate": "",
            "warm_memory_datasets": '["credit-approval"]',
            "warm_start_used": "true",
            "status": "completed",
            "error": "",
        },
        {
            "dataset": "credit-g",
            "seed": 0,
            "method": "autopilot_warm",
            "test_auc": "",
            "cv_auc": "",
            "metric": "roc_auc",
            "selected_model": "",
            "seconds": 999,
            "planner_duplicate_rate": "",
            "warm_memory_datasets": "",
            "warm_start_used": "",
            "status": "failed",
            "error": "failed retry",
        },
    ])
    pd.DataFrame(rows).to_csv(results, index=False)

    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    for name in ("agent_results.csv", "zoo_results.csv", "baselines.csv"):
        pd.DataFrame(
            columns=["dataset", "seed", "method", "test_auc"]
        ).to_csv(stage_dir / name, index=False)
    monkeypatch.setattr(
        "scripts.analyze_benchmark_v2.FROZEN_DIR",
        stage_dir,
    )

    output = tmp_path / "analysis"
    output.mkdir()
    ablation_row = dict(rows[-2])
    ablation_row.update({
        "test_auc": 0.90,
        "seconds": 70,
        "selected_model": "warm-ablation-latest",
    })
    ablation_file = output / "results_ablation.csv"
    pd.DataFrame([ablation_row]).to_csv(ablation_file, index=False)
    analyze([results, ablation_file], output)

    auc = pd.read_csv(output / "direct_auc_ablations.csv")
    warm_auc = auc.loc[auc["variant"].eq("warm_mem26")].iloc[0]
    assert warm_auc["paired_runs"] == 2
    assert warm_auc["auc_wins"] == 1
    assert warm_auc["auc_losses"] == 1
    assert abs(warm_auc["mean_auc_difference"] + 0.025) < 1e-12

    timing = pd.read_csv(output / "direct_time_ablations.csv")
    warm_time = timing.loc[timing["variant"].eq("warm_mem26")].iloc[0]
    assert warm_time["paired_runs"] == 2
    assert warm_time["variant_median_seconds"] == 140.0
    assert warm_time["baseline_median_seconds"] == 100.0
    assert warm_time["faster_count"] == 1
    assert warm_time["slower_count"] == 1

    joined = pd.read_csv(output / "joined_results.csv")
    warm_rows = joined.loc[
        joined["method"].eq("warm_mem26"),
        ["dataset", "seed", "test_auc"],
    ]
    assert len(warm_rows) == 2
    latest = warm_rows.loc[
        warm_rows["seed"].eq(0),
        "test_auc",
    ].iloc[0]
    assert latest == 0.85
    assert len(joined.loc[joined["method"].eq("warm_mem7")]) == 1


def test_multi_file_analysis_keeps_memory_conditions_and_passes_separate(
    tmp_path: Path,
    monkeypatch,
):
    original = [
        "credit-g",
        "credit-approval",
        "diabetes",
        "blood-transfusion-service-center",
        "ilpd",
        "wdbc",
        "kc1",
        "phoneme",
    ]
    expanded = [f"new-{index}" for index in range(19)]
    ablation_rows = []
    for dataset in original:
        for seed in range(3):
            common = {
                "dataset": dataset,
                "seed": seed,
                "test_auc": 0.80,
                "seconds": 100 + seed,
                "status": "completed",
                "warm_start_used": "",
            }
            ablation_rows.append({**common, "method": "autopilot"})
            ablation_rows.append({
                **common,
                "method": "autopilot_warm",
                "test_auc": 0.81,
                "seconds": 120 + seed,
                "warm_start_used": "true",
            })

    cc18_rows = []
    for dataset in expanded:
        for seed in range(3):
            cc18_rows.append({
                "dataset": dataset,
                "seed": seed,
                "method": "autopilot",
                "test_auc": 0.82,
                "seconds": 130 + seed,
                "status": "completed",
                "warm_start_used": "",
            })
    for dataset in original + expanded:
        for seed in range(3):
            cc18_rows.append({
                "dataset": dataset,
                "seed": seed,
                "method": "autopilot_warm",
                "test_auc": 0.83,
                "seconds": 150 + seed,
                "status": "completed",
                "warm_start_used": "true",
            })

    ablation_file = tmp_path / "results_ablation.csv"
    cc18_file = tmp_path / "results_cc18.csv"
    pd.DataFrame(ablation_rows).to_csv(ablation_file, index=False)
    pd.DataFrame(cc18_rows).to_csv(cc18_file, index=False)
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    for name in ("agent_results.csv", "zoo_results.csv", "baselines.csv"):
        pd.DataFrame(
            columns=["dataset", "seed", "method", "test_auc"]
        ).to_csv(stage_dir / name, index=False)
    monkeypatch.setattr(
        "scripts.analyze_benchmark_v2.FROZEN_DIR",
        stage_dir,
    )

    output = tmp_path / "analysis"
    from scripts.analyze_benchmark_v2 import main

    main([
        "--results-file",
        str(cc18_file),
        str(ablation_file),
        "--output-dir",
        str(output),
    ])

    joined = pd.read_csv(output / "joined_results.csv")
    assert len(joined.loc[joined["method"].eq("autopilot")]) == 81
    assert len(joined.loc[joined["method"].eq("warm_mem7")]) == 24
    assert len(joined.loc[joined["method"].eq("warm_mem26")]) == 81
    assert joined["source_file"].str.contains("results_ablation.csv").any()
    assert joined["source_file"].str.contains("results_cc18.csv").any()
    auc = pd.read_csv(output / "direct_auc_ablations.csv")
    warm26_auc = auc.loc[
        auc["variant"].eq("warm_mem26")
        & auc["baseline"].eq("autopilot")
    ].iloc[0]
    assert warm26_auc["paired_runs"] == 81
    assert pd.read_csv(output / "memory_size_auc.csv").iloc[0][
        "paired_runs"
    ] == 24

    timing = pd.read_csv(output / "direct_time_ablations.csv")
    warm7_time = timing.loc[
        timing["variant"].eq("warm_mem7")
        & timing["baseline"].eq("autopilot")
    ].iloc[0]
    warm26_time = timing.loc[
        timing["variant"].eq("warm_mem26")
        & timing["baseline"].eq("autopilot")
    ].iloc[0]
    assert warm7_time["timing_pass"] == "same pass"
    assert warm7_time["same_pass_pairs"] == 24
    assert warm26_time["timing_pass"] == "different passes"
    assert warm26_time["different_pass_pairs"] == 81

    usage = pd.read_csv(output / "memory_size_warm_start_usage.csv")
    assert set(usage["condition"]) == {"warm_mem7", "warm_mem26"}
    assert set(usage["paired_runs"]) == {24}

    available = pd.read_csv(output / "all_available_mean_auc.csv")
    autopilot_coverage = available.loc[
        available["method"].eq("autopilot"), "datasets"
    ].iloc[0]
    assert autopilot_coverage == 27
    summary_text = (output / "summary.md").read_text(encoding="utf-8")
    assert "methods can cover different dataset sets" in summary_text
    assert "7-dataset per-run history was overwritten" in summary_text
    assert len(pd.read_csv(output / "memory_size_anytime_comparisons.csv")) == 0


def test_result_loader_keeps_latest_completed_per_file_and_source(
    tmp_path: Path,
):
    from scripts.analyze_benchmark_v2 import _benchmark_results

    result_file = tmp_path / "results.csv"
    rows = [
        {"dataset": "tiny", "seed": 0, "method": "autopilot",
         "test_auc": 0.7, "status": "completed"},
        {"dataset": "tiny", "seed": 0, "method": "autopilot",
         "test_auc": 0.9, "status": "completed"},
        {"dataset": "tiny", "seed": 0, "method": "autopilot",
         "test_auc": "", "status": "failed"},
    ]
    pd.DataFrame(rows).to_csv(result_file, index=False)

    loaded = _benchmark_results([result_file])

    assert len(loaded) == 1
    assert loaded.iloc[0]["test_auc"] == 0.9
    assert loaded.iloc[0]["source_file"] == str(result_file.resolve())


def test_time_is_not_same_pass_when_command_ids_differ():
    from scripts.analyze_benchmark_v2 import _paired_ablation

    frame = pd.DataFrame([
        {
            "dataset": "tiny",
            "seed": 0,
            "method": "warm_mem26",
            "test_auc": 0.82,
            "seconds": 2,
            "source_file": "results.csv",
            "_pass_group": 0,
            "benchmark_pass_id": "command-a",
        },
        {
            "dataset": "tiny",
            "seed": 0,
            "method": "autopilot",
            "test_auc": 0.80,
            "seconds": 1,
            "source_file": "results.csv",
            "_pass_group": 0,
            "benchmark_pass_id": "command-b",
        },
    ])

    _, timing, _ = _paired_ablation(
        frame,
        "warm_mem26",
        "autopilot",
    )

    assert timing.iloc[0]["timing_pass"] == "different passes"
    assert timing.iloc[0]["different_pass_pairs"] == 1
