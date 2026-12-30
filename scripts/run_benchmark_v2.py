"""Resumable Phase 7 benchmark runner for AutoPilot on Stage I splits."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
import random
import subprocess
import sys
import time
import traceback
import uuid
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.autopilot.automl import (  # noqa: E402
    final_pipeline,
    search_models,
    score_on_test,
)
from src.autopilot import meta as autopilot_meta  # noqa: E402
from src.data import get_cv_splits, load_dataset  # noqa: E402

METHODS = (
    "autopilot",
    "autopilot_warm",
    "autopilot_warm_shuffled",
    "autopilot_warm_k2",
    "autopilot_warm_k4",
    "autopilot_planner",
)
DEFAULT_PLANNER_MODEL = "qwen2.5-coder:7b"
RESULT_COLUMNS = (
    "dataset",
    "seed",
    "method",
    "test_auc",
    "cv_auc",
    "metric",
    "selected_model",
    "seconds",
    "planner_duplicate_rate",
    "planner_model",
    "planner_llm_seconds",
    "planner_time_budget_seconds",
    "planner_stop_reason",
    "warm_memory_datasets",
    "warm_start_used",
    "warm_memory_skipped",
    "tuning_stop_reason",
    "benchmark_pass_id",
    "status",
    "error",
)
OLD_RESULT_COLUMNS = (
    "dataset",
    "seed",
    "method",
    "test_auc",
    "cv_auc",
    "metric",
    "selected_model",
    "seconds",
    "planner_duplicate_rate",
    "status",
    "error",
)
PHASE7_UPGRADED_RESULT_COLUMNS = (
    "dataset",
    "seed",
    "method",
    "test_auc",
    "cv_auc",
    "metric",
    "selected_model",
    "seconds",
    "planner_duplicate_rate",
    "warm_memory_datasets",
    "warm_start_used",
    "status",
    "error",
)
OUTPUT_DIR = PROJECT_ROOT / "benchmarks" / "v2"
RESULTS_FILE = OUTPUT_DIR / "results.csv"


def _resolve_project_path(path: str | Path) -> Path:
    selected = Path(path)
    return selected if selected.is_absolute() else PROJECT_ROOT / selected


def _run_details_directory(results_path: str | Path) -> Path:
    csv_path = _resolve_project_path(results_path)
    smoke_dir = (OUTPUT_DIR / "smoke").resolve()
    if csv_path.resolve().is_relative_to(smoke_dir):
        return csv_path.parent / "runs" / csv_path.stem
    if csv_path.parent.resolve() == OUTPUT_DIR.resolve():
        return OUTPUT_DIR / "runs" / csv_path.stem
    return csv_path.parent / "runs" / csv_path.stem


def _effective_planner_time_budget(
    time_budget: float | None,
    planner_time_budget: float | None,
) -> float | None:
    if planner_time_budget is None:
        return time_budget
    return None if planner_time_budget == 0 else planner_time_budget


def _legacy_run_details_directory(results_path: str | Path) -> Path:
    csv_path = _resolve_project_path(results_path)
    if csv_path.parent.resolve() == OUTPUT_DIR.resolve():
        return OUTPUT_DIR / "runs"
    return csv_path.parent / "runs"


def _upgrade_results_header(csv_path: Path) -> bool:
    """Upgrade any known older results schema without discarding its rows."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return False
    with csv_path.open("r", newline="", encoding="utf-8") as result_file:
        reader = csv.DictReader(result_file)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise ValueError(f"Missing header in {csv_path}")
        unknown_columns = set(fieldnames) - set(RESULT_COLUMNS)
        if unknown_columns or len(fieldnames) != len(set(fieldnames)):
            raise ValueError(
                f"Unexpected columns in {csv_path}: {fieldnames!r}"
            )
        if fieldnames == list(RESULT_COLUMNS):
            return False
        rows = list(reader)

    backup_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = csv_path.with_name(
        f"{csv_path.stem}_backup_{backup_stamp}{csv_path.suffix}"
    )
    import shutil

    shutil.copy2(csv_path, backup_path)

    with csv_path.open("w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in RESULT_COLUMNS})
    return True


def _load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    selected = (
        Path(config_path)
        if config_path is not None
        else PROJECT_ROOT / "configs" / "config.yaml"
    )
    if not selected.is_absolute():
        selected = PROJECT_ROOT / selected
    with selected.open(
        encoding="utf-8"
    ) as config_file:
        selected_config = yaml.safe_load(config_file)

    if "llm" not in selected_config:
        with (PROJECT_ROOT / "configs" / "config.yaml").open(
            encoding="utf-8"
        ) as base_file:
            base_config = yaml.safe_load(base_file)
        selected_config = {
            **base_config,
            **selected_config,
        }
    if "datasets" not in selected_config:
        raise ValueError(
            f"Config {selected} must contain a 'datasets' list"
        )
    if "seeds" not in selected_config:
        selected_config["seeds"] = [0, 1, 2]
    if "test_size" not in selected_config:
        selected_config["test_size"] = 0.2
    if "cv_folds" not in selected_config:
        selected_config["cv_folds"] = 5
    if isinstance(selected_config["datasets"], list) and selected_config["datasets"]:
        first = selected_config["datasets"][0]
        if isinstance(first, dict):
            expanded_names = [
                str(item["name"]) for item in selected_config["datasets"]
            ]
            existing_names = [
                str(item)
                for item in selected_config.get("existing_datasets", [])
            ]
            selected_config["datasets"] = existing_names + expanded_names
    return selected_config


def _read_finished(csv_path: Path) -> set[tuple[str, int, str]]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    _upgrade_results_header(csv_path)
    with csv_path.open("r", newline="", encoding="utf-8") as result_file:
        reader = csv.DictReader(result_file)
        if reader.fieldnames != list(RESULT_COLUMNS):
            raise ValueError(
                f"Unexpected columns in {csv_path}: {reader.fieldnames!r}"
            )
        return {
            (row["dataset"], int(row["seed"]), row["method"])
            for row in reader
            if row.get("status") == "completed"
        }


def _append_result(csv_path: Path, result: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    _upgrade_results_header(csv_path)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=RESULT_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(result)


def _package_versions() -> dict[str, str]:
    names = (
        "numpy",
        "pandas",
        "scikit-learn",
        "optuna",
        "openml",
        "pyyaml",
        "scipy",
    )
    packages: dict[str, str] = {}
    for name in names:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not-installed"
    return packages


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _write_manifest(
    config: dict[str, Any],
    datasets: list[str],
    seeds: list[int],
    methods: list[str],
    max_trials: int,
    time_budget: float | None,
    planner_time_budget: float | None,
    per_run_timeout: float,
) -> None:
    llm = config["llm"]
    manifest = {
        "git_commit": _git_commit(),
        "package_versions": _package_versions(),
        "config": {
            "datasets": datasets,
            "seeds": seeds,
            "methods": methods,
            "test_size": config["test_size"],
            "cv_folds": config["cv_folds"],
            "max_trials": max_trials,
            "time_budget": time_budget,
            "planner_time_budget": planner_time_budget,
            "per_run_timeout": per_run_timeout,
            "llm_model": llm["model"],
        },
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def _prepare_leave_one_out_memory(
    dataset: str,
    seeds: list[int],
    method: str = "autopilot_warm",
    config_path: str | Path | None = None,
    memory_results_files: Sequence[str | Path] | None = None,
) -> tuple[Path, list[str], dict[str, int], list[str]]:
    details_scope = (
        Path(memory_results_files[0]).stem
        if memory_results_files
        else "legacy"
    )
    memory_dir = (
        OUTPUT_DIR
        / "memory"
        / details_scope
        / dataset
        / method
        / f"seeds-{'-'.join(str(seed) for seed in seeds)}"
        / uuid.uuid4().hex
    )
    memory_dir.mkdir(parents=True, exist_ok=True)
    memory_path = memory_dir / "memory.db"

    config = _load_config(config_path) if config_path is not None else _load_config()
    expanded_config = bool(
        config_path is not None
        and str(config_path).endswith("benchmark_cc18.yaml")
    )
    missing_run_details: list[str] = []
    runs_by_pair: dict[
        tuple[str, int],
        tuple[dict[str, Any], Path],
    ] = {}

    if memory_results_files:
        ordered_sources: list[tuple[int, int, Path, dict[tuple[str, int], dict[str, str]]]] = []
        for source_index, source in enumerate(memory_results_files):
            source_path = _resolve_project_path(source)
            if not source_path.is_file():
                continue
            latest_rows: dict[tuple[str, int], dict[str, str]] = {}
            with source_path.open(
                "r",
                newline="",
                encoding="utf-8",
            ) as source_file:
                for row in csv.DictReader(source_file):
                    if row.get("status") != "completed" or row.get("method") != "autopilot":
                        continue
                    try:
                        key = (row["dataset"], int(row["seed"]))
                    except (KeyError, TypeError, ValueError):
                        continue
                    latest_rows[key] = row
            ordered_sources.append((
                source_path.stat().st_mtime_ns,
                source_index,
                source_path,
                latest_rows,
            ))

        for _, _, source_path, latest_rows in sorted(ordered_sources):
            namespaced_root = _run_details_directory(source_path)
            legacy_root = _legacy_run_details_directory(source_path)
            for key, row in latest_rows.items():
                if key[1] not in seeds:
                    continue
                details_path = (
                    namespaced_root
                    / key[0]
                    / str(key[1])
                    / "autopilot"
                    / "run.json"
                )
                if not details_path.is_file():
                    details_path = (
                        legacy_root
                        / key[0]
                        / str(key[1])
                        / "autopilot"
                        / "run.json"
                    )
                if not details_path.is_file():
                    continue
                try:
                    details = json.loads(details_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if (
                    details.get("dataset", key[0]) != key[0]
                    or details.get("method", "autopilot") != "autopilot"
                ):
                    continue
                try:
                    if int(details.get("seed", key[1])) != key[1]:
                        continue
                except (TypeError, ValueError):
                    continue
                source_stem = details.get("results_file_stem")
                if source_stem and source_stem != source_path.stem:
                    continue
                try:
                    expected_auc = float(row["test_auc"])
                    saved_auc = float(details["test_auc"])
                except (KeyError, TypeError, ValueError):
                    continue
                if abs(expected_auc - saved_auc) > 1e-12:
                    continue
                runs_by_pair[key] = (details, details_path)

        eligible_datasets = [
            other_dataset
            for other_dataset in config["datasets"]
            if other_dataset != dataset
            and any(
                (other_dataset, seed) in runs_by_pair
                for seed in seeds
            )
        ]
        if expanded_config:
            for other_dataset in config["datasets"]:
                if other_dataset == dataset:
                    continue
                for seed in seeds:
                    if (other_dataset, seed) not in runs_by_pair:
                        missing_run_details.append(
                            f"{other_dataset}/seed={seed}"
                        )
    else:
        rerun_path = OUTPUT_DIR / "results_rerun.csv"
        rerun_pairs: set[tuple[str, int]] = set()
        if rerun_path.is_file():
            with rerun_path.open("r", newline="", encoding="utf-8") as rerun_file:
                for row in csv.DictReader(rerun_file):
                    if row.get("status") == "completed" and row.get("method") == "autopilot":
                        try:
                            rerun_pairs.add((row["dataset"], int(row["seed"])))
                        except (KeyError, TypeError, ValueError):
                            continue

        eligible_datasets = []
        for other_dataset in config["datasets"]:
            if other_dataset == dataset:
                continue
            run_dir = OUTPUT_DIR / "runs" / other_dataset
            if expanded_config:
                complete = True
                for seed in seeds:
                    run_file = run_dir / str(seed) / "autopilot" / "run.json"
                    if not run_file.is_file():
                        complete = False
                        missing_run_details.append(
                            f"{other_dataset}/seed={seed}"
                        )
                if complete:
                    eligible_datasets.append(other_dataset)
            else:
                if any(
                    (other_dataset, int(run_file.parent.parent.name)) in rerun_pairs
                    for run_file in run_dir.glob("*/autopilot/run.json")
                    if run_file.parent.parent.name.isdigit()
                ):
                    eligible_datasets.append(other_dataset)
        for other_dataset in eligible_datasets:
            run_dir = OUTPUT_DIR / "runs" / other_dataset
            for run_file in sorted(run_dir.glob("*/autopilot/run.json")):
                try:
                    seed = int(run_file.parent.parent.name)
                except (TypeError, ValueError):
                    continue
                if not expanded_config and (other_dataset, seed) not in rerun_pairs:
                    continue
                try:
                    details = json.loads(run_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                runs_by_pair[(other_dataset, seed)] = (details, run_file)

    if expanded_config and missing_run_details:
        raise RuntimeError(
            "Pass 2 refuses to start: missing saved autopilot run details for "
            + ", ".join(missing_run_details)
        )

    k_limit = 2 if method == "autopilot_warm_k2" else (
        4 if method == "autopilot_warm_k4" else None
    )
    if k_limit is not None:
        selection_seed = sum(
            seeds
        ) + sum(ord(character) for character in dataset)
        selected = sorted(eligible_datasets)
        random.Random(selection_seed).shuffle(selected)
        eligible_datasets = selected[:k_limit]

    memory_datasets: list[str] = []
    entry_count = 0
    tuned_config_count = 0
    skipped_entries: list[str] = []
    for other_dataset in eligible_datasets:
        for seed in seeds:
            selected_run = runs_by_pair.get((other_dataset, seed))
            if selected_run is None:
                continue
            details, _ = selected_run
            metadata = details.get("meta_features")
            memory_models = details.get("memory_models")
            if not isinstance(metadata, dict) or not isinstance(memory_models, list):
                continue
            tuned_models = [
                model
                for model in memory_models
                if isinstance(model, dict)
                and isinstance(model.get("best_parameters"), dict)
                and bool(model["best_parameters"])
            ]
            if not tuned_models:
                tuning = details.get("tuning")
                tuning = tuning if isinstance(tuning, list) else []
                reasons: list[str] = []
                if not tuning:
                    reasons.append("tuning list empty")
                else:
                    stops = {
                        str(item.get("stopped_by"))
                        for item in tuning
                        if isinstance(item, dict)
                    }
                    improved = [
                        bool(item.get("improved"))
                        for item in tuning
                        if isinstance(item, dict)
                    ]
                    if "trial limit" in stops:
                        reasons.append("trial limit")
                    if "time budget" in stops:
                        reasons.append("time budget")
                    if improved and not any(improved):
                        reasons.append("no tuning improved")
                if not reasons:
                    reasons.append("no tuned non-empty configs")
                skipped_entries.append(
                    f"skipped: {other_dataset} seed {seed} "
                    f"(no tuned configs: {'; '.join(reasons)})"
                )
                continue
            autopilot_meta.save_autopilot_run(
                metadata,
                tuned_models,
                db_path=memory_path,
            )
            entry_count += len(tuned_models)
            tuned_config_count += len(tuned_models)
            if other_dataset not in memory_datasets:
                memory_datasets.append(other_dataset)

    summary = {
        "entries": entry_count,
        "tuned_configs": tuned_config_count,
    }
    print(
        f"[memory] held_out={dataset} datasets={memory_datasets} "
        f"entries={entry_count} tuned configs={tuned_config_count}",
        flush=True,
    )
    for skipped in skipped_entries:
        print(f"[memory] {skipped}", flush=True)
    required_datasets = (
        1
        if expanded_config
        else (k_limit if k_limit is not None else 3)
    )
    if len(memory_datasets) < required_datasets:
        raise RuntimeError(
            f"Warm-start memory is missing for fewer than {required_datasets} other datasets "
            f"(held out {dataset!r}; found {memory_datasets}). "
            "Check the selected autopilot results files and their per-file "
            "run-details directories."
        )
    if dataset in memory_datasets:
        raise RuntimeError(
            f"Warm-start memory leaked held-out dataset {dataset!r}"
        )
    if tuned_config_count == 0:
        raise RuntimeError(
            "Warm-start memory has no tuned non-empty configs; "
            "marking this row error instead of running."
        )
    return memory_path, memory_datasets, summary, skipped_entries


def _check_ollama(config: dict[str, Any]) -> None:
    base_url = str(config["llm"].get("base_url", "http://localhost:11434")).rstrip("/")
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            f"Ollama is not reachable at {base_url}: {type(error).__name__}: {error}"
        ) from error


def _run_worker(
    dataset: str,
    seed: int,
    method: str,
    max_trials: int,
    time_budget: float | None,
    seeds: list[int],
    config_path: str | Path | None = None,
    run_details_dir: str | Path | None = None,
    memory_results_files: Sequence[str | Path] | None = None,
    benchmark_pass_id: str = "",
    planner_model: str = DEFAULT_PLANNER_MODEL,
    llm_timeout: float | None = None,
    planner_time_budget: float | None = None,
) -> dict[str, Any]:
    config = _load_config(config_path) if config_path is not None else _load_config()
    effective_planner_time_budget = _effective_planner_time_budget(
        time_budget,
        planner_time_budget,
    )
    result: dict[str, Any] = {
        "dataset": dataset,
        "seed": seed,
        "method": method,
        "test_auc": "",
        "cv_auc": "",
        "metric": "roc_auc",
        "selected_model": "",
        "seconds": "",
        "planner_duplicate_rate": "",
        "planner_model": planner_model if method == "autopilot_planner" else "",
        "planner_llm_seconds": "",
        "planner_time_budget_seconds": (
            effective_planner_time_budget
            if method == "autopilot_planner"
            else ""
        ),
        "planner_stop_reason": "",
        "warm_memory_datasets": "",
        "warm_start_used": "",
        "warm_memory_skipped": "",
        "benchmark_pass_id": benchmark_pass_id,
        "status": "failed",
        "error": "",
    }
    started = time.perf_counter()
    try:
        if method == "autopilot_planner":
            _check_ollama(config)

        X_train, X_test, y_train, y_test = load_dataset(dataset, seed)
        get_cv_splits(X_train, y_train, seed)

        train_ids = set(X_train.index)
        test_ids = set(X_test.index)
        overlap = train_ids & test_ids
        if overlap:
            raise RuntimeError(
                f"Stage I train/test leakage: {len(overlap)} row ids overlap"
            )

        target = "__phase7_target__"
        train = X_train.copy()
        train[target] = y_train.to_numpy()
        test = X_test.copy()
        test[target] = y_test.to_numpy()

        warm_db: Path | None = None
        warm_start = method in {
            "autopilot_warm",
            "autopilot_warm_shuffled",
            "autopilot_warm_k2",
            "autopilot_warm_k4",
        }
        warm_memory_datasets: list[str] = []
        warm_memory_skipped: list[str] = []
        if warm_start:
            warm_db, warm_memory_datasets, _, warm_memory_skipped = _prepare_leave_one_out_memory(
                dataset,
                seeds,
                method,
                config_path,
                memory_results_files,
            )

        if method == "autopilot_warm_k2":
            warm_neighbor_k = 2
        elif method == "autopilot_warm_k4":
            warm_neighbor_k = 4
        else:
            warm_neighbor_k = 3
        warm_neighbor_selection = (
            "random" if method == "autopilot_warm_shuffled" else "similarity"
        )
        warm_neighbor_seed = (
            sum(seeds) + sum(ord(character) for character in dataset)
        )

        search = search_models(
            train,
            target,
            "binary",
            seed=seed,
            folds=int(config["cv_folds"]),
            max_trials=max_trials,
            time_budget=time_budget,
            ensemble=True,
            warm_start=warm_start,
            warm_start_db_path=warm_db,
            warm_start_neighbor_k=warm_neighbor_k,
            warm_start_neighbor_selection=warm_neighbor_selection,
            warm_start_neighbor_seed=warm_neighbor_seed,
            planner=method == "autopilot_planner",
            planner_iterations=6,
            planner_time_budget=effective_planner_time_budget,
            planner_model=planner_model,
            planner_llm_timeout=llm_timeout,
        )
        pipeline = final_pipeline(search.report, search.chosen).fit(
            search.X, search.y
        )
        test_auc, _ = score_on_test(pipeline, test, search)

        cv_auc = float(search.chosen_cv.mean)
        tuning_stop_reasons = sorted({
            str(tuning.stopped_by)
            for tuning in getattr(search, "tuning", [])
        })
        tuning_stop_reason = (
            "+".join(tuning_stop_reasons)
            if tuning_stop_reasons
            else "no_tuning"
        )
        if len(search.chosen) == 1:
            selected_model = search.chosen[0].name
        else:
            selected_model = "ensemble(" + " + ".join(
                model.name for model in search.chosen
            ) + ")"

        planner_duplicate_rate = ""
        if method == "autopilot_planner":
            reliability = search.planner_details.get("reliability", {})
            planner_duplicate_rate = reliability.get("duplicate_rate", "")
            planner_stop_reason = search.planner_details.get(
                "stop_reason_code", ""
            )
            planner_model = (
                search.planner_details.get("llm_model") or planner_model
            )
            planner_llm_seconds = round(
                sum(
                    float(attempt.get("llm_seconds", 0) or 0)
                    for attempt in search.planner_details.get("attempts", [])
                    if isinstance(attempt, dict)
                ),
                3,
            )
            effective_llm_timeout = float(
                llm_timeout
                if llm_timeout is not None
                else config["llm"].get("timeout", 600)
            )
        else:
            planner_llm_seconds = ""
            effective_llm_timeout = ""
            planner_stop_reason = ""

        warm_start_used = ""
        if warm_start:
            warm_start_used = str(
                bool(
                    search.warm_start_context.get("retrieved_datasets")
                    or search.warm_start_suggestions
                )
            ).lower()

        details_root = (
            Path(run_details_dir)
            if run_details_dir is not None
            else OUTPUT_DIR / "runs"
        )
        if not details_root.is_absolute():
            details_root = PROJECT_ROOT / details_root
        run_dir = details_root / dataset / str(seed) / method
        run_dir.mkdir(parents=True, exist_ok=True)
        run_details = {
            "dataset": dataset,
            "seed": seed,
            "method": method,
            "results_file_stem": details_root.name,
            "benchmark_pass_id": benchmark_pass_id,
            "metric": "roc_auc",
            "cv_auc": cv_auc,
            "test_auc": float(test_auc),
            "selected_model": selected_model,
            "seconds": time.perf_counter() - started,
            "planner_model": planner_model if method == "autopilot_planner" else "",
            "planner_llm_seconds": planner_llm_seconds,
            "llm_timeout_seconds": effective_llm_timeout,
            "planner_time_budget_seconds": effective_planner_time_budget,
            "planner_stop_reason": planner_stop_reason,
            "tuning_stop_reason": tuning_stop_reason,
            "meta_features": search.meta_features,
            "memory_models": search.memory_models,
            "tuning": [
                {
                    "model": tuning.model,
                    "trials": tuning.trials,
                    "improved": tuning.improved,
                    "best_parameters": tuning.best_parameters,
                    "trial_history": tuning.trial_history,
                }
                for tuning in getattr(search, "tuning", [])
            ],
            "warm_start": {
                "memory_datasets": warm_memory_datasets,
                "memory_skipped": warm_memory_skipped,
                "used": warm_start_used,
                "context": search.warm_start_context,
                "suggestions": search.warm_start_suggestions,
            },
            "planner": (
                search.planner_details
                if method == "autopilot_planner"
                else None
            ),
        }
        (run_dir / "run.json").write_text(
            json.dumps(run_details, indent=2),
            encoding="utf-8",
        )

        result.update(
            test_auc=float(test_auc),
            cv_auc=cv_auc,
            selected_model=selected_model,
            seconds=run_details["seconds"],
            planner_duplicate_rate=planner_duplicate_rate,
            planner_model=(
                planner_model if method == "autopilot_planner" else ""
            ),
            planner_llm_seconds=planner_llm_seconds,
            planner_time_budget_seconds=(
                effective_planner_time_budget
                if method == "autopilot_planner"
                else ""
            ),
            planner_stop_reason=planner_stop_reason,
            warm_memory_datasets=json.dumps(warm_memory_datasets),
            warm_start_used=warm_start_used,
            warm_memory_skipped=json.dumps(warm_memory_skipped),
            benchmark_pass_id=benchmark_pass_id,
            tuning_stop_reason=tuning_stop_reason,
            status="completed",
        )
    except Exception as error:
        result["seconds"] = time.perf_counter() - started
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def _run_subprocess(
    dataset: str,
    seed: int,
    method: str,
    max_trials: int,
    time_budget: float | None,
    seeds: list[int],
    per_run_timeout: float,
    config_path: str | Path | None = None,
    run_details_dir: str | Path | None = None,
    memory_results_files: Sequence[str | Path] | None = None,
    benchmark_pass_id: str = "",
    planner_model: str = DEFAULT_PLANNER_MODEL,
    llm_timeout: float | None = None,
    planner_time_budget: float | None = None,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_benchmark_v2.py"),
        "--worker",
        "--worker-dataset",
        dataset,
        "--worker-seed",
        str(seed),
        "--worker-method",
        method,
        "--max-trials",
        str(max_trials),
        "--planner-model",
        planner_model,
    ]
    if time_budget is not None:
        command.extend(["--time-budget", str(time_budget)])
    if config_path is not None:
        command.extend(["--config", str(config_path)])
    if llm_timeout is not None:
        command.extend(["--llm-timeout", str(llm_timeout)])
    if planner_time_budget is not None:
        command.extend(["--planner-time-budget", str(planner_time_budget)])
    if run_details_dir is not None:
        command.extend(["--run-details-dir", str(run_details_dir)])
    if memory_results_files:
        command.extend([
            "--memory-results-file",
            *(str(path) for path in memory_results_files),
        ])
    if benchmark_pass_id:
        command.extend(["--benchmark-pass-id", benchmark_pass_id])
    command.extend(["--worker-seeds", *(str(value) for value in seeds)])
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=per_run_timeout,
            check=False,
        )
        if completed.stdout:
            return json.loads(completed.stdout.strip().splitlines()[-1])
        error = completed.stderr.strip() or (
            f"Worker exited with status {completed.returncode}"
        )
    except subprocess.TimeoutExpired:
        error = f"TimeoutExpired: run exceeded {per_run_timeout:.1f} seconds"
    except (json.JSONDecodeError, OSError) as error:
        error = f"{type(error).__name__}: {error}"
    return {
        "dataset": dataset,
        "seed": seed,
        "method": method,
        "test_auc": "",
        "cv_auc": "",
        "metric": "roc_auc",
        "selected_model": "",
        "seconds": per_run_timeout,
        "planner_duplicate_rate": "",
        "planner_model": planner_model if method == "autopilot_planner" else "",
        "planner_llm_seconds": "",
        "planner_time_budget_seconds": (
            _effective_planner_time_budget(time_budget, planner_time_budget)
        ) if method == "autopilot_planner" else "",
        "planner_stop_reason": "",
        "warm_memory_datasets": "",
        "warm_start_used": "",
        "warm_memory_skipped": "",
        "benchmark_pass_id": benchmark_pass_id,
        "tuning_stop_reason": "",
        "status": "error",
        "error": str(error),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Benchmark config YAML (default configs/config.yaml)",
    )
    parser.add_argument(
        "--run-details-dir",
        help="Override run.json output directory",
    )
    parser.add_argument(
        "--memory-results-file",
        nargs="+",
        type=Path,
        help=(
            "Autopilot result files whose per-file run details seed warm memory; "
            "defaults to the current results file"
        ),
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-dataset")
    parser.add_argument("--worker-seed", type=int)
    parser.add_argument("--worker-method")
    parser.add_argument("--worker-seeds", nargs="*", type=int)
    parser.add_argument("--benchmark-pass-id", default="")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--max-trials", type=int, default=30)
    parser.add_argument("--time-budget", type=float, default=300.0)
    parser.add_argument("--per-run-timeout", type=float, default=900.0)
    parser.add_argument(
        "--planner-model",
        default=DEFAULT_PLANNER_MODEL,
        help=f"LLM model for autopilot_planner (default {DEFAULT_PLANNER_MODEL})",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        help="LLM request timeout in seconds (default: configured LLM timeout)",
    )
    parser.add_argument(
        "--planner-time-budget",
        type=float,
        help=(
            "Planner-only time budget in seconds (default: inherit --time-budget; "
            "0 means no limit)"
        ),
    )
    parser.add_argument(
        "--rerun-completed",
        action="store_true",
        help="ignore existing completed rows and write to a separate results file",
    )
    parser.add_argument(
        "--results-file",
        help="CSV output path (default benchmarks/v2/results.csv)",
    )
    arguments = parser.parse_args(argv)

    if arguments.worker:
        if not all(
            (
                arguments.worker_dataset,
                arguments.worker_seed is not None,
                arguments.worker_method,
            )
        ):
            parser.error("Worker mode requires dataset, seed and method")
        budget = arguments.time_budget if arguments.time_budget > 0 else None
        if arguments.planner_time_budget is not None and (
            not math.isfinite(arguments.planner_time_budget)
            or arguments.planner_time_budget < 0
        ):
            parser.error("--planner-time-budget must be finite and non-negative")
        result = _run_worker(
            arguments.worker_dataset,
            arguments.worker_seed,
            arguments.worker_method,
            arguments.max_trials,
            budget,
            arguments.worker_seeds or [arguments.worker_seed],
            arguments.config,
            arguments.run_details_dir,
            arguments.memory_results_file,
            arguments.benchmark_pass_id,
            arguments.planner_model,
            arguments.llm_timeout,
            arguments.planner_time_budget,
        )
        print(json.dumps(result))
        return 0

    config = _load_config(arguments.config)
    datasets = arguments.datasets or config["datasets"]
    seeds = arguments.seeds or config["seeds"]
    methods = arguments.methods or list(METHODS)
    budget = arguments.time_budget if arguments.time_budget > 0 else None
    if arguments.planner_time_budget is not None and (
        not math.isfinite(arguments.planner_time_budget)
        or arguments.planner_time_budget < 0
    ):
        parser.error("--planner-time-budget must be finite and non-negative")
    effective_planner_time_budget = _effective_planner_time_budget(
        budget,
        arguments.planner_time_budget,
    )
    csv_path = (
        Path(arguments.results_file)
        if arguments.results_file
        else RESULTS_FILE
    )
    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path

    run_details_dir = (
        Path(arguments.run_details_dir)
        if arguments.run_details_dir
        else _run_details_directory(csv_path)
    )
    if arguments.memory_results_file:
        memory_results_files = [
            _resolve_project_path(path)
            for path in arguments.memory_results_file
        ]
    elif (
        arguments.config
        and str(arguments.config).endswith("benchmark_cc18.yaml")
    ):
        memory_results_files = [
            OUTPUT_DIR / "results_ablation.csv",
            OUTPUT_DIR / "results_cc18.csv",
        ]
    else:
        memory_results_files = [csv_path]
        rerun_path = OUTPUT_DIR / "results_rerun.csv"
        if rerun_path.is_file() and csv_path.resolve() != rerun_path.resolve():
            memory_results_files.append(rerun_path)
    benchmark_pass_id = uuid.uuid4().hex

    if arguments.rerun_completed:
        if not arguments.results_file:
            parser.error(
                "--rerun-completed requires --results-file to keep pass 1 results untouched"
            )
        if csv_path.resolve() == RESULTS_FILE.resolve():
            parser.error(
                "--rerun-completed refuses to overwrite benchmarks/v2/results.csv"
            )

    _write_manifest(
        config,
        datasets,
        seeds,
        methods,
        arguments.max_trials,
        budget,
        effective_planner_time_budget,
        arguments.per_run_timeout,
    )
    finished = set() if arguments.rerun_completed else _read_finished(csv_path)
    pending = [
        (dataset, seed, method)
        for dataset in datasets
        for seed in seeds
        for method in methods
        if (dataset, seed, method) not in finished
    ]

    for dataset, seed, method in pending:
        print(
            f"[progress] running dataset={dataset} seed={seed} method={method}",
            flush=True,
        )
        result = _run_subprocess(
            dataset,
            seed,
            method,
            arguments.max_trials,
            budget,
            seeds,
            arguments.per_run_timeout,
            arguments.config,
            run_details_dir,
            memory_results_files,
            benchmark_pass_id,
            arguments.planner_model,
            arguments.llm_timeout,
            arguments.planner_time_budget,
        )
        _append_result(csv_path, result)
        print(
            f"[progress] {result['status']} "
            f"dataset={dataset} seed={seed} method={method}",
            flush=True,
        )

    print(
        f"[progress] completed={len(_read_finished(csv_path))}, "
        f"rows={len(pending) + len(finished)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
