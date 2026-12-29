"""Select an expanded binary OpenML-CC18 dataset list for Phase 8."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable, Mapping

import openml
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import _configure_cache, _load_openml_data, load_dataset  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "configs" / "benchmark_cc18.yaml"
DEFAULT_EXISTING = (
    "credit-g",
    "credit-approval",
    "diabetes",
    "blood-transfusion-service-center",
    "ilpd",
    "wdbc",
    "kc1",
    "phoneme",
)
DEFAULT_MAX_ROWS = 20_000
DEFAULT_MAX_FEATURES = 500
PHONEME_ROWS = 5404
PHONEME_FEATURES = 5
PHONEME_MINUTES_PER_RUN = 5.0


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _float_quality(qualities: Mapping[str, object], *names: str) -> float | None:
    for name in names:
        value = qualities.get(name)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    return None


def _candidate_from_metadata(
    task_id: int,
    dataset_id: int,
    name: str,
    task_type: object,
    qualities: Mapping[str, object],
    existing_names: Iterable[str],
) -> dict[str, object] | None:
    task_type_text = str(task_type).lower()
    if "classification" not in task_type_text:
        return None
    if not (
        "binary" in task_type_text
        or "supervised" in task_type_text
    ):
        return None

    rows = _float_quality(
        qualities,
        "NumberOfInstances",
        "number_of_instances",
    )
    features = _float_quality(
        qualities,
        "NumberOfFeatures",
        "number_of_features",
    )
    classes = _float_quality(
        qualities,
        "NumberOfClasses",
        "number_of_classes",
    )
    if classes is not None and classes != 2:
        return None
    if rows is None or features is None:
        return None
    if int(rows) > DEFAULT_MAX_ROWS or int(features) > DEFAULT_MAX_FEATURES:
        return None

    excluded = {_normalize_name(item) for item in existing_names}
    if _normalize_name(name) in excluded:
        return None

    missing = _float_quality(
        qualities,
        "PercentageOfMissingValues",
        "percentage_of_missing_values",
    )
    major = _float_quality(
        qualities,
        "MajorityClassPercentage",
        "MajorClassPercentage",
        "majority_class_percentage",
    )
    minor = _float_quality(
        qualities,
        "MinorityClassPercentage",
        "MinorClassPercentage",
        "minority_class_percentage",
    )
    workload = int(rows) * int(features)
    baseline_workload = PHONEME_ROWS * PHONEME_FEATURES
    estimate = PHONEME_MINUTES_PER_RUN * workload / baseline_workload

    return {
        "task_id": int(task_id),
        "dataset_id": int(dataset_id),
        "name": str(name),
        "rows": int(rows),
        "features": int(features),
        "class_balance": {
            "major": major,
            "minor": minor,
        },
        "missing_percent": missing,
        "estimated_minutes_per_autopilot_run": round(estimate, 2),
    }


def select_candidates(
    suite_id: int = 99,
    existing_names: Iterable[str] = DEFAULT_EXISTING,
) -> list[dict[str, object]]:
    _configure_cache()
    suite = openml.study.get_suite(int(suite_id))
    task_ids = getattr(suite, "tasks", None) or getattr(suite, "data", [])
    candidates: list[dict[str, object]] = []

    for task_id in task_ids:
        try:
            task = openml.tasks.get_task(int(task_id))
            dataset_id = int(task.dataset_id)
            dataset = openml.datasets.get_dataset(
                dataset_id,
                download_data=False,
                download_qualities=True,
                download_features_meta_data=False,
            )
            candidate = _candidate_from_metadata(
                int(task_id),
                dataset_id,
                str(dataset.name),
                getattr(task, "task_type", ""),
                getattr(dataset, "qualities", {}) or {},
                existing_names,
            )
            if candidate is not None:
                candidates.append(candidate)
        except Exception as error:
            print(
                f"SKIP task={task_id}: metadata error "
                f"{type(error).__name__}: {error}",
                file=sys.stderr,
            )

    return sorted(
        candidates,
        key=lambda item: (str(item["name"]).lower(), int(item["task_id"])),
    )


def write_config(
    candidates: list[dict[str, object]],
    path: Path = CONFIG_PATH,
    suite_id: int = 99,
) -> Path:
    config = {
        "openml_suite_id": int(suite_id),
        "constraints": {
            "task_type": "binary classification",
            "max_rows": DEFAULT_MAX_ROWS,
            "max_features": DEFAULT_MAX_FEATURES,
        },
        "existing_datasets": list(DEFAULT_EXISTING),
        "datasets": candidates,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
    return path


def print_candidates(candidates: list[dict[str, object]]) -> None:
    if not candidates:
        print("No expanded CC18 binary datasets matched.")
        return
    print(
        "task_id\tdataset_id\tname\trows\tfeatures\t"
        "major_class_%\tminor_class_%\tmissing_%\t"
        "est_min/run"
    )
    for item in candidates:
        balance = item["class_balance"]
        print(
            f"{item['task_id']}\t{item['dataset_id']}\t{item['name']}\t"
            f"{item['rows']}\t{item['features']}\t"
            f"{balance['major']}\t{balance['minor']}\t"
            f"{item['missing_percent']}\t"
            f"{item['estimated_minutes_per_autopilot_run']}"
        )


def download_and_check(
    candidates: list[dict[str, object]],
    seeds: Iterable[int] = (0, 1, 2),
) -> list[dict[str, object]]:
    report: list[dict[str, object]] = []
    for item in candidates:
        row: dict[str, object] = {
            "task_id": item["task_id"],
            "dataset_id": item["dataset_id"],
            "name": item["name"],
            "status": "ok",
            "error": "",
            "splits": [],
        }
        try:
            _load_openml_data(str(item["name"]))
            splits: list[dict[str, int]] = []
            for seed in seeds:
                X_train, X_test, y_train, y_test = load_dataset(
                    str(item["name"]),
                    int(seed),
                )
                splits.append({
                    "seed": int(seed),
                    "train_rows": len(X_train),
                    "test_rows": len(X_test),
                })
                if set(X_train.index) & set(X_test.index):
                    raise RuntimeError(
                        f"train/test row overlap at seed {seed}"
                    )
            row["splits"] = splits
        except Exception as error:
            row["status"] = "failed"
            row["error"] = f"{type(error).__name__}: {error}"
        report.append(row)
    return report


def print_download_report(report: list[dict[str, object]]) -> None:
    print("name\ttask_id\tdataset_id\tstatus\ttrain/test_by_seed\terror")
    for row in report:
        splits = ",".join(
            f"{item['seed']}={item['train_rows']}/{item['test_rows']}"
            for item in row["splits"]
        )
        print(
            f"{row['name']}\t{row['task_id']}\t{row['dataset_id']}\t"
            f"{row['status']}\t{splits}\t{row['error']}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-id", type=int, default=99)
    parser.add_argument(
        "--write-config",
        action="store_true",
        help="Write the selected list to configs/benchmark_cc18.yaml",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download/cache and split-check the selected datasets",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Config file used for download/check",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check Stage I splits for configured datasets",
    )
    arguments = parser.parse_args(argv)

    if arguments.download or arguments.check:
        config_path = (
            arguments.config
            if arguments.config.is_absolute()
            else PROJECT_ROOT / arguments.config
        )
        config = yaml.safe_load(
            config_path.read_text(encoding="utf-8")
        )
        candidates = config["datasets"]
        report = download_and_check(candidates)
        print_download_report(report)
        return 1 if any(row["status"] == "failed" for row in report) else 0

    candidates = select_candidates(arguments.suite_id)
    print_candidates(candidates)
    if arguments.write_config:
        path = write_config(
            candidates,
            arguments.config,
            arguments.suite_id,
        )
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
