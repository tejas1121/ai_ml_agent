"""Training-only meta-features and isolated AutoPilot experiment memory."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
import random
import sqlite3
import unicodedata
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.profiler import meta_features as profiler_meta_features
from src.profiler import profile_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MEMORY_DB = PROJECT_ROOT / "results" / "demo" / "autopilot_memory.db"
PROFILE_FEATURE_COUNT = 8
MIN_REFERENCE_DATASETS = 3
DEFAULT_MAX_DISTANCE = 10.0
DEFAULT_NEAR_DUPLICATE_DISTANCE = 0.05
TASK_TYPES = {"binary", "multiclass", "regression"}
_NUMERIC_TEXT = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_ISO_DATE_TEXT = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[Tt ].*)?$")


def _database_path(db_path: str | Path | None) -> Path:
    if db_path is None:
        path = DEFAULT_MEMORY_DB
    else:
        path = Path(db_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    resolved = path.resolve()
    stage_i_databases = {
        (PROJECT_ROOT / "results" / "memory_pool.db").resolve(),
        (PROJECT_ROOT / "data" / "memory.db").resolve(),
    }
    if resolved in stage_i_databases:
        raise ValueError("AutoPilot memory must not use a Stage I memory database.")
    return resolved


def _canonical_decimal(number: Decimal) -> str:
    if number == 0:
        return "0"
    text = format(number, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _canonical_scalar(value: Any) -> list[str]:
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and missing:
        return ["null", ""]
    if isinstance(value, (bool, np.bool_)):
        return ["boolean", "true" if value else "false"]
    if isinstance(value, (pd.Timestamp, datetime, date, np.datetime64)):
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert("UTC")
        return ["datetime", timestamp.isoformat()]
    if isinstance(value, (numbers.Real, Decimal)) and not isinstance(value, bool):
        try:
            number = Decimal(str(value))
        except InvalidOperation as error:
            raise ValueError(f"Cannot canonicalize numeric training value {value!r}.") from error
        if number.is_nan():
            return ["null", ""]
        if not number.is_finite():
            return ["number", str(number).lower()]
        return ["number", _canonical_decimal(number)]

    text = unicodedata.normalize("NFC", str(value).strip())
    if not text:
        return ["null", ""]
    folded = text.casefold()
    boolean_values = {
        "true": "true", "false": "false",
        "yes": "true", "no": "false",
        "y": "true", "n": "false",
    }
    if folded in boolean_values:
        return ["boolean", boolean_values[folded]]
    if _NUMERIC_TEXT.fullmatch(text):
        try:
            number = Decimal(text)
        except InvalidOperation:
            return ["string", text]
        if number.is_finite():
            return ["number", _canonical_decimal(number)]
    if _ISO_DATE_TEXT.fullmatch(text):
        try:
            timestamp = pd.Timestamp(text)
        except (TypeError, ValueError):
            pass
        else:
            if not pd.isna(timestamp):
                if timestamp.tzinfo is not None:
                    timestamp = timestamp.tz_convert("UTC")
                return ["datetime", timestamp.isoformat()]
    if isinstance(value, (Mapping, list, tuple)):
        return [
            "json",
            json.dumps(value, sort_keys=True, separators=(",", ":"), default=str),
        ]
    return ["string", text]


def _training_data_hash(
    X_train: pd.DataFrame, y_train: pd.Series, task_type: str
) -> str:
    columns = [
        (unicodedata.normalize("NFC", str(column).strip()), position)
        for position, column in enumerate(X_train.columns)
    ]
    columns.sort(key=lambda item: item[0])
    column_names = [name for name, _ in columns]
    canonical_columns = [
        [
            _canonical_scalar(value)
            for value in X_train.iloc[:, position].array
        ]
        for _, position in columns
    ]
    canonical_target = [_canonical_scalar(value) for value in y_train.array]
    rows = []
    for row_index in range(len(X_train)):
        values = [column[row_index] for column in canonical_columns]
        values.append(canonical_target[row_index])
        rows.append(json.dumps(values, separators=(",", ":"), ensure_ascii=False))
    payload = {
        "task_type": task_type,
        "columns": column_names,
        "rows": sorted(rows),
    }
    encoded = json.dumps(
        payload, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_meta_features(
    X_train: pd.DataFrame, y_train: Any, task_type: str
) -> dict[str, Any]:
    """Profile training rows only and attach task, class count, and stable identity."""
    if task_type not in TASK_TYPES:
        raise ValueError(f"task_type must be one of {sorted(TASK_TYPES)}")
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame.")
    target = pd.Series(y_train).reset_index(drop=True)
    features = X_train.reset_index(drop=True)
    if len(features) != len(target):
        raise ValueError("X_train and y_train must contain the same number of rows.")

    profile = profile_dataset(features, target)
    vector = profiler_meta_features(profile)
    n_classes = 0 if task_type == "regression" else int(target.nunique(dropna=True))
    return {
        "features": vector,
        "task_type": task_type,
        "n_classes": n_classes,
        "dataset_hash": _training_data_hash(features, target, task_type),
    }


def _validate_metadata(metadata: Mapping[str, Any], task_type: str) -> tuple[list[float], int]:
    if task_type not in TASK_TYPES:
        raise ValueError(f"task_type must be one of {sorted(TASK_TYPES)}")
    if metadata.get("task_type") != task_type:
        raise ValueError("metadata task_type does not match the requested task_type.")
    try:
        features = [float(value) for value in metadata["features"]]
        n_classes = int(metadata["n_classes"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Meta-feature metadata is incomplete or invalid.") from error
    if len(features) != PROFILE_FEATURE_COUNT or not all(
        math.isfinite(value) for value in features
    ):
        raise ValueError(f"Meta-features must contain {PROFILE_FEATURE_COUNT} finite values.")
    if n_classes < 0:
        raise ValueError("n_classes must be non-negative.")
    return features, n_classes


def save_autopilot_run(
    metadata: Mapping[str, Any],
    models: Sequence[Mapping[str, Any]],
    db_path: str | Path | None = None,
) -> int:
    """Append one completed AutoPilot run to its separate SQLite memory."""
    task_type = str(metadata.get("task_type", ""))
    features, n_classes = _validate_metadata(metadata, task_type)
    dataset_hash = str(metadata.get("dataset_hash", ""))
    if not dataset_hash:
        raise ValueError("metadata must include a non-empty dataset_hash.")

    model_rows: list[tuple[str, float, str]] = []
    for model in models:
        family = str(model.get("model_family", ""))
        score = float(model["cv_score"])
        parameters = model.get("best_parameters", {})
        if not family or not math.isfinite(score) or not isinstance(parameters, Mapping):
            raise ValueError("Each model record needs a family, finite CV score, and parameters.")
        model_rows.append(
            (family, score, json.dumps(dict(parameters), separators=(",", ":")))
        )

    database = _database_path(db_path)
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS autopilot_runs (
                run_id INTEGER PRIMARY KEY,
                dataset_hash TEXT NOT NULL,
                task_type TEXT NOT NULL,
                n_classes INTEGER NOT NULL,
                features_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS autopilot_model_results (
                run_id INTEGER NOT NULL REFERENCES autopilot_runs(run_id),
                model_family TEXT NOT NULL,
                cv_score REAL NOT NULL,
                best_parameters_json TEXT NOT NULL,
                PRIMARY KEY (run_id, model_family)
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_autopilot_runs_task "
            "ON autopilot_runs(task_type, dataset_hash)"
        )
        cursor = connection.execute(
            """
            INSERT INTO autopilot_runs (
                dataset_hash, task_type, n_classes, features_json, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                dataset_hash,
                task_type,
                n_classes,
                json.dumps([*features, float(n_classes)], separators=(",", ":")),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        run_id = int(cursor.lastrowid)
        connection.executemany(
            """
            INSERT INTO autopilot_model_results (
                run_id, model_family, cv_score, best_parameters_json
            ) VALUES (?, ?, ?, ?)
            """,
            [(run_id, *row) for row in model_rows],
        )
    return run_id


def _distance_vector(values: Sequence[float]) -> list[float]:
    vector = [float(value) for value in values]
    if len(vector) != PROFILE_FEATURE_COUNT + 1 or not all(
        math.isfinite(value) for value in vector
    ):
        raise ValueError("Distance vectors must contain nine finite values.")
    if vector[0] < 0 or vector[1] < 0:
        raise ValueError("Row and column counts must be non-negative.")
    vector[0] = math.log1p(vector[0])
    vector[1] = math.log1p(vector[1])
    return vector


def retrieve_warm_start_context(
    metadata: Mapping[str, Any],
    task_type: str,
    k: int = 3,
    max_distance: float = DEFAULT_MAX_DISTANCE,
    db_path: str | Path | None = None,
    near_duplicate_distance: float = DEFAULT_NEAR_DUPLICATE_DISTANCE,
    neighbor_selection: str = "similarity",
    neighbor_seed: int = 0,
) -> dict[str, Any]:
    """Rank same-task datasets and explain which can safely warm-start this run."""
    if k < 0:
        raise ValueError("k must be non-negative.")
    if neighbor_selection not in {"similarity", "random"}:
        raise ValueError("neighbor_selection must be 'similarity' or 'random'.")
    if not math.isfinite(max_distance) or max_distance < 0:
        raise ValueError("max_distance must be a finite non-negative number.")
    if not math.isfinite(near_duplicate_distance) or near_duplicate_distance < 0:
        raise ValueError("near_duplicate_distance must be a finite non-negative number.")
    target_features, target_classes = _validate_metadata(metadata, task_type)
    target_vector = _distance_vector([*target_features, float(target_classes)])
    empty_context: dict[str, Any] = {
        "candidate_count": 0,
        "reference_count": 0,
        "candidate_datasets": [],
        "retrieved_datasets": [],
        "too_far_datasets": [],
        "near_duplicate_datasets": [],
        "skip_reason": "",
        "status": "skipped",
        "max_distance": float(max_distance),
        "near_duplicate_distance": float(near_duplicate_distance),
    }
    database = _database_path(db_path).resolve()
    if not database.is_file():
        empty_context["skip_reason"] = "AutoPilot memory database has no prior runs."
        return empty_context

    with closing(
        sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
    ) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        expected = {"autopilot_runs", "autopilot_model_results"}
        if not expected.issubset(tables):
            raise ValueError(f"AutoPilot memory is missing tables: {sorted(expected - tables)}")
        rows = connection.execute(
            """
            SELECT dataset_hash, features_json
            FROM autopilot_runs
            WHERE task_type = ?
            """,
            (task_type,),
        ).fetchall()

    current_hash = str(metadata.get("dataset_hash", ""))
    vectors_by_dataset: dict[str, list[list[float]]] = defaultdict(list)
    for dataset_hash, features_json in rows:
        try:
            vector = _distance_vector(json.loads(features_json))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Stored meta-features for {dataset_hash!r} are invalid."
            ) from error
        vectors_by_dataset[str(dataset_hash)].append(vector)
    if not vectors_by_dataset:
        empty_context["skip_reason"] = (
            f"Need at least {MIN_REFERENCE_DATASETS} previous same-task datasets "
            "after excluding near-duplicates; found 0."
        )
        return empty_context

    dataset_vectors = {
        dataset_hash: [
            sum(vector[index] for vector in vectors) / len(vectors)
            for index in range(PROFILE_FEATURE_COUNT + 1)
        ]
        for dataset_hash, vectors in vectors_by_dataset.items()
    }
    scale_vectors = [
        vector for dataset_hash, vector in dataset_vectors.items()
        if dataset_hash != current_hash
    ]
    scales: list[float] = []
    if scale_vectors:
        for index in range(PROFILE_FEATURE_COUNT + 1):
            values = [vector[index] for vector in scale_vectors]
            mean = sum(values) / len(values)
            deviation = math.hypot(
                *(value - mean for value in values)
            ) / math.sqrt(len(values))
            fallback = max(
                0.1 * max(
                    median(abs(value) for value in values),
                    abs(target_vector[index]),
                    1.0,
                ),
                0.1,
            )
            scales.append(
                deviation
                if (
                    len(scale_vectors) >= MIN_REFERENCE_DATASETS
                    and deviation > max(1e-8, fallback * 1e-6)
                )
                else fallback
            )

    distances = {}
    for dataset_hash, vector in dataset_vectors.items():
        if dataset_hash == current_hash:
            distances[dataset_hash] = 0.0
        else:
            distances[dataset_hash] = math.hypot(
                *(
                    (vector[index] - target_vector[index]) / scales[index]
                    for index in range(PROFILE_FEATURE_COUNT + 1)
                )
            )
    ordered = sorted(distances, key=lambda dataset: (distances[dataset], dataset))
    near_duplicates = {
        dataset_hash for dataset_hash in ordered
        if (
            dataset_hash == current_hash
            or distances[dataset_hash] < near_duplicate_distance
        )
    }
    reference_count = len(dataset_vectors) - len(near_duplicates)
    enough_references = reference_count >= MIN_REFERENCE_DATASETS
    within_threshold = [
        dataset_hash for dataset_hash in ordered
        if (
            dataset_hash not in near_duplicates
            and distances[dataset_hash] <= max_distance
        )
    ]
    if not enough_references:
        retrieved = []
    elif neighbor_selection == "random":
        eligible = list(within_threshold)
        random.Random(neighbor_seed).shuffle(eligible)
        retrieved = eligible[:k]
    else:
        retrieved = within_threshold[:k]
    retrieved_set = set(retrieved)
    candidates = []
    for dataset_hash in ordered:
        distance = distances[dataset_hash]
        if dataset_hash in near_duplicates:
            status = "excluded: near-duplicate"
        elif distance > max_distance:
            status = "too_far"
        elif not enough_references:
            status = "skipped_insufficient_memory"
        elif dataset_hash in retrieved_set:
            status = "retrieved"
        else:
            status = "within_threshold_not_selected"
        candidates.append(
            {"dataset_hash": dataset_hash, "distance": distance, "status": status}
        )

    skip_reason = ""
    if k == 0:
        skip_reason = "Neighbor limit is zero."
    elif not enough_references:
        skip_reason = (
            f"Need at least {MIN_REFERENCE_DATASETS} previous same-task datasets "
            "after excluding near-duplicates; "
            f"found {reference_count}."
        )
    elif not retrieved:
        skip_reason = f"No same-task dataset was within distance {max_distance:g}."
    return {
        "candidate_count": len(dataset_vectors),
        "reference_count": reference_count,
        "candidate_datasets": candidates,
        "retrieved_datasets": [item for item in candidates if item["status"] == "retrieved"],
        "too_far_datasets": [item for item in candidates if item["status"] == "too_far"],
        "near_duplicate_datasets": [
            item for item in candidates
            if item["status"] == "excluded: near-duplicate"
        ],
        "skip_reason": skip_reason,
        "status": "ready" if not skip_reason else "skipped",
        "max_distance": float(max_distance),
        "near_duplicate_distance": float(near_duplicate_distance),
    }


def retrieve_nearest_datasets(
    metadata: Mapping[str, Any],
    task_type: str,
    k: int = 3,
    db_path: str | Path | None = None,
    *,
    max_distance: float = DEFAULT_MAX_DISTANCE,
    near_duplicate_distance: float = DEFAULT_NEAR_DUPLICATE_DISTANCE,
) -> list[dict[str, Any]]:
    """Return nearest same-task datasets, excluding exact and near duplicates."""
    context = retrieve_warm_start_context(
        metadata, task_type, k, max_distance, db_path, near_duplicate_distance
    )
    return context["retrieved_datasets"]


def suggest_warm_start(
    metadata: Mapping[str, Any],
    task_type: str,
    k: int = 3,
    db_path: str | Path | None = None,
    *,
    max_distance: float = DEFAULT_MAX_DISTANCE,
    near_duplicate_distance: float = DEFAULT_NEAR_DUPLICATE_DISTANCE,
    retrieval_context: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Rank model families from the k nearest same-task datasets and return parameters."""
    _validate_metadata(metadata, task_type)
    context = retrieval_context or retrieve_warm_start_context(
        metadata, task_type, k, max_distance, db_path, near_duplicate_distance
    )
    neighbors = context["retrieved_datasets"]
    if not neighbors:
        return []
    database = _database_path(db_path).resolve()
    neighbor_hashes = [item["dataset_hash"] for item in neighbors]
    placeholders = ",".join("?" for _ in neighbor_hashes)
    with closing(
        sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
    ) as connection:
        rows = connection.execute(
            f"""
            SELECT runs.dataset_hash, results.model_family, results.cv_score,
                   results.best_parameters_json
            FROM autopilot_runs AS runs
            JOIN autopilot_model_results AS results ON results.run_id = runs.run_id
            WHERE runs.task_type = ? AND runs.dataset_hash IN ({placeholders})
            """,
            [task_type, *neighbor_hashes],
        ).fetchall()

    higher_is_better = task_type != "regression"
    scores_by_dataset: dict[str, dict[str, tuple[float, dict[str, Any]]]] = defaultdict(dict)
    for dataset_hash, family, score, parameters_json in rows:
        parameters = json.loads(parameters_json)
        current = scores_by_dataset[str(dataset_hash)].get(str(family))
        value = float(score)
        if not math.isfinite(value):
            raise ValueError(f"Stored CV score for {family!r} is not finite.")
        if current is None or (value > current[0] if higher_is_better else value < current[0]):
            scores_by_dataset[str(dataset_hash)][str(family)] = (value, parameters)

    neighbor_distances = {item["dataset_hash"]: item["distance"] for item in neighbors}
    ranks: dict[str, list[int]] = defaultdict(list)
    for neighbor in neighbors:
        dataset_hash = neighbor["dataset_hash"]
        model_scores = scores_by_dataset.get(dataset_hash, {})
        ordered = sorted(
            model_scores,
            key=lambda family: (
                -model_scores[family][0] if higher_is_better else model_scores[family][0],
                family,
            ),
        )
        for rank, family in enumerate(ordered, start=1):
            ranks[family].append(rank)

    suggestions: list[dict[str, Any]] = []
    for family, family_ranks in ranks.items():
        source = next(
            item for item in neighbors if family in scores_by_dataset[item["dataset_hash"]]
        )
        score, parameters = scores_by_dataset[source["dataset_hash"]][family]
        suggestions.append(
            {
                "model_family": family,
                "parameters": parameters,
                "source_dataset_hash": source["dataset_hash"],
                "source_distance": neighbor_distances[source["dataset_hash"]],
                "cv_score": score,
                "mean_rank": sum(family_ranks) / len(family_ranks),
                "suggestion_id": f"{source['dataset_hash']}:{family}",
            }
        )
    return sorted(
        suggestions,
        key=lambda suggestion: (suggestion["mean_rank"], suggestion["model_family"]),
    )
