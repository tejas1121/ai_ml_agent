"""Analyze Phase 7 benchmark rows against frozen Stage I results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd
from scipy.stats import wilcoxon

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NEW_RESULTS = PROJECT_ROOT / "benchmarks" / "v2" / "results.csv"
OUTPUT_DIR = PROJECT_ROOT / "benchmarks" / "v2"
FROZEN_DIR = PROJECT_ROOT / "results"


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    columns = [str(column) for column in frame.columns]

    def display(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.6f}"
        if pd.isna(value):
            return ""
        return str(value)

    rows = [[display(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    widths = [
        max(len(columns[index]), *(len(row[index]) for row in rows))
        for index in range(len(columns))
    ]
    header = "| " + " | ".join(
        columns[index].ljust(widths[index]) for index in range(len(columns))
    ) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(
            row[index].ljust(widths[index]) for index in range(len(columns))
        ) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _completed(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if "status" in frame.columns:
        frame = frame.loc[frame["status"].astype(str).eq("completed")].copy()
    key_columns = {"dataset", "seed", "method"}
    if key_columns.issubset(frame.columns):
        frame = (
            frame
            .drop_duplicates(
                subset=["dataset", "seed", "method"],
                keep="last",
            )
            .copy()
        )
    return frame


def _benchmark_results(paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    ordered_paths = sorted(
        enumerate(paths),
        key=lambda item: (item[1].stat().st_mtime_ns, item[0]),
    )
    for _, path in ordered_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Benchmark results file not found: {path}")
        frame = pd.read_csv(path)
        if frame.empty:
            frame["source_file"] = pd.Series(dtype="object")
            continue
        frame["source_file"] = str(path.resolve())
        frame["source_row"] = frame.index + 2
        group_ids: list[int] = []
        prior_key: tuple[object, object] | None = None
        group_id = -1
        for dataset, seed in zip(frame["dataset"], frame["seed"]):
            key = (dataset, seed)
            if key != prior_key:
                group_id += 1
                prior_key = key
            group_ids.append(group_id)
        frame["_pass_group"] = group_ids
        if "status" in frame.columns:
            frame = frame.loc[
                frame["status"].astype(str).eq("completed")
            ].copy()
        if {"dataset", "seed", "method"}.issubset(frame.columns):
            frame = frame.drop_duplicates(
                subset=["dataset", "seed", "method"],
                keep="last",
            ).copy()
        if path.stem.lower() == "results_ablation":
            frame.loc[
                frame["method"].eq("autopilot_warm"), "method"
            ] = "warm_mem7"
        elif path.stem.lower() in {"results_cc18", "results_timing"}:
            frame.loc[
                frame["method"].eq("autopilot_warm"), "method"
            ] = "warm_mem26"
        frame["_source_priority"] = path.stat().st_mtime_ns
        frames.append(frame)

    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True, sort=False)
    if {"dataset", "seed", "method"}.issubset(combined.columns):
        combined = combined.sort_values(
            ["_source_priority", "source_row"],
            kind="stable",
        ).drop_duplicates(
            subset=["dataset", "seed", "method"],
            keep="last",
        )
    return combined.drop(columns=["_source_priority"], errors="ignore")


def _load_stage_i() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    agent = _completed(FROZEN_DIR / "agent_results.csv")
    if not agent.empty:
        agent = agent.loc[agent["method"].isin(["plain", "memory"])].copy()
        agent["method"] = agent["method"].map(
            {"plain": "agent_plain", "memory": "agent_memory"}
        )
        agent["source_file"] = str(FROZEN_DIR / "agent_results.csv")
        frames.append(agent[["dataset", "seed", "method", "test_auc", "source_file"]])

    zoo = _completed(FROZEN_DIR / "zoo_results.csv")
    if not zoo.empty:
        zoo = zoo.rename(columns={"test_auc": "test_auc"}).copy()
        zoo["method"] = "zoo"
        zoo["source_file"] = str(FROZEN_DIR / "zoo_results.csv")
        frames.append(zoo[["dataset", "seed", "method", "test_auc", "source_file"]])

    baselines = _completed(FROZEN_DIR / "baselines.csv")
    if not baselines.empty:
        frames.append(
            baselines.loc[
                baselines["method"].isin(["xgboost_default", "autogluon"])
            ][["dataset", "seed", "method", "test_auc"]].assign(
                source_file=str(FROZEN_DIR / "baselines.csv")
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["dataset", "seed", "method", "test_auc", "source_file"]
    )


def _wilcoxon_p(left: pd.Series, right: pd.Series) -> object:
    if len(left) < 2:
        return ""
    try:
        return float(wilcoxon(
            left,
            right,
            zero_method="wilcox",
            alternative="two-sided",
        ).pvalue)
    except ValueError:
        return ""


def _holm_adjust(frame: pd.DataFrame, p_column: str) -> pd.Series:
    values = pd.to_numeric(frame[p_column], errors="coerce")
    corrected = pd.Series(index=frame.index, dtype="float64")
    numeric_positions = [
        position
        for position, value in enumerate(values.tolist())
        if pd.notna(value)
    ]
    ordered = sorted(
        numeric_positions,
        key=lambda position: float(values.iloc[position]),
    )
    running = 0.0
    m = len(numeric_positions)
    for rank, position in enumerate(ordered, start=1):
        raw = float(values.iloc[position])
        adjusted = min(1.0, max(running, raw * (m - rank + 1)))
        corrected.iloc[position] = adjusted
        running = adjusted
    return corrected


def _run_anytime_scores(
    root: Path,
    method: str,
    warm_used_only: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for run_file in sorted(root.glob("runs/*/*/" + method + "/run.json")):
        try:
            details = json.loads(run_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if warm_used_only:
            warm = details.get("warm_start")
            if not isinstance(warm, dict) or str(warm.get("used")).lower() != "true":
                continue
        tuning = details.get("tuning")
        if not isinstance(tuning, list) or not tuning:
            continue
        for checkpoint in (1, 3, 5, 10, 20):
            checkpoint_scores: list[float] = []
            for model in tuning:
                history = model.get("trial_history")
                if not isinstance(history, list):
                    continue
                scores = [
                    float(item["cv_score"])
                    for item in history
                    if isinstance(item, dict)
                    and isinstance(item.get("cv_score"), (int, float))
                    and int(item.get("trial", 0)) <= checkpoint
                ]
                if scores:
                    checkpoint_scores.append(max(scores))
            if checkpoint_scores:
                rows.append({
                    "dataset": details.get("dataset", run_file.parts[-4]),
                    "seed": int(details.get("seed", run_file.parts[-3]))
                    if str(details.get("seed", run_file.parts[-3])).isdigit()
                    else run_file.parts[-3],
                    "method": method,
                    "trials": checkpoint,
                    "best_cv": max(checkpoint_scores),
                })
    return pd.DataFrame(rows)


def _paired_anytime(
    root: Path,
    left_method: str,
    right_method: str,
    warm_used_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    left = _run_anytime_scores(root, left_method, warm_used_only)
    right = _run_anytime_scores(root, right_method, False)
    if left.empty or right.empty:
        columns = [
            "trials",
            "left_method",
            "right_method",
            "paired_runs",
            "mean_difference",
            "wilcoxon_p",
        ]
        return pd.DataFrame(columns=columns), pd.DataFrame(
            columns=["dataset", "seed", "method", "trials", "best_cv"]
        )
    curves = left.merge(
        right,
        on=["dataset", "seed", "trials"],
        suffixes=("_left", "_right"),
        how="inner",
    )
    comparison_rows: list[dict[str, object]] = []
    for checkpoint in (1, 3, 5, 10, 20):
        subset = curves.loc[curves["trials"].eq(checkpoint)]
        if subset.empty:
            continue
        differences = (
            subset["best_cv_left"] - subset["best_cv_right"]
        )
        comparison_rows.append({
            "trials": checkpoint,
            "left_method": left_method,
            "right_method": right_method,
            "paired_runs": len(subset),
            "mean_difference": float(differences.mean()),
            "wilcoxon_p": _wilcoxon_p(
                subset["best_cv_left"],
                subset["best_cv_right"],
            ),
        })
    curve_rows = pd.concat(
        [
            left.rename(columns={"method": "method"}),
            right.rename(columns={"method": "method"}),
        ],
        ignore_index=True,
    )
    return pd.DataFrame(comparison_rows), curve_rows


def _run_details_for_result(row: pd.Series) -> dict[str, object] | None:
    source_path = Path(str(row.get("source_file", "")))
    if not source_path.is_file():
        return None
    result_method = str(row.get("method", ""))
    run_method = (
        "autopilot_warm"
        if result_method in {"warm_mem7", "warm_mem26"}
        else result_method
    )
    run_dirs = (
        source_path.parent / "runs" / source_path.stem,
        source_path.parent / "runs",
    )
    for run_root in run_dirs:
        run_file = (
            run_root
            / str(row["dataset"])
            / str(int(row["seed"]))
            / run_method
            / "run.json"
        )
        if not run_file.is_file():
            continue
        try:
            details = json.loads(run_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            details.get("dataset", row["dataset"]) != row["dataset"]
            or details.get("method", run_method) != run_method
        ):
            continue
        try:
            if int(details.get("seed", row["seed"])) != int(row["seed"]):
                continue
        except (TypeError, ValueError):
            continue
        recorded_stem = details.get("results_file_stem")
        if recorded_stem and recorded_stem != source_path.stem:
            continue
        try:
            if abs(float(details["test_auc"]) - float(row["test_auc"])) > 1e-12:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        if result_method in {"warm_mem7", "warm_mem26"} and not recorded_stem:
            warm_details = details.get("warm_start")
            warm_datasets = (
                warm_details.get("memory_datasets", [])
                if isinstance(warm_details, dict)
                else []
            )
            expected_count = 7 if result_method == "warm_mem7" else 26
            if len(set(warm_datasets)) != expected_count:
                continue
        return details
    return None


def _run_anytime_scores_for_rows(
    rows: pd.DataFrame,
    method: str,
    warm_used_only: bool = False,
) -> pd.DataFrame:
    result_rows: list[dict[str, object]] = []
    selected = rows.loc[rows["method"].eq(method)]
    if warm_used_only:
        selected = selected.loc[
            selected["warm_start_used"].astype(str).str.lower().eq("true")
        ]
    for _, row in selected.iterrows():
        details = _run_details_for_result(row)
        if details is None:
            continue
        tuning = details.get("tuning")
        if not isinstance(tuning, list):
            continue
        for checkpoint in (1, 3, 5, 10, 20):
            model_scores: list[float] = []
            for model in tuning:
                history = model.get("trial_history") if isinstance(model, dict) else None
                if not isinstance(history, list):
                    continue
                scores = [
                    float(item["cv_score"])
                    for item in history
                    if isinstance(item, dict)
                    and isinstance(item.get("cv_score"), (int, float))
                    and int(item.get("trial", 0)) <= checkpoint
                ]
                if scores:
                    model_scores.append(max(scores))
            if model_scores:
                result_rows.append({
                    "dataset": str(row["dataset"]),
                    "seed": int(row["seed"]),
                    "method": method,
                    "trials": checkpoint,
                    "best_cv": max(model_scores),
                    "source_file": str(row["source_file"]),
                })
    return pd.DataFrame(result_rows)


def _paired_anytime_from_rows(
    benchmark: pd.DataFrame,
    left_method: str,
    right_method: str,
    left_warm_used_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    left = _run_anytime_scores_for_rows(
        benchmark,
        left_method,
        left_warm_used_only,
    )
    right = _run_anytime_scores_for_rows(benchmark, right_method)
    if left.empty or right.empty:
        return pd.DataFrame(), pd.DataFrame()
    curves = left.merge(
        right,
        on=["dataset", "seed", "trials"],
        suffixes=("_left", "_right"),
        how="inner",
    )
    comparison_rows: list[dict[str, object]] = []
    for checkpoint in (1, 3, 5, 10, 20):
        subset = curves.loc[curves["trials"].eq(checkpoint)]
        if subset.empty:
            continue
        difference = subset["best_cv_left"] - subset["best_cv_right"]
        comparison_rows.append({
            "trials": checkpoint,
            "left_method": left_method,
            "right_method": right_method,
            "paired_runs": len(subset),
            "mean_difference": float(difference.mean()),
            "wilcoxon_p": _wilcoxon_p(
                subset["best_cv_left"],
                subset["best_cv_right"],
            ),
        })
    left_curves = curves[
        [
            "dataset",
            "seed",
            "trials",
            "method_left",
            "best_cv_left",
            "source_file_left",
        ]
    ].rename(columns={
        "method_left": "method",
        "best_cv_left": "best_cv",
        "source_file_left": "source_file",
    })
    right_curves = curves[
        [
            "dataset",
            "seed",
            "trials",
            "method_right",
            "best_cv_right",
            "source_file_right",
        ]
    ].rename(columns={
        "method_right": "method",
        "best_cv_right": "best_cv",
        "source_file_right": "source_file",
    })
    curve_rows = pd.concat(
        [left_curves, right_curves],
        ignore_index=True,
    )
    return pd.DataFrame(comparison_rows), curve_rows


def _paired_ablation(
    benchmark: pd.DataFrame,
    variant: str,
    baseline: str = "autopilot",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create paired AUC, time, and per-dataset ablation tables."""
    columns = ["dataset", "seed", "test_auc", "seconds"]
    metadata_columns = [
        column
        for column in ("source_file", "_pass_group", "benchmark_pass_id")
        if column in benchmark.columns
    ]
    left = benchmark.loc[
        benchmark["method"].eq(variant),
        columns + metadata_columns,
    ].rename(
        columns={
            "test_auc": "variant_auc",
            "seconds": "variant_seconds",
            "source_file": "variant_source_file",
            "_pass_group": "variant_pass_group",
            "benchmark_pass_id": "variant_pass_id",
        }
    )
    right = benchmark.loc[
        benchmark["method"].eq(baseline),
        columns + metadata_columns,
    ].rename(
        columns={
            "test_auc": "baseline_auc",
            "seconds": "baseline_seconds",
            "source_file": "baseline_source_file",
            "_pass_group": "baseline_pass_group",
            "benchmark_pass_id": "baseline_pass_id",
        }
    )
    paired = left.merge(
        right,
        on=["dataset", "seed"],
        how="inner",
    )
    if paired.empty:
        auc_table = pd.DataFrame(
            columns=[
                "variant",
                "baseline",
                "paired_runs",
                "auc_wins",
                "auc_ties",
                "auc_losses",
                "mean_auc_difference",
                "auc_wilcoxon_p",
            ]
        )
        time_table = pd.DataFrame(
            columns=[
                "variant",
                "baseline",
                "paired_runs",
                "variant_median_seconds",
                "baseline_median_seconds",
                "variant_total_seconds",
                "baseline_total_seconds",
                "faster_count",
                "slower_count",
                "time_ties",
                "mean_time_difference",
                "median_time_difference",
                "time_wilcoxon_p",
                "timing_pass",
                "same_pass_pairs",
                "different_pass_pairs",
            ]
        )
        per_dataset = pd.DataFrame(
            columns=[
                "dataset",
                "variant",
                "baseline",
                "paired_runs",
                "mean_auc_difference",
                "median_time_difference",
            ]
        )
        return auc_table, time_table, per_dataset

    paired["auc_difference"] = paired["variant_auc"] - paired["baseline_auc"]
    auc_wins = int((paired["auc_difference"] > 1e-12).sum())
    auc_ties = int((paired["auc_difference"].abs() <= 1e-12).sum())
    auc_losses = int((paired["auc_difference"] < -1e-12).sum())
    auc_table = pd.DataFrame(
        [{
            "variant": variant,
            "baseline": baseline,
            "paired_runs": len(paired),
            "auc_wins": auc_wins,
            "auc_ties": auc_ties,
            "auc_losses": auc_losses,
            "mean_auc_difference": float(paired["auc_difference"].mean()),
            "auc_wilcoxon_p": _wilcoxon_p(
                paired["variant_auc"],
                paired["baseline_auc"],
            ),
        }]
    )

    paired["time_difference"] = (
        paired["variant_seconds"] - paired["baseline_seconds"]
    )
    if {
        "variant_source_file",
        "baseline_source_file",
        "variant_pass_group",
        "baseline_pass_group",
    }.issubset(paired.columns):
        labels: list[str] = []
        for _, pair in paired.iterrows():
            pass_ids_exist = (
                "variant_pass_id" in paired.columns
                and "baseline_pass_id" in paired.columns
            )
            left_pass_id = (
                str(pair["variant_pass_id"])
                if pass_ids_exist and pd.notna(pair["variant_pass_id"])
                else ""
            )
            right_pass_id = (
                str(pair["baseline_pass_id"])
                if pass_ids_exist and pd.notna(pair["baseline_pass_id"])
                else ""
            )
            pass_id_matches = (
                left_pass_id == right_pass_id
                if left_pass_id and right_pass_id
                else not left_pass_id and not right_pass_id
            )
            is_same_pass = (
                pair["variant_source_file"] == pair["baseline_source_file"]
                and pair["variant_pass_group"] == pair["baseline_pass_group"]
                and pass_id_matches
            )
            labels.append("same pass" if is_same_pass else "different passes")
        paired["timing_pass"] = labels
    else:
        paired["timing_pass"] = "different passes"
    faster = int((paired["time_difference"] < -1e-12).sum())
    slower = int((paired["time_difference"] > 1e-12).sum())
    time_ties = int((paired["time_difference"].abs() <= 1e-12).sum())
    same_pass_pairs = int(paired["timing_pass"].eq("same pass").sum())
    different_pass_pairs = len(paired) - same_pass_pairs
    timing_pass = (
        "same pass"
        if same_pass_pairs == len(paired)
        else "different passes"
    )
    time_table = pd.DataFrame(
        [{
            "variant": variant,
            "baseline": baseline,
            "paired_runs": len(paired),
            "variant_median_seconds": float(paired["variant_seconds"].median()),
            "baseline_median_seconds": float(paired["baseline_seconds"].median()),
            "variant_total_seconds": float(paired["variant_seconds"].sum()),
            "baseline_total_seconds": float(paired["baseline_seconds"].sum()),
            "faster_count": faster,
            "slower_count": slower,
            "time_ties": time_ties,
            "mean_time_difference": float(paired["time_difference"].mean()),
            "median_time_difference": float(paired["time_difference"].median()),
            "time_wilcoxon_p": _wilcoxon_p(
                paired["variant_seconds"],
                paired["baseline_seconds"],
            ),
            "timing_pass": timing_pass,
            "same_pass_pairs": same_pass_pairs,
            "different_pass_pairs": different_pass_pairs,
        }]
    )

    per_dataset = (
        paired.groupby("dataset", as_index=False)
        .agg(
            paired_runs=("dataset", "size"),
            mean_auc_difference=("auc_difference", "mean"),
            mean_time_difference=("time_difference", "mean"),
            median_time_difference=("time_difference", "median"),
            same_pass_pairs=(
                "timing_pass",
                lambda values: int(values.eq("same pass").sum()),
            ),
            different_pass_pairs=(
                "timing_pass",
                lambda values: int(values.eq("different passes").sum()),
            ),
        )
    )
    per_dataset["timing_pass"] = per_dataset.apply(
        lambda row: (
            "same pass"
            if row["same_pass_pairs"] == row["paired_runs"]
            else "different passes"
        ),
        axis=1,
    )
    per_dataset.insert(1, "variant", variant)
    per_dataset.insert(2, "baseline", baseline)
    return auc_table, time_table, per_dataset

def analyze(
    results_paths: Path | Sequence[Path],
    output_dir: Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_paths = (
        [results_paths]
        if isinstance(results_paths, Path)
        else list(results_paths)
    )
    new = _benchmark_results(requested_paths)
    stage_i = _load_stage_i()
    if not new.empty:
        new = new.rename(columns={"test_auc": "test_auc"}).copy()
        new["test_auc"] = pd.to_numeric(new["test_auc"], errors="coerce")
        if "seconds" in new.columns:
            new["seconds"] = pd.to_numeric(new["seconds"], errors="coerce")
    benchmark_join_columns = [
        "dataset",
        "seed",
        "method",
        "test_auc",
        "source_file",
    ]
    benchmark_join = (
        new[benchmark_join_columns]
        if not new.empty
        else pd.DataFrame(columns=benchmark_join_columns)
    )
    combined = (
        benchmark_join.copy()
        if stage_i.empty
        else pd.concat([stage_i, benchmark_join], ignore_index=True)
    ).dropna(subset=["test_auc"])

    combined.to_csv(output_dir / "joined_results.csv", index=False)

    all_available_auc = (
        combined.groupby("method", as_index=False)
        .agg(
            mean_test_auc=("test_auc", "mean"),
            runs=("test_auc", "count"),
            datasets=("dataset", "nunique"),
            source_files=(
                "source_file",
                lambda values: "; ".join(sorted(set(values.dropna()))),
            ),
        )
    )
    all_available_auc = all_available_auc.sort_values(
        "mean_test_auc", ascending=False
    )
    all_available_auc.to_csv(output_dir / "all_available_mean_auc.csv", index=False)

    methods = sorted(combined["method"].dropna().unique().tolist())
    common_pairs = pd.DataFrame(columns=["dataset", "seed"])
    if methods:
        common_pairs = combined.loc[
            combined["method"].eq(methods[0]),
            ["dataset", "seed"],
        ].drop_duplicates()
        for method in methods[1:]:
            method_pairs = combined.loc[
                combined["method"].eq(method),
                ["dataset", "seed"],
            ].drop_duplicates()
            common_pairs = common_pairs.merge(
                method_pairs,
                on=["dataset", "seed"],
                how="inner",
            )

    paired = combined.merge(
        common_pairs,
        on=["dataset", "seed"],
        how="inner",
    )
    mean_auc = (
        paired.groupby("method", as_index=False)
        .agg(mean_test_auc=("test_auc", "mean"), paired_runs=("test_auc", "count"))
        .sort_values("mean_test_auc", ascending=False)
    )
    mean_auc["common_pairs"] = int(len(common_pairs))
    mean_auc.to_csv(output_dir / "mean_auc.csv", index=False)
    mean_auc.to_csv(output_dir / "paired_mean_auc.csv", index=False)

    all_available_per_dataset = (
        combined.groupby(
            ["dataset", "method", "source_file"],
            as_index=False,
        )["test_auc"]
        .mean()
    )
    all_available_per_dataset.to_csv(
        output_dir / "all_available_per_dataset_auc.csv",
        index=False,
    )

    per_dataset = (
        paired.groupby(["dataset", "method"], as_index=False)["test_auc"]
        .mean()
    )
    per_dataset["common_pairs"] = int(len(common_pairs))
    per_dataset.to_csv(output_dir / "per_dataset_auc.csv", index=False)
    per_dataset.to_csv(output_dir / "paired_per_dataset_auc.csv", index=False)

    pivot = per_dataset.pivot(
        index="dataset", columns="method", values="test_auc"
    )
    ranks = pivot.rank(axis=1, method="average", ascending=False)
    rank_table = (
        ranks.mean(axis=0)
        .rename("mean_rank")
        .reset_index()
        .sort_values("mean_rank")
    )
    rank_table["common_pairs"] = int(len(common_pairs))
    rank_table.to_csv(output_dir / "mean_ranks.csv", index=False)
    rank_table.to_csv(output_dir / "paired_mean_ranks.csv", index=False)

    comparisons: list[dict[str, object]] = []
    new_methods = sorted(
        set(new["method"].astype(str).tolist())
        if not new.empty
        else []
    )
    baselines = [
        "agent_plain",
        "agent_memory",
        "zoo",
        "autogluon",
        "xgboost_default",
    ]
    for method in new_methods:
        own = combined.loc[
            combined["method"].eq(method),
            ["dataset", "seed", "test_auc"],
        ].rename(columns={"test_auc": "candidate"})
        for baseline in baselines:
            other = combined.loc[
                combined["method"].eq(baseline),
                ["dataset", "seed", "test_auc"],
            ].rename(columns={"test_auc": "baseline"})
            paired = own.merge(
                other,
                on=["dataset", "seed"],
                how="inner",
            )
            wins = ties = losses = 0
            if not paired.empty:
                difference = paired["candidate"] - paired["baseline"]
                wins = int((difference > 1e-12).sum())
                ties = int((difference.abs() <= 1e-12).sum())
                losses = int((difference < -1e-12).sum())
            p_value = ""
            if len(paired) >= 2:
                try:
                    p_value = float(wilcoxon(
                        paired["candidate"],
                        paired["baseline"],
                        zero_method="wilcox",
                        alternative="two-sided",
                    ).pvalue)
                except ValueError:
                    p_value = ""
            comparisons.append(
                {
                    "method": method,
                    "baseline": baseline,
                    "paired_runs": len(paired),
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "wilcoxon_p": p_value,
                }
            )
    comparisons_frame = pd.DataFrame(comparisons)
    comparisons_frame.to_csv(output_dir / "comparisons.csv", index=False)

    benchmark_columns = [
        "dataset",
        "seed",
        "method",
        "test_auc",
        "seconds",
        "warm_start_used",
        "source_file",
        "source_row",
        "_pass_group",
        "benchmark_pass_id",
        "warm_memory_datasets",
        "warm_memory_skipped",
    ]
    available_columns = [
        column for column in benchmark_columns if column in new.columns
    ]
    benchmark = (
        new[available_columns].copy()
        if not new.empty
        else pd.DataFrame(columns=benchmark_columns)
    )
    if "warm_start_used" not in benchmark.columns:
        benchmark["warm_start_used"] = ""
    benchmark["test_auc"] = pd.to_numeric(
        benchmark["test_auc"], errors="coerce"
    )
    benchmark["seconds"] = pd.to_numeric(
        benchmark["seconds"], errors="coerce"
    )
    benchmark = benchmark.dropna(subset=["test_auc", "seconds"])

    ablation_auc_frames: list[pd.DataFrame] = []
    ablation_time_frames: list[pd.DataFrame] = []
    ablation_per_dataset_frames: list[pd.DataFrame] = []
    for variant in (
        "warm_mem7",
        "warm_mem26",
        "autopilot_warm_shuffled",
        "autopilot_warm_k2",
        "autopilot_warm_k4",
        "autopilot_planner",
    ):
        for baseline in ("autopilot", "warm_mem26"):
            if variant == baseline:
                continue
            auc_frame, time_frame, per_dataset_frame = _paired_ablation(
                benchmark,
                variant,
                baseline,
            )
            ablation_auc_frames.append(auc_frame)
            ablation_time_frames.append(time_frame)
            ablation_per_dataset_frames.append(per_dataset_frame)

    nonempty_auc_frames = [frame for frame in ablation_auc_frames if not frame.empty]
    nonempty_time_frames = [
        frame for frame in ablation_time_frames if not frame.empty
    ]
    nonempty_per_dataset_frames = [
        frame for frame in ablation_per_dataset_frames if not frame.empty
    ]
    ablation_auc = (
        pd.concat(nonempty_auc_frames, ignore_index=True)
        if nonempty_auc_frames
        else pd.DataFrame()
    )
    ablation_time = (
        pd.concat(nonempty_time_frames, ignore_index=True)
        if nonempty_time_frames
        else pd.DataFrame()
    )
    ablation_per_dataset = (
        pd.concat(nonempty_per_dataset_frames, ignore_index=True)
        if nonempty_per_dataset_frames
        else pd.DataFrame()
    )
    ablation_auc.to_csv(output_dir / "ablations.csv", index=False)
    ablation_auc.to_csv(output_dir / "direct_auc_ablations.csv", index=False)
    ablation_time.to_csv(output_dir / "time_ablations.csv", index=False)
    ablation_time.to_csv(output_dir / "direct_time_ablations.csv", index=False)
    ablation_per_dataset.to_csv(
        output_dir / "per_dataset_time.csv",
        index=False,
    )

    memory_size_auc = pd.DataFrame()
    memory_size_time = pd.DataFrame()
    memory_size_warm_usage = pd.DataFrame()
    original_names = {
        "credit-g",
        "credit-approval",
        "diabetes",
        "blood-transfusion-service-center",
        "ilpd",
        "wdbc",
        "kc1",
        "phoneme",
    }
    seven = benchmark.loc[
        benchmark["method"].eq("warm_mem7")
        & benchmark["dataset"].isin(original_names)
    ].rename(columns={
        "test_auc": "auc_seven",
        "seconds": "seconds_seven",
        "warm_start_used": "warm_used_seven",
        "source_file": "source_file_seven",
    })
    twenty_six = benchmark.loc[
        benchmark["method"].eq("warm_mem26")
        & benchmark["dataset"].isin(original_names)
    ].rename(columns={
        "test_auc": "auc_twenty_six",
        "seconds": "seconds_twenty_six",
        "warm_start_used": "warm_used_twenty_six",
        "source_file": "source_file_twenty_six",
    })
    memory_size_pairs = seven.merge(
        twenty_six,
        on=["dataset", "seed"],
        how="inner",
        suffixes=("_seven", "_twenty_six"),
    )
    if not memory_size_pairs.empty:
        auc_diff = (
            memory_size_pairs["auc_twenty_six"]
            - memory_size_pairs["auc_seven"]
        )
        time_diff = (
            memory_size_pairs["seconds_twenty_six"]
            - memory_size_pairs["seconds_seven"]
        )
        memory_size_auc = pd.DataFrame([{
            "paired_runs": len(memory_size_pairs),
            "mean_auc_difference": float(auc_diff.mean()),
            "auc_wins": int((auc_diff > 1e-12).sum()),
            "auc_ties": int((auc_diff.abs() <= 1e-12).sum()),
            "auc_losses": int((auc_diff < -1e-12).sum()),
            "auc_wilcoxon_p": _wilcoxon_p(
                memory_size_pairs["auc_twenty_six"],
                memory_size_pairs["auc_seven"],
            ),
            "seven_source_files": "; ".join(
                sorted(memory_size_pairs["source_file_seven"].unique())
            ),
            "twenty_six_source_files": "; ".join(
                sorted(memory_size_pairs["source_file_twenty_six"].unique())
            ),
        }])
        memory_size_time = pd.DataFrame([{
            "paired_runs": len(memory_size_pairs),
            "mean_time_difference": float(time_diff.mean()),
            "median_time_difference": float(time_diff.median()),
            "time_wilcoxon_p": _wilcoxon_p(
                memory_size_pairs["seconds_twenty_six"],
                memory_size_pairs["seconds_seven"],
            ),
            "timing_pass": "different passes",
        }])
        usage_rows = []
        for label, column in (
            ("warm_mem7", "warm_used_seven"),
            ("warm_mem26", "warm_used_twenty_six"),
        ):
            usage = memory_size_pairs[column].astype(str).str.lower()
            usage_rows.append({
                "condition": label,
                "paired_runs": len(memory_size_pairs),
                "warm_start_used_true": int(usage.eq("true").sum()),
                "warm_start_used_false": int(usage.eq("false").sum()),
                "warm_start_used_unknown": int(
                    len(usage) - usage.eq("true").sum() - usage.eq("false").sum()
                ),
            })
        memory_size_warm_usage = pd.DataFrame(usage_rows)
    memory_size_auc.to_csv(
        output_dir / "memory_size_auc.csv",
        index=False,
    )
    memory_size_time.to_csv(
        output_dir / "memory_size_time.csv",
        index=False,
    )
    memory_size_warm_usage.to_csv(
        output_dir / "memory_size_warm_start_usage.csv",
        index=False,
    )

    warm_count_rows: list[dict[str, object]] = []
    used_only_auc_frames: list[pd.DataFrame] = []
    used_only_time_frames: list[pd.DataFrame] = []
    warm_methods = (
        "warm_mem7",
        "warm_mem26",
        "autopilot_warm_shuffled",
        "autopilot_warm_k2",
        "autopilot_warm_k4",
    )
    for method in warm_methods:
        method_rows = benchmark.loc[benchmark["method"].eq(method)]
        used_count = int(
            method_rows["warm_start_used"]
            .astype(str)
            .str.lower()
            .eq("true")
            .sum()
        )
        not_used_count = int(
            method_rows["warm_start_used"]
            .astype(str)
            .str.lower()
            .eq("false")
            .sum()
        )
        unknown_count = int(len(method_rows) - used_count - not_used_count)
        warm_count_rows.append({
            "method": method,
            "warm_start_used_true": used_count,
            "warm_start_used_false": not_used_count,
            "warm_start_used_unknown": unknown_count,
            "deduplicated_runs": len(method_rows),
        })
    warm_counts = pd.DataFrame(warm_count_rows)
    warm_counts.to_csv(output_dir / "warm_start_used_counts.csv", index=False)

    for variant in ("autopilot_warm_k2", "autopilot_warm_k4"):
        used_variant_rows = benchmark.loc[
            benchmark["method"].eq(variant)
            & benchmark["warm_start_used"].astype(str).str.lower().eq("true"),
            ["dataset", "seed"],
        ].drop_duplicates()
        if used_variant_rows.empty:
            continue
        used_subset = benchmark.merge(
            used_variant_rows,
            on=["dataset", "seed"],
            how="inner",
        )
        for baseline in ("autopilot", "warm_mem26"):
            auc_frame, time_frame, _ = _paired_ablation(
                used_subset,
                variant,
                baseline,
            )
            if not auc_frame.empty:
                auc_frame["scope"] = "warm_start_used_only"
                used_only_auc_frames.append(auc_frame)
            if not time_frame.empty:
                time_frame["scope"] = "warm_start_used_only"
                used_only_time_frames.append(time_frame)

    used_only_auc = (
        pd.concat(used_only_auc_frames, ignore_index=True)
        if used_only_auc_frames
        else pd.DataFrame()
    )
    used_only_time = (
        pd.concat(used_only_time_frames, ignore_index=True)
        if used_only_time_frames
        else pd.DataFrame()
    )
    used_only_auc.to_csv(
        output_dir / "k2_k4_warm_used_auc_ablations.csv",
        index=False,
    )
    used_only_time.to_csv(
        output_dir / "k2_k4_warm_used_time_ablations.csv",
        index=False,
    )

    anytime_comparison_frames: list[pd.DataFrame] = []
    anytime_curves_frames: list[pd.DataFrame] = []
    variants = (
        "warm_mem7",
        "warm_mem26",
        "autopilot_warm_shuffled",
        "autopilot_warm_k2",
        "autopilot_warm_k4",
    )
    for left_method in variants:
        for right_method in ("autopilot", "warm_mem26"):
            if left_method == right_method:
                continue
            comparison, curves = _paired_anytime_from_rows(
                benchmark,
                left_method,
                right_method,
            )
            if not comparison.empty:
                comparison["scope"] = "all_runs"
                anytime_comparison_frames.append(comparison)
            if not curves.empty:
                anytime_curves_frames.append(curves)

    for left_method in ("autopilot_warm_k2", "autopilot_warm_k4"):
        for right_method in ("autopilot", "warm_mem26"):
            comparison, curves = _paired_anytime_from_rows(
                benchmark,
                left_method,
                right_method,
                True,
            )
            if not comparison.empty:
                comparison["scope"] = "warm_start_used_only"
                anytime_comparison_frames.append(comparison)
            if not curves.empty:
                anytime_curves_frames.append(curves)

    anytime_comparison = (
        pd.concat(anytime_comparison_frames, ignore_index=True)
        if anytime_comparison_frames
        else pd.DataFrame()
    )
    if not anytime_comparison.empty and "wilcoxon_p" in anytime_comparison:
        anytime_comparison["wilcoxon_p"] = pd.to_numeric(
            anytime_comparison["wilcoxon_p"], errors="coerce"
        )
        anytime_comparison["holm_wilcoxon_p"] = _holm_adjust(
            anytime_comparison,
            "wilcoxon_p",
        )
    anytime_curves = (
        pd.concat(anytime_curves_frames, ignore_index=True)
        if anytime_curves_frames
        else pd.DataFrame()
    )
    if not anytime_curves.empty:
        anytime_curves = anytime_curves.drop_duplicates(
            subset=["dataset", "seed", "method", "trials", "source_file"],
            keep="last",
        )
    anytime_comparison.to_csv(
        output_dir / "anytime_comparisons.csv",
        index=False,
    )
    anytime_curves.to_csv(
        output_dir / "anytime_curves.csv",
        index=False,
    )

    memory_anytime_comparison, memory_anytime_curves = (
        _paired_anytime_from_rows(
            benchmark.loc[benchmark["dataset"].isin(original_names)],
            "warm_mem26",
            "warm_mem7",
        )
    )
    if memory_anytime_comparison.empty:
        memory_anytime_comparison = pd.DataFrame(
            columns=[
                "trials",
                "left_method",
                "right_method",
                "paired_runs",
                "mean_difference",
                "wilcoxon_p",
                "holm_wilcoxon_p",
                "scope",
            ]
        )
    if memory_anytime_curves.empty:
        memory_anytime_curves = pd.DataFrame(
            columns=[
                "dataset",
                "seed",
                "method",
                "trials",
                "best_cv",
                "source_file",
            ]
        )
    if not memory_anytime_comparison.empty:
        memory_anytime_comparison["holm_wilcoxon_p"] = _holm_adjust(
            memory_anytime_comparison,
            "wilcoxon_p",
        )
        memory_anytime_comparison["scope"] = "original_8_7_vs_26"
    memory_anytime_comparison.to_csv(
        output_dir / "memory_size_anytime_comparisons.csv",
        index=False,
    )
    memory_anytime_curves.to_csv(
        output_dir / "memory_size_anytime_curves.csv",
        index=False,
    )
    memory_history_note = ""
    if not seven.empty and memory_anytime_comparison.empty:
        memory_history_note = "7-dataset per-run history was overwritten"
    elif seven.empty:
        memory_history_note = "No 7-dataset warm rows were provided"

    if plt is not None:
        if not per_dataset.empty:
            fig, ax = plt.subplots(figsize=(12, 6))
            for method, group in per_dataset.groupby("method"):
                ax.plot(
                    group["dataset"],
                    group["test_auc"],
                    marker="o",
                    label=method,
                )
            ax.set_xlabel("Dataset")
            ax.set_ylabel("Test ROC-AUC")
            ax.set_title("Phase 7 paired per-dataset test ROC-AUC")
            ax.tick_params(axis="x", rotation=45)
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
            fig.tight_layout()
            fig.savefig(output_dir / "per_dataset_auc.png", dpi=150)
            plt.close(fig)

        if not rank_table.empty:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(rank_table["method"], rank_table["mean_rank"])
            ax.set_xlabel("Method")
            ax.set_ylabel("Mean rank (lower is better)")
            ax.set_title(
                f"Phase 7 paired mean ranks ({len(common_pairs)} common pairs)"
            )
            ax.tick_params(axis="x", rotation=45)
            fig.tight_layout()
            fig.savefig(output_dir / "mean_rank.png", dpi=150)
            plt.close(fig)

        if not ablation_per_dataset.empty:
            for variant, group in ablation_per_dataset.groupby("variant"):
                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                axes[0].bar(
                    group["dataset"],
                    group["mean_auc_difference"],
                )
                axes[0].axhline(0, color="black", linewidth=1)
                axes[0].set_title(f"{variant} minus plain: mean AUC difference")
                axes[0].set_ylabel("AUC difference")
                axes[0].tick_params(axis="x", rotation=45)

                axes[1].bar(
                    group["dataset"],
                    group["median_time_difference"],
                )
                axes[1].axhline(0, color="black", linewidth=1)
                axes[1].set_title(
                    f"{variant} minus plain: median time difference"
                )
                axes[1].set_ylabel("Seconds difference")
                axes[1].tick_params(axis="x", rotation=45)

                fig.tight_layout()
                suffix = variant.replace("autopilot_", "")
                fig.savefig(
                    output_dir / f"{suffix}_minus_plain_differences.png",
                    dpi=150,
                )
                plt.close(fig)

        if not anytime_curves.empty:
            fig, ax = plt.subplots(figsize=(10, 5))
            for method in (
                "autopilot",
                "warm_mem7",
                "warm_mem26",
                "autopilot_warm_shuffled",
                "autopilot_warm_k2",
                "autopilot_warm_k4",
            ):
                group = anytime_curves.loc[
                    anytime_curves["method"].eq(method)
                ]
                if group.empty:
                    continue
                means = (
                    group.groupby("trials", as_index=False)["best_cv"]
                    .mean()
                    .sort_values("trials")
                )
                ax.plot(
                    means["trials"],
                    means["best_cv"],
                    marker="o",
                    label=method,
                )
            ax.set_xlabel("Tuning trials")
            ax.set_ylabel("Best paired CV ROC-AUC")
            ax.set_title("Phase 8 anytime CV curves")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / "anytime_curves.png", dpi=150)
            plt.close(fig)

        if not memory_anytime_curves.empty:
            fig, ax = plt.subplots(figsize=(10, 5))
            for method, group in memory_anytime_curves.groupby("method"):
                means = (
                    group.groupby("trials", as_index=False)["best_cv"]
                    .mean()
                    .sort_values("trials")
                )
                ax.plot(
                    means["trials"],
                    means["best_cv"],
                    marker="o",
                    label=method,
                )
            ax.set_xlabel("Tuning trials")
            ax.set_ylabel("Best paired CV ROC-AUC")
            ax.set_title("Original 8: 7-dataset vs 26-dataset warm memory")
            ax.legend()
            fig.tight_layout()
            fig.savefig(
                output_dir / "memory_size_anytime_curves.png",
                dpi=150,
            )
            plt.close(fig)

    included = int(len(new))
    completed_by_status = len(new)
    warm_plain_rows = (
        ablation_auc.loc[
            ablation_auc["variant"].eq("warm_mem26")
            & ablation_auc["baseline"].eq("autopilot"),
            "paired_runs",
        ]
        if {"variant", "baseline", "paired_runs"}.issubset(ablation_auc.columns)
        else pd.Series(dtype="int64")
    )
    warm_plain_pairs = (
        int(warm_plain_rows.iloc[0]) if not warm_plain_rows.empty else 0
    )
    source_files = sorted(new["source_file"].dropna().unique()) if not new.empty else []
    lines = [
        "# Benchmark analysis summary",
        "",
        f"- Completed benchmark runs included: **{included}**",
        f"- Completed status rows: **{completed_by_status}**",
        f"- Input result files: **{'; '.join(source_files)}**",
        f"- `warm_mem26` vs plain paired `(dataset, seed)` rows: **{warm_plain_pairs}**",
        f"- Common (dataset, seed) pairs shared by every method: **{len(common_pairs)}**",
        "",
        "## Paired mean test ROC-AUC",
        "",
        _markdown_table(mean_auc),
        "",
        "## All available runs (not paired)",
        "",
        "Warning: methods can cover different dataset sets; use the `datasets` column to assess coverage. These means are not directly comparable across methods with different coverage.",
        "",
        _markdown_table(all_available_auc),
        "",
        "### All available per-dataset mean AUC (not paired)",
        "",
        _markdown_table(all_available_per_dataset),
        "",
        "## Paired mean rank",
        "",
        _markdown_table(rank_table),
        "",
        "## Win/tie/loss and Wilcoxon signed-rank tests",
        "",
    ]
    if comparisons_frame.empty:
        lines.append("No completed Phase 7 rows were available for comparison.")
    else:
        lines.append(_markdown_table(comparisons_frame))
    lines.extend(
        [
            "",
            "## Direct ablations: variant versus plain",
            "",
            "## Warm-start usage",
            "",
            _markdown_table(warm_counts),
            "",
            "k2 and k4 runs with `warm_start_used=false` are identical to plain by design because no close stored dataset was available.",
            "",
            "## k2/k4 warm-start-used-only AUC",
            "",
            _markdown_table(used_only_auc),
            "",
            "### Paired AUC comparison",
            "",
            _markdown_table(ablation_auc),
            "",
            "### Paired runtime comparison",
            "",
            _markdown_table(ablation_time),
            "",
            "### Per-dataset differences",
            "",
            _markdown_table(ablation_per_dataset),
            "",
            "## 7-dataset vs 26-dataset warm memory (original 8)",
            "",
            _markdown_table(memory_size_auc),
            "",
            _markdown_table(memory_size_time),
            "",
            _markdown_table(memory_size_warm_usage),
            "",
            _markdown_table(memory_anytime_comparison),
            "",
            memory_history_note,
            "",
            "## Anytime curves",
            "",
            _markdown_table(anytime_comparison),
            "",
            "## Notes",
            "",
            "- The analysis joins only completed benchmark rows with the frozen Stage I CSVs.",
            "- Duplicate benchmark rows are ignored; only the latest completed `(dataset, seed, method)` row is used.",
            "- Paired mean AUC, per-dataset AUC, ranks, win/tie/loss, and Wilcoxon use only the common pairs with all methods.",
            "- Direct ablations compare warm/planner against plain only on shared `(dataset, seed)` pairs.",
            "- Warm rows from `results_ablation.csv` and `results_cc18.csv` remain separate conditions (`warm_mem7` and `warm_mem26`).",
            "- Time is labelled `same pass` only when paired rows are interleaved for the same dataset/seed in one results file; all other timing comparisons are `different passes`.",
            "- Times from different passes may differ because of machine load.",
            "- Negative time differences mean the variant was faster than plain.",
            "- Missing datasets, seeds, or methods are omitted from paired comparisons.",
            "- Higher test ROC-AUC and lower mean rank are better.",
        ]
    )
    (output_dir / "summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return {
        "included_runs": included,
        "mean_auc": mean_auc,
        "rank_table": rank_table,
        "comparisons": comparisons_frame,
        "warm_mem26_plain_pairs": warm_plain_pairs,
        "memory_size_pairs": len(memory_size_pairs),
        "memory_size_anytime_pairs": (
            int(memory_anytime_comparison["paired_runs"].max())
            if not memory_anytime_comparison.empty
            else 0
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-file",
        nargs="+",
        type=Path,
        default=[NEW_RESULTS],
        help="One or more benchmark results CSV files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )
    arguments = parser.parse_args(argv)
    results_paths = [
        path if path.is_absolute() else PROJECT_ROOT / path
        for path in arguments.results_file
    ]
    output_dir = (
        arguments.output_dir
        if arguments.output_dir.is_absolute()
        else PROJECT_ROOT / arguments.output_dir
    )
    summary = analyze(results_paths, output_dir)
    print(
        f"Wrote Phase 7 analysis for "
        f"{summary['included_runs']} completed runs to {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
