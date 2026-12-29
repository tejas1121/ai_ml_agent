"""Analyze Phase 7 benchmark rows against frozen Stage I results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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


def _load_stage_i() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    agent = _completed(FROZEN_DIR / "agent_results.csv")
    if not agent.empty:
        agent = agent.loc[agent["method"].isin(["plain", "memory"])].copy()
        agent["method"] = agent["method"].map(
            {"plain": "agent_plain", "memory": "agent_memory"}
        )
        frames.append(agent[["dataset", "seed", "method", "test_auc"]])

    zoo = _completed(FROZEN_DIR / "zoo_results.csv")
    if not zoo.empty:
        zoo = zoo.rename(columns={"test_auc": "test_auc"}).copy()
        zoo["method"] = "zoo"
        frames.append(zoo[["dataset", "seed", "method", "test_auc"]])

    baselines = _completed(FROZEN_DIR / "baselines.csv")
    if not baselines.empty:
        frames.append(
            baselines.loc[
                baselines["method"].isin(["xgboost_default", "autogluon"])
            ][["dataset", "seed", "method", "test_auc"]]
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["dataset", "seed", "method", "test_auc"]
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

def _paired_ablation(
    benchmark: pd.DataFrame,
    variant: str,
    baseline: str = "autopilot",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create paired AUC, time, and per-dataset ablation tables."""
    columns = ["dataset", "seed", "test_auc", "seconds"]
    left = benchmark.loc[
        benchmark["method"].eq(variant),
        columns,
    ].rename(
        columns={
            "test_auc": "variant_auc",
            "seconds": "variant_seconds",
        }
    )
    right = benchmark.loc[
        benchmark["method"].eq(baseline),
        columns,
    ].rename(
        columns={
            "test_auc": "baseline_auc",
            "seconds": "baseline_seconds",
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
    faster = int((paired["time_difference"] < -1e-12).sum())
    slower = int((paired["time_difference"] > 1e-12).sum())
    time_ties = int((paired["time_difference"].abs() <= 1e-12).sum())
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
        }]
    )

    per_dataset = (
        paired.groupby("dataset", as_index=False)
        .agg(
            paired_runs=("dataset", "size"),
            mean_auc_difference=("auc_difference", "mean"),
            mean_time_difference=("time_difference", "mean"),
            median_time_difference=("time_difference", "median"),
        )
    )
    per_dataset.insert(1, "variant", variant)
    per_dataset.insert(2, "baseline", baseline)
    return auc_table, time_table, per_dataset

def analyze(results_path: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    new = _completed(results_path)
    benchmark_dir = PROJECT_ROOT / "benchmarks" / "v2"
    extra_frames: list[pd.DataFrame] = []
    if output_dir.resolve() == benchmark_dir.resolve():
        cc18_path = benchmark_dir / "results_cc18.csv"
        cc18 = _completed(cc18_path)
        if not cc18.empty:
            cc18 = cc18.copy()
            cc18["test_auc"] = pd.to_numeric(cc18["test_auc"], errors="coerce")
            if "seconds" in cc18.columns:
                cc18["seconds"] = pd.to_numeric(cc18["seconds"], errors="coerce")
            extra_frames.append(cc18)
    if output_dir.resolve() == benchmark_dir.resolve():
        ablation_path = benchmark_dir / "results_ablation.csv"
    else:
        ablation_path = output_dir / "results_ablation.csv"
    ablation = _completed(ablation_path)
    if not ablation.empty:
        ablation = ablation.copy()
        ablation["test_auc"] = pd.to_numeric(
            ablation["test_auc"], errors="coerce"
        )
        if "seconds" in ablation.columns:
            ablation["seconds"] = pd.to_numeric(
                ablation["seconds"], errors="coerce"
            )
        benchmark_rows = pd.concat(
            [new, ablation, *extra_frames],
            ignore_index=True,
        )
        benchmark_rows = benchmark_rows.drop_duplicates(
            subset=["dataset", "seed", "method"],
            keep="last",
        )
        new = benchmark_rows
    elif extra_frames:
        benchmark_rows = pd.concat(
            [new, *extra_frames],
            ignore_index=True,
        ).drop_duplicates(
            subset=["dataset", "seed", "method"],
            keep="last",
        )
        new = benchmark_rows
    stage_i = _load_stage_i()
    if not new.empty:
        new = new.rename(columns={"test_auc": "test_auc"}).copy()
        new["test_auc"] = pd.to_numeric(new["test_auc"], errors="coerce")
        if "seconds" in new.columns:
            new["seconds"] = pd.to_numeric(new["seconds"], errors="coerce")
    combined = pd.concat(
        [
            stage_i,
            new[["dataset", "seed", "method", "test_auc"]]
            if not new.empty
            else pd.DataFrame(columns=["dataset", "seed", "method", "test_auc"]),
        ],
        ignore_index=True,
    ).dropna(subset=["test_auc"])

    combined.to_csv(output_dir / "joined_results.csv", index=False)

    all_available_auc = (
        combined.groupby("method", as_index=False)
        .agg(mean_test_auc=("test_auc", "mean"), runs=("test_auc", "count"))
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
        combined.groupby(["dataset", "method"], as_index=False)["test_auc"]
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
        "autopilot_warm",
        "autopilot_warm_shuffled",
        "autopilot_warm_k2",
        "autopilot_warm_k4",
        "autopilot_planner",
    ):
        for baseline in ("autopilot", "autopilot_warm"):
            if variant == "autopilot_warm" and baseline == "autopilot_warm":
                continue
            auc_frame, time_frame, per_dataset_frame = _paired_ablation(
                benchmark,
                variant,
                baseline,
            )
            ablation_auc_frames.append(auc_frame)
            ablation_time_frames.append(time_frame)
            ablation_per_dataset_frames.append(per_dataset_frame)

    ablation_auc = pd.concat(
        ablation_auc_frames,
        ignore_index=True,
    ) if ablation_auc_frames else pd.DataFrame()
    ablation_time = pd.concat(
        ablation_time_frames,
        ignore_index=True,
    ) if ablation_time_frames else pd.DataFrame()
    ablation_per_dataset = pd.concat(
        ablation_per_dataset_frames,
        ignore_index=True,
    ) if ablation_per_dataset_frames else pd.DataFrame()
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
    if output_dir.resolve() == benchmark_dir.resolve():
        ablation_raw = _completed(
            benchmark_dir / "results_ablation.csv"
        )
        cc18_raw = _completed(
            benchmark_dir / "results_cc18.csv"
        )
        original_names = set(
            _load_configured_original_names()
        ) if False else {
            "credit-g",
            "credit-approval",
            "diabetes",
            "blood-transfusion-service-center",
            "ilpd",
            "wdbc",
            "kc1",
            "phoneme",
        }
        if not ablation_raw.empty and not cc18_raw.empty:
            seven = ablation_raw.loc[
                ablation_raw["method"].eq("autopilot_warm")
                & ablation_raw["dataset"].isin(original_names),
                ["dataset", "seed", "test_auc", "seconds"],
            ].rename(columns={
                "test_auc": "variant_auc",
                "seconds": "variant_seconds",
            })
            twenty_six = cc18_raw.loc[
                cc18_raw["method"].eq("autopilot_warm")
                & cc18_raw["dataset"].isin(original_names),
                ["dataset", "seed", "test_auc", "seconds"],
            ].rename(columns={
                "test_auc": "variant_auc",
                "seconds": "variant_seconds",
            })
            paired = seven.merge(
                twenty_six,
                on=["dataset", "seed"],
                suffixes=("_seven", "_twenty_six"),
                how="inner",
            )
            if not paired.empty:
                auc_diff = (
                    paired["variant_auc_twenty_six"]
                    - paired["variant_auc_seven"]
                )
                time_diff = (
                    paired["variant_seconds_twenty_six"]
                    - paired["variant_seconds_seven"]
                )
                memory_size_auc = pd.DataFrame([{
                    "paired_runs": len(paired),
                    "mean_auc_difference": float(auc_diff.mean()),
                    "auc_wins": int((auc_diff > 1e-12).sum()),
                    "auc_ties": int((auc_diff.abs() <= 1e-12).sum()),
                    "auc_losses": int((auc_diff < -1e-12).sum()),
                    "auc_wilcoxon_p": _wilcoxon_p(
                        paired["variant_auc_twenty_six"],
                        paired["variant_auc_seven"],
                    ),
                }])
                memory_size_time = pd.DataFrame([{
                    "paired_runs": len(paired),
                    "mean_time_difference": float(time_diff.mean()),
                    "median_time_difference": float(time_diff.median()),
                    "time_wilcoxon_p": _wilcoxon_p(
                        paired["variant_seconds_twenty_six"],
                        paired["variant_seconds_seven"],
                    ),
                }])
    memory_size_auc.to_csv(
        output_dir / "memory_size_auc.csv",
        index=False,
    )
    memory_size_time.to_csv(
        output_dir / "memory_size_time.csv",
        index=False,
    )

    warm_count_rows: list[dict[str, object]] = []
    used_only_auc_frames: list[pd.DataFrame] = []
    used_only_time_frames: list[pd.DataFrame] = []
    warm_methods = (
        "autopilot_warm",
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
        for baseline in ("autopilot", "autopilot_warm"):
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

    benchmark_root = PROJECT_ROOT / "benchmarks" / "v2"
    anytime_comparison_frames: list[pd.DataFrame] = []
    anytime_curves_frames: list[pd.DataFrame] = []
    variants = (
        "autopilot_warm",
        "autopilot_warm_shuffled",
        "autopilot_warm_k2",
        "autopilot_warm_k4",
    )
    for left_method in variants:
        for right_method in ("autopilot", "autopilot_warm"):
            if left_method == "autopilot_warm" and right_method == "autopilot_warm":
                continue
            comparison, curves = _paired_anytime(
                benchmark_root,
                left_method,
                right_method,
                False,
            )
            if not comparison.empty:
                comparison["scope"] = "all_runs"
                anytime_comparison_frames.append(comparison)
            anytime_curves_frames.append(curves)

    for left_method in ("autopilot_warm_k2", "autopilot_warm_k4"):
        for right_method in ("autopilot", "autopilot_warm"):
            comparison, curves = _paired_anytime(
                benchmark_root,
                left_method,
                right_method,
                True,
            )
            if not comparison.empty:
                comparison["scope"] = "warm_start_used_only"
                anytime_comparison_frames.append(comparison)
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
    anytime_comparison.to_csv(
        output_dir / "anytime_comparisons.csv",
        index=False,
    )
    anytime_curves.to_csv(
        output_dir / "anytime_curves.csv",
        index=False,
    )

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
                "autopilot_warm",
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

    included = int(len(new))
    completed_by_status = len(new)
    lines = [
        "# Phase 7 benchmark summary",
        "",
        f"- Completed benchmark runs included: **{included}**",
        f"- Completed status rows: **{completed_by_status}**",
        f"- Common (dataset, seed) pairs shared by every method: **{len(common_pairs)}**",
        "",
        "## Paired mean test ROC-AUC",
        "",
        _markdown_table(mean_auc),
        "",
        "## All available runs (not paired)",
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
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-file",
        type=Path,
        default=NEW_RESULTS,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )
    arguments = parser.parse_args(argv)
    results_path = (
        arguments.results_file
        if arguments.results_file.is_absolute()
        else PROJECT_ROOT / arguments.results_file
    )
    output_dir = (
        arguments.output_dir
        if arguments.output_dir.is_absolute()
        else PROJECT_ROOT / arguments.output_dir
    )
    summary = analyze(results_path, output_dir)
    print(
        f"Wrote Phase 7 analysis for "
        f"{summary['included_runs']} completed runs to {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
