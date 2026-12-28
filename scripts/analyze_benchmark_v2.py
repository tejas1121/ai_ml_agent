"""Analyze Phase 7 benchmark rows against frozen Stage I results."""

from __future__ import annotations

import argparse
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


def analyze(results_path: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    new = _completed(results_path)
    stage_i = _load_stage_i()
    if not new.empty:
        new = new.rename(columns={"test_auc": "test_auc"}).copy()
        new["test_auc"] = pd.to_numeric(new["test_auc"], errors="coerce")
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
            "## Notes",
            "",
            "- The analysis joins only completed benchmark rows with the frozen Stage I CSVs.",
            "- Paired mean AUC, per-dataset AUC, ranks, win/tie/loss, and Wilcoxon use only the common pairs with all methods.",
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
