"""The full AutoPilot run: one table in, a tested model and a leaderboard out.

Order matters here. The target and task define the problem and are found on the
whole table; then unusable rows are dropped, and the table is split. Everything
after that (column decisions, features, model choice, tuning, ensemble) sees
training rows only, and the chosen model is scored once on the test rows.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

from src.autopilot.clean import (
    RemovedRows,
    class_values,
    drop_unusable_rows,
    encode_target,
    split_xy,
)
from src.autopilot.inspect import (
    RARE_CLASS_ROWS,
    DatasetReport,
    infer_columns,
    inspect_dataset,
    normalize_frame,
    target_as_model_input,
)
from src.autopilot.models import (
    TASK_METRICS,
    CVResult,
    FoldData,
    Leaderboard,
    LeaderboardRow,
    ZooModel,
    average_results,
    clearly_better,
    cross_validate_model,
    final_pipeline,
    model_zoo,
    predict_scores,
)
from src.autopilot import meta as autopilot_meta
from src.autopilot import planner as autopilot_planner
from src.autopilot import explain as autopilot_explain
from src.autopilot.pipeline import save_pipeline
from src.autopilot.target import TargetResult, detect_target, detect_task_type
from src.autopilot.tuning import (
    TRIAL_LIMIT,
    TuningResult,
    normalize_search_parameters,
    tune_models,
    tuning_summary,
    validate_warm_start_parameters,
)

MIN_ROWS = 30
ENSEMBLE_SIZE = 3


@dataclass
class ModellingTable:
    """Usable rows, before the split, with a parsed target."""

    frame: pd.DataFrame
    target: str
    task: str
    removed: RemovedRows
    detection: TargetResult


@dataclass
class SearchResult:
    """Everything decided from the training rows."""

    report: DatasetReport
    X: pd.DataFrame
    y: np.ndarray
    target_info: dict[str, Any]
    chosen: list[ZooModel]            # one model, or several to average
    chosen_cv: CVResult
    leaderboard: Leaderboard
    tuning: list[TuningResult]
    ensemble_note: str
    meta_features: dict[str, Any]
    memory_models: list[dict[str, Any]]
    retrieved_datasets: list[dict[str, Any]]
    warm_start_suggestions: list[dict[str, Any]]
    warm_start_context: dict[str, Any]
    planner_details: dict[str, Any]
    cv_splits: list[tuple[np.ndarray, np.ndarray]]
    test_roc_auc: float | None = None


@dataclass
class AutoMLResult:
    """A finished run: the fitted pipeline, leaderboard and run details."""

    pipeline: Pipeline
    search: SearchResult
    details: dict[str, Any]
    explanations: autopilot_explain.ExplanationResult | None = None

    @property
    def leaderboard(self) -> Leaderboard:
        return self.search.leaderboard

    def save(self, folder: str | Path) -> list[Path]:
        """Write the pipeline, leaderboard and run details, replacing an earlier run."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        s = self.search
        metric, secondary = TASK_METRICS[s.report.task]
        written = list(save_pipeline(
            folder / "pipeline.joblib", self.pipeline, s.report, s.target_info, s.X, s.y,
            {m.name: m.config for m in s.chosen} if len(s.chosen) > 1 else s.chosen[0].config,
            {metric.name: s.chosen_cv.scores, secondary.name: s.chosen_cv.secondary},
        ))
        csv, text, details = (folder / n for n in ("leaderboard.csv", "leaderboard.txt", "run.json"))
        s.leaderboard.to_csv(csv)
        text.write_text(s.leaderboard.to_text() + "\n", encoding="utf-8")
        details.write_text(json.dumps(self.details, indent=2, ensure_ascii=False, default=str),
                           encoding="utf-8")
        explanation_files = []
        if self.explanations is not None:
            explanation_json = folder / "explanations.json"
            explanation_json.write_text(
                json.dumps(
                    self.explanations.data,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
                encoding="utf-8",
            )
            explanation_files.append(explanation_json)
            for name, image in self.explanations.images.items():
                image_path = folder / name
                image_path.write_bytes(image)
                explanation_files.append(image_path)
        return [*written, csv, text, details, *explanation_files]


def prepare_table(
    df: pd.DataFrame, target: str | None = None, task: str | None = None, test_size: float = 0.2
) -> ModellingTable:
    """Find the target and task, then drop and count rows that cannot be used.

    Duplicates must go before the split: a copy in both parts would let the
    test score reward memorized rows.
    """
    df = normalize_frame(df)
    infos = infer_columns(df)
    usable = [c for c in df.columns if infos[c].kind in {"numeric", "boolean", "categorical"}]
    detection = detect_target(df, user_target=target,
                              candidate_columns=usable if target is None else None)
    target = detection.target
    task = detect_task_type(df[target], user_task=task, column_kind=infos[target].kind).task_type
    labels = target_as_model_input(df[target], infos[target], task)
    if labels.notna().sum() < 0.9 * df[target].notna().sum():
        raise ValueError(f"Target {target!r} is mostly non-numeric; it cannot be a regression target.")

    # a class needs RARE_CLASS_ROWS rows left for cross-validation after the split
    min_class_rows = RARE_CLASS_ROWS
    while min_class_rows - math.ceil(min_class_rows * test_size) < RARE_CLASS_ROWS:
        min_class_rows += 1
    frame, labels, removed = drop_unusable_rows(
        df, target, labels, task, min_class_rows=min_class_rows
    )
    if len(frame) < MIN_ROWS:
        raise ValueError(f"Only {len(frame)} usable rows remain; at least {MIN_ROWS} are needed.\n"
                         + removed.to_text())
    if task != "regression":
        n_classes = labels.nunique()
        if n_classes < 2:
            raise ValueError("Fewer than two classes remain; cannot train.\n" + removed.to_text())
        if n_classes == 2:
            task = "binary"
    frame = frame.assign(**{target: labels}).reset_index(drop=True)
    return ModellingTable(frame, target, task, removed, detection)


def holdout_split(table: ModellingTable, test_size: float = 0.2,
                  seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into train and test, stratified by class for classification."""
    stratify = None if table.task == "regression" else table.frame[table.target].astype(str)
    train, test = train_test_split(table.frame, test_size=test_size, random_state=seed,
                                   stratify=stratify)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _planner_leaderboard_summary(board: Leaderboard) -> str:
    """Provide deterministic CV facts without volatile timings or test scores."""
    def score(value: float | None) -> str:
        return "-" if value is None else f"{value:.6f}"

    lines = [f"Task: {board.task}; selection metric: {board.metric.name}."]
    for row in board.ranked():
        if row.status != "ok":
            lines.append(f"{row.model}: failed ({row.error})")
            continue
        lines.append(
            f"{row.model}: stage={row.stage}, CV={score(row.cv_mean)}, "
            f"std={score(row.cv_std)}, secondary={score(row.cv_secondary)}, "
            f"trials={row.trials}, selected={row.selected}."
        )
    return "\n".join(lines)


def search_models(
    train: pd.DataFrame,
    target: str,
    task: str,
    *,
    seed: int = 0,
    folds: int = 5,
    max_trials: int = 30,
    time_budget: float | None = 300,
    tune_top: int = 3,
    ensemble: bool = True,
    drop_columns: Iterable[str] = (),
    keep_columns: Iterable[str] = (),
    zoo: list[ZooModel] | None = None,
    progress: Callable[[str], None] = lambda message: None,
    on_stage: Callable[[str], None] | None = None,
    warm_start: bool = False,
    warm_start_db_path: str | Path | None = None,
    warm_start_neighbor_k: int = 3,
    warm_start_neighbor_selection: str = "similarity",
    warm_start_neighbor_seed: int = 0,
    warm_start_max_distance: float = autopilot_meta.DEFAULT_MAX_DISTANCE,
    warm_start_near_duplicate_distance: float = (
        autopilot_meta.DEFAULT_NEAR_DUPLICATE_DISTANCE
    ),
    planner: bool = False,
    planner_iterations: int = autopilot_planner.DEFAULT_ITERATIONS,
    planner_time_budget: float | None = autopilot_planner.DEFAULT_TIME_BUDGET,
    planner_improvement_margin: float = autopilot_planner.DEFAULT_IMPROVEMENT_MARGIN,
    planner_model: str | None = None,
    planner_llm_timeout: float | None = None,
) -> SearchResult:
    """Choose a model using training rows only."""
    report = inspect_dataset(train, target=target, task=task,
                             drop_columns=drop_columns, keep_columns=keep_columns)
    X, y, target_info = split_xy(train, report)
    data = FoldData(report, X, y, folds, seed)
    metric, _ = TASK_METRICS[task]
    board = Leaderboard(task)
    meta_features = autopilot_meta.compute_meta_features(X, y, task)
    if not math.isfinite(warm_start_max_distance) or warm_start_max_distance < 0:
        raise ValueError("warm_start_max_distance must be a finite non-negative number.")
    if (
        not math.isfinite(warm_start_near_duplicate_distance)
        or warm_start_near_duplicate_distance < 0
    ):
        raise ValueError(
            "warm_start_near_duplicate_distance must be a finite non-negative number."
        )
    if planner_iterations < 0:
        raise ValueError("planner_iterations must be non-negative.")
    if planner_time_budget is not None and (
        not math.isfinite(planner_time_budget) or planner_time_budget < 0
    ):
        raise ValueError("planner_time_budget must be a finite non-negative number or None.")
    if (
        not math.isfinite(planner_improvement_margin)
        or planner_improvement_margin < 0
    ):
        raise ValueError(
            "planner_improvement_margin must be a finite non-negative number."
        )
    warm_start_context = (
        autopilot_meta.retrieve_warm_start_context(
            meta_features,
            task,
            k=warm_start_neighbor_k,
            max_distance=warm_start_max_distance,
            near_duplicate_distance=warm_start_near_duplicate_distance,
            db_path=warm_start_db_path,
            neighbor_selection=warm_start_neighbor_selection,
            neighbor_seed=warm_start_neighbor_seed,
        )
        if warm_start else {
            "candidate_count": 0,
            "reference_count": 0,
            "candidate_datasets": [],
            "retrieved_datasets": [],
            "too_far_datasets": [],
            "near_duplicate_datasets": [],
            "skip_reason": "",
            "status": "disabled",
            "max_distance": warm_start_max_distance,
            "near_duplicate_distance": warm_start_near_duplicate_distance,
        }
    )
    retrieved_datasets = warm_start_context["retrieved_datasets"]
    suggestions = (
        autopilot_meta.suggest_warm_start(
            meta_features,
            task,
            max_distance=warm_start_max_distance,
            near_duplicate_distance=warm_start_near_duplicate_distance,
            retrieval_context=warm_start_context,
            db_path=warm_start_db_path,
        )
        if warm_start else []
    )
    original_zoo = list(zoo if zoo is not None else model_zoo(task, seed, len(X)))
    zoo_models = list(original_zoo)
    suggested_order = [
        suggestion["model_family"] for suggestion in suggestions
        if suggestion["model_family"] in {model.name for model in zoo_models}
    ]
    order = {family: position for position, family in enumerate(suggested_order)}
    original_order = {model.name: position for position, model in enumerate(original_zoo)}
    zoo_models.sort(
        key=lambda model: (order.get(model.name, len(order)), original_order[model.name])
    )

    warm_start_parameters: dict[str, list[dict[str, Any]]] = {}
    for suggestion in suggestions:
        family = suggestion["model_family"]
        model = next((candidate for candidate in zoo_models if candidate.name == family), None)
        parameters = suggestion["parameters"]
        suggestion["enqueued"] = False
        suggestion["used"] = False
        suggestion["skip_reason"] = ""
        if model is None:
            suggestion["skip_reason"] = "model family is not in this run's zoo"
            continue
        if not parameters:
            suggestion["skip_reason"] = "no tuned parameters were stored"
            continue
        original_parameters = dict(parameters)
        parameters = normalize_search_parameters(
            family, model.estimator, parameters, snap=True
        )
        suggestion["parameters"] = parameters
        if parameters != original_parameters:
            suggestion["original_parameters"] = original_parameters
        valid, reason = validate_warm_start_parameters(
            family, model.estimator, parameters
        )
        if not valid:
            suggestion["validation_error"] = reason
            continue
        warm_start_parameters[family] = [
            {"suggestion_id": suggestion["suggestion_id"], "parameters": parameters}
        ]

    defaults: dict[str, CVResult] = {}
    failures: dict[str, LeaderboardRow] = {}
    if on_stage is not None:
        on_stage("model search")
    for model in zoo_models:
        try:
            defaults[model.name] = cross_validate_model(model, data)
            progress(f"{model.name}: CV {metric.name} {defaults[model.name].mean:.4f}")
        except Exception as error:  # noqa: BLE001 - one broken model must not end the run
            message = f"{type(error).__name__}: {error}".splitlines()[0]
            failures[model.name] = LeaderboardRow(model.name, status="failed", error=message)
            progress(f"{model.name}: FAILED ({message})")
    defaults = {
        model.name: defaults[model.name]
        for model in original_zoo
        if model.name in defaults
    }
    board.rows.extend(
        failures[model.name] for model in original_zoo if model.name in failures
    )
    if not defaults:
        raise RuntimeError("Every model failed:\n" + board.to_text())

    def ranked(results: Iterable[CVResult]) -> list[CVResult]:
        return sorted(results, key=lambda r: metric.best_first(r.mean))

    tuning: list[TuningResult] = []
    if max_trials > 0:
        if on_stage is not None:
            on_stage("tuning")
        top = ranked(defaults.values())[:tune_top]
        progress(f"Tuning {', '.join(r.model.name for r in top)}")
        tuning = tune_models(
            top, data, max_trials, time_budget, seed,
            warm_start_parameters={
                result.model.name: warm_start_parameters[result.model.name]
                for result in top if result.model.name in warm_start_parameters
            },
        )
    tuned = {t.model: t for t in tuning}
    completed_warm_start_ids = {
        trial["suggestion_id"]
        for result in tuning for trial in result.warm_start_trials
    }
    tuned_models = {result.model for result in tuning}
    for suggestion in suggestions:
        suggestion["enqueued"] = (
            suggestion["model_family"] in warm_start_parameters
            and suggestion["model_family"] in tuned_models
        )
        suggestion["used"] = suggestion["suggestion_id"] in completed_warm_start_ids
        if (
            not suggestion["enqueued"]
            and not suggestion["skip_reason"]
            and "validation_error" not in suggestion
        ):
            suggestion["skip_reason"] = (
                "model was not tuned (max_trials or tune_top may have excluded it)"
            )
    final = {name: tuned[name].best if name in tuned else result
             for name, result in defaults.items()}
    memory_models = [
        {
            "model_family": name,
            "cv_score": result.mean,
            "best_parameters": tuned[name].best_parameters if name in tuned else {},
        }
        for name, result in final.items()
    ]

    for name, result in final.items():
        info = tuned.get(name)
        board.rows.append(LeaderboardRow(
            name, "tuned" if info and info.improved else "default",
            cv_mean=result.mean, cv_std=result.std, default_cv_mean=defaults[name].mean,
            cv_secondary=float(np.mean(result.secondary)), fit_seconds=result.fit_seconds,
            trials=info.trials if info else 0,
        ))

    best = ranked(final.values())
    chosen, chosen_cv, note = [best[0].model], best[0], "Ensemble: not tried."
    if ensemble and len(best) >= 2:
        members = best[:ENSEMBLE_SIZE]
        average = average_results(members, data)
        board.rows.append(LeaderboardRow(
            average.model.name, "ensemble", cv_mean=average.mean, cv_std=average.std,
            cv_secondary=float(np.mean(average.secondary)), fit_seconds=average.fit_seconds,
        ))
        used = clearly_better(average.mean, best[0].mean, metric)
        if used:
            chosen, chosen_cv = [m.model for m in members], average
        note = (f"Ensemble: {'used' if used else 'not used'}; CV {metric.name} {average.mean:.4f} "
                f"against {best[0].mean:.4f} for {best[0].model.name}.")
        progress(note)
    next(r for r in board.rows if r.model == chosen_cv.model.name).selected = True
    board.tuning_summary = tuning_summary(tuning, max_trials, time_budget) + "\n" + note
    if warm_start:
        candidates_text = ", ".join(
            f"{item['dataset_hash']} (distance {item['distance']:.4f}, {item['status']})"
            for item in warm_start_context["candidate_datasets"]
        ) or "none"
        used_text = ", ".join(
            f"{item['model_family']} "
            f"({'used' if item['used'] else 'not used' + (': ' + item['skip_reason'] if item['skip_reason'] else '')})"
            for item in suggestions
        ) or "none"
        board.tuning_summary += (
            f"\nWarm-start status: {warm_start_context['status']} "
            f"(max distance {warm_start_context['max_distance']:g}, "
            f"near-duplicate distance "
            f"{warm_start_context['near_duplicate_distance']:g}; "
            f"{warm_start_context['reference_count']} distinct references)"
            f"{': ' + warm_start_context['skip_reason'] if warm_start_context['skip_reason'] else ''}.\n"
            f"Warm-start candidates: {candidates_text}.\n"
            f"Warm-start suggestions: {used_text}."
        )
    planner_details = autopilot_planner.disabled_planner_details(warm_start)
    if planner:
        if on_stage is not None:
            on_stage("planner")
        starting_cv = chosen_cv
        outcome = autopilot_planner.run_planner(
            data,
            chosen,
            chosen_cv,
            final,
            _planner_leaderboard_summary(board),
            suggestions if warm_start else [],
            warm_start_enabled=warm_start,
            iterations=planner_iterations,
            time_budget=planner_time_budget,
            improvement_margin=planner_improvement_margin,
            allow_ensemble=ensemble,
            seed=seed,
            llm_model=planner_model,
            llm_timeout=planner_llm_timeout,
            progress=progress,
        )
        chosen = outcome.models
        chosen_cv = outcome.cv
        planner_details = outcome.details
        if outcome.details["improved"]:
            for row in board.rows:
                row.selected = False
            planner_row = LeaderboardRow(
                f"planner_iteration_{outcome.accepted_iteration}",
                "planner",
                cv_mean=chosen_cv.mean,
                cv_std=chosen_cv.std,
                default_cv_mean=starting_cv.mean,
                cv_secondary=float(np.mean(chosen_cv.secondary)),
                fit_seconds=chosen_cv.fit_seconds,
                selected=True,
            )
            board.rows.append(planner_row)
        attempt_lines = []
        for attempt in planner_details["attempts"]:
            action_text = json.dumps(
                attempt["action"], ensure_ascii=False, sort_keys=True
            ) if attempt["action"] is not None else "-"
            score_text = (
                "-"
                if attempt["cv_score"] is None
                else f"{attempt['cv_score']:.4f}"
            )
            attempt_lines.append(
                f"  iter {attempt['iteration']} attempt {attempt['attempt']}"
                f"{' (repair)' if attempt['repair'] else ''}: "
                f"{attempt['hypothesis'] or '-'} | {action_text} | "
                f"{attempt['status']} | CV {score_text} | "
                f"accepted={attempt['accepted']} | {attempt['seconds']:.2f}s total "
                f"({attempt['llm_seconds']:.3f}s LLM; cached={attempt['cached']}) | "
                f"tokens={attempt['prompt_tokens']}/{attempt['completion_tokens']}"
            )
        reliability = planner_details["reliability"]
        board.tuning_summary += (
            f"\nPlanner status: {planner_details['status']}; improved on starting "
            f"pipeline: {'yes' if planner_details['improved'] else 'no'} "
            f"({planner_details['selection_metric']} {planner_details['starting_cv_score']:.4f}"
            f" -> {planner_details['final_cv_score']:.4f})."
            f"{' ' + planner_details['reason'] if planner_details['reason'] else ''}\n"
            f"Planner reliability: invalid-action rate "
            f"{reliability['invalid_action_rate']:.3f}, repair rate "
            f"{reliability['repair_rate']:.3f}, no-op rate "
            f"{reliability['no_op_rate']:.3f}, duplicate rate "
            f"{reliability['duplicate_rate']:.3f} "
            f"({reliability['invalid_actions']}/{reliability['attempts']}, "
            f"{reliability['repair_attempts']}/{reliability['attempts']}, "
            f"{reliability['no_op_candidates']}/{reliability['attempts']}, "
            f"{reliability['duplicate_proposals']}/{reliability['attempts']}).\n"
            + ("\n".join(attempt_lines) if attempt_lines else "  No planner attempts.")
        )
    return SearchResult(
        report,
        X,
        y,
        target_info,
        chosen,
        chosen_cv,
        board,
        tuning,
        note,
        meta_features,
        memory_models,
        retrieved_datasets,
        suggestions,
        warm_start_context,
        planner_details,
        data.splits,
    )


def score_on_test(pipeline: Pipeline, test: pd.DataFrame,
                  search: SearchResult) -> tuple[float, float]:
    """Score the final pipeline on the held-out rows. Called once per run."""
    report = search.report
    info = report.column(report.target)
    labels = target_as_model_input(test[report.target], info, report.task)
    if report.task == "regression":
        y = labels.to_numpy(dtype=float)
    else:
        y = encode_target(class_values(labels, info), search.target_info["classes"])
    predictions = predict_scores(pipeline, test, report.task)
    primary, secondary = TASK_METRICS[report.task]
    primary_score = float(primary.score(y, predictions))
    search.test_roc_auc = (
        primary_score
        if report.task == "binary"
        else _classification_roc_auc(report.task, y, predictions)
    )
    return primary_score, float(secondary.score(y, predictions))


def _classification_roc_auc(
    task: str, labels: np.ndarray, predictions: np.ndarray
) -> float | None:
    if task == "regression":
        return None
    try:
        if task == "binary":
            return float(roc_auc_score(labels, predictions[:, 1]))
        return float(
            roc_auc_score(
                labels, predictions, multi_class="ovr", average="weighted"
            )
        )
    except (IndexError, ValueError):
        return None


def _cv_roc_auc(search: SearchResult) -> float | None:
    if search.report.task == "regression":
        return None
    if search.report.task == "binary":
        return search.chosen_cv.mean
    scores = []
    weights = []
    for (_, valid), predictions in zip(
        search.cv_splits, search.chosen_cv.predictions
    ):
        score = _classification_roc_auc(
            search.report.task, search.y[valid], predictions
        )
        if score is None:
            return None
        scores.append(score)
        weights.append(len(valid))
    if not scores:
        return None
    return float(np.average(scores, weights=weights))


def _explanation_performance(
    search: SearchResult, test_secondary: float
) -> dict[str, dict[str, float | None]]:
    if search.report.task == "regression":
        return {
            "cv": {"r2": float(np.mean(search.chosen_cv.secondary))},
            "test": {"r2": float(test_secondary)},
        }
    return {
        "cv": {
            "roc_auc": _cv_roc_auc(search),
            "balanced_accuracy": float(np.mean(search.chosen_cv.secondary)),
        },
        "test": {
            "roc_auc": search.test_roc_auc,
            "balanced_accuracy": float(test_secondary),
        },
    }


def run_automl(
    df: pd.DataFrame,
    target: str | None = None,
    task: str | None = None,
    *,
    seed: int = 0,
    test_size: float = 0.2,
    progress: Callable[[str], None] = lambda message: None,
    on_stage: Callable[[str], None] | None = None,
    explain: bool = False,
    explain_time_budget: float | None = autopilot_explain.DEFAULT_TIME_BUDGET,
    **search_options: Any,
) -> AutoMLResult:
    """Run the whole flow. ``search_options`` are those of ``search_models``."""
    if explain_time_budget is not None and (
        not math.isfinite(explain_time_budget) or explain_time_budget < 0
    ):
        raise ValueError(
            "explain_time_budget must be a finite non-negative number or None."
        )
    notify_stage = on_stage or (lambda _stage: None)
    start = time.perf_counter()
    notify_stage("inspect")
    table = prepare_table(df, target, task, test_size)
    notify_stage("clean")
    train, test = holdout_split(table, test_size, seed)
    progress(f"Target {table.target!r} ({table.task}); {len(train)} training and "
             f"{len(test)} test rows")

    search = search_models(train, table.target, table.task, seed=seed, progress=progress,
                           on_stage=on_stage, **search_options)
    pipeline = final_pipeline(search.report, search.chosen).fit(search.X, search.y)
    test_score, test_secondary = score_on_test(pipeline, test, search)

    board = search.leaderboard
    board.removed = table.removed
    row = next(r for r in board.rows if r.selected)
    row.test_score, row.test_secondary = test_score, test_secondary
    metric, secondary = TASK_METRICS[table.task]
    memory_run_id = autopilot_meta.save_autopilot_run(
        search.meta_features, search.memory_models
    )
    quality_warnings = (
        search.report.quality_report.warnings
        if search.report.quality_report is not None
        else []
    )
    run_warnings = list(
        dict.fromkeys(
            [
                *table.detection.warnings,
                *search.report.warnings,
                *quality_warnings,
            ]
        )
    )
    explanation_result = None
    if explain:
        notify_stage("explain")
        try:
            explanation_result = autopilot_explain.explain_pipeline(
                pipeline,
                search.X,
                search.y,
                table.task,
                search.target_info["classes"],
                seed=seed,
                time_budget=explain_time_budget,
                performance=_explanation_performance(
                    search, test_secondary
                ),
                validation_pipeline=final_pipeline(search.report, search.chosen),
                cv_splits=search.cv_splits,
            )
        except Exception as error:
            explanation_result = autopilot_explain.ExplanationResult(
                {
                    "status": "skipped",
                    "reason": f"{type(error).__name__}: {error}",
                    "summary": (
                        f"Explanations skipped: {type(error).__name__}: {error}"
                    ),
                }
            )
        board.tuning_summary += "\n" + explanation_result.to_text()
    planner_enabled = bool(search_options.get("planner", False))
    recorded_search_options = {
        key: value for key, value in search_options.items() if key != "zoo"
    }
    if not planner_enabled:
        for key in (
            "planner",
            "planner_iterations",
            "planner_time_budget",
            "planner_improvement_margin",
        ):
            recorded_search_options.pop(key, None)
    details = {
        "target": table.target,
        "target_reason": table.detection.reason,
        "target_needs_confirmation": table.detection.needs_confirmation,
        "task": table.task,
        "classes": search.target_info["classes"],
        "rows_received": len(df) + int(df.attrs.get("empty_rows_dropped", 0)),
        "rows_removed_before_split": {**asdict(table.removed), "total": table.removed.total},
        "train_rows": len(train),
        "test_rows": len(test),
        "columns_dropped": {c.name: c.reason for c in search.report.dropped()},
        "dataset_report": search.report.to_dict(),
        "seed": seed,
        "test_size": test_size,
        "search_options": recorded_search_options,
        "selection_metric": metric.name,
        "selected": row.model,
        "selected_parameters": {m.name: _changed_parameters(m) for m in search.chosen},
        "cv": {metric.name: row.cv_mean, "std": row.cv_std, secondary.name: row.cv_secondary},
        "test": {metric.name: test_score, secondary.name: test_secondary},
        "tuning": [{"model": t.model, "stopped_by": t.stopped_by, "trials": t.trials,
                    "failed_trials": t.failed_trials, "seconds": round(t.seconds, 2),
                    "improved": t.improved, "best_parameters": t.best_parameters,
                    "warm_start_count": t.warm_start_count,
                    "warm_start_trials": t.warm_start_trials,
                    "trial_history": t.trial_history}
                   for t in search.tuning],
        "autopilot_memory_run_id": memory_run_id,
        "warm_start": {
            "enabled": bool(search_options.get("warm_start", False)),
            **search.warm_start_context,
            "suggestions": search.warm_start_suggestions,
        },
        "reproducible_from_seed": all(t.stopped_by == TRIAL_LIMIT for t in search.tuning),
        "ensemble": search.ensemble_note,
        "warnings": run_warnings,
        "seconds": round(time.perf_counter() - start, 1),
    }
    if planner_enabled:
        details["planner"] = search.planner_details
    if explain:
        details["explanation"] = explanation_result.data
    return AutoMLResult(pipeline, search, details, explanation_result)


def _changed_parameters(model: ZooModel) -> dict[str, Any]:
    """Settings that differ from the estimator's library defaults."""
    current = model.estimator.get_params()
    library = type(model.estimator)().get_params()
    return {k: v for k, v in current.items() if k not in library or library[k] != v}
