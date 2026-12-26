"""Tests for the model zoo, metrics, holdout protocol, ensemble and full run."""

from __future__ import annotations

import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score

import scripts.run_autopilot as cli
from src.autopilot import automl, tuning, inspect_dataset, load_pipeline, load_table, run_automl, split_xy
from src.autopilot.models import (
    LARGE_TABLE_ROWS,
    MACRO_F1,
    RMSE,
    ROC_AUC,
    TASK_METRICS,
    FoldData,
    Leaderboard,
    LeaderboardRow,
    ZooModel,
    average_results,
    clearly_better,
    cross_validate_model,
    model_zoo,
)
from src.autopilot.pipeline import build_pipeline, make_cv
from src.zoo import fixed_candidates

TASKS = ["binary", "multiclass", "regression"]


def table(task: str, n: int = 180, seed: int = 0) -> pd.DataFrame:
    """Small mixed table with a product signal and a many-level category."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, n))
    signal = a * b + 0.5 * a + rng.normal(0, 0.2, n)
    target = {"binary": np.where(signal > 0, "yes", "no"),
              "multiclass": np.array(["low", "mid", "top"])[np.digitize(signal, [-0.4, 0.4])],
              "regression": signal * 100}[task]
    return pd.DataFrame({"a": a, "b": b, "shop": [f"s{i}" for i in rng.integers(0, 30, n)],
                         "color": rng.choice(["red", "blue"], n), "target": target})


def small_zoo(task: str) -> list[ZooModel]:
    regression = task == "regression"
    trees = ExtraTreesRegressor if regression else ExtraTreesClassifier
    return [
        ZooModel("ridge", "linear", Ridge()) if regression else
        ZooModel("logistic_regression", "linear", LogisticRegression(max_iter=1000)),
        ZooModel("extra_trees", "tree", trees(n_estimators=15, random_state=0)),
    ]


@pytest.fixture(autouse=True)
def small_forests(monkeypatch):
    """Cap tuned forests at 20 trees: the tests check the protocol, not the scores."""
    original = tuning.suggest_parameters

    def capped(*args):
        parameters = original(*args)
        if "n_estimators" in parameters:
            parameters["n_estimators"] = 20
        return parameters
    monkeypatch.setattr(tuning, "suggest_parameters", capped)


@pytest.fixture(autouse=True)
def isolated_autopilot_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(
        automl.autopilot_meta, "DEFAULT_MEMORY_DB", tmp_path / "autopilot_memory.db"
    )


def quick_run(df, target="target", **options):
    task = options.pop("zoo_task", "binary")
    return run_automl(df, target, **{"zoo": small_zoo(task), "folds": 3, "max_trials": 0, **options})


def fold_data(task: str, folds: int = 3) -> FoldData:
    report = inspect_dataset(table(task), target="target")
    X, y, _ = split_xy(table(task), report)
    return FoldData(report, X, y, folds)


# metrics --------------------------------------------------------------------
def test_metric_for_each_task():
    names = {task: tuple(m.name for m in metrics) for task, metrics in TASK_METRICS.items()}
    assert names == {"binary": ("roc_auc", "balanced_accuracy"),
                     "multiclass": ("f1_macro", "balanced_accuracy"),
                     "regression": ("rmse", "r2")}
    assert not RMSE.higher_is_better


def test_metric_values_and_direction():
    y = np.array([0, 1, 2, 2])
    probabilities = np.eye(3)[[0, 1, 1, 2]]
    assert MACRO_F1.score(y, probabilities) == f1_score(y, [0, 1, 1, 2], average="macro")
    assert ROC_AUC.score(np.array([0, 1]), np.array([[0.9, 0.1], [0.2, 0.8]])) == 1
    assert RMSE.score(np.array([0.0, 2.0]), np.array([0.0, 0.0])) == pytest.approx(2 ** 0.5)
    assert clearly_better(0.81, 0.80, ROC_AUC) and not clearly_better(0.8005, 0.80, ROC_AUC)
    assert clearly_better(9.0, 10.0, RMSE) and not clearly_better(9.995, 10.0, RMSE)


# zoo ------------------------------------------------------------------------
@pytest.mark.parametrize("task", TASKS)
def test_every_zoo_model_fits_and_only_linear_is_scaled(task):
    data = fold_data(task)
    models = model_zoo(task)
    assert [m.name for m in models] == [
        "ridge" if task == "regression" else "logistic_regression", "random_forest", "extra_trees",
        "gradient_boosting", "xgboost", "lightgbm", "catboost"]
    assert {m.name for m in models if m.config.scale} == {models[0].name}
    X, y = data.matrices(models[1].config)[0][0], data.y[data.splits[0][0]]
    for model in models:
        if model.name == "catboost":
            model = replace(model, estimator=model.estimator.copy().set_params(iterations=20))
        fitted = clone(model.estimator).fit(X, y)
        assert len(fitted.predict(X)) == len(y)


def test_classifier_settings_match_the_v1_zoo():
    """v1 stores code strings; compare the settings written in them."""
    ours = {m.name: m.estimator for m in model_zoo("binary", seed=7)}
    for candidate in fixed_candidates(7):
        name = candidate.name.replace("_default", "")
        call = re.search(rf"{type(ours[name]).__name__}\((.*?)\)", candidate.code, re.S).group(1)
        settings = dict(re.findall(r"(\w+)=([^,\s]+)", call))
        params = ours[name].get_params()
        for key, value in settings.items():
            if key not in {"n_jobs", "thread_count"}:  # fewer threads on small machines
                assert str(params[key]) == value.strip("'\""), (name, key)


def test_large_tables_use_histogram_boosting():
    models = {m.name: m for m in model_zoo("regression", n_rows=LARGE_TABLE_ROWS + 1)}
    assert "Hist" in type(models["gradient_boosting"].estimator).__name__
    with pytest.raises(ValueError, match="task must be"):
        model_zoo("ranking")


# folds ----------------------------------------------------------------------
@pytest.mark.parametrize("task", TASKS)
def test_cached_folds_score_like_refitting_the_whole_pipeline(task):
    data = fold_data(task)
    scoring = {"binary": "roc_auc", "multiclass": "f1_macro",
               "regression": "neg_root_mean_squared_error"}[task]
    for model in small_zoo(task):
        whole = cross_val_score(build_pipeline(data.report, clone(model.estimator), model.config),
                                data.X, data.y, cv=make_cv(task, 3), scoring=scoring)
        np.testing.assert_allclose(cross_validate_model(model, data).scores, np.abs(whole))


@pytest.mark.parametrize("task", TASKS)
def test_target_based_features_never_see_the_validation_fold(task):
    """Interactions and target encoding must be chosen from fold training rows only."""
    data = fold_data(task)
    train, valid = data.splits[0]
    changed = FoldData(data.report, data.X, data.y.copy())
    changed.splits = data.splits
    changed.y[valid] = np.random.default_rng(1).permutation(data.y[valid])[::-1]
    changed.y[valid[:10]] = data.y[train[0]]
    assert not np.array_equal(changed.y, data.y)
    config = small_zoo(task)[0].config
    for before, after in zip(data.matrices(config)[0], changed.matrices(config)[0]):
        np.testing.assert_array_equal(before, after)
    # the same change does reach the folds in which those rows are training rows
    assert not np.array_equal(data.matrices(config)[1][0], changed.matrices(config)[1][0])


def test_target_based_steps_are_refitted_for_every_fold(monkeypatch):
    from src.autopilot import clean, features

    sizes: dict[str, list[int]] = {"interactions": [], "target_encoder": [], "frequency": []}

    def spy(cls, method, name):
        original = getattr(cls, method)

        def wrapper(self, X, y=None, *args, **kwargs):
            sizes[name].append(len(X))
            return original(self, X, y, *args, **kwargs)
        monkeypatch.setattr(cls, method, wrapper)

    spy(features.NumericInteractions, "fit", "interactions")
    spy(features.FrequencyEncoder, "fit", "frequency")
    spy(clean.TargetEncoder, "fit_transform", "target_encoder")
    data = fold_data("binary")
    data.matrices(small_zoo("binary")[0].config)
    expected = [len(train) for train, _ in data.splits]
    assert sizes == dict.fromkeys(sizes, expected)


# holdout --------------------------------------------------------------------
@pytest.mark.parametrize("task", TASKS)
def test_test_rows_cannot_influence_any_choice(task, monkeypatch):
    options = dict(zoo_task=task, max_trials=2, time_budget=None)
    normal = quick_run(table(task), **options)
    original = automl.holdout_split

    def corrupted(*args):
        train, test = original(*args)
        return train, test.assign(a=1e6, b=-5.0, shop="unseen", color=None)

    monkeypatch.setattr(automl, "holdout_split", corrupted)
    damaged = quick_run(table(task), **options)
    hidden = ["fit_seconds", "test_score", "test_secondary"]
    pd.testing.assert_frame_equal(normal.leaderboard.to_frame().drop(columns=hidden),
                                  damaged.leaderboard.to_frame().drop(columns=hidden))
    for key in ("selected", "selected_parameters", "cv", "columns_dropped", "ensemble"):
        assert normal.details[key] == damaged.details[key]
    assert normal.details["test"] != damaged.details["test"]


def test_test_split_is_scored_once_after_the_search(monkeypatch):
    events = []
    for name in ("holdout_split", "inspect_dataset", "tune_models", "score_on_test"):
        original = getattr(automl, name)
        monkeypatch.setattr(automl, name, lambda *a, _f=original, _n=name, **k: (
            events.append((_n, len(a[0]) if isinstance(a[0], pd.DataFrame) else None)),
            _f(*a, **k))[1])
    result = quick_run(table("binary"), max_trials=1)
    assert [name for name, _ in events] == [
        "holdout_split", "inspect_dataset", "tune_models", "score_on_test"]
    assert dict(events)["inspect_dataset"] == result.details["train_rows"] == 144
    scored = [r for r in result.leaderboard.rows if r.test_score is not None]
    assert len(scored) == 1 and scored[0].selected


def test_split_has_no_shared_rows_and_keeps_class_shares():
    df = pd.concat([table("binary"), table("binary").head(60)], ignore_index=True)
    prepared = automl.prepare_table(df, "target")
    train, test = automl.holdout_split(prepared)
    assert prepared.removed.duplicates == 60 and len(train) + len(test) == 180
    assert train.merge(test, how="inner").empty
    shares = [(part["target"] == "yes").mean() for part in (train, test)]
    assert abs(shares[0] - shares[1]) < 0.03


# removed rows ---------------------------------------------------------------
def test_every_removed_row_is_reported(tmp_path):
    df = table("multiclass", 200)
    df.loc[:2, "target"] = None
    df.loc[3:6, "target"] = "tiny"
    df.loc[7:8, "target"] = ["rare one", "rare one"]
    df = pd.concat([df, df.iloc[20:25]], ignore_index=True)
    df = df.reindex([*range(100), -1, -2, *range(100, len(df))])  # two blank rows inside
    source = tmp_path / "table.xlsx"
    df.to_excel(source, index=False)
    result = quick_run(load_table(source), zoo_task="multiclass")

    removed = result.details["rows_removed_before_split"]
    assert removed == {"empty": 2, "missing_target": 3, "unreadable_target": 0, "duplicates": 5,
                       "small_classes": {"tiny": 4, "rare one": 2}, "total": 16}
    assert result.details["rows_received"] == len(df)
    assert result.details["train_rows"] + result.details["test_rows"] == len(df) - 16
    text = result.leaderboard.to_text()
    assert "'tiny' (4 rows), 'rare one' (2 rows)" in text
    assert re.search(r"exact duplicate rows\s*: 5", text) and "Rows removed before the split: 16" in text


def test_unreadable_regression_targets_are_counted():
    df = table("regression")
    df["target"] = [f"${v:,.2f}" for v in df["target"]]
    df.loc[[1, 5], "target"] = "ask"
    result = quick_run(df, zoo_task="regression")
    assert result.details["rows_removed_before_split"]["unreadable_target"] == 2
    assert "unreadable target       : 2" in result.leaderboard.to_text()


def test_dropping_classes_can_leave_a_binary_problem_or_none():
    df = table("binary")
    df.loc[:3, "target"] = "maybe"
    prepared = automl.prepare_table(df, "target")
    assert prepared.task == "binary" and prepared.removed.small_classes == {"maybe": 4}
    df["target"] = ["only"] * 177 + ["x", "y", "z"]
    with pytest.raises(ValueError, match="Fewer than two classes(.|\n)*'x' \\(1 rows\\)"):
        automl.prepare_table(df, "target")
    with pytest.raises(ValueError, match="at least 30 are needed"):
        automl.prepare_table(table("binary", 20), "target")


# ensemble and leaderboard ---------------------------------------------------
def test_ensemble_averages_predictions():
    data = fold_data("regression")
    results = [cross_validate_model(m, data) for m in small_zoo("regression")]
    average = average_results(results, data)
    valid = data.splits[0][1]
    expected = (results[0].predictions[0] + results[1].predictions[0]) / 2
    assert average.scores[0] == pytest.approx(root_mean_squared_error(data.y[valid], expected))


@pytest.mark.parametrize("task", TASKS)
def test_selected_ensemble_is_saved_and_reloaded(task, tmp_path, monkeypatch):
    monkeypatch.setattr(automl, "clearly_better", lambda *args: True)
    df = table(task)
    result = quick_run(df, zoo_task=task)
    assert result.details["selected"].startswith("ensemble(")
    result.save(tmp_path)
    bundle = load_pipeline(tmp_path / "pipeline.joblib")
    np.testing.assert_array_equal(np.ravel(bundle.pipeline.predict(df)), result.pipeline.predict(df))
    assert set(bundle.metadata["feature_config"]) == {m.name for m in small_zoo(task)}
    if task == "regression":
        with pytest.raises(AttributeError):
            result.pipeline.predict_proba(df)
    else:
        assert set(bundle.predict(df)) <= set(df["target"])
        assert np.allclose(bundle.predict_proba(df).sum(axis=1), 1)


def test_ensemble_is_skipped_unless_clearly_better(monkeypatch):
    monkeypatch.setattr(automl, "clearly_better", lambda *args: False)
    result = quick_run(table("binary"))
    assert not result.details["selected"].startswith("ensemble")
    assert "not used" in result.details["ensemble"]


def test_leaderboard_order_and_export(tmp_path):
    board = Leaderboard("regression", [
        LeaderboardRow("bad", cv_mean=9.0, cv_std=1, cv_secondary=0.1, fit_seconds=1),
        LeaderboardRow("broken", status="failed", error="ValueError: no"),
        LeaderboardRow("good", cv_mean=2.0, cv_std=1, cv_secondary=0.9, fit_seconds=1),
    ])
    board.to_csv(tmp_path / "board.csv")
    frame = pd.read_csv(tmp_path / "board.csv")
    assert frame["model"].tolist() == ["good", "bad", "broken"] and set(frame["metric"]) == {"rmse"}
    assert "lower is better" in board.to_text() and "FAILED: ValueError: no" in board.to_text()


def test_a_failing_model_does_not_end_the_run():
    broken = ZooModel("broken", "tree", ExtraTreesClassifier(max_depth=-1))
    result = quick_run(table("binary"), zoo=[broken, *small_zoo("binary")])
    row = next(r for r in result.leaderboard.rows if r.model == "broken")
    assert row.status == "failed" and "max_depth" in row.error
    with pytest.raises(RuntimeError, match="Every model failed"):
        quick_run(table("binary"), zoo=[broken])


# end to end -----------------------------------------------------------------
@pytest.mark.parametrize("task", TASKS)
def test_run_is_reproducible_and_learns(task):
    first, second = (quick_run(table(task), zoo_task=task, max_trials=3, time_budget=None)
                     for _ in range(2))
    assert first.details["task"] == task and first.details["reproducible_from_seed"]
    for key in ("selected", "selected_parameters", "cv", "test"):
        assert first.details[key] == second.details[key]
    score = next(iter(first.details["test"].values()))
    assert score < table(task)["target"].std() if task == "regression" else score > 0.6


def test_command_line(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(automl, "model_zoo", lambda task, seed, n: small_zoo(task))
    source = tmp_path / "my table.csv"
    table("binary").to_csv(source, index=False)
    out = tmp_path / "out"
    assert cli.main([str(source), "--target", "target", "--max-trials", "2",
                     "--time-budget", "0", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "LEADERBOARD" in printed and "stopped by the TRIAL LIMIT" in printed
    output_files = {p.name for p in out.iterdir()}
    assert {
        "pipeline.joblib",
        "pipeline.json",
        "leaderboard.csv",
        "leaderboard.txt",
        "run.json",
        "explanations.json",
        "feature_importance.png",
        "report.html",
    } <= output_files
    details = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert details["search_options"]["max_trials"] == 2 and details["reproducible_from_seed"]
    with pytest.raises(SystemExit, match="frozen"):
        cli.main([str(source), "--out", str(cli.PROJECT_ROOT / "results" / "x")])
