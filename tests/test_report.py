"""Tests for self-contained AutoPilot HTML reports."""

from __future__ import annotations

import base64
import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

import scripts.run_autopilot as cli
from src.autopilot import automl
from src.autopilot.models import ZooModel
from src.autopilot import report as report_module
from src.autopilot.report import build_report
from tests.test_models import table


@pytest.fixture(autouse=True)
def isolate_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(
        automl.autopilot_meta, "DEFAULT_MEMORY_DB", tmp_path / "autopilot_memory.db"
    )


def _saved_run(tmp_path, task: str, *, frame: pd.DataFrame | None = None):
    frame = frame if frame is not None else table(task, n=75, seed=22)
    if task == "regression":
        model = ZooModel(
            "extra_trees",
            "tree",
            ExtraTreesRegressor(n_estimators=6, random_state=4, n_jobs=1),
        )
    else:
        model = ZooModel(
            "extra_trees",
            "tree",
            ExtraTreesClassifier(n_estimators=6, random_state=4, n_jobs=1),
        )
    result = automl.run_automl(
        frame,
        "target",
        task=task,
        seed=3,
        folds=3,
        max_trials=0,
        ensemble=False,
        zoo=[model],
    )
    result.details["source_file_name"] = "example data.csv"
    run_dir = tmp_path / task
    result.save(run_dir)
    return run_dir


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_report_builds_from_saved_runs_for_each_task(tmp_path, task):
    run_dir = _saved_run(tmp_path, task)

    output = build_report(run_dir)
    report = output.read_text(encoding="utf-8")

    assert output.name == "report.html"
    assert "<!doctype html>" in report
    assert "example data.csv" in report
    assert "Model search" in report
    assert "Reproducibility" in report
    if task == "binary":
        assert "ranks a positive case above a negative case" in report
    elif task == "multiclass":
        assert "macro F1 score" in report
    else:
        assert "root-mean-square prediction error" in report


def test_near_chance_warning_is_prominent_and_importance_is_not_claimed(tmp_path):
    run_dir = _saved_run(tmp_path, "binary")
    warning = (
        "Model performance is close to chance; feature importances likely reflect noise."
    )
    explanation = {
        "status": "completed",
        "summary": "No reliable feature effects: model performance is close to chance.",
        "reliability_warning": warning,
        "validation_importance": {
            "status": "completed",
            "reliable": False,
            "reliable_features": 0,
            "original_columns": [
                {
                    "name": "noise",
                    "importance": 0.0,
                    "share_percent": 0.0,
                    "reliable": False,
                }
            ],
        },
    }
    (run_dir / "explanations.json").write_text(
        json.dumps(explanation), encoding="utf-8"
    )
    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    run_json["explanation"] = explanation
    run_json["test"]["roc_auc"] = 0.473423
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")

    report = build_report(run_dir).read_text(encoding="utf-8")

    assert report.count(warning) == 3
    summary = report.split('<section id="summary">', 1)[1].split("</section>", 1)[0]
    assert summary.index('<div class="warning"') < summary.index("<p>")
    assert "no better than random guessing (0.5)" in summary
    assert "No reliable feature effects were identified" in report
    assert "reliable validation importance" not in report.lower()


def test_report_escapes_user_data_including_column_category_and_filename(tmp_path):
    hostile = "<script>alert(1)</script>"
    frame = table("binary", n=75, seed=41)
    frame[hostile] = [
        "<img src=x onerror=alert(1)>" if index % 2 else "safe"
        for index in range(len(frame))
    ]
    run_dir = _saved_run(tmp_path, "binary", frame=frame)
    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    run_json["source_file_name"] = f"{hostile}.csv"
    run_json["warnings"].append(f"Untrusted warning: {hostile}")
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")

    report = build_report(run_dir).read_text(encoding="utf-8")

    assert hostile not in report
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in report
    assert "&lt;img src=x onerror=alert(1)&gt;" in report
    assert "<script" not in report.lower()
    assert "<img src=x" not in report.lower()


def test_html_has_no_external_resources_and_embeds_images(tmp_path):
    run_dir = _saved_run(tmp_path, "binary")
    (run_dir / "feature_importance.png").write_bytes(b"\x89PNG\r\n\x1a\nimage")

    report = build_report(run_dir).read_text(encoding="utf-8")

    assert not re.search(r"""(?:src|href)=["']https?://""", report, re.IGNORECASE)
    assert "<link " not in report.lower()
    assert "data:image/png;base64," in report


def test_llm_invented_number_falls_back_to_template_text(tmp_path):
    run_dir = _saved_run(tmp_path, "binary")

    class FakeClient:
        def chat(self, *_args, **_kwargs):
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "summary": "The model is 987.654% accurate.",
                        "limitations": "The model is useful.",
                    }
                ),
                cached=False,
            )

    report = build_report(run_dir, llm_report=True, client=FakeClient()).read_text(
        encoding="utf-8"
    )

    assert "987.654%" not in report
    assert (
        "The AI-written summary was not used because it contained a number "
        "that could not be verified against the results."
    ) in report
    assert "ranks a positive case above a negative case" in report
    status = json.loads((run_dir / "report_status.json").read_text(encoding="utf-8"))
    assert status["requested"] is True
    assert status["used"] is False
    assert "could not be verified" in status["fallback_reason"]


def test_leaderboard_uses_friendly_headers_and_rounded_values(tmp_path):
    source = tmp_path / "leaderboard.csv"
    original = (
        "rank,model,metric,secondary_metric,stage,status,cv_mean,cv_std,"
        "default_cv_mean,cv_secondary,fit_seconds,trials,selected,test_score,"
        "test_secondary,error\n"
        "1,ridge,rmse,r2,tuned,ok,0.123456,0.000078,0.111111,0.9,"
        "1.234567,5,True,0.456789,0.8,\n"
    )
    source.write_text(original, encoding="utf-8")

    table_html = report_module._leaderboard_table(source)

    assert all(
        header in table_html
        for header in (
            "<th>Rank</th>",
            "<th>Model</th>",
            "<th>Stage</th>",
            "<th>CV score</th>",
            "<th>CV std</th>",
            "<th>Test score</th>",
            "<th>Fit time</th>",
        )
    )
    assert "default_cv_mean" not in table_html
    assert "secondary_metric" not in table_html
    assert "<th>error</th>" not in table_html
    assert "0.1235" in table_html
    assert "0.0001" in table_html
    assert "0.4568" in table_html
    assert "1.2346 s" in table_html
    assert source.read_text(encoding="utf-8") == original


def test_regression_summary_explains_r2_alongside_rmse():
    summary = report_module._summary(
        {
            "task": "regression",
            "selection_metric": "rmse",
            "target": "progression",
            "selected": "ridge",
            "test": {"rmse": 58.5754, "r2": 0.3309},
        },
        "diabetes",
    )

    assert "58.5754" in summary
    assert "explains about 33% of the variation in progression" in summary


def test_missing_quality_findings_are_deduplicated_and_handled_by_type(tmp_path):
    run_dir = _saved_run(tmp_path, "binary")
    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    quality = run_json["dataset_report"]["quality_report"]
    quality["missing_percent_by_column"] = {"age": 40.0, "target": 5.0}
    age_warning = "Column 'age' is 40% missing; missing-value indicators will be added."
    target_warning = "Column 'target' is 5% missing."
    quality["warnings"].extend([age_warning, target_warning])
    run_json["warnings"].extend([age_warning, target_warning, age_warning])
    run_json["rows_removed_before_split"]["missing_target"] = 3
    run_json["rows_removed_before_split"]["total"] = 3
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")

    report = build_report(run_dir).read_text(encoding="utf-8")
    missing_section = report.split("<h4>Missing values by column</h4>", 1)[1].split(
        "</table>", 1
    )[0]

    assert "Column 'age' is 40% missing" not in report
    assert missing_section.count("<td>age</td>") == 1
    assert "Missing feature values are imputed" in missing_section
    assert "Rows with missing target values were removed" in missing_section


def test_template_report_writes_not_requested_status(tmp_path):
    run_dir = _saved_run(tmp_path, "binary")

    build_report(run_dir)

    status = json.loads((run_dir / "report_status.json").read_text(encoding="utf-8"))
    assert status == {
        "requested": False,
        "used": False,
        "fallback_reason": None,
    }


def test_web_warning_rewording_and_deduplication():
    leakage = (
        "Column 'churned_flag' predicts the target almost perfectly on its own "
        "(score 1.000). It was dropped as likely leakage; "
        "pass keep_columns=['churned_flag'] if it is a genuine feature."
    )
    run = {
        "warnings": [leakage, leakage],
        "dataset_report": {
            "quality_report": {"missing_percent_by_column": {}, "warnings": []}
        },
    }

    warnings = report_module.deduplicate_run_warnings(run)

    assert len(warnings) == 1
    assert "excluded to reduce target leakage" in warnings[0]
    assert "keep_columns" not in warnings[0]


def test_missing_warning_keeps_one_informative_age_warning():
    informative = (
        "Column 'age' is 40% missing; missing-value indicators will be added."
    )
    shorter = "Column 'age' is 40% missing."
    run = {
        "warnings": [informative, shorter],
        "dataset_report": {
            "quality_report": {
                "missing_percent_by_column": {"age": 40.0},
                "warnings": [shorter],
            }
        },
    }

    warnings = report_module.deduplicate_run_warnings(run)
    age_warnings = [warning for warning in warnings if "age" in warning and "missing" in warning]

    assert len(age_warnings) == 1
    assert age_warnings[0] == informative


def test_empty_tuning_parameters_are_reported_as_default_settings(tmp_path):
    run_dir = _saved_run(tmp_path, "binary")
    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    run_json["tuning"] = [
        {
            "model": "extra_trees",
            "stopped_by": "trial limit",
            "trials": 5,
            "failed_trials": 0,
            "seconds": 1.0,
            "improved": False,
            "best_parameters": {},
        }
    ]
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")

    report = build_report(run_dir).read_text(encoding="utf-8")

    assert "kept default settings" in report
    assert "best parameters {}" not in report


def test_no_report_skips_report_generation(monkeypatch, tmp_path):
    class FakeResult:
        details = {"warnings": [], "columns_dropped": {}}
        leaderboard = SimpleNamespace(to_text=lambda: "LEADERBOARD")

        def save(self, _folder):
            return []

    monkeypatch.setattr(cli, "load_table", lambda _path: table("binary", n=60))
    monkeypatch.setattr(cli, "run_automl", lambda *_args, **_kwargs: FakeResult())
    monkeypatch.setattr(
        cli,
        "build_report",
        lambda *_args, **_kwargs: pytest.fail("report builder should be skipped"),
    )
    output = tmp_path / "no-report"

    assert cli.main(["data.csv", "--no-report", "--out", str(output)]) == 0
    assert not (output / "report.html").exists()


def test_report_rounds_column_examples_and_tuned_parameters_to_4_sig_figs(tmp_path):
    run_dir = _saved_run(tmp_path, "binary")
    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    run_json["dataset_report"]["columns"] = [
        {
            "name": "score",
            "kind": "numeric",
            "action": "use",
            "reason": "",
            "examples": ["0.123456789", 12345.6789, "1.23456e-05", "category_a", "42"],
        }
    ]
    run_json["tuning"] = [
        {
            "model": "logistic",
            "stopped_by": "trial limit",
            "trials": 5,
            "failed_trials": 0,
            "seconds": 1.0,
            "improved": True,
            "best_parameters": {
                "C": 0.0314159265,
                "max_iter": 1000,
                "nested": {"tol": 0.0001234567},
                "penalty": "l2",
                "use_bias": True,
            },
        }
    ]
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")

    report = build_report(run_dir).read_text(encoding="utf-8")

    assert "0.1235, 1.235e+04, 1.235e-05, category_a, 42" in report
    assert "0.123456789" not in report
    assert "0.03142" in report
    assert "0.0314159265" not in report
    assert "0.0001235" in report
    assert "0.0001234567" not in report
    assert "1000" in report
    assert "true" in report


def _llm_report(tmp_path, summary, limitations="Results can vary."):
    """Build a report from the saved facts of the real diabetes run and an LLM reply."""
    run = {
        "source_file_name": "03_regression_diabetes.csv",
        "target": "progression",
        "task": "regression",
        "selected": "ridge",
        "selection_metric": "rmse",
        "test": {"rmse": 58.41113325521532, "r2": 0.334651123429221},
        "train_rows": 353,
        "test_rows": 89,
    }
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (tmp_path / "pipeline.json").write_text("{}", encoding="utf-8")
    reply = json.dumps({"summary": summary, "limitations": limitations})
    client = SimpleNamespace(
        chat=lambda *_args, **_kwargs: SimpleNamespace(text=reply, cached=False)
    )
    return build_report(tmp_path, llm_report=True, client=client).read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    "summary",
    [
        "The RMSE is 58.4.",
        "The RMSE is 58.41.",
        "The RMSE is 58.4111.",
        "The model explains 33% of the variation.",
        "The model explains 33.5 percent of the variation.",
        "R\u00b2 is 0.33.",
        "It was trained on 353 rows and tested on 89.",
        "The test scores come from a single split.",
    ],
)
def test_llm_report_accepts_facts_and_their_correct_roundings(tmp_path, summary):
    report = _llm_report(tmp_path, summary)
    assert "LLM rewrite applied" in report
    assert summary in report


@pytest.mark.parametrize(
    "summary",
    [
        "The RMSE is 58.5.",
        "The RMSE is 58.42.",
        "The error is 58.41%.",
        "The model explains 34% of the variation.",
        "R\u00b2 is 0.34.",
        "R\u00b2 is 0.",
        "It was trained on 350 rows.",
        "The model is right ninety times.",
        "The RMSE is 58.41, better than 61.2 before.",
    ],
)
def test_llm_report_rejects_invented_or_wrongly_rounded_numbers(tmp_path, summary):
    report = _llm_report(tmp_path, summary)
    assert "could not be verified against the results" in report
    assert summary not in report


def test_real_diabetes_llm_reply_is_accepted(tmp_path):
    summary = (
        "The model's test RMSE is 58.41 target units, explaining about 33% of the "
        "variation in progression (R\u00b2 0.33). The dataset used is "
        "03_regression_diabetes.csv."
    )
    limitations = (
        "The evaluation uses a single train/test split. The model was chosen based on "
        "cross-validation, which can lead to overly optimistic CV scores. The training "
        "split contains 353 rows."
    )
    assert "LLM rewrite applied" in _llm_report(tmp_path, summary, limitations)


def test_training_importance_figure_and_label_appear_once(tmp_path):
    run_dir = _saved_run(tmp_path, "regression")
    image = b"\x89PNG\r\n\x1a\nimportance"
    (run_dir / "feature_importance.png").write_bytes(image)
    report = build_report(run_dir).read_text(encoding="utf-8")

    assert report.count(base64.b64encode(image).decode("ascii")) == 1
    assert report.count("Training-sample feature importance") == 1
