"""Tests for self-contained AutoPilot HTML reports."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

import scripts.run_autopilot as cli
from src.autopilot import automl
from src.autopilot.models import ZooModel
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
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")

    report = build_report(run_dir).read_text(encoding="utf-8")

    assert report.count(warning) == 2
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
    assert "LLM rewrite not applied; template wording retained" in report
    assert "ranks a positive case above a negative case" in report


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
