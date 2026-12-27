"""Render a self-contained, plain-English HTML report from a saved AutoPilot run."""

from __future__ import annotations

import base64
import csv
import html
import json
import math
import re
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from string import Template
from typing import Any
from xml.sax.saxutils import escape as xml_escape

HTML_TEMPLATE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title</title>
<style>
body{font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;color:#202633;
  background:#f4f6f9;margin:0}
main{max-width:1050px;margin:2rem auto;padding:0 1rem}
h1,h2{line-height:1.2}h1{font-size:2rem}h2{font-size:1.4rem;margin-top:0}
section{background:#fff;border:1px solid #dfe4eb;border-radius:10px;
  padding:1.25rem 1.5rem;margin:1rem 0;overflow-wrap:anywhere}
.selected{font-weight:600}
.warning{border-left:5px solid #b45309;background:#fff7ed;padding:.7rem 1rem;
  font-weight:600}
.muted{color:#586477}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.92rem}
th,td{text-align:left;padding:.45rem .6rem;border-bottom:1px solid #e5e9ef;
  vertical-align:top}
th{background:#f4f6f9}.badge{display:inline-block;background:#eef2ff;
  border-radius:1rem;padding:.1rem .6rem}
img.chart{max-width:100%;height:auto;display:block;margin:1rem 0}
code{overflow-wrap:anywhere}
@media print{body{background:#fff}main{max-width:none;margin:0}section{
  break-inside:avoid;box-shadow:none}}
</style>
</head>
<body><main>
<h1>$title</h1>
<p class="muted">Generated from the saved AutoPilot run artifacts.</p>
$summary
$data
$search
$explanations
$limitations
$reproducibility
</main></body></html>
"""
)

REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "limitations": {"type": "string"},
    },
    "required": ["summary", "limitations"],
    "additionalProperties": False,
}

_NUMBER_TOKEN = re.compile(
    r"(?<![\w.])([-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)(\s?%|\s+per\s?cent\b)?",
    re.IGNORECASE,
)
# Test scores on a 0-1 scale, which may also be quoted as percentages.
_RATIO_METRICS = {"roc_auc", "f1_macro", "balanced_accuracy", "r2"}
_NUMBER_WORD = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|thousand|million|billion|first|second|"
    r"third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|once|twice|"
    r"thrice|single|couple|pair|double|doubled|triple|tripled|half|"
    r"halves|quarter|quarters|dozen|dozens)\b",
    re.IGNORECASE,
)


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required AutoPilot report input not found: {path.name}")
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}.")
    return value


def _format_sig_figs(value: Any, sig: int = 4) -> Any:
    """Format floats (and float-formatted strings) to ``sig`` significant digits."""
    if isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return value
        return f"{value:.{sig}g}"
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or not re.fullmatch(
            r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?\d+[eE][-+]?\d+",
            stripped,
        ):
            return value
        try:
            number = float(stripped)
        except ValueError:
            return value
        if not math.isfinite(number):
            return value
        return f"{number:.{sig}g}"
    return value


def _round_params(value: Any, sig: int = 4) -> Any:
    """Recursively round float parameter values to ``sig`` significant digits."""
    if isinstance(value, dict):
        return {key: _round_params(item, sig) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_params(item, sig) for item in value]
    if isinstance(value, tuple):
        return [_round_params(item, sig) for item in value]
    if isinstance(value, float) and math.isfinite(value):
        return float(f"{value:.{sig}g}")
    return value


def _number(value: Any, digits: int = 4) -> str:
    if value is None:
        return "Not recorded"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _escape(value)
    if not math.isfinite(number):
        return "Not recorded"
    return f"{number:.{digits}f}"


def _section(title: str, content: str, section_id: str) -> str:
    return f'<section id="{section_id}"><h2>{_escape(title)}</h2>{content}</section>'


def _list(items: list[str], empty: str = "None recorded.") -> str:
    if not items:
        return f"<p>{_escape(empty)}</p>"
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


def _summary_warning(run: dict[str, Any]) -> str:
    warnings = []
    explanation = run.get("explanation", {})
    reliability_warning = (
        explanation.get("reliability_warning")
        if isinstance(explanation, dict)
        else None
    )
    if reliability_warning:
        warnings.append(str(reliability_warning))

    task = run.get("task")
    metric = run.get("selection_metric")
    test = run.get("test", {})
    score = test.get(metric) if isinstance(test, dict) else None
    if task == "binary" and metric == "roc_auc" and score is not None:
        try:
            auc = float(score)
        except (TypeError, ValueError):
            auc = math.nan
        if math.isfinite(auc) and auc < 0.5:
            warnings.append(
                f"The test ROC-AUC is {auc:.4f}, below 0.5; the model is no better "
                "than random guessing (0.5)."
            )
    return " ".join(warnings)


def _summary(
    run: dict[str, Any],
    dataset_name: str,
    paragraph_override: str | None = None,
    llm_note: str | None = None,
) -> str:
    task = str(run.get("task", "unknown"))
    metric = str(run.get("selection_metric", ""))
    test = run.get("test", {})
    score = test.get(metric) if isinstance(test, dict) else None
    selected = _escape(run.get("selected", "Not recorded"))
    secondary_metric = {
        "binary": "balanced_accuracy",
        "multiclass": "balanced_accuracy",
        "regression": "r2",
    }.get(task)
    secondary = test.get(secondary_metric) if secondary_metric else None

    if paragraph_override is not None:
        details = f"<p>{_escape(paragraph_override)}</p>"
    else:
        score_text = _number(score, 4)
        if task == "binary" and metric == "roc_auc" and score is not None:
            score_text = f"{float(score) * 100:.1f}%"
            sentence = (
                f"The model ranks a positive case above a negative case "
                f"{score_text} of the time (ROC-AUC)."
            )
        elif task == "multiclass" and metric == "f1_macro":
            sentence = (
                f"The model's macro F1 score is {score_text}; this gives each "
                "class equal weight when combining precision and recall."
            )
        elif task == "regression" and metric == "rmse":
            sentence = (
                f"The test root-mean-square prediction error is {score_text} "
                "target units; lower is better."
            )
        else:
            sentence = f"The test {metric or 'score'} is {score_text}."

        details = (
            f"<p>{_escape(sentence)}</p>"
            f"<p>For <strong>{_escape(dataset_name)}</strong>, the target is "
            f"<strong>{_escape(run.get('target', 'Not recorded'))}</strong> "
            f"({_escape(task)}); the selected model is "
            f"<strong>{selected}</strong>.</p>"
        )
        if task == "regression" and secondary is not None:
            target = _escape(run.get("target", "the target"))
            r2 = float(secondary)
            if r2 >= 0:
                details += (
                    f"<p>The model explains about {r2 * 100:.0f}% of the variation "
                    f"in {target} (R² {_number(r2)}).</p>"
                )
            else:
                details += (
                    f"<p>R² is {_number(r2)}, below zero, meaning the model performs "
                    f"worse than predicting the average {target} value.</p>"
                )
    if secondary is not None and task != "regression":
        details += (
            f"<p>Also reported: {_escape(secondary_metric)} "
            f"{_number(secondary)}.</p>"
        )
    if llm_note:
        details += f'<p class="muted">{_escape(llm_note)}</p>'
    warning = _summary_warning(run)
    if warning:
        details = f'<div class="warning" role="note">{_escape(warning)}</div>' + details
    return _section("Summary", details, "summary")


def web_warning(warning: str) -> str:
    """Reword implementation-facing warnings for web and report readers."""
    lowered = warning.casefold()
    match = re.search(r"Column ([\"'])(.*?)\1 predicts the target almost perfectly", warning)
    if "predicts the target almost perfectly" in lowered and match:
        column = match.group(2)
        score_match = re.search(r"\bscore ([0-9.]+)", warning)
        score_text = (
            f" (score {score_match.group(1)})"
            if score_match
            else ""
        )
        return (
            f"Column '{column}' appears to predict the target almost perfectly"
            f"{score_text}. It was excluded to reduce target leakage."
        )
    return warning


def deduplicate_run_warnings(run: dict[str, Any]) -> list[str]:
    """Deduplicate saved run warnings without dropping column-specific findings."""
    profile = run.get("dataset_report", {})
    quality = profile.get("quality_report") or {} if isinstance(profile, dict) else {}

    warnings = [
        *((run.get("warnings") or []) if isinstance(run.get("warnings"), list) else []),
        *((quality.get("warnings") or []) if isinstance(quality, dict) and isinstance(quality.get("warnings"), list) else []),
    ]
    missing_by_column: dict[str, str] = {}
    other: list[str] = []
    for warning in warnings:
        text = str(warning)
        text = web_warning(text)
        match = re.search(
            r"""Column\s+(['"])(.*?)\1\s+is\s+[^.]*\bmissing\b""",
            text,
            re.IGNORECASE,
        )
        if match:
            column = match.group(2)
            previous = missing_by_column.get(column)
            if previous is None or len(text) > len(previous):
                missing_by_column[column] = text
            continue
        if text not in other:
            other.append(text)

    deduplicated = [*missing_by_column.values(), *other]
    return deduplicated


def _quality_handling(warning: str, target: str) -> str:
    lowered = warning.casefold()
    if "missing" in lowered:
        target_quoted = target and (
            f"'{target}'" in warning or f'"{target}"' in warning
        )
        if target_quoted or "missing target" in lowered:
            return "Rows with missing target values were removed before splitting; see removal counts."
        return (
            "Missing feature values are imputed by pipeline preprocessing; "
            "the warning notes whether missing-value indicators were added."
        )
    if "duplicate" in lowered:
        return "Exact duplicate rows are removed before the train/test split; counts are below."
    if "outlier" in lowered:
        return "This is reported as a diagnostic; values are not automatically removed."
    return (
        "This is a diagnostic warning. A column is excluded only when it appears in the "
        "dropped-columns list below."
    )


def _data_section(run: dict[str, Any]) -> str:
    profile = run.get("dataset_report", {})
    quality = profile.get("quality_report") or {}
    rows = (
        f"<p>Rows received: {_escape(run.get('rows_received', 'Not recorded'))}; "
        f"training rows: {_escape(run.get('train_rows', 'Not recorded'))}; "
        f"test rows: {_escape(run.get('test_rows', 'Not recorded'))}. "
        f"Columns in the inspected table: {_escape(profile.get('n_cols', 'Not recorded'))}.</p>"
    )

    removed = run.get("rows_removed_before_split", {})
    removal_labels = {
        "empty": "Empty rows",
        "missing_target": "Missing target",
        "unreadable_target": "Unreadable target",
        "duplicates": "Exact duplicates",
        "total": "Total",
    }
    removal_rows = []
    for key, label in removal_labels.items():
        if key in removed:
            removal_rows.append(
                f"<tr><th>{_escape(label)}</th><td>{_escape(removed[key])}</td></tr>"
            )
    small_classes = removed.get("small_classes", {})
    for label, count in small_classes.items():
        removal_rows.append(
            f"<tr><th>Rows in undersized class {_escape(label)}</th>"
            f"<td>{_escape(count)}</td></tr>"
        )
    removal_table = (
        "<div class=\"scroll\"><table><tbody>"
        + "".join(removal_rows)
        + "</tbody></table></div>"
        if removal_rows
        else "<p>No row-removal details were saved.</p>"
    )

    dropped = run.get("columns_dropped", {})
    dropped_items = [
        f"<strong>{_escape(name)}</strong>: {_escape(reason)}"
        for name, reason in dropped.items()
    ]

    missing_columns = quality.get("missing_percent_by_column", {})

    warnings = deduplicate_run_warnings(run)
    warning_items = [
        f"<strong>{_escape(warning)}</strong><br>"
        f"<span class=\"muted\">Handling: "
        f"{_escape(_quality_handling(str(warning), str(run.get('target', ''))))}</span>"
        for warning in warnings
    ]

    column_rows = []
    for column in profile.get("columns", []):
        examples = column.get("examples", [])
        example_text = ", ".join(str(_format_sig_figs(value, 4)) for value in examples[:5])
        column_rows.append(
            "<tr>"
            f"<td>{_escape(column.get('name', ''))}</td>"
            f"<td>{_escape(column.get('kind', ''))}</td>"
            f"<td>{_escape(column.get('action', ''))}</td>"
            f"<td>{_escape(column.get('reason', ''))}</td>"
            f"<td>{_escape(example_text)}</td>"
            "</tr>"
        )
    columns_table = (
        "<div class=\"scroll\"><table><thead><tr>"
        "<th>Column</th><th>Detected type</th><th>Action</th><th>Reason</th>"
        "<th>Examples</th></tr></thead><tbody>"
        + "".join(column_rows)
        + "</tbody></table></div>"
        if column_rows
        else "<p>Per-column inspection details were not saved for this run.</p>"
    )

    class_counts = quality.get("class_counts") or {}
    class_distribution = ""
    if class_counts:
        class_distribution = "<h3>Target class counts</h3>" + _list(
            [
                f"{_escape(label)}: {_escape(count)}"
                for label, count in class_counts.items()
            ]
        )

    diagnostic_groups = (
        ("Constant columns", quality.get("constant_columns", [])),
        ("Near-constant columns", quality.get("near_constant_columns", [])),
        (
            "High-cardinality categorical columns",
            quality.get("high_cardinality_categorical_columns", []),
        ),
        ("ID-like columns", quality.get("id_like_columns", [])),
        ("Free-text columns", quality.get("free_text_columns", [])),
    )
    diagnostic_items = [
        f"<strong>{_escape(label)}:</strong> "
        f"{_escape(', '.join(str(name) for name in names))}. "
        "See the column action and dropped-column reason below; a diagnostic "
        "flag does not itself imply that the column was removed."
        for label, names in diagnostic_groups
        if names
    ]
    diagnostics = (
        "<h3>Additional quality flags</h3>" + _list(diagnostic_items)
        if diagnostic_items
        else ""
    )

    target_name = str(run.get("target", ""))
    missing_rows = []
    for name, percent in missing_columns.items():
        if float(percent) <= 0:
            continue
        if str(name) == target_name:
            handling = (
                "Rows with missing target values were removed before splitting; "
                "see removal counts."
            )
        else:
            handling = (
                "Missing feature values are imputed by pipeline preprocessing; "
                "the run's warning notes whether missing-value indicators were added."
            )
        missing_rows.append(
            f"<tr><td>{_escape(name)}</td><td>{_number(percent, 1)}%</td>"
            f"<td>{_escape(handling)}</td></tr>"
        )
    if missing_rows:
        diagnostics += (
            "<h4>Missing values by column</h4><div class=\"scroll\"><table>"
            "<thead><tr><th>Column</th><th>Missing</th><th>Handling</th></tr></thead><tbody>"
            + "".join(missing_rows)
            + "</tbody></table></div>"
        )

    outliers = quality.get("outliers_by_column", {})
    outlier_rows = [
        f"<tr><td>{_escape(name)}</td><td>{_escape(values.get('count', 0))}</td>"
        f"<td>{_number(values.get('percent'), 1)}%</td></tr>"
        for name, values in outliers.items()
        if int(values.get("count", 0)) > 0
    ]
    if outlier_rows:
        diagnostics += (
            "<h4>Detected IQR outliers (diagnostic; not automatically removed)</h4>"
            "<div class=\"scroll\"><table><thead><tr><th>Column</th><th>Count</th>"
            "<th>Percent</th></tr></thead><tbody>"
            + "".join(outlier_rows)
            + "</tbody></table></div>"
        )

    content = (
        rows
        + "<h3>Data-quality findings and handling</h3>"
        + _list(warning_items, "No data-quality warnings were recorded.")
        + class_distribution
        + diagnostics
        + "<h3>Rows removed before splitting</h3>"
        + removal_table
        + "<h3>Columns dropped</h3>"
        + _list(dropped_items, "No columns were dropped.")
        + "<h3>Column inspection</h3>"
        + columns_table
    )
    return _section("Data", content, "data")


def _leaderboard_table(path: Path) -> str:
    if not path.is_file():
        return "<p>Leaderboard CSV was not saved for this run.</p>"
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    if not reader.fieldnames:
        return "<p>Leaderboard CSV contains no table.</p>"
    display_columns = [
        ("rank", "Rank"),
        ("model", "Model"),
        ("stage", "Stage"),
        ("cv_mean", "CV score"),
        ("cv_std", "CV std"),
        ("test_score", "Test score"),
        ("fit_seconds", "Fit time"),
    ]

    def present(value: Any) -> bool:
        return value is not None and str(value).strip().casefold() not in {
            "",
            "nan",
            "none",
        }

    display_columns = [
        (key, label)
        for key, label in display_columns
        if any(present(row.get(key)) for row in rows)
    ]
    header_html = "".join(f"<th>{_escape(label)}</th>" for _, label in display_columns)
    rendered_rows = []
    for row in rows:
        cells = []
        for key, _ in display_columns:
            value = row.get(key)
            if not present(value):
                rendered = "—"
            elif key == "rank":
                rendered = str(int(float(value)))
            elif key in {"cv_mean", "cv_std", "test_score", "fit_seconds"}:
                rendered = f"{float(value):.4f}"
                if key == "fit_seconds":
                    rendered += " s"
            else:
                rendered = str(value)
            cells.append(f"<td>{_escape(rendered)}</td>")
        selected = str(row.get("selected", "")).casefold() in {"true", "1"}
        class_name = ' class="selected"' if selected else ""
        rendered_rows.append(f"<tr{class_name}>" + "".join(cells) + "</tr>")
    row_html = "".join(rendered_rows)
    return (
        "<div class=\"scroll\"><table><thead><tr>"
        + header_html
        + "</tr></thead><tbody>"
        + row_html
        + "</tbody></table></div>"
    )


def _planner_repeats(reliability: dict[str, Any]) -> str:
    if "duplicate_proposals" not in reliability:  # runs saved before this was recorded
        return ""
    return (
        f"<p>Duplicate proposals: {_escape(reliability['duplicate_proposals'])} of "
        f"{_escape(reliability.get('attempts', 0))} (not evaluated again); no-op rate "
        f"{_number(100 * float(reliability.get('no_op_rate', 0.0)), 1)}%.</p>"
    )


def _search_section(run: dict[str, Any], run_dir: Path) -> str:
    tuning_items = []
    for item in run.get("tuning", []):
        model = _escape(item.get("model", "unknown"))
        best_parameters = item.get("best_parameters", {})
        parameter_text = (
            "kept default settings"
            if not best_parameters
            else "best parameters "
            + f"<code>{_escape(json.dumps(_round_params(best_parameters, 4), ensure_ascii=False, default=str))}</code>"
        )
        tuning_items.append(
            f"<strong>{model}</strong>: {_escape(item.get('stopped_by', 'Not recorded'))}; "
            f"{_escape(item.get('trials', 0))} trials, "
            f"{_escape(item.get('failed_trials', 0))} failed; {parameter_text}; "
            f"{_number(item.get('seconds'), 2)} seconds; "
            f"improved: {_escape('yes' if item.get('improved') else 'no')}."
        )
    content = (
        "<h3>Leaderboard</h3>"
        + _leaderboard_table(run_dir / "leaderboard.csv")
        + "<h3>Tuning</h3>"
        + _list(tuning_items, "No tuning runs were recorded.")
        + f"<h3>Ensemble decision</h3><p>{_escape(run.get('ensemble', 'Not recorded'))}</p>"
    )

    warm = run.get("warm_start", {})
    if warm.get("enabled"):
        warm_items = []
        for item in warm.get("candidate_datasets", []):
            warm_items.append(
                f"{_escape(item.get('dataset_hash', 'dataset'))} — "
                f"distance {_number(item.get('distance'))}; "
                f"{_escape(item.get('status', 'Not recorded'))}."
            )
        content += (
            "<h3>Warm start</h3>"
            f"<p>Status: {_escape(warm.get('status', 'Not recorded'))}. "
            f"{_escape(warm.get('skip_reason', ''))}</p>"
            + _list(warm_items, "No retrieved datasets were recorded.")
        )
        suggestion_items = [
            f"{_escape(item.get('model_family', 'model'))}: "
            f"{_escape('used' if item.get('used') else 'not used')} "
            f"(source distance {_number(item.get('source_distance'))})."
            for item in warm.get("suggestions", [])
        ]
        content += "<h4>Suggestions</h4>" + _list(
            suggestion_items, "No warm-start suggestions were recorded."
        )

    planner = run.get("planner")
    if isinstance(planner, dict) and planner.get("enabled"):
        attempts = []
        for attempt in planner.get("attempts", []):
            action = json.dumps(attempt.get("action"), ensure_ascii=False, default=str)
            attempts.append(
                f"Iteration {_escape(attempt.get('iteration', ''))}: "
                f"{_escape(attempt.get('hypothesis', ''))} "
                f"<code>{_escape(action)}</code>; "
                f"{_escape(attempt.get('status', ''))}; CV "
                f"{_number(attempt.get('cv_score'))}; "
                f"{_escape('accepted' if attempt.get('accepted') else 'not accepted')}; "
                f"{_number(attempt.get('seconds'), 2)} seconds; "
                f"{_escape(attempt.get('prompt_tokens', 0))}/"
                f"{_escape(attempt.get('completion_tokens', 0))} tokens."
            )
        content += (
            "<h3>Planner</h3>"
            f"<p>Status: {_escape(planner.get('status', 'Not recorded'))}; "
            f"improved on starting pipeline: "
            f"{_escape('yes' if planner.get('improved') else 'no')} "
            f"({_escape(planner.get('selection_metric', 'metric'))} "
            f"{_number(planner.get('starting_cv_score'))} to "
            f"{_number(planner.get('final_cv_score'))}). "
            f"{_escape(planner.get('reason', ''))}</p>"
            + _planner_repeats(planner.get("reliability") or {})
            + _list(attempts, "No planner attempts were recorded.")
        )
    return _section("Model search", content, "model-search")


def _validation_chart(entries: list[dict[str, Any]]) -> str:
    reliable = [
        item for item in entries
        if item.get("reliable") and float(item.get("share_percent", 0.0)) > 0
    ][:12]
    if not reliable:
        return ""
    width = 760
    row_height = 30
    height = 24 + row_height * len(reliable)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    ]
    for index, item in enumerate(reliable):
        y = 18 + index * row_height
        label = xml_escape(str(item.get("name", "")))
        share = float(item.get("share_percent", 0.0))
        bar_width = max(0.0, min(100.0, share)) * 4.3
        elements.append(
            f'<text x="0" y="{y + 14}" font-family="sans-serif" font-size="13">'
            f"{label}</text>"
            f'<rect x="260" y="{y}" width="{bar_width:.2f}" height="18" '
            'fill="#315ea8"/>'
            f'<text x="{270 + bar_width:.2f}" y="{y + 14}" font-family="sans-serif" '
            f'font-size="13">{share:.1f}%</text>'
        )
    elements.append("</svg>")
    encoded = base64.b64encode("".join(elements).encode("utf-8")).decode("ascii")
    return (
        '<img class="chart" alt="Validation importance by original feature" '
        f'src="data:image/svg+xml;base64,{encoded}">'
    )


def _embedded_png(path: Path, label: str, alt: str) -> str:
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f'<figure><img class="chart" alt="{_escape(alt)}" '
        f'src="data:image/png;base64,{encoded}"><figcaption>{_escape(label)}</figcaption></figure>'
    )


def _explanation_section(run: dict[str, Any], run_dir: Path) -> str:
    explanation = run.get("explanation", {})
    explanation_path = run_dir / "explanations.json"
    if explanation_path.is_file():
        explanation = _read_json(explanation_path)

    if not explanation:
        content = "<p>Explanations were not generated for this run.</p>"
        content += _embedded_png(
            run_dir / "feature_importance.png",
            "Training-sample feature importance (not validation importance)",
            "Bar chart of mean absolute contribution per column",
        )
        content += _embedded_png(
            run_dir / "shap_summary.png",
            "SHAP summary plot on a training sample",
            "Beeswarm chart of SHAP values per feature",
        )
        return _section(
            "Explanations",
            content,
            "explanations",
        )

    warning = explanation.get("reliability_warning")
    summary = explanation.get("summary", "No explanation summary was recorded.")
    content = ""
    if warning:
        content += f'<p class="warning">{_escape(warning)}</p>'
    if summary and summary != warning:
        content += f"<p>{_escape(summary)}</p>"
    validation = explanation.get("validation_importance", {})
    entries = validation.get("original_columns", [])
    reliable = [
        item for item in entries
        if item.get("reliable") and float(item.get("importance", 0.0)) > 0
    ]
    if validation.get("status") == "completed" and reliable:
        feature_items = [
            f"{_escape(item.get('name', ''))}: "
            f"{_number(item.get('share_percent'), 1)}% of reliable validation importance"
            for item in reliable[:10]
        ]
        content += "<h3>Reliable validation importance</h3>" + _list(feature_items)
        content += _validation_chart(entries)
    elif validation.get("status") == "completed":
        content += (
            "<p>No reliable feature effects were identified by validation importance.</p>"
        )
    elif validation:
        content += (
            f"<p>Validation importance: {_escape(validation.get('status', 'Not recorded'))}; "
            f"{_escape(validation.get('reason', ''))}</p>"
        )

    content += _embedded_png(
        run_dir / "feature_importance.png",
        "Training-sample feature importance (not validation importance)",
        "Bar chart of mean absolute contribution per column",
    )
    content += _embedded_png(
        run_dir / "shap_summary.png",
        "SHAP summary plot on a training sample",
        "Beeswarm chart of SHAP values per feature",
    )
    return _section("Explanations", content, "explanations")


def _limitations(run: dict[str, Any], explanation: dict[str, Any]) -> str:
    items = [
        "This evaluation uses one train/test split; results can vary with a different split or seed.",
        "The selected model was chosen after comparing candidates on cross-validation, so its CV score can be optimistic.",
        "With a small training sample, estimates may be unstable; use domain review and independent validation before relying on the model.",
    ]
    warning = explanation.get("reliability_warning")
    if warning:
        items.insert(0, str(warning))
    return _section("Limitations", _list([_escape(item) for item in items]), "limitations")


def _reproducibility(run: dict[str, Any], pipeline: dict[str, Any]) -> str:
    versions = pipeline.get("versions", {})
    version_items = [
        f"{_escape(name)}: {_escape(version)}" for name, version in versions.items()
    ]
    if not version_items:
        version_items = ["Package versions were not recorded."]
    hash_value = pipeline.get("training_data_sha1", "Not recorded")
    created = pipeline.get("created_utc", "Not recorded")
    content = (
        f"<p>Seed: {_escape(run.get('seed', 'Not recorded'))}</p>"
        f"<p>Training-data hash (SHA-1): <code>{_escape(hash_value)}</code></p>"
        f"<p>Run date: {_escape(created)}</p>"
        + _list(version_items, "Package versions were not recorded.")
    )
    return _section("Reproducibility", content, "reproducibility")


def _number_facts(text: str) -> tuple[set[tuple[Decimal, bool]], set[str]]:
    """Extract ``(value, is_percent)`` pairs and spelled-out numbers from text."""
    numeric = set()
    for token, percent in _NUMBER_TOKEN.findall(text):
        try:
            numeric.add((Decimal(token.replace(",", "")), bool(percent)))
        except InvalidOperation:
            continue
    words = {word.casefold() for word in _NUMBER_WORD.findall(text)}
    # "a single split" states the same fact as "one split".
    return numeric, {"one" if word == "single" else word for word in words}


def _is_rounding_of(value: Decimal, fact: Decimal) -> bool:
    """Tell whether ``value`` is ``fact`` correctly rounded to fewer decimals.

    Whole-number facts such as row counts are never rounded, and a rounded value
    needs two significant digits, so 0.33 cannot be passed off as 0.
    """
    exponent = value.as_tuple().exponent
    if exponent > 0 or fact.as_tuple().exponent >= exponent:
        return False
    if fact == fact.to_integral_value() or len(value.as_tuple().digits) < 2:
        return False
    return any(
        fact.quantize(Decimal(1).scaleb(exponent), rounding=mode) == value
        for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN)
    )


def _unverified_numbers(text: str, facts: str, test_scores: Any) -> bool:
    """Tell whether ``text`` has a number that is neither a fact nor its rounding."""
    fact_numbers, fact_words = _number_facts(facts)
    if isinstance(test_scores, dict):
        fact_numbers |= {
            (Decimal(str(score)) * 100, True)
            for name, score in test_scores.items()
            if name in _RATIO_METRICS
            and isinstance(score, (int, float))
            and math.isfinite(score)
        }
    numbers, words = _number_facts(text)
    return not words.issubset(fact_words) or any(
        not any(
            percent == fact_percent and (value == fact or _is_rounding_of(value, fact))
            for fact, fact_percent in fact_numbers
        )
        for value, percent in numbers
    )


def _rewrite_paragraphs(
    run: dict[str, Any],
    pipeline: dict[str, Any],
    summary_text: str,
    limitations_text: str,
    client: Any | None,
) -> tuple[str, str, str]:
    facts = json.dumps(
        {
            "dataset": run.get("source_file_name"),
            "target": run.get("target"),
            "task": run.get("task"),
            "selected_model": run.get("selected"),
            "selection_metric": run.get("selection_metric"),
            "test_scores": run.get("test"),
            "train_rows": run.get("train_rows"),
            "test_rows": run.get("test_rows"),
            "template_summary": summary_text,
            "template_limitations": limitations_text,
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    try:
        if client is None:
            from src.llm import LLMClient

            client = LLMClient()
        response = client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Rewrite only the Summary and Limitations in clear, friendly English. "
                        "Use only facts in the supplied JSON. Do not add numeric claims. "
                        "If you use numbers, copy their exact numeric forms from the facts; "
                        "do not spell numbers out or change their formatting. Return JSON "
                        "matching the requested schema."
                    ),
                },
                {"role": "user", "content": facts},
            ],
            temperature=0,
            max_tokens=700,
            run_id=f"autopilot-report-{pipeline.get('training_data_sha1', 'unknown')}",
            format=REPORT_SCHEMA,
        )
        content = json.loads(response.text)
        if (
            not isinstance(content, dict)
            or set(content) != {"summary", "limitations"}
            or not all(isinstance(content[key], str) for key in content)
        ):
            raise ValueError("LLM response must contain summary and limitations strings only.")
        rewritten = content["summary"] + "\n" + content["limitations"]
        if _unverified_numbers(rewritten, facts, run.get("test")):
            return (
                summary_text,
                limitations_text,
                "The AI-written summary was not used because it contained a number "
                "that could not be verified against the results.",
            )
        cached = bool(getattr(response, "cached", False))
        cache_note = "LLM rewrite applied" + (" from cache." if cached else ".")
        return content["summary"], content["limitations"], cache_note
    except Exception:
        return (
            summary_text,
            limitations_text,
            "The AI-written summary was unavailable; the template wording is shown instead.",
        )


def build_report(
    run_dir: str | Path,
    *,
    llm_report: bool = False,
    client: Any | None = None,
) -> Path:
    """Create ``report.html`` from the JSON, CSV and image artifacts in ``run_dir``."""
    run_dir = Path(run_dir)
    run = _read_json(run_dir / "run.json")
    pipeline = _read_json(run_dir / "pipeline.json")
    dataset_name = str(run.get("source_file_name") or run_dir.name)

    explanation = run.get("explanation", {})
    explanation_path = run_dir / "explanations.json"
    if explanation_path.is_file():
        explanation = _read_json(explanation_path)
    if explanation:
        run["explanation"] = explanation

    summary_section = _summary(run, dataset_name)
    data_section = _data_section(run)
    search_section = _search_section(run, run_dir)
    explanation_section = _explanation_section(run, run_dir)

    limitations_section = _limitations(run, explanation)
    llm_status = ""
    if llm_report:
        summary_text = _summary_plain(run, dataset_name)
        limitations_text = _limitations_plain(run, explanation)
        summary_text, limitations_text, llm_status = _rewrite_paragraphs(
            run, pipeline, summary_text, limitations_text, client
        )
        summary_section = _summary(
            run, dataset_name, paragraph_override=summary_text, llm_note=llm_status
        )
        limitations_section = _section(
            "Limitations",
            _list([_escape(line) for line in limitations_text.splitlines() if line]),
            "limitations",
        )

    output = run_dir / "report.html"
    output.write_text(
        HTML_TEMPLATE.substitute(
            title=_escape(f"AutoPilot report — {dataset_name}"),
            summary=summary_section,
            data=data_section,
            search=search_section,
            explanations=explanation_section,
            limitations=limitations_section,
            reproducibility=_reproducibility(run, pipeline),
        ),
        encoding="utf-8",
    )
    llm_used = bool(llm_report and llm_status.startswith("LLM rewrite applied"))
    fallback_reason = None
    if llm_report and not llm_used:
        fallback_reason = (
            llm_status
            if llm_status.startswith("The AI-written summary")
            else "The AI-written summary was unavailable; the template wording is shown instead."
        )
    status_path = run_dir / "report_status.json"
    status_path.write_text(
        json.dumps(
            {
                "requested": bool(llm_report),
                "used": llm_used,
                "fallback_reason": fallback_reason,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return output


def _summary_plain(run: dict[str, Any], dataset_name: str) -> str:
    """Provide plain, fact-backed Summary text for optional LLM rewriting."""
    task = str(run.get("task", "unknown"))
    metric = str(run.get("selection_metric", ""))
    test = run.get("test", {})
    score = test.get(metric) if isinstance(test, dict) else None
    if task == "binary" and metric == "roc_auc" and score is not None:
        score_text = f"{float(score) * 100:.1f}%"
        score_sentence = (
            f"The model ranks a positive case above a negative case {score_text} "
            "of the time (ROC-AUC)."
        )
    elif task == "multiclass" and metric == "f1_macro":
        score_sentence = f"The macro F1 score is {_number(score)}."
    elif task == "regression" and metric == "rmse":
        score_sentence = f"The test RMSE is {_number(score)} target units."
        r2 = test.get("r2") if isinstance(test, dict) else None
        target = run.get("target", "the target")
        if r2 is not None and float(r2) >= 0:
            score_sentence += (
                f" The model explains about {float(r2) * 100:.0f}% of the "
                f"variation in {target} (R² {_number(r2)})."
            )
        elif r2 is not None:
            score_sentence += (
                f" R² is {_number(r2)}, below zero, meaning the model performs "
                f"worse than predicting the average {target} value."
            )
    else:
        score_sentence = f"The test {metric or 'score'} is {_number(score)}."
    return (
        f"{score_sentence} Dataset: {dataset_name}. Target: {run.get('target', 'Not recorded')}. "
        f"Task: {task}. Selected model: {run.get('selected', 'Not recorded')}."
    )


def _limitations_plain(run: dict[str, Any], explanation: dict[str, Any]) -> str:
    lines = [
        "This evaluation uses one train/test split; results can vary with a different split or seed.",
        "The selected model was chosen after comparing candidates on cross-validation, so its CV score can be optimistic.",
        f"The training split contains {run.get('train_rows', 'an unrecorded number of')} rows; "
        "estimates on small samples may be unstable.",
    ]
    warning = explanation.get("reliability_warning")
    if warning:
        lines.insert(0, str(warning))
    return "\n".join(lines)
