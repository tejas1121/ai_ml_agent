"""AutoPilot: turn any tabular file into a clean, model-ready dataset.

Stage II extension of TabAgent. The frozen Stage I experiment modules in
``src/`` are not modified by this package.

Typical use::

    from src.autopilot import load_table, inspect_dataset, prepare_xy, build_preprocessor

    df = load_table("my_data.csv")
    report = inspect_dataset(df, target="churn")
    X, y, target_info = prepare_xy(df, report)
    preprocessor = build_preprocessor(report)
"""

from src.autopilot.inspect import (
    ColumnInfo,
    DatasetReport,
    inspect_dataset,
    load_table,
)
from src.autopilot.clean import build_preprocessor, prepare_xy
from src.autopilot.quality import QualityReport, build_quality_report
from src.autopilot.target import (
    TargetCandidate,
    TargetResult,
    TaskType,
    TaskTypeResult,
    detect_target,
    detect_task_type,
)

__all__ = [
    "ColumnInfo",
    "DatasetReport",
    "QualityReport",
    "TargetCandidate",
    "TargetResult",
    "TaskType",
    "TaskTypeResult",
    "build_preprocessor",
    "build_quality_report",
    "detect_target",
    "detect_task_type",
    "inspect_dataset",
    "load_table",
    "prepare_xy",
]
