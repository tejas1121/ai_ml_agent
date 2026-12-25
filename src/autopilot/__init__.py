"""AutoPilot: turn any tabular file into a clean, model-ready dataset.

Stage II extension of TabAgent. The frozen Stage I experiment modules in
``src/`` are not modified by this package.

Typical use::

    from src.autopilot import (
        build_pipeline, evaluate_pipeline, inspect_dataset, load_pipeline, load_table,
        save_pipeline, split_xy,
    )

    df = load_table("my_data.csv")
    report = inspect_dataset(df, target="churn")
    X, y, target_info = split_xy(df, report)
    pipeline = build_pipeline(report, model=some_sklearn_model)
    scores = evaluate_pipeline(pipeline, X, y, report.task)
    save_pipeline("model.joblib", pipeline.fit(X, y), report, target_info, X, y)
    predictions = load_pipeline("model.joblib").predict(new_raw_rows)
"""

from src.autopilot.inspect import (
    ColumnInfo,
    DatasetReport,
    inspect_dataset,
    load_table,
)
from src.autopilot.clean import TableCleaner, build_preprocessor, prepare_xy, split_xy
from src.autopilot.features import FeatureConfig
from src.autopilot.automl import AutoMLResult, run_automl
from src.autopilot.models import Leaderboard, model_zoo
from src.autopilot.pipeline import (
    PipelineBundle,
    build_pipeline,
    evaluate_pipeline,
    load_pipeline,
    save_pipeline,
)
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
    "AutoMLResult",
    "ColumnInfo",
    "DatasetReport",
    "FeatureConfig",
    "Leaderboard",
    "PipelineBundle",
    "QualityReport",
    "TableCleaner",
    "TargetCandidate",
    "TargetResult",
    "TaskType",
    "TaskTypeResult",
    "build_pipeline",
    "build_preprocessor",
    "build_quality_report",
    "detect_target",
    "detect_task_type",
    "evaluate_pipeline",
    "inspect_dataset",
    "load_pipeline",
    "load_table",
    "model_zoo",
    "prepare_xy",
    "run_automl",
    "save_pipeline",
    "split_xy",
]
