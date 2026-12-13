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

__all__ = [
    "ColumnInfo",
    "DatasetReport",
    "build_preprocessor",
    "inspect_dataset",
    "load_table",
    "prepare_xy",
]
