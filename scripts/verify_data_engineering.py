"""Stress-test Phase 3 data engineering on deliberately messy tables.

Every case runs inspection, 5-fold CV with basic and with engineered features
(gradient boosting and a linear model), then export, reload and prediction on
the original raw rows. Run from the repository root; needs no network or LLM:

    .\\.venv\\Scripts\\python.exe scripts\\verify_data_engineering.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

WORKERS = 3
os.environ.setdefault("OMP_NUM_THREADS", "2")  # keep parallel cases from crowding the CPU

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_pipeline import default_model  # noqa: E402
from scripts.test_autopilot import messy_frame  # noqa: E402
from src.autopilot import (  # noqa: E402
    FeatureConfig,
    build_pipeline,
    evaluate_pipeline,
    inspect_dataset,
    load_pipeline,
    save_pipeline,
    split_xy,
)


def _binary(rng: np.random.Generator, signal: np.ndarray) -> np.ndarray:
    signal = (signal - signal.mean()) / signal.std()
    return np.where(rng.random(len(signal)) < 1 / (1 + np.exp(-2 * signal)), "yes", "no")


def seasonal_dates() -> pd.DataFrame:
    """dd/mm/yyyy text; weekends and the time between two dates drive the target."""
    rng = np.random.default_rng(0)
    start = pd.Series(pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 700, 800), "D"))
    wait = rng.integers(0, 60, 800)
    end = start + pd.to_timedelta(wait, "D")
    signal = wait / 20 + (start.dt.dayofweek >= 5) * 2
    return pd.DataFrame({"ordered": start.dt.strftime("%d/%m/%Y"), "delivered": end.dt.strftime("%d/%m/%Y"),
                         "amount": rng.normal(100, 20, 800), "target": _binary(rng, signal.to_numpy())})


def reviews() -> pd.DataFrame:
    """Free text where both the words and the shouting matter; some are blank."""
    rng = np.random.default_rng(1)
    words = "the delivery arrived item was box colour quality price support team size order".split()
    text, signal = [], []
    for _ in range(600):
        angry, bad = rng.random() < 0.4, rng.random() < 0.4
        body = " ".join(rng.choice(words, rng.integers(5, 18))) + (" broken" if bad else " fine")
        text.append((body.upper() + "!!!" if angry else body) if rng.random() > 0.08 else None)
        signal.append(angry + bad)
    return pd.DataFrame({"review": text, "stars_given": rng.integers(1, 6, 600),
                         "target": _binary(rng, np.array(signal, float))})


def ratio_regression() -> pd.DataFrame:
    """Price depends on area times rate; currency text, outliers and gaps."""
    rng = np.random.default_rng(2)
    area, rate = rng.uniform(20, 200, 700), rng.lognormal(3, 0.5, 700)
    price = area * rate * rng.lognormal(0, 0.15, 700)
    area_text = pd.Series([f"{a:,.1f}" for a in area], dtype=object)
    area_text[rng.choice(700, 60, replace=False)] = "n/a"
    rate[:5] = 1e7
    return pd.DataFrame({"area": area_text, "rate": [f"₹{r:,.2f}" for r in rate],
                         "age": rng.integers(0, 40, 700), "price": price.round(2)})


def many_categories() -> pd.DataFrame:
    """300 shops spelled inconsistently, three classes, one of them rare."""
    rng = np.random.default_rng(3)
    shop = rng.integers(0, 300, 1500)
    level = np.digitize((shop % 7) / 3 + rng.normal(0, 0.5, 1500), [0.8, 2.3])
    spelling = [f"Shop {s}" if rng.random() < 0.7 else f"SHOP {s} " for s in shop]
    return pd.DataFrame({"shop": spelling, "size": rng.choice(["S", "m", "M", "L", "?"], 1500),
                         "noise": rng.normal(size=1500), "target": np.array(["low", "mid", "high"])[level]})


def imbalanced_duplicates() -> pd.DataFrame:
    """5% positives, 15% duplicate rows, an ID, infinities and a mostly-empty column."""
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(2, 1200))
    df = pd.DataFrame({"record_id": [f"R{i:05d}" for i in range(1200)], "a": a, "b": b,
                       "mostly_empty": np.where(rng.random(1200) < 0.9, np.nan, 1.5 * a),
                       "target": (a * b + rng.normal(0, 0.4, 1200) > 1.6).astype(int)})
    df.loc[:3, "a"] = [np.inf, -np.inf, np.inf, np.nan]
    return pd.concat([df, df.sample(180, random_state=0)], ignore_index=True)


def tiny() -> pd.DataFrame:
    """Only 40 rows."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=40)
    return pd.DataFrame({"x": x, "group": rng.choice(["a", "b", "c"], 40),
                         "day": pd.date_range("2024-01-01", periods=40).astype(str),
                         "target": _binary(rng, x)})


def _sklearn(loader: Callable) -> pd.DataFrame:
    return loader(as_frame=True).frame


CASES: dict[str, tuple[Callable[[], pd.DataFrame], str]] = {
    "messy churn table": (messy_frame, "Churn"),
    "dd/mm date pairs": (seasonal_dates, "target"),
    "blank and shouted reviews": (reviews, "target"),
    "price = area x rate": (ratio_regression, "price"),
    "300 misspelled shops": (many_categories, "target"),
    "imbalanced, duplicates, inf": (imbalanced_duplicates, "target"),
    "40 rows": (tiny, "target"),
    "breast cancer (clean)": (lambda: _sklearn(load_breast_cancer), "target"),
    "wine (clean)": (lambda: _sklearn(load_wine), "target"),
    "diabetes (clean)": (lambda: _sklearn(load_diabetes), "target"),
}


def run_case(name: str) -> tuple[list[str], str]:
    """Return the table rows for one case, and its traceback if it failed."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            return _run_case(name, Path(tmp)), ""
    except Exception:  # noqa: BLE001 - every case is reported, then main exits non-zero
        return [f"| {name} | FAILED | | | | | |"], traceback.format_exc()


def _run_case(name: str, folder: Path) -> list[str]:
    make, target = CASES[name]
    df = make()
    report = inspect_dataset(df, target=target)
    X, y, info = split_xy(df, report)
    rows = []
    for family in ("tree", "linear"):
        model = default_model(report.task, family)
        engineered = FeatureConfig.for_family(family)
        means = []
        for config in (FeatureConfig.basic(scale=engineered.scale), engineered):
            scores = evaluate_pipeline(build_pipeline(report, model, config), X, y, report.task)
            metric, values = next(iter(scores.items()))
            means.append((values.mean(), values.std()))
        pipeline = build_pipeline(report, model, engineered).fit(X, y)
        path, _ = save_pipeline(folder / f"{family}.joblib", pipeline, report, info,
                                X, y, engineered)
        bundle = load_pipeline(path)
        if len(bundle.predict(df)) != len(df):
            raise AssertionError("raw prediction lost rows")
        if not np.array_equal(bundle.pipeline.predict(X), pipeline.predict(X)):
            raise AssertionError("reloaded pipeline predicts differently")
        n_out = len(pipeline.named_steps["features"].get_feature_names_out())
        (basic, b_std), (full, f_std) = means
        rows.append(f"| {name} | {family} | {metric} | {basic:.3f} ± {b_std:.3f} | "
                    f"{full:.3f} ± {f_std:.3f} | {full - basic:+.3f} | {X.shape[1]} → {n_out} |")
    return rows


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    start, failures = time.perf_counter(), 0
    print("| table | model | metric | basic | engineered | change | columns |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    errors = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for rows, error in pool.map(run_case, CASES):
            print("\n".join(rows), flush=True)
            if error:
                failures += 1
                errors.append(error)
    print("\n".join(errors), file=sys.stderr)
    print(f"\n{len(CASES) - failures}/{len(CASES)} tables passed in {time.perf_counter() - start:.0f} s")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
