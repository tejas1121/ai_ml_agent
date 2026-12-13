"""Offline tests for src.autopilot (no network, no LLM).

Run from the repository root:
    .\\.venv\\Scripts\\python.exe scripts\\test_autopilot.py
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.autopilot import build_preprocessor, inspect_dataset, load_table, prepare_xy  # noqa: E402


def messy_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """A deliberately dirty customer-churn table."""
    rng = np.random.default_rng(seed)
    income = rng.normal(50_000, 15_000, n).round(0)
    age = rng.integers(18, 80, n).astype(float)
    tenure = rng.integers(0, 72, n)
    plan = rng.choice(["Basic", "basic ", "Premium", "Gold", "?"], n, p=[0.3, 0.1, 0.3, 0.25, 0.05])
    city = rng.choice([f"City{i}" for i in range(60)], n)
    logit = -1.5 + 0.04 * (40 - tenure) / 10 + (plan == "Basic") * 0.8 + rng.normal(0, 0.5, n)
    churn = np.where(logit + rng.normal(0, 1, n) > 0, "Yes", "No")
    df = pd.DataFrame({
        "CustomerID": np.arange(1000, 1000 + n),
        "Signup Date": pd.date_range("2020-01-01", periods=n, freq="D").strftime("%d/%m/%Y"),
        "Income": [f"${v:,.0f}" for v in income],
        "Age": age,
        "Tenure": tenure,
        "Plan": plan,
        "City": city,
        "Has Card": rng.choice(["yes", "no", "Yes ", "NO"], n),
        "Feedback": rng.choice([
            "The service was very slow and support never answered my calls",
            "Great value for money and the app works well for me",
            "Average experience, nothing special but no big problems",
            "I am thinking of switching because prices keep going up",
        ], n),
        "Country": "India",
        "Notes": np.nan,
        "Churn": churn,
    })
    df["Churn Flag"] = (df["Churn"] == "Yes").astype(int)          # leakage
    df.loc[rng.choice(n, 30, replace=False), "Age"] = np.nan        # missing values
    df.loc[rng.choice(n, 5, replace=False), "Churn"] = "NA"         # missing target
    df = pd.concat([df, df.iloc[:7]], ignore_index=True)            # duplicates
    return df


def test_messy_inspection():
    r = inspect_dataset(messy_frame(), target="Churn")
    kinds = {c.name: (c.kind, c.action) for c in r.columns}
    assert r.task == "binary", r.task
    assert kinds["CustomerID"] == ("id", "drop"), kinds["CustomerID"]
    assert kinds["Country"] == ("constant", "drop")
    assert kinds["Notes"] == ("empty", "drop")
    assert kinds["Income"] == ("numeric", "use") and r.column("Income").needs_numeric_parse
    assert kinds["Signup Date"][0] == "datetime", kinds["Signup Date"]
    assert kinds["Has Card"] == ("boolean", "use"), kinds["Has Card"]
    assert kinds["Feedback"] == ("text", "use"), kinds["Feedback"]
    assert kinds["City"] == ("categorical", "use") and r.column("City").high_cardinality
    assert kinds["Churn Flag"][1] == "drop" and "leakage" in r.column("Churn Flag").reason
    assert r.missing_target_rows == 5, r.missing_target_rows
    assert r.duplicate_rows == 7, r.duplicate_rows


def test_messy_end_to_end():
    df = messy_frame()
    r = inspect_dataset(df, target="Churn")
    X, y, info = prepare_xy(df, r)
    assert set(np.unique(y)) == {0, 1} and info["classes"] == ["No", "Yes"]
    assert len(X) == len(df) - 7 - 5, (len(X), info)
    assert X["Income"].dtype == float and X["Income"].notna().all()
    assert set(X["Plan"].dropna()) == {"Basic", "Premium", "Gold"}, set(X["Plan"].dropna())
    for model, scale in ((HistGradientBoostingClassifier(random_state=0), False),
                         (LogisticRegression(max_iter=2000), True)):
        pipe = Pipeline([("prep", build_preprocessor(r, scale=scale)), ("m", model)])
        auc = cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              scoring="roc_auc", error_score="raise").mean()
        assert 0.5 < auc < 0.99, auc  # learns something, and no leakage left


def test_target_guess_and_override():
    df = messy_frame()
    r = inspect_dataset(df)                         # guess
    assert r.target == "Churn", r.target
    r2 = inspect_dataset(df, target="Churn", keep_columns=["Churn Flag"])
    assert r2.column("Churn Flag").action == "use"
    r3 = inspect_dataset(df, target="Churn", drop_columns=["City"])
    assert r3.column("City").action == "drop"


def test_builtin_datasets():
    from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine

    cases = [(load_breast_cancer, "binary"), (load_iris, "multiclass"),
             (load_wine, "multiclass"), (load_diabetes, "regression")]
    for loader, expected in cases:
        data = loader(as_frame=True)
        df = data.frame.rename(columns={"target": "outcome"})
        if expected != "regression":
            df["outcome"] = df["outcome"].map(lambda i: str(data.target_names[i]))
        r = inspect_dataset(df, target="outcome")
        assert r.task == expected, (loader.__name__, r.task)
        X, y, _ = prepare_xy(df, r)
        if expected == "regression":
            pipe = Pipeline([("prep", build_preprocessor(r)), ("m", HistGradientBoostingRegressor(random_state=0))])
            score = cross_val_score(pipe, X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="r2").mean()
            assert score > 0.2, score
        else:
            pipe = Pipeline([("prep", build_preprocessor(r)), ("m", HistGradientBoostingClassifier(random_state=0))])
            metric = "roc_auc" if expected == "binary" else "roc_auc_ovr_weighted"
            score = cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring=metric).mean()
            assert score > 0.9, (loader.__name__, score)


def test_file_formats():
    df = messy_frame(120)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        semi = tmp / "semicolon_latin1.csv"
        df.assign(Plan=df["Plan"].str.replace("Gold", "Göld")).to_csv(semi, sep=";", index=False, encoding="latin-1")
        excel = tmp / "data.xlsx"
        df.to_excel(excel, index=False)
        for path in (semi, excel):
            loaded = load_table(path)
            assert list(loaded.columns)[:3] == ["CustomerID", "Signup Date", "Income"], loaded.columns
            r = inspect_dataset(loaded, target="Churn")
            assert r.task == "binary"
            if path == semi:
                assert any("Göld" in str(v) for v in loaded["Plan"].unique())


def test_regression_integer_rules():
    rng = np.random.default_rng(1)
    n = 300
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "z": rng.normal(size=n),
                       "rating": np.clip(np.round(3 + x + rng.normal(0, .5, n)), 1, 5).astype(int),
                       "price": np.round(1000 + 300 * x + rng.normal(0, 50, n))})
    assert inspect_dataset(df, target="rating").task == "multiclass"
    assert inspect_dataset(df, target="rating", task="regression").task == "regression"
    assert inspect_dataset(df.drop(columns="rating"), target="price").task == "regression"


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {test.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
