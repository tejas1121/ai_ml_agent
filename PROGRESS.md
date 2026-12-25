# Stage II progress: AutoPilot (any-dataset AutoML)

Goal: upload any tabular file (CSV / Excel / Parquet / JSON), and the system
cleans it, detects the task, selects and tunes models, lets the LLM agent with
experiment memory improve the result, and reports which model is best.

The frozen Stage I experiment (`src/agent.py`, `src/memory.py`, `results/`, ...)
is **not modified**. New work lives in `src/autopilot/`.

## Done

### Step 1: data understanding and cleaning (10 Dec 2026)
- `src/autopilot/inspect.py`
  - `load_table()` reads CSV/TSV (auto delimiter and encoding), Excel, Parquet, JSON.
  - Normalises column names, trims text, turns "?", "NA", "null", "-" etc. into missing values.
  - Detects each column's kind: numeric (including "$1,200", "12%"), boolean
    (yes/no, true/false, 0/1), categorical, datetime, free text, ID, constant, empty.
  - Guesses the target column from its name (or uses the last column) and detects
    the task: binary, multiclass or regression.
  - Drops IDs, constant, empty and mostly-missing (>= 60%) columns.
  - Screens for target leakage (a column that predicts the target almost perfectly).
  - Reports duplicates, conflicting duplicates, missing targets, class imbalance,
    rare classes and skewed regression targets.
- `src/autopilot/clean.py`
  - `prepare_xy()` does row-wise fixes only (parsing, label encoding, removing
    duplicates / missing targets / rare classes, merging "Basic"/"basic ").
  - `build_preprocessor()` returns an unfitted scikit-learn pipeline: median
    imputation + missing indicators, one-hot (low cardinality), cross-fitted target
    encoding (high cardinality), date parts, TF-IDF for text, optional scaling.
    It is fitted inside each CV fold, so nothing leaks from validation/test rows.
- `scripts/inspect_dataset.py`: command-line report and a quick 5-fold CV check.
- `scripts/test_autopilot.py`: 6 offline tests (messy churn table, 4 built-in
  datasets for binary/multiclass/regression, semicolon + Latin-1 CSV, Excel).

Try it:

    .\.venv\Scripts\python.exe -m pip install openpyxl
    .\.venv\Scripts\python.exe scripts\test_autopilot.py
    .\.venv\Scripts\python.exe scripts\inspect_dataset.py path\to\file.csv --check
    .\.venv\Scripts\python.exe scripts\inspect_dataset.py path\to\file.xlsx --target Churn --check

### Step 2: data engineering, Phase 3 (25 Dec 2026)
- `src/autopilot/features.py`: transformers that learn only in `fit`
  - dates: parts, sine/cosine, weekend, days since first training date, days between date columns
  - text: TF-IDF plus length, word count, digit/capital share, `!`/`?` count
  - categories: frequency encoding next to the existing one-hot and target encoding
  - scaling: `ColumnScaler("auto")` picks standard, Yeo-Johnson or robust per column
  - interactions: at most 8 products/ratios/sums/differences that beat both parent columns
- `src/autopilot/clean.py`: `TableCleaner` (raw rows to typed columns) and `split_xy`;
  `prepare_xy` is now the two combined and returns the same output as before
- `src/autopilot/pipeline.py`: `build_pipeline`, `evaluate_pipeline`, `save_pipeline`, `load_pipeline`
- `scripts/export_pipeline.py` (command line) and `scripts/verify_data_engineering.py` (10 tables)
- 37 new tests; bug log and results in `VERIFICATION.md`

### Step 3: modeling, Phase 4 part 1 (25 Dec 2026)
- `src/autopilot/models.py`: seven models per task (v1 classifier settings kept), metrics,
  fold-wise evaluation, averaging ensemble, leaderboard
- `src/autopilot/tuning.py`: Optuna tuning with a trial limit and a time budget
- `src/autopilot/automl.py`: the full run with a holdout that is scored once
- `scripts/run_autopilot.py`: command line; output in `results/demo/<file name>/`
- 44 new tests; details in `VERIFICATION.md`

## Remaining

4. LLM agent + experiment memory as the improvement stage on top of the tuned best
   (generalise the Stage I agent to multiclass and regression).
6. Results: feature importance, plain-English explanation, downloadable model
   (.joblib), PDF/HTML report.
7. Streamlit web app: upload, live progress, leaderboard, download.
8. Evaluation on 20+ datasets (OpenML + messy real-world CSVs), Objective 3
   memory ablations, second LLM.
9. Paper, Stage II report, final presentation.
