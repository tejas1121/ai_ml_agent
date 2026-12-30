# TabAgent: experiment code and frozen results

[![CI](https://github.com/tejas1121/ai_ml_agent/actions/workflows/ci.yml/badge.svg)](https://github.com/tejas1121/ai_ml_agent/actions/workflows/ci.yml)

This repository contains the plain and memory LLM agents, a no-LLM zoo, and
conventional baselines for **Does Experiment Memory Help? A Budget-Matched
Study of LLM Agents for Tabular AutoML**.

## Continuous integration

GitHub Actions runs the backend and frontend checks on every push and pull
request. The Docker image is built for pushes to `main` only.

## Model registry (MLflow)

AutoPilot MLflow tracking is disabled by default. Enable it for a CLI run with
`--mlflow`; without `AUTOPILOT_MLFLOW_TRACKING_URI`, the CLI stores tracking
metadata in `sqlite:///runtime/mlflow.db` and artifacts in `runtime/mlartifacts`.
Set `AUTOPILOT_MLFLOW_TRACKING_URI` to use another tracking database or server.

The tracked run records seed, trial limit, task, target and options, CV/test
metrics, and the report, leaderboard and run JSON artifacts. The selected
pipeline is registered as `autopilot-<dataset-stem>`.

In Docker Compose, start the MLflow UI with:

```powershell
docker compose --profile mlflow up
```

The UI is available at `http://localhost:5000` and shares the named runtime
volume's SQLite backend and artifact directory. Set
`AUTOPILOT_MLFLOW_TRACKING_URI=sqlite:///app/runtime/mlflow.db` in the app
environment to enable tracking inside Docker.

## Results at a glance

Mean held-out test AUC over 8 datasets × 3 seeds (see
`results/analysis/summary.md` for every table, confidence interval and caveat):

| Method | Mean rank (1 = best) | Median compute per run |
| --- | --- | --- |
| zoo (fixed six-classifier sweep, no LLM) | 1.7500 | 57.6284 s |
| autogluon (medium quality, tree-only) | 2.5000 | 15.9099 s |
| plain LLM agent | 2.9375 | 251.1376 s |
| memory LLM agent | 3.1875 | 210.9568 s |
| xgboost_default | 4.6250 | 1.4136 s |

- Memory versus plain: mean test-AUC difference -0.0009 (95% bootstrap CI
  [-0.007678, 0.005133]); no benefit detected on final accuracy.
- Memory reduced code-error attempts from 0.2444 for plain to 0.0833 for
  memory. Memory's CV lead over plain was 0.0156 at iteration 1 and 0.0021
  at iteration 6.
- The no-LLM zoo matched or exceeded both agents (memory minus zoo -0.0050,
  95% CI [-0.007839, -0.002109]).
- All methods beat default XGBoost: mean paired differences were 0.0197
  (plain), 0.0188 (memory), 0.0238 (zoo), and 0.0053 (AutoGluon).
- All of these results come from 8 small datasets, 3 seeds and one quantized
  7B model, so treat them as descriptive. `results/analysis/summary.md`
  contains all tables and caveats.

Paper-writing handoff: see [HANDOFF.md](HANDOFF.md).

## Environment

Use the project virtual environment and install the dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

AutoGluon 1.6.3 installed and ran on Python 3.12 / Windows 11 for the frozen
results.

## Dataset profiles

From this directory, print profiles for all eight requested datasets (downloads
are cached below `data/openml`):

```powershell
.\.venv\Scripts\python.exe -m src.data
```

The profile output reports rows, columns, numeric/categorical feature counts,
missing-value rate, and class balance. Dataset loading encodes the binary
target as `0`/`1`, keeps categorical features as categories/objects, and makes
a stratified 80/20 split. The test split is only passed to the final test-score
calculation; cross-validation uses the training split only.

## AutoPilot target and task detection

The AutoPilot tabular-file workflow is separate from the frozen binary OpenML
experiment pipeline. Target selection and task inference are available as:

```python
from src.autopilot import detect_target, detect_task_type, load_table

df = load_table("my_data.csv")
target = detect_target(df)
task = detect_task_type(df[target.target], user_task=None)
print(target.target, target.confidence, target.alternatives)
print(task.task_type, task.reason)
```

`detect_target` validates an explicit `user_target` when supplied, reports
alternative columns and reasons, and warns about missing values or ID-like
selections. Guessed targets also report a `confidence_level` (`high`,
`medium`, or `low`) and `needs_confirmation`; review candidates when
confirmation is requested. `detect_task_type` accepts `user_task="binary"`,
`"multiclass"`, or `"regression"` to override inference. The integrated
`inspect_dataset` workflow uses these same detectors, and `prepare_xy` drops
rows with missing target values. Its `DatasetReport.quality_report` includes
missingness, duplicates, feature outliers and cardinality, and target balance
or skewness. You can also build a standalone report:

```python
from src.autopilot import build_quality_report, inspect_dataset

report = inspect_dataset(df, target="churn")
print(report.quality_report.to_text())
print(report.to_dict()["quality_report"])

quality = build_quality_report(df, target_col="churn", task_type="binary")
```

For inputs above 200,000 rows, outlier statistics use a fixed-seed 200,000-row
sample; the quality report marks that sampling was used.

### Feature engineering and pipeline export

`build_pipeline` returns one scikit-learn `Pipeline` (clean, engineer, encode,
scale, model) that takes raw table rows. Every learnt step is refitted on the
training part of each cross-validation fold.

```python
from sklearn.linear_model import LogisticRegression
from src.autopilot import (
    FeatureConfig, build_pipeline, evaluate_pipeline, inspect_dataset,
    load_pipeline, load_table, save_pipeline, split_xy,
)

df = load_table("my_data.csv")
report = inspect_dataset(df, target="churn")
X, y, target_info = split_xy(df, report)
config = FeatureConfig.for_family("linear")   # or "tree" (no scaling)
pipeline = build_pipeline(report, LogisticRegression(max_iter=2000), config)
scores = evaluate_pipeline(pipeline, X, y, report.task)
save_pipeline("churn.joblib", pipeline.fit(X, y), report, target_info, X, y, config, scores)

load_pipeline("churn.joblib").predict(new_rows)   # raw rows in, original labels out
```

Or from the command line, which compares basic with engineered features and
exports the better one to `results/demo/pipelines/`:

```powershell
.\.venv\Scripts\python.exe scripts\export_pipeline.py my_data.csv --target churn
```

The `.json` beside each `.joblib` lists columns, settings, scores, library
versions and a hash of the training data. Loading needs this repository on the
Python path. Joblib files can run code when opened, so only load trusted ones.

### Model selection, tuning and leaderboard

```powershell
.\.venv\Scripts\python.exe scripts\run_autopilot.py my_data.csv --target churn
```

This drops unusable rows (and reports how many, and why), holds out 20% of the
rows, and then uses the training part only: column checks, 5-fold CV of seven
models, Optuna tuning of the best three, and an average of the top three if it
is clearly better. The chosen model is scored once on the held-out rows.

Add `--warm-start` to retrieve up to three similar prior AutoPilot training
datasets, run their suggested model families first, and enqueue compatible
saved tuning parameters before the normal Optuna trials. Every completed run
is saved to the separate `results/demo/autopilot_memory.db`; the frozen Stage I
memory database and results are not used or modified. Warm-start retrieval is
off by default. Retrieved dataset hashes, distances, and suggestion usage are
reported in the leaderboard and `run.json`.

Warm start requires at least three distinct prior same-task datasets after
excluding the current training data and near-duplicates. Training-data identity
is canonicalized across column/row order and CSV, Excel, Parquet, and JSON
numeric dtype differences. Datasets closer than
`--warm-start-near-duplicate-distance` (default `0.05`) are reported as
near-duplicates and do not count toward the minimum. Dataset row and column
counts are log-transformed for similarity; datasets beyond
`--warm-start-max-distance` (default `10`) are reported but not used. When
memory is too small, the report includes candidate distances and explains why
warm start was skipped.

Add `--planner` to let the configured local LLM propose structured changes to
the best tuned AutoPilot pipeline. Iteration 0 is that selected pipeline; each
proposal is evaluated on the same training-only CV folds and is kept only when
it improves the task's selection metric by the configured margin. The held-out
test split is still scored once, after planning finishes. Actions can change a
model or its parameters, adjust supported feature-engineering/encoding/scaling
settings, try an ensemble, or modify one member of the current ensemble.
Hyperparameter actions accept partial updates; omitted values retain the
model's current tuned parameters or zoo defaults. Model
responses use an action JSON schema and an 8192-token context window; seeded
requests use the shared response cache. Repeated identical prompts reuse cached
responses. If Ollama or its configured model is unavailable, the planner is
skipped and the normal AutoPilot result is returned. Attempts, CV scores,
outcomes, LLM/cache timings, token counts, and reliability rates are included
in the leaderboard and `run.json`; warm-start suggestions are also included
when `--warm-start` is enabled. Planning is off by default. Configure its budget
with `--planner-iterations` (default 6), `--planner-time-budget` (default 900
seconds; 0 means no limit), and `--planner-improvement-margin` (default 0.002).

Explanations are enabled by default in the AutoPilot CLI; use `--no-explain` to
skip them. Global SHAP explanations and raw-column permutation fallback use
training rows only, and the fallback is labelled as such. When available,
permutation importance on the same training-only CV validation folds is also
reported and used for the top-feature summary. A validation feature counts
only when its positive mean permutation drop exceeds three standard errors
across folds; other effects and shares are shown as zero. If none pass, the
summary says no feature has a reliable effect on predictions. If validation
importance runs out of the time budget, its skipped status and reason are
reported while the training explanation is retained. Near-chance performance
suppresses all percentages in the summary; detailed estimates remain in JSON
marked unreliable. Classification uses ROC-AUC first (below 0.6), then falls
back to balanced accuracy within 0.05 of `1 / classes` only when AUC is
unavailable; regression uses R² below 0.1.
Explanations have a 120-second wall-time budget by default
(`--explain-time-budget 0` removes the limit). `run.json` and the leaderboard
include the summary; saved runs also include `explanations.json` and available
feature-importance/SHAP PNGs. The data-quality report warns, but does not drop,
datetime columns that are unique per row or at least 98% unique and evenly
spaced, since they may act like row IDs or leak time order.

Every CLI run also writes a self-contained `report.html` with the selected
model's test score, data-quality findings and handling, model search,
explanations, limitations, and reproducibility details. Charts are embedded;
the file can be opened offline or emailed. Use `--no-report` to skip it.
`--llm-report` optionally asks the local, cached LLM to rewrite only the
Summary and Limitations; numeric claims are checked against the saved facts,
and failures retain the template wording with a note. The HTML escapes
user-provided names, examples, warnings, and labels. To make a PDF, open the
HTML and use the browser's print-to-PDF option.

| task | selection metric | also reported |
| --- | --- | --- |
| binary | ROC-AUC | balanced accuracy |
| multiclass | macro F1 | balanced accuracy |
| regression | RMSE | R2 |

`results/demo/<file name>/` receives `pipeline.joblib`, `pipeline.json`,
`leaderboard.csv`, `leaderboard.txt`, `run.json`, `report.html` (unless
`--no-report`), and (when enabled) `explanations.json` with available PNGs,
replacing an earlier run of the same file. `--time-budget` (seconds, default 300) and `--max-trials` (per
model, default 30) limit tuning only; the seven default models always run. The
summary says which limit stopped tuning. For benchmark runs that repeat exactly
on the same computer and library versions, remove the time limit:

```powershell
.\.venv\Scripts\python.exe scripts\run_autopilot.py my_data.csv --max-trials 20 --time-budget 0
```

From Python, use `run_automl(df, target="churn")` and `result.save(folder)`.

## Baselines

Smoke test (first two configured datasets, seed 0, AutoGluon limit 60 seconds):

```powershell
.\.venv\Scripts\python.exe scripts\run_baselines.py --quick
```

Full batch (8 datasets × 3 seeds × 2 methods; AutoGluon limit 300 seconds):

```powershell
.\.venv\Scripts\python.exe scripts\run_baselines.py
```

Each completed or failed full run is appended to `results/baselines.csv`;
quick-run results are written to `results/baselines_quick.csv`; the archived
smoke-test copy is in `results/dev_artifacts/baselines_quick.csv`.
Existing `(dataset, method, seed)` rows in the selected results CSV are skipped
on rerun. To retry a failed run, remove only its corresponding row from that
CSV before rerunning. Runs are also logged to the local SQLite-backed MLflow
store in `mlflow.db`. AutoGluon uses a temporary output directory which is
removed after each run. CPU parallelism is capped at six jobs.

AutoGluon baseline uses tree-based models only (LightGBM, CatBoost, XGBoost,
RandomForest, ExtraTrees, linear), no neural networks.

Start the MLflow UI from this directory:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The test AUC is final reporting only and is not used for fitting, cross-
validation, or model selection. XGBoost's CV AUC is calculated with shuffled,
stratified five-fold CV on the training split.

## Fixed no-LLM zoo baseline

Run the seven fixed candidates for the configured dataset/seed combinations:

```powershell
.\.venv\Scripts\python.exe scripts\run_zoo.py
```

The runner selects candidates only by the same five-fold, training-only CV
protocol used by the agents, then evaluates the winner on the held-out test
split once. Results are resumable in `results/zoo_results.csv`; candidate
traces are kept separately in `results/zoo_traces/` and are not used to build
the experiment-memory pool. For a smoke run, override the dataset, seed, and
output paths, for example:

```powershell
.\.venv\Scripts\python.exe scripts\run_zoo.py --datasets credit-g --seeds 0 `
  --results-file results/mock/zoo_smoke.csv `
  --traces-dir results/mock/zoo_traces
```

## Agent candidate structure

Both the plain and memory-agent proposal prompts use the same function
skeleton. Candidate code must derive numeric and categorical columns from
`X_train`, use a `ColumnTransformer` with imputation and
`OneHotEncoder(handle_unknown="ignore")` for categorical features, and return
a `Pipeline` with the estimator as its final step. Categorical columns arrive
as pandas category/object dtype. Keep encoders inside the pipeline. Never use
`LabelEncoder` or target encoders inside `build_model`: `LabelEncoder` is for
target columns only and breaks inside a `Pipeline`. For categorical features,
use `OneHotEncoder(handle_unknown="ignore")` or
`OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`. Refer
to columns by name, never integer position. Target encoding or labeling `y` is
not needed. Candidates may use only the prompt's allowed imports.

## Experiment memory

Build the SQLite memory pool from explicitly marked live plain-agent traces:

```powershell
.\.venv\Scripts\python.exe scripts\build_memory.py
```

The builder skips iteration-zero baselines and infrastructure-error attempts.
It derives comparisons and compact model-change tags from training-only CV
results; it never uses final held-out scores. Mock traces and memory-agent
traces are not memory sources. Retrieval excludes all traces from the target
dataset, regardless of seed.

Run the memory method with the single-run interface:

```powershell
.\.venv\Scripts\python.exe scripts\run_agent.py --dataset credit-g --seed 0 --method memory
```

The default database is `data/memory.db`; override it with `--memory-db`.
Plain runs keep an empty memory context. Each trace records its mode, method,
and the exact context used in its header.

## Batch experiments

Run the plain phase, build the memory pool, and then run the memory phase:

```powershell
.\.venv\Scripts\python.exe scripts\run_batch.py --phase all
```

Use `--phase plain`, `--phase build`, or `--phase memory` to run an individual
phase. Batch runs are sequential and resumable from the selected agent-results
CSV. The build phase requires live plain traces for all 8 configured datasets
and 3 seeds unless `--allow-partial` is supplied. A mock dry run can use
separate outputs and the checked-in offline fixture traces:

```powershell
.\.venv\Scripts\python.exe scripts\run_batch.py --phase all --mock-llm `
  --datasets credit-g diabetes --seeds 0 --allow-partial `
  --results-file results/mock/batch.csv `
  --traces-dir results/mock/batch_traces `
  --memory-db results/mock/batch_memory.db
```

Single-agent, batch, baseline, and zoo runs default their generated outputs to
`results/demo/` so they do not alter the frozen experiment record. AutoPilot
JSON reports can also be saved there with `--json-out`. Existing files in the
frozen trace directories and frozen result files are protected; an intentional
replacement requires `--allow-overwrite`.

Generate the detailed report, tables and standard analysis figures under
`results/analysis/` with:

```powershell
.\.venv\Scripts\python.exe scripts\summarize.py
```

## Candidate execution harness

Before candidate code is executed in the sandbox or final evaluator, the
execution harness prepends a fixed import header for `numpy as np`,
`pandas as pd`, scikit-learn's `ColumnTransformer`, `make_column_selector`,
`SimpleImputer`, `Pipeline`, `make_pipeline`, `OneHotEncoder`, `OrdinalEncoder`,
`StandardScaler`, `MinMaxScaler`, and `RobustScaler`; common ensemble
classifiers (`AdaBoostClassifier`, `BaggingClassifier`, `ExtraTreesClassifier`,
`GradientBoostingClassifier`, `HistGradientBoostingClassifier`,
`RandomForestClassifier`, `StackingClassifier`, `VotingClassifier`); common
linear classifiers (`LogisticRegression`, `RidgeClassifier`, `SGDClassifier`,
`Perceptron`, `PassiveAggressiveClassifier`); and `XGBClassifier`,
`LGBMClassifier`, and `CatBoostClassifier`. The same header is applied
identically to every method. Static validation still checks only the model's
original code and continues to reject imports outside the allowed-module list.

## Phase 7 benchmark

Phase 7 compares AutoPilot with the frozen Stage I results on the same eight
binary OpenML-CC18 datasets, seeds, train/test splits, and 5-fold training CV.
The benchmark runner never passes Stage I test rows to AutoPilot; it searches
and fits only on `src.data.load_dataset()` training rows, then scores the final
pipeline once on the held-out test rows. Binary model selection and CV use
ROC-AUC.

```powershell
.\.venv\Scripts\python.exe scripts\run_benchmark_v2.py `
  --max-trials 30 --time-budget 300 --per-run-timeout 900
.\.venv\Scripts\python.exe scripts\analyze_benchmark_v2.py
```

Methods are `autopilot`, `autopilot_warm`, and `autopilot_planner`.
`autopilot_warm` uses a leave-one-dataset-out copy of the memory database under
`benchmarks/v2/memory/`; it does not read or modify the frozen Stage I memory
database. Planner rows fail independently with a clear Ollama or timeout error
and do not stop other runs. Use `--datasets`, `--seeds`, `--methods`,
`--max-trials`, `--time-budget`, and `--per-run-timeout` to narrow or configure
the run.

Run details are isolated by result-file stem:
`benchmarks/v2/runs/<results-file-stem>/<dataset>/<seed>/<method>/run.json`.
Smoke results are isolated under `benchmarks/v2/smoke/runs/<results-file-stem>/`.
For warm runs, `--memory-results-file` selects one or more completed autopilot
result files; each donor file is read from its matching per-file run-details
folder. The CC18 config defaults to `results_ablation.csv` (the original eight)
and `results_cc18.csv` (the 19 added datasets) as memory sources.

The smoke run must use the ignored `benchmarks/v2/smoke/` folder and must not
be committed:

```powershell
.\.venv\Scripts\python.exe scripts\run_benchmark_v2.py `
  --datasets credit-g --seeds 0 --methods autopilot `
  --max-trials 1 --time-budget 300 --per-run-timeout 900 `
  --results-file benchmarks/v2/smoke/results.csv
.\.venv\Scripts\python.exe scripts\analyze_benchmark_v2.py `
  --results-file benchmarks/v2/smoke/results.csv `
  --output-dir benchmarks/v2/smoke/analysis
```

The runner writes a resumable `benchmarks/v2/results.csv` and
`benchmarks/v2/manifest.json`. The analyzer writes joined rows, summary tables,
Wilcoxon comparisons, charts, and `benchmarks/v2/summary.md`. It reads
`results/` read-only and works with partial benchmark results.

## Phase 8 warm-start and planner research

Phase 8 adds warm-start ablation methods while preserving the Phase I split and
test protocol:

- `autopilot_warm_shuffled`: the same LOODO memory pool with randomly seeded
  neighbour selection instead of similarity ranking.
- `autopilot_warm_k2` and `autopilot_warm_k4`: seeded selection of only 2 or 4
  other-dataset memory sources.

All Phase 8 methods use saved run details for real tuned configurations, save
per-trial Optuna history, and write to `benchmarks/v2/results_ablation.csv`.
Warm memory summaries are printed per run; held-out datasets are excluded.
Planner runs use `qwen2.5-coder:7b` by default; `--planner-model` selects a
different Ollama model, and the response cache is scoped by model name.
`--llm-timeout` overrides the configured per-request timeout (600 seconds by
default). The selected planner model, effective request timeout, and cumulative
per-run LLM time are saved in the result row and `run.json`. An explicit
request timeout may let an in-flight planner call finish after the planner
budget; no new planner iteration starts once that budget is exhausted.
`--planner-time-budget` independently sets the planner budget and defaults to
the value of `--time-budget`, preserving existing behavior. Its effective value
and normalized planner stop reason are recorded in the manifest, result row,
and `run.json`.

```powershell
.\.venv\Scripts\python.exe scripts\run_benchmark_v2.py `
  --methods autopilot autopilot_warm autopilot_warm_shuffled autopilot_warm_k2 autopilot_warm_k4 `
  --results-file benchmarks/v2/results_ablation.csv `
  --max-trials 20 --time-budget 900 --per-run-timeout 1800
.\.venv\Scripts\python.exe scripts\analyze_benchmark_v2.py
```

For the seed-0 14B planner comparison against the saved 7B check:

```powershell
.\.venv\Scripts\python.exe scripts\run_benchmark_v2.py `
  --seeds 0 --methods autopilot_planner `
  --results-file benchmarks\v2\results_planner_14b.csv `
  --planner-model qwen2.5-coder:14b --llm-timeout 1800 `
  --max-trials 20 --time-budget 900 --planner-time-budget 7200 `
  --per-run-timeout 9000
.\.venv\Scripts\python.exe scripts\diagnose_planner_v2.py `
  --results-file benchmarks\v2\results_planner_check.csv benchmarks\v2\results_planner_14b.csv `
  --output benchmarks\v2\planner_model_runs.csv `
  --comparison-output benchmarks\v2\planner_model_comparison.csv
```

For multi-file analysis, pass result files from different conditions together.
Warm rows are kept distinct as `warm_mem7` from `results_ablation.csv` and
`warm_mem26` from `results_cc18.csv`; the latter is compared with plain on all
27 datasets. To run a timing-only warm pass with the existing 26-dataset memory:

```powershell
.\.venv\Scripts\python.exe scripts\run_benchmark_v2.py `
  --config configs\benchmark_cc18.yaml --seeds 0 1 2 `
  --methods autopilot_warm --results-file benchmarks\v2\results_timing.csv `
  --memory-results-file benchmarks\v2\results_ablation.csv benchmarks\v2\results_cc18.csv `
  --max-trials 20 --time-budget 900 --per-run-timeout 1800
.\.venv\Scripts\python.exe scripts\analyze_benchmark_v2.py `
  --results-file benchmarks\v2\results_cc18.csv benchmarks\v2\results_ablation.csv benchmarks\v2\results_timing.csv
```

Analysis labels runtime pairs as `same pass` only when methods were interleaved
for the same dataset/seed in one results file and have the same runner command
ID; legacy rows without command IDs use their interleaved row group. All other
timing comparisons are `different passes`.

## Frozen results and reproducibility

### Frozen record (2026-10-20)

These SHA-256 hashes identify the experiment inputs and frozen code record.
`results/analysis/` is derived from the frozen results and traces; it is not
frozen and can be regenerated with `scripts\summarize.py`.

| Artifact | SHA-256 |
| --- | --- |
| `results/agent_results.csv` | `172079542E4B64B7F7BE58334E3E118774F4BE3339F2700BCD8EAAFBE105B6FC` |
| `results/zoo_results.csv` | `2CF0CA3C88EBBE75C6B76DFF6192482224FA0C5E5AC9685B27678CCD92C0043F` |
| `results/baselines.csv` | `284C5C411C0D1804D92918FA81E52C46BA01BBFCF2B2ADE12C99AD83FE625F0E` |
| `data/memory.db` | `60E697B6881C66AC2CA8C1B044D591B148ABB495E4B67844BA5BC378F430EFCE` |
| `src/agent.py` | `880D8E6F59958F96839BD5B629D95D2C9DD676155087434A3887A4AC75725E25` |
| `src/code_template.py` | `9EF6D132BB23156DE116EE34D6EEC2D85444978C9A218CF8D9907139E83C2C3B` |
| `src/sandbox.py` | `36C0B68FFD94188E0F92CB0FADC68DB392AE46833316FD0FDB005C1397E100BB` |
| `src/memory.py` | `0F81ACF6B267DE90FB8F7C668E5EDBDB1C0AD2CBF487ECDCAD14BF252FE60863` |
| `src/evaluate_final.py` | `D379E8E36ACF6809645C7BA0941019FF623B1E23CC100407C62C0BC3BB1195D2` |
| `src/train_only.py` | `980FF6A9D51A254F443928F2A37165B3354C2E73FED0D5F1D3C37902476CF3EF` |

The results were produced at commit
`afdde397bc0add0e7224472b4f3997077a3c5cfc` (`zoo baseline and extended
analysis`); this identifies the results-producing commit, not a new commit.

### Setup

The frozen run environment used Python 3.12 and AutoGluon Tabular 1.6.3.
AutoGluon's configuration was `medium_quality`, with a 300-second time limit;
the configured model set was tree-based only, excluding `NN_TORCH` and
`FASTAI`. Although the per-run cap was 300 seconds, actual AutoGluon compute
time was about 16 seconds median. The full pinned environment is recorded in
`requirements.lock.txt`.

### Experiment design

- Datasets: the eight binary OpenML-CC18 datasets `credit-g`,
  `credit-approval`, `diabetes`, `blood-transfusion-service-center`, `ilpd`,
  `wdbc`, `kc1`, and `phoneme`.
- Seeds: `0`, `1`, and `2`. The seed also determines the stratified 80/20
  train/test split.
- Candidate selection uses five-fold cross-validation on the training split
  only. The held-out test split is used once per run for its final score, not
  for candidate selection.
- The agents use `qwen2.5-coder:7b` through local Ollama at temperature `0.2`,
  with seeded calls.
- Each agent run has a fixed iteration 0 followed by up to 6 proposal
  iterations, up to 2 repairs per iteration, and a 900-second compute budget.
- **plain** is the LLM agent without retrieved experiment memory.
- **memory** is the same agent with a read-only pool built only from plain
  traces. Retrieval is leave-one-dataset-out: traces from the target dataset
  are excluded.
- **zoo** is a no-LLM post-hoc control added after seeing the agent results.
  It evaluates the fixed iteration-0 default and a fixed six-classifier sweep
  (LightGBM, CatBoost, Logistic Regression, Random Forest, Gradient Boosting,
  and Extra Trees), selects by training-only CV AUC, and tests the winner.

### Execution harness notes

The agent's shared prompt and candidate skeleton are frozen in `src/agent.py`;
the shared code template is in `src/code_template.py`. Plain and memory runs
use the same shared prompt text; only the optional `memory_context` differs.
The candidate import header is shared by sandbox and final evaluation from
`src/sandbox.py`. No-op detection marks a candidate when its normalized code
repeats an earlier candidate or its CV AUC rounds to the incumbent's score at
six decimal places. The repair prompt provides the previous error and code,
asks for a targeted repair that preserves the same idea, and says not to
replace the candidate with the default XGBoost pipeline.

### Disclosures

- `wdbc` seed 2 and `ilpd` seed 2 (memory) were truncated by a system sleep.
  They were rerun with the same seeds after clearing the LLM cache; the
  original runs are retained in `backup_before_rerun/`.
- Plain `diabetes` seed 1 was affected by a stall: one LLM attempt took 873
  seconds. It was retained because plain traces form the memory pool. The
  sensitivity analysis in `results/analysis/summary.md` excludes it.
- `compute_seconds` uses the original LLM seconds stored in the cache; a
  repeated run reproduces the same text.
- The LLM cache (`data/llm_cache`) is git-ignored, so a fresh checkout
  regenerates responses. Exact replication of the agent runs is not guaranteed
  even with fixed seeds; the committed traces in `results/traces/` are the
  record of what was run.

### Reproduction commands

From the project directory, run these in order to reproduce the experiment:

```powershell
.\.venv\Scripts\python.exe scripts\run_baselines.py
.\.venv\Scripts\python.exe scripts\run_batch.py --phase plain
.\.venv\Scripts\python.exe scripts\run_batch.py --phase build
.\.venv\Scripts\python.exe scripts\run_batch.py --phase memory
.\.venv\Scripts\python.exe scripts\run_zoo.py
.\.venv\Scripts\python.exe scripts\summarize.py
```

The project tests can be run with:

```powershell
.\.venv\Scripts\python.exe scripts\test_memory.py
.\.venv\Scripts\python.exe scripts\test_batch.py
```

Mock-only batch commands use `--mock-llm`; mock results, traces, and memory
databases are isolated under `results/mock/` and are never written to the live
experiment paths.

### Known limitations

- The study covers only eight small datasets and three seeds.
- The seed changes both the model randomness and the train/test split.
- The LLM results represent one quantized 7B model.
- Reported p-values are uncorrected and should be treated as descriptive.
- AutoGluon uses a `medium_quality`, tree-only configuration.

## Results dashboard

Regenerate with `python scripts\build_dashboard.py`, then open
`dashboard/index.html` to view it. Verify the embedded results with
`python scripts\build_dashboard.py --check`. The dashboard is read-only and
works offline.

## Run with Docker

Build and start the stack:

```powershell
docker compose build
docker compose up -d
```

Stop the stack with `docker compose stop`. Remove the containers while keeping
their named volumes with `docker compose down`; add `-v` only when you intend
to delete the uploaded datasets, job database, results, and optional Ollama
models.

Persistent Docker data is kept in named volumes:

- `tabagent_runtime`: uploads and `runtime/autopilot_api.db`
- `tabagent_results_demo`: API job artifacts under `/app/results/demo`
- `tabagent_ollama`: optional container Ollama models

By default, the app expects Ollama on the host at
`http://host.docker.internal:11434`. To run Ollama in the compose stack instead,
set the app URL to the compose service and enable the optional profile:

```powershell
$env:AUTOPILOT_OLLAMA_URL="http://ollama:11434"
docker compose --profile ollama up -d
```

The API at port `8000` is unauthenticated and has no login; only expose it on
trusted networks.

## Run the API

Start the FastAPI backend wrapping AutoPilot (interactive OpenAPI docs at
`http://127.0.0.1:8000/docs`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.autopilot.api.app:app --reload
```

Supported environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `AUTOPILOT_UPLOAD_DIR` | `runtime/uploads` | Gitignored upload folder |
| `AUTOPILOT_RESULTS_DIR` | `results/demo/api` | Per-job run artifacts (must not point to frozen `results/`) |
| `AUTOPILOT_DB_PATH` | `runtime/autopilot_api.db` | SQLite database for datasets and jobs |
| `AUTOPILOT_MAX_UPLOAD_MB` | `50` | Maximum upload size in MB |
| `AUTOPILOT_MAX_WORKERS` | `1` | `ProcessPoolExecutor` worker count |
| `AUTOPILOT_OLLAMA_URL` | `http://localhost:11434` | Ollama URL for optional health/LLM checks |
| `AUTOPILOT_CORS_ORIGINS` | `http://localhost:5173` | Allowed CORS origins (comma-separated or JSON list) |

Example `curl` calls (PowerShell: use `curl.exe`):

```powershell
# Health check (includes optional Ollama reachability)
curl.exe http://127.0.0.1:8000/api/health

# Upload a dataset and inspect preview (CSV, TSV, XLSX, XLSM, Parquet, JSON)
curl.exe -F "file=@tests/data/format_sample.csv" http://127.0.0.1:8000/api/datasets

# Start a training job (replace <dataset_id>)
curl.exe -X POST http://127.0.0.1:8000/api/jobs `
  -H "Content-Type: application/json" `
  -d "{\"dataset_id\":\"<dataset_id>\",\"max_trials\":10,\"time_budget\":60,\"seed\":0}"

# Poll job status, then fetch results, HTML report, model, and predictions (replace <job_id>)
curl.exe http://127.0.0.1:8000/api/jobs/<job_id>
curl.exe http://127.0.0.1:8000/api/jobs/<job_id>/results
curl.exe http://127.0.0.1:8000/api/jobs/<job_id>/report -o report.html
curl.exe http://127.0.0.1:8000/api/jobs/<job_id>/model -o pipeline.joblib
curl.exe -F "file=@new_rows.csv" http://127.0.0.1:8000/api/jobs/<job_id>/predict -o predictions.csv
```

> Joblib files can execute code when loaded; only load pipelines generated by this server.

## Run the web app

Start the FastAPI backend in one terminal (from `tabagent/`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.autopilot.api.app:app --reload
```

Start the React frontend in a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Set `VITE_API_URL` if the API runs at a different
address (default: `http://127.0.0.1:8000`). To regenerate TypeScript API types
after changing backend schemas (with the backend running):

```powershell
cd frontend
npm run gen:api
```

### Run the app on one port

Build the React frontend once, then let FastAPI serve both the UI and `/api` on
port `8000` (same-origin, no CORS needed):

```powershell
cd frontend
npm run build
cd ..
.\.venv\Scripts\python.exe -m uvicorn src.autopilot.api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. API docs remain at `http://127.0.0.1:8000/docs`.

### Share with teammates over Tailscale

Bind the single-port server to all interfaces so teammates on your Tailnet can
reach it via your Tailscale `100.x.y.z` IPv4 address:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.autopilot.api.app:app --host 0.0.0.0 --port 8000
```

Teammates can then open `http://100.x.y.z:8000` (replace `100.x.y.z` with the
output of `tailscale ip -4`).
