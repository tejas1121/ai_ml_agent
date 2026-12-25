# AutoPilot verification

## Summary

- Full pytest suite: **55 passed, 8 subtests passed**.
- `scripts/test_autopilot.py`: **6/6 passed**.
- End-to-end verifier: **12/12 cases matched**, with no unexpected crashes.
- California housing was skipped because it is not in the local scikit-learn
  cache. The empty CSV was rejected as expected because it has no rows.
- Regression tests now cover named constant targets, target-likeness and
  confirmation, outlier warning aggregation/severity, integer class labels,
  warning priority, and ID/free-text quality information.
- No v1 code or results were changed.

## End-to-end results

The verifier prints every column name/type, total warning count, three leading
quality warnings, cleaning result, leakage flags, and crash status. The table
below summarizes column types by count to keep the notes readable.

| dataset | expected target | detected target | expected task | detected task | leakage caught (yes/no) | crashed (yes/no) | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| breast cancer (sklearn) | `target` | `target` | binary | binary | no | no | Types: 30 numeric, 1 boolean. 7 warnings. Cleaning passed (569 rows, 30 model features). Leading quality warnings: radius error 38 IQR outliers (6.7%); perimeter error 38 (6.7%); area error 65 (11.4%). |
| credit-g (local OpenML cache) | `class` | `class` | binary | binary | no | no | Types: 7 numeric, 12 categorical, 1 boolean, 1 constant. 9 warnings. Cleaning passed (1,000 rows, 52 model features). Leading quality warnings: other_parties 91% missing; other_payment_plans 81%; own_telephone 60%. |
| iris (sklearn) | `target` | `target` | multiclass | multiclass | no | no | Types: 5 numeric. 4 warnings. Cleaning passed (149 rows, 4 model features). Leading quality warnings: 1 exact duplicate row (0.7%); mild outliers in 1 column (max 2.7%). |
| wine (sklearn) | `target` | `target` | multiclass | multiclass | no | no | Types: 14 numeric. 2 warnings. Cleaning passed (178 rows, 13 model features). Mild outliers summarized in 7 columns (max 2.2%). |
| diabetes regression (sklearn) | `target` | `target` | regression | regression | no | no | Types: 11 numeric. 2 warnings. Cleaning passed (442 rows, 10 model features). Mild outliers summarized in 7 columns (max 2.0%). |
| California housing (sklearn) | `MedHouseVal` | not run | regression | not run | no | no | Skipped: dataset is absent from the offline cache; no download was attempted. |
| messy synthetic CSV | `target` | `target` | binary | binary | yes (`leaky_copy`) | no | Types: 1 numeric, 1 categorical, 1 constant, 1 ID, 1 datetime, 1 text, 1 empty, 2 boolean. 10 warnings. Cleaning passed (120 rows, 21 model features); 3 duplicate rows removed. Leading quality warnings: empty_column 100% missing; income 41%; 3 duplicates (2.4%). |
| format sample CSV | `target` | `target` | binary | binary | no | no | Types: 1 numeric, 1 categorical, 1 boolean. 3 warnings. Cleaning passed (48 rows, 5 model features); no quality warnings. |
| format sample Excel | `target` | `target` | binary | binary | no | no | Types: 1 numeric, 1 categorical, 1 boolean. 3 warnings. Cleaning passed (48 rows, 5 model features); no quality warnings. |
| format sample Parquet | `target` | `target` | binary | binary | no | no | Types: 1 numeric, 1 categorical, 1 boolean. 3 warnings. Cleaning passed (48 rows, 5 model features); no quality warnings. |
| format sample JSON | `target` | `target` | binary | binary | no | no | Types: 1 numeric, 1 categorical, 1 boolean. 3 warnings. Cleaning passed (48 rows, 5 model features); no quality warnings. |
| empty CSV | not applicable | not run | not applicable | not run | no | yes | Expected refusal: `ValueError: Cannot detect a target in an empty DataFrame.` |

**Mismatches:** none. The two special cases are explicit: California housing
was skipped because it is unavailable offline; the empty CSV's expected
empty-input refusal is shown as a crash.

## Manual bug regressions

- A constant column named `target` remains the selected candidate, then raises
  `Target 'target' has only one class; cannot train.` instead of falling back.
- On Wine with the label renamed to `cultivar` and moved into the middle,
  automatic detection selects `cultivar` with low confidence and requests
  confirmation; `cultivar` is also ranked as an alternative when `proline` is
  explicitly selected.
- Float `0.0`/`1.0` classification labels display as `0`/`1`.
- Outlier warnings are individual only above 5%; lower rates are summarized,
  and warning ordering prioritizes leakage, high missingness, then duplicates.
- Quality reports identify ID-like and free-text columns as information.

The verifier generated reusable upload fixtures in `tests/data/`:
`messy_synthetic.csv`, `empty.csv`, and `format_sample` files in CSV, Excel,
Parquet, and JSON formats. The messy file has 40% missing values before the
duplicate rows are appended (41% across the saved rows),
duplicates, mixed values, a constant feature, a sequential ID, dates, free text,
an empty column, and a direct target copy.

## Coverage

Command: `python -m pytest --cov=src.autopilot --cov-report=term-missing -q`

| file | statements | missed | coverage |
| --- | ---: | ---: | ---: |
| `src/autopilot/__init__.py` | 5 | 0 | 100% |
| `src/autopilot/clean.py` | 109 | 5 | 95% |
| `src/autopilot/inspect.py` | 413 | 41 | 90% |
| `src/autopilot/quality.py` | 160 | 14 | 91% |
| `src/autopilot/target.py` | 237 | 20 | 92% |
| **Total** | **924** | **80** | **91%** |

No AutoPilot function had zero executed statements. Some individual branches
remain uncovered, including report text truncation and invalid-input handling
in the quality report, and less common inspection/target validation paths.

## Frozen Stage-1 SHA-256 verification

Every listed hash matched the frozen record in `README.md`. `results/` also
matches `HEAD` with no diff.

| artifact | SHA-256 | result |
| --- | --- | --- |
| `results/agent_results.csv` | `172079542E4B64B7F7BE58334E3E118774F4BE3339F2700BCD8EAAFBE105B6FC` | pass |
| `results/zoo_results.csv` | `2CF0CA3C88EBBE75C6B76DFF6192482224FA0C5E5AC9685B27678CCD92C0043F` | pass |
| `results/baselines.csv` | `284C5C411C0D1804D92918FA81E52C46BA01BBFCF2B2ADE12C99AD83FE625F0E` | pass |
| `data/memory.db` | `60E697B6881C66AC2CA8C1B044D591B148ABB495E4B67844BA5BC378F430EFCE` | pass |
| `src/agent.py` | `880D8E6F59958F96839BD5B629D95D2C9DD676155087434A3887A4AC75725E25` | pass |
| `src/code_template.py` | `9EF6D132BB23156DE116EE34D6EEC2D85444978C9A218CF8D9907139E83C2C3B` | pass |
| `src/sandbox.py` | `36C0B68FFD94188E0F92CB0FADC68DB392AE46833316FD0FDB005C1397E100BB` | pass |
| `src/memory.py` | `0F81ACF6B267DE90FB8F7C668E5EDBDB1C0AD2CBF487ECDCAD14BF252FE60863` | pass |
| `src/evaluate_final.py` | `D379E8E36ACF6809645C7BA0941019FF623B1E23CC100407C62C0BC3BB1195D2` | pass |
| `src/train_only.py` | `980FF6A9D51A254F443928F2A37165B3354C2E73FED0D5F1D3C37902476CF3EF` | pass |

## Phase 3: data engineering (25 Dec 2026)

- Full pytest suite: **125 passed, 8 subtests passed** (92 before the target-detection
  fixes, bugs 9 to 11 below, when AutoPilot coverage was measured at **93%**:
  `features.py` 98%, `pipeline.py` 96%, `clean.py` 96%).
- `scripts/verify_autopilot.py` still matches 12/12 with the same feature counts as above.
- All 10 frozen SHA-256 hashes match, and `results/` has no diff.
- Leakage check: with a purely random target, 5-fold AUC stays within 0.06 of 0.5
  with target encoding and supervised interactions switched on.

### Messy-table results

`scripts/verify_data_engineering.py`, 5-fold CV mean ± std, default models.
"Basic" is cleaning and encoding only.

| table | model | metric | basic | engineered | change | columns |
| --- | --- | --- | --- | --- | --- | --- |
| messy churn table | tree | roc_auc | 0.559 ± 0.134 | 0.517 ± 0.134 | -0.041 | 8 → 77 |
| messy churn table | linear | roc_auc | 0.584 ± 0.093 | 0.594 ± 0.078 | +0.010 | 8 → 77 |
| dd/mm date pairs | tree | roc_auc | 0.722 ± 0.022 | 0.812 ± 0.023 | +0.090 | 3 → 22 |
| dd/mm date pairs | linear | roc_auc | 0.759 ± 0.026 | 0.863 ± 0.018 | +0.104 | 3 → 22 |
| blank and shouted reviews | tree | roc_auc | 0.627 ± 0.033 | 0.799 ± 0.028 | +0.171 | 2 → 57 |
| blank and shouted reviews | linear | roc_auc | 0.673 ± 0.035 | 0.831 ± 0.032 | +0.158 | 2 → 57 |
| price = area x rate | tree | r2 | 0.809 ± 0.018 | 0.805 ± 0.024 | -0.004 | 3 → 6 |
| price = area x rate | linear | r2 | 0.668 ± 0.049 | 0.702 ± 0.041 | +0.034 | 3 → 6 |
| 300 misspelled shops | tree | roc_auc | 0.738 ± 0.014 | 0.733 ± 0.012 | -0.006 | 3 → 9 |
| 300 misspelled shops | linear | roc_auc | 0.814 ± 0.015 | 0.813 ± 0.014 | -0.000 | 3 → 9 |
| imbalanced, duplicates, inf | tree | roc_auc | 0.983 ± 0.016 | 0.989 ± 0.006 | +0.006 | 2 → 6 |
| imbalanced, duplicates, inf | linear | roc_auc | 0.583 ± 0.089 | 0.993 ± 0.007 | +0.409 | 2 → 6 |
| 40 rows | tree | roc_auc | 0.500 ± 0.000 | 0.500 ± 0.000 | +0.000 | 3 → 13 |
| 40 rows | linear | roc_auc | 0.762 ± 0.183 | 0.738 ± 0.179 | -0.025 | 3 → 13 |
| breast cancer (clean) | tree | roc_auc | 0.994 ± 0.005 | 0.995 ± 0.004 | +0.001 | 30 → 35 |
| breast cancer (clean) | linear | roc_auc | 0.996 ± 0.004 | 0.996 ± 0.004 | +0.000 | 30 → 35 |
| wine (clean) | tree | roc_auc | 0.999 ± 0.001 | 0.999 ± 0.001 | -0.000 | 13 → 17 |
| wine (clean) | linear | roc_auc | 1.000 ± 0.000 | 1.000 ± 0.000 | +0.000 | 13 → 17 |
| diabetes (clean) | tree | r2 | 0.398 ± 0.141 | 0.404 ± 0.098 | +0.006 | 10 → 18 |
| diabetes (clean) | linear | r2 | 0.490 ± 0.091 | 0.489 ± 0.090 | -0.001 | 10 → 18 |

The large gains are on synthetic tables built to contain date, text or product
signal: they show that the features work, not how much they help on real data.
On the clean built-in datasets the change is about zero, and on small or noisy
tables the extras can hurt slightly, so `export_pipeline.py` compares both and
keeps the basic pipeline unless the engineered one scores better.

### Bugs found and fixed

| # | bug | effect | fix |
| --- | --- | --- | --- |
| 1 | `dd/mm/yyyy` parsed value by value: 01/02/2020 as 2 Jan, 13/02/2020 as 13 Feb | wrong dates in one column | one day/month order per column, stored in the report; warning when it cannot be determined |
| 2 | dates with mixed time zones gave an object column | date features crashed | everything converted to UTC without a zone |
| 3 | duplicate rows made an ID column look non-unique | `customer_id` was used as a text feature | column types inferred from distinct rows |
| 4 | infinite values | inspection crashed (`qcut`) | treated as missing |
| 5 | a CV fold with no usable words | TF-IDF crashed (empty vocabulary) | `SafeTfidfVectorizer` returns no columns |
| 6 | lists or dicts inside JSON cells | cannot be hashed for duplicate checks | converted to text |
| 7 | an unknown value in a yes/no column | `KeyError` | treated as missing |
| 8 | extreme outliers on both sides cancel in the skewness | new auto scaler squashed ordinary rows to about 0 | heavy-tail check, then robust scaling |
| 9 | the penalty for continuous columns cancelled the last-column signal | diabetes picked `s6`, not `progression` | without any name hint, a continuous last column scores 7.5; more regression names recognized |
| 10 | a numeric target whose values are all different counted as an ID | detection failed with "no suitable target" | numeric columns are IDs only by name or when they are consecutive whole numbers |
| 11 | targets stored as text such as `$1,200` or `Rs. 45,000` were not read as numbers | another column was picked, or the task became multiclass | target and task detection parse numeric text; `Rs`, `INR`, `USD`, `EUR`, `GBP` and `/-` are understood; unreadable values are reported |

### Known limits

- With no name hint, a whole-number column with few values (such as `rooms`) still
  beats a continuous last column, because Wine's `cultivar` looks exactly the same.
  Such guesses are marked low confidence and ask for confirmation.
- Numbers use a point for decimals. European text such as `"1.200,50"` is misread as 1.2005.

- Column types and the leakage screen are decided on the table passed to
  `inspect_dataset`. For a held-out test split (Phase 4), inspect the training part only.
- Dates that are ambiguous throughout are read as month/day, with a warning; set
  `report.column(name).dayfirst = True` to change that.
- `.joblib` files need the same library versions; a mismatch gives a warning.

## Phase 4 part 1: modeling (25 Dec 2026)

- Full pytest suite: **169 passed, 8 subtests passed**; AutoPilot coverage **95%**
  (`models.py` 99%, `automl.py` 99%, `tuning.py` 100%).
- Phase 2 verifier 12/12, Phase 3 verifier 10/10 with unchanged scores, frozen
  hashes 10/10, no diff in `results/` or the v1 modules.

What the tests establish:

- **Test rows:** replacing every test-row feature with nonsense changes the test score
  and nothing else (same CV scores, parameters, columns and choice). Scoring happens once.
- **Target-based features:** interactions, target encoding and frequency encoding are
  refitted in every fold. Changing the target of a validation fold leaves that fold's
  features identical. Cached folds score the same as refitting the whole pipeline.
- **v1 settings:** the classifiers are compared with the code strings in `src/zoo.py`.
- **Reproducibility:** two runs with one seed and no time limit agree exactly.

| table | selected | CV | test | rows removed | tuning stopped by |
| --- | --- | --- | --- | --- | --- |
| phoneme (25 s budget) | extra trees | ROC-AUC 0.9645 | 0.9650 | 9 duplicates | time budget |
| iris (run twice, identical) | random forest | macro F1 0.9570 | 0.9327 | 1 duplicate | trial limit |
| messy customers (random target) | gradient boosting | ROC-AUC 0.5015 | 0.4734 | 30 duplicates | trial limit |

These are single splits with little tuning, meant as checks of the flow, not as benchmark results.

### Known limits

- Column types, the leakage screen and the choice between one-hot and target encoding are
  decided once on the training split, not per fold. The leakage screen looks at the target.
  Test rows are never involved, so the test score is unaffected; CV can be slightly optimistic.
- The CV score of the selected model is the best of many, so it is optimistic. Report the test score.
- The time budget covers tuning only. The seven default models always run, and CatBoost
  dominates that time on larger tables.
- Phase 4 drops duplicates before the split; the frozen Stage I splits did not. AUCs on the
  same dataset are therefore not from identical rows.

## Recommended follow-up

The reported AutoPilot regressions are fixed and covered. Populate the local
California housing cache if that dataset must be verified without network
access; the empty-file refusal is expected and did not disrupt the other cases.
