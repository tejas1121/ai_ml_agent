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

## Recommended follow-up

The reported AutoPilot regressions are fixed and covered. Populate the local
California housing cache if that dataset must be verified without network
access; the empty-file refusal is expected and did not disrupt the other cases.
