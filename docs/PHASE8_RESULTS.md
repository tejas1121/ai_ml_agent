# Phase 7 and Phase 8 benchmark results

This is a descriptive summary of the saved benchmark outputs. Comparisons are paired on
`(dataset, seed)` unless noted; test ROC-AUC is higher-is-better. Statistical p-values below are
the values in the cited analysis CSVs, not newly adjusted unless labeled Holm.

## 1. Setup and reproducibility

| Phase | Dataset and seed coverage | Main tuning flags |
| --- | --- | --- |
| Phase 7 | 8 original datasets x seeds 0, 1, 2 (24 pairs) | `--max-trials 20 --time-budget 900 --per-run-timeout 1800` |
| Phase 8 expanded set | 8 original + 19 selected CC18 datasets x seeds 0, 1, 2 (27 datasets) | Same flags |

Original datasets: blood-transfusion-service-center, credit-approval, credit-g, diabetes, ilpd,
kc1, phoneme, and wdbc. The Phase 8 additions are listed in
[benchmark_cc18.yaml](../configs/benchmark_cc18.yaml). The split protocol used stratified 80/20
train/test splits with the listed seeds.

| Reproducibility check | Exact test-AUC and CV-AUC matches |
| --- | ---: |
| Phase 7 results vs rerun | 24/24 |
| Phase 7 results vs ablation run (autopilot and autopilot_warm) | 48/48 |

Sources: [results.csv](../benchmarks/v2/results.csv),
[results_rerun.csv](../benchmarks/v2/results_rerun.csv), and
[results_ablation.csv](../benchmarks/v2/results_ablation.csv).

## 2. AutoPilot vs Stage I baselines (8 datasets)

AutoPilot's mean test ROC-AUC was **0.857225** over 24 common pairs.

| Stage I baseline | Mean test AUC | AutoPilot W/T/L | Paired Wilcoxon p |
| --- | ---: | ---: | ---: |
| Agent without memory | 0.857324 | 15/0/9 | 0.508766 |
| Agent with memory | 0.856398 | 11/0/13 | 0.877407 |
| Model zoo | 0.861396 | 11/0/13 | 0.374750 |
| AutoGluon | 0.856113 | 13/0/11 | 0.527059 |
| Default XGBoost | 0.837576 | 20/0/4 | 0.000742 |

Only the AutoPilot vs default-XGBoost comparison has an unadjusted p-value below 0.05 in this
table. AutoPilot and `autopilot_planner` have identical test AUC in all 24 Phase 7 pairs.

Sources: [mean_auc.csv](../benchmarks/v2/mean_auc.csv),
[comparisons.csv](../benchmarks/v2/comparisons.csv), and
[direct_auc_ablations.csv](../benchmarks/v2/direct_auc_ablations.csv).

## 3. Warm start on the expanded set

| Paired comparison | Pairs | Mean AUC difference | Wins/ties/losses |
| --- | ---: | ---: | ---: |
| 26-dataset-memory warm minus plain, all 27 datasets | 81 | -0.000130 | 26/36/19 |
| 26-dataset-memory warm minus 7-dataset-memory warm, original 8 | 24 | -0.000405 | 4/13/7 |

The 81-pair AUC row is a descriptive join of completed rows: the original-eight plain rows come
from `results_ablation.csv`, the other plain rows and all 27 warm rows from `results_cc18.csv`.
The existing expanded-set direct-AUC export contains only 19 pairs, so this 81-pair AUC result is
not an exported inferential analysis; no 81-pair Wilcoxon p-value is available. The saved
7-vs-26 memory-size analysis tables are empty, so the 24-pair result above is also descriptive
and has no p-value.

### Best-CV-so-far curves

Each cell is mean `(method - comparator)` best CV score at trials 1/3/5/10/20. Holm-adjusted
p-values were 1.000 at every listed trial.

| Method vs comparator | Pairs | Mean differences at 1/3/5/10/20 | Holm p at each point |
| --- | ---: | --- | --- |
| Warm (26-dataset memory) vs plain, 27 datasets | 81 | +0.000051 / +0.000144 / -0.000035 / +0.000064 / -0.000029 | 1.000 |
| Warm vs plain, original 8 | 24 | +0.000878 / +0.000845 / +0.000579 / +0.000308 / -0.000060 | 1.000 |
| Shuffled warm vs plain, original 8 | 24 | +0.000156 / +0.000004 / +0.000206 / +0.000088 / +0.001191 | 1.000 |
| Shuffled warm vs warm, original 8 | 24 | -0.000722 / -0.000841 / -0.000373 / -0.000219 / +0.001251 | 1.000 |
| k2 warm vs plain, original 8 | 24 | +0.000193 / +0.000182 / -0.000352 / +0.000183 / -0.000058 | 1.000 |
| k2 warm vs warm, original 8 | 24 | -0.000684 / -0.000663 / -0.000931 / -0.000125 / +0.000002 | 1.000 |
| k4 warm vs plain, original 8 | 24 | +0.000107 / +0.000501 / -0.000333 / +0.000259 / +0.000075 | 1.000 |
| k4 warm vs warm, original 8 | 24 | -0.000770 / -0.000344 / -0.000912 / -0.000049 / +0.000136 | 1.000 |

Sources: expanded-set curves in
[cc18_analysis/anytime_comparisons.csv](../benchmarks/v2/cc18_analysis/anytime_comparisons.csv);
original-eight curves and Holm values in
[anytime_comparisons.csv](../benchmarks/v2/anytime_comparisons.csv).

### Ablations and memory coverage

| Method vs plain (original 8) | Pairs | Mean AUC difference | AUC W/T/L | Raw Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| Warm | 24 | +0.000506 | 8/11/5 | 0.806766 |
| Shuffled warm | 24 | -0.001026 | 8/8/8 | 0.876722 |
| k2 warm | 24 | -0.001034 | 1/18/5 | 0.128190 |
| k4 warm | 24 | +0.000419 | 8/9/7 | 0.954708 |

| Warm-start method | Used | Not used |
| --- | ---: | ---: |
| 26-dataset memory, expanded set | 81/81 | 0 |
| Warm, original-eight ablation | 24/24 | 0 |
| Shuffled warm | 24/24 | 0 |
| k2 warm | 9/24 | 15 |
| k4 warm | 18/24 | 6 |

The k2 comparison includes 15 runs where warm start was not applied; do not interpret those as
warm-started runs. The saved analysis attributes k2/k4 rows with warm start not applied to there
being no close stored dataset; the result rows do not record a more specific per-run reason. The
expanded warm rows list two memory donors skipped for having no tuned configs:
banknote-authentication seeds 0 and 1 (`no tuning improved`).

Sources: [direct_auc_ablations.csv](../benchmarks/v2/direct_auc_ablations.csv),
[warm_start_used_counts.csv](../benchmarks/v2/warm_start_used_counts.csv), and
[results_cc18.csv](../benchmarks/v2/results_cc18.csv) and
[timing_analysis/summary.md](../benchmarks/v2/timing_analysis/summary.md).

## 4. Runtime and pass fairness

On the 19 new datasets (57 matched dataset-seed pairs), the pass-1 plain runs totaled **16,546.50
seconds** and pass-2 warm runs totaled **13,197.79 seconds**, an apparent **20.24% lower** total
for warm. Across all 81 matched rows, the raw totals imply 14.46% less time. These are
cross-pass comparisons, not controlled timing estimates.

The separate same-pass timing comparison had 19 pairs:

| Variant vs plain | Variant median | Plain median | Variant total | Plain total | Faster/slower | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 26-dataset-memory warm vs plain | 315.50 s | 295.09 s | 6,925.20 s | 6,982.05 s | 11/8 | 0.890568 |

The same-pass test found no evidence of a timing difference: its p-value is 0.89, and the warm
median was higher. The apparent cross-pass speed-up is confounded by running plain and warm in
different passes, so machine load and pass/order effects can explain it; it should not be
attributed to warm start.

Sources: [results_cc18.csv](../benchmarks/v2/results_cc18.csv),
[time_ablations.csv](../benchmarks/v2/timing_analysis/time_ablations.csv), and
[timing_analysis/summary.md](../benchmarks/v2/timing_analysis/summary.md).

## 5. LLM planner (7B)

The Phase 7 planner had identical test AUC to plain AutoPilot in 24/24 pairs. Its median runtime
was 523.46 s versus 123.67 s for plain AutoPilot (about 4.2x), in the saved 24-pair timing
comparison.

The saved planner diagnosis check covers 8 runs, all seed 0: **49 proposal attempts**, **47
distinct proposals**, **2 duplicates**, and **0 accepted improvements**. The planner's `_beats()`
acceptance margin was 0.002 CV points. For diabetes, the best proposal was 0.835199 versus a
starting CV of 0.833555, a gain of 0.001645; it did not meet that margin. This is below the
planner's acceptance threshold, not evidence that an above-threshold proposal was discarded.

Sources: [direct_auc_ablations.csv](../benchmarks/v2/direct_auc_ablations.csv),
[time_ablations.csv](../benchmarks/v2/time_ablations.csv),
[planner_diagnosis_check.csv](../benchmarks/v2/planner_diagnosis_check.csv),
[results_planner_check.csv](../benchmarks/v2/results_planner_check.csv), and saved
[planner run details](../benchmarks/v2/runs).

### 7B vs 14B

Not yet run. Add the paired proposal, duplicate, accepted-improvement, final-AUC, runtime, and
LLM-time comparison here after the 14B benchmark.

## 6. Limitations

- Four autopilot and four warm result rows are marked `time budget+trial limit` in
  `results_cc18.csv`; the stop-reason field reports both limits together.
- Two banknote-authentication donor entries (seeds 0 and 1) had no tuned configs and were skipped
  from warm memory.
- The planner diagnosis check has only one seed (seed 0); it is not a three-seed planner analysis.
- Stage I baseline results cover only the original eight datasets. The 19 CC18 additions have no
  frozen Stage I baseline comparison here.
- The expanded-set AUC and 7-vs-26 memory-size exports are incomplete, as noted above; those
  descriptive paired calculations should not be mistaken for completed significance analyses.
