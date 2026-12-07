# Financial Stress Prediction Capstone
## Five-Fold Cross-Validation and Baseline Model Selection

### 1. Purpose

The initial 80/20 holdout results suggested that histogram gradient boosting performed better than logistic regression. Five-fold stratified cross-validation was run to check whether this result was consistent across different partitions of the labelled training data.

### 2. Validation setup

- Folds: 5
- Split strategy: StratifiedKFold
- Shuffle: enabled
- Random seed: 42
- Preprocessing: fitted inside each model pipeline on each training fold
- Primary metrics: Log Loss and ROC-AUC
- Supplementary metric: Brier score

### 3. Cross-validation results

| Model | Mean Log Loss | Std. Log Loss | Mean ROC-AUC | Std. ROC-AUC | Mean Brier |
|---|---:|---:|---:|---:|---:|
| Histogram gradient boosting | **0.25489** | 0.00395 | **0.90276** | 0.00434 | **0.07681** |
| Logistic regression | 0.32527 | 0.00777 | 0.82734 | 0.00864 | 0.09568 |

Histogram gradient boosting outperformed logistic regression on all three reported metrics. Its fold-to-fold variation was also relatively small.

### 4. Fold-level results

| Model | Fold | Log Loss | ROC-AUC |
|---|---:|---:|---:|
| Logistic regression | 1 | 0.31936 | 0.83286 |
| Logistic regression | 2 | 0.32602 | 0.82499 |
| Logistic regression | 3 | 0.32260 | 0.83228 |
| Logistic regression | 4 | 0.32003 | 0.83340 |
| Logistic regression | 5 | 0.33836 | 0.81316 |
| Histogram gradient boosting | 1 | 0.24835 | 0.90977 |
| Histogram gradient boosting | 2 | 0.25474 | 0.90203 |
| Histogram gradient boosting | 3 | 0.25788 | 0.90003 |
| Histogram gradient boosting | 4 | 0.25539 | 0.90341 |
| Histogram gradient boosting | 5 | 0.25812 | 0.89856 |

### 5. Model selection decision

Histogram gradient boosting is the current leading candidate because it has:
- Lower average Log Loss.
- Higher average ROC-AUC.
- Lower average Brier score.
- Consistent results across the five folds.

This is a baseline model-selection decision, not a claim that the model is fully optimized or ready for deployment.

### 6. Validation limitation

The data dictionary describes ID as a unique row identifier for a customer snapshot entry, not a persistent customer identifier. Cross-validation was therefore stratified by row. If multiple rows can represent the same underlying customer, the folds may contain related records and the measured performance may be optimistic.

A persistent customer key or confirmation that each row represents an independent customer is needed to resolve this limitation.

### 7. Next steps

1. Tune the leading model with a controlled search and compare the same primary metrics.
2. Assess probability calibration.
3. Evaluate performance across relevant customer subgroups.
4. Confirm the expected submission file format and exact target probability column.
5. Refit the selected pipeline on all labelled training rows and generate test predictions only after the validation design is accepted.
