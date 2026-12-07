# Financial Stress Prediction Capstone
## Data Understanding and Initial Quality Assessment

### 1. Objective

The assignment asks for a machine-learning model that predicts whether a customer snapshot will experience liquidity stress within the next 30 days, using six months of mobile-money transaction history.

The target variable is liquidity_stress_next_30d:
- 1: liquidity stress within the next 30 days.
- 0: no liquidity stress within the next 30 days.

The supplied data dictionary defines M1 as the most recent month and M6 as the oldest month.

### 2. Dataset overview

| Dataset | Rows | Columns |
|---|---:|---:|
| Training | 40,000 | 184 |
| Test | 30,000 | 183 |
| Data dictionary | 184 definitions | 4 |

The training dataset contains 183 non-target columns, including the ID field, plus one target column. After excluding ID from modelling, there are 182 usable original predictors. The test dataset contains the same 183 non-target columns but does not include the target.

### 3. Target distribution

| Target | Meaning | Records | Share |
|---|---|---:|---:|
| 0 | No liquidity stress | 34,000 | 85.0% |
| 1 | Liquidity stress | 6,000 | 15.0% |
| **Total** | | **40,000** | **100.0%** |

The target is imbalanced. A model that predicts class 0 for every row would achieve 85% accuracy while failing to identify any positive cases. Accuracy is therefore not an adequate primary evaluation measure. The assignment's Log Loss and ROC-AUC metrics must guide model selection.

### 4. Data quality assessment

| Check | Result |
|---|---:|
| Missing cells in training data | 0 |
| Missing cells in test data | 0 |
| Exact duplicate training rows | 0 |
| Exact duplicate test rows | 0 |
| Duplicate training IDs | 0 |
| Duplicate test IDs | 0 |
| ID overlap between train and test | 0 |
| Constant columns in training data | 0 |
| Constant columns in test data | 0 |
| Training predictor columns absent from test | 0 |
| Test columns absent from training predictors | 0 |
| Training columns absent from data dictionary | 0 |

The supplied data is structurally consistent. No imputation is required for missing values at this stage. This does not mean that all values are valid or that outliers do not exist; further checks are required.

### 5. Initial observations

#### 5.1 Class imbalance

Only 15% of training rows have a positive target. Model evaluation should include Log Loss and ROC-AUC, as required by the assignment. Validation must preserve a representative class distribution.

#### 5.2 Transaction features and zero values

Many transaction-volume and transaction-value features can legitimately be zero when no transaction of that type occurred during a month. These zeros must not automatically be treated as missing values.

#### 5.3 Skewed numerical variables

The ARPU feature has a mean of approximately 24,480.98 and a median of approximately 7,070.80. The difference suggests a strongly right-skewed distribution. The daily average balance features also have means substantially above their medians. Distribution plots and robust summaries will be useful in the next EDA stage.

#### 5.4 Descriptive target rates by profile

Observed stress rates differ across some customer segments:

| Segment | Records | Stress rate |
|---|---:|---:|
| HVC | 3,736 | 19.03% |
| LVC | 15,732 | 17.23% |
| MVC | 20,532 | 12.56% |

Observed stress rates by earning pattern:

| Earning pattern | Records | Stress rate |
|---|---:|---:|
| Weekly Earner | 24,116 | 15.18% |
| Irregular Earner | 6,040 | 15.10% |
| Monthly Earner | 9,844 | 14.51% |

These are unadjusted descriptive comparisons. They do not establish that a segment or earning pattern causes financial stress. Differences may be influenced by other variables.

#### 5.5 Average balance pattern

Across the six months, mean daily average balances are approximately 14,600–14,800, while medians are approximately 5,060–5,083. The mean is much higher than the median, indicating that a smaller number of high-balance observations influence the average. The mean alone does not describe a typical row particularly well.

### 6. Important modelling considerations

1. Exclude ID from predictive features. The data dictionary describes it as a unique row identifier used for submission matching.
2. Keep the target out of the test data and all predictor transformations.
3. Fit preprocessing steps using training folds only to avoid data leakage.
4. Treat zero transaction amounts as possible no-activity indicators unless the data dictionary or further evidence establishes another meaning.
5. Do not remove outliers automatically. First inspect whether they are plausible financial observations or data errors.
6. The data dictionary describes IDs as snapshot-entry identifiers but does not provide a persistent customer-level key. We therefore cannot yet confirm whether multiple rows belong to the same underlying customer. This limitation must be considered when designing validation.
7. Group differences are associations, not causal evidence.

### 7. Conclusion

The initial inspection confirms that the datasets are complete in terms of missingness, have consistent schemas, and contain a 15% positive target class. The next stage is exploratory data analysis of transaction behaviour over time, including paybill payments, merchant payments, bank transfers, deposits, withdrawals, and daily balances.

No predictive model has been trained at this stage. Model performance and business conclusions will only be reported after reproducible validation and evaluation.
