# Financial Stress Prediction Capstone
## Feature Engineering and Initial Baseline Models

### 1. Objective

This stage creates additional features from the six-month historical transaction window and establishes reproducible baseline model performance. The target is liquidity_stress_next_30d.

### 2. Feature engineering

The original data has 183 non-target columns, including the row identifier. ID and the target were excluded from model inputs, leaving 182 original predictors.

Sixty-five additional features were engineered from the existing historical variables, giving 247 model inputs. The derived features include:
- Six-month transaction volume and recorded value by channel.
- Recent three-month versus older three-month transaction volume ratios.
- Number of active months per transaction channel.
- Average recorded value per transaction by channel.
- Total six-month transaction volume across channels and number of active channels.
- Six-month mean, median and standard deviation of daily average balance.
- Recent versus older balance averages, absolute difference and ratio.

All engineered features use the supplied six-month historical window. No target information or ID value is used to construct model inputs.

### 3. Validation design

A stratified 80/20 holdout split was used:
- Training fold: 32,000 rows.
- Validation fold: 8,000 rows.
- Positive class rate: 15% in both folds.
- Random seed: 42.

Preprocessing was placed inside scikit-learn pipelines so that imputation, scaling and one-hot encoding are fitted on the training fold only.

**Important limitation:** The data dictionary defines ID as a unique snapshot-entry identifier and does not provide a persistent customer identifier. The holdout split is therefore stratified by row, not grouped by customer. If the data contains multiple snapshots from the same customer, validation performance may be optimistic. The results are provisional until this limitation is resolved or acknowledged by the assignment provider.

### 4. Baseline model results

| Model | Validation Log Loss | Validation ROC-AUC | Brier Score |
|---|---:|---:|---:|
| Dummy prior baseline | 0.42271 | 0.50000 | 0.12750 |
| Logistic regression | 0.32933 | 0.82332 | 0.09830 |
| Histogram gradient boosting | **0.25753** | **0.90109** | **0.07776** |

Histogram gradient boosting performed best among the three initial models on this holdout set. Compared with the dummy prior baseline, it reduced Log Loss and substantially improved ranking performance.

Logistic regression also improved on the dummy baseline, providing a useful simpler benchmark.

### 5. Interpretation

- The dummy model confirms the minimum performance obtained by predicting the training prior for every validation row.
- Logistic regression captures useful signal with a relatively simple linear decision function.
- Histogram gradient boosting captures nonlinear relationships and feature interactions that the linear model may miss.
- The Brier score is included as a supplementary measure of probability error. The assignment's specified primary metrics remain Log Loss and ROC-AUC.
- The exact formula for combining Log Loss and ROC-AUC into a single leaderboard score was not provided in the assignment brief. No combined score has therefore been invented.

### 6. Status and next steps

These results are an initial baseline, not a final competition result. Before selecting a final model:
1. Confirm whether the assignment provider can supply a persistent customer key or clarify whether rows are independent customer snapshots.
2. Run stratified cross-validation and report fold-level variation.
3. Tune the strongest model using validation-safe procedures.
4. Check probability calibration and performance across important subgroups.
5. Generate test probabilities only after selecting the model and validation strategy.
6. Save the final model, prediction file and reproducibility instructions.

The current best baseline is histogram gradient boosting, with validation Log Loss 0.25753 and ROC-AUC 0.90109 on the provisional stratified holdout.
