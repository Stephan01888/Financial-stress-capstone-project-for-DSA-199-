# Financial Stress Prediction Capstone

## Assignment objective

Build a machine-learning model that predicts whether a customer snapshot is likely to experience liquidity stress within the next 30 days, using six months of mobile-money transaction history.

The target column is `liquidity_stress_next_30d`:
- `1`: liquidity stress within the next 30 days.
- `0`: no liquidity stress within the next 30 days.

The assignment evaluates predictions using:
- Log Loss: 60%.
- ROC-AUC: 40%.

The exact formula for combining the two metrics is not specified in the supplied brief. The project therefore reports both metrics separately.

## Dataset

| File | Description |
|---|---|
| `Train (1).csv` | Labelled training data |
| `Test.csv` | Unlabelled data for final predictions |
| `data_dictionary.csv` | Column definitions and feature descriptions |
| `project description.txt` | Original assignment brief |

The training data contains 40,000 rows and 184 columns. The test data contains 30,000 rows and 183 columns. The target is present only in the training data. M1 is the most recent month and M6 is the oldest month.

## Project structure

```text
financial stress/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_feature_engineering_and_baseline.ipynb
│   └── 04_cross_validation.ipynb
├── reports/
│   ├── 01_data_understanding.md
│   ├── 02_exploratory_data_analysis.md
│   ├── 03_baseline_modeling.md
│   ├── 04_cross_validation.md
│   ├── 03_baseline_metrics.csv
│   ├── 03_validation_predictions.csv
│   ├── 04_cross_validation_folds.csv
│   └── 04_cross_validation_summary.csv
├── scripts/
│   ├── 01_profile_data.py
│   ├── build_data_understanding_notebook.py
│   ├── build_eda_notebook.py
│   ├── build_baseline_notebook.py
│   └── build_cv_notebook.py
├── data_dictionary.csv
├── project description.txt
├── Test.csv
├── Train (1).csv
├── requirements.txt
└── README.md
```

## Environment setup

Use Python 3.10 or later.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name financial-stress-capstone --display-name "Python (Financial Stress Capstone)"
```

Open the notebooks folder in VS Code and select the `Python (Financial Stress Capstone)` kernel.

## Notebook sequence

1. **01 Data Understanding:** inspect the files, target, schema and data quality.
2. **02 Exploratory Data Analysis:** examine transaction activity, transaction values, balances and descriptive target relationships.
3. **03 Feature Engineering and Baseline:** create historical summary features and compare dummy, logistic regression and histogram gradient boosting baselines.
4. **04 Cross-Validation:** compare logistic regression and histogram gradient boosting using five-fold stratified cross-validation.

The notebooks contain executed outputs and charts. The reports folder contains written summaries of the findings.

## Current preliminary results

Five-fold stratified cross-validation produced the following baseline results:

| Model | Mean Log Loss | Mean ROC-AUC |
|---|---:|---:|
| Histogram gradient boosting | 0.25489 | 0.90276 |
| Logistic regression | 0.32527 | 0.82734 |

These are preliminary validation results, not final competition or deployment results. Further tuning, calibration checks, subgroup evaluation and final test prediction remain.

## Important limitations and responsible use

- The supplied data dictionary describes `ID` as a unique snapshot-entry identifier, not a persistent customer identifier. If multiple snapshots belong to the same customer, row-based validation may overestimate generalisation. This must be clarified with the assignment provider if possible.
- `ID` is used for matching predictions and must not be used as a model feature.
- Zero transaction counts and values can represent no activity; they are not automatically missing data.
- Observed relationships are descriptive associations, not proof of causation.
- Financial stress predictions should not be treated as definitive diagnoses or used for consequential customer decisions without appropriate human review, fairness assessment and validation.
- Confirm the dataset's license and redistribution permissions before sharing the raw data outside the intended academic assignment.

## Reproducibility

The analysis scripts in `scripts/` generate the corresponding notebooks. Notebooks read the original CSV files without modifying them. The original assignment files should be preserved unchanged.
