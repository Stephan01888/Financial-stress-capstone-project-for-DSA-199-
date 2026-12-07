# Financial Stress Prediction

A machine learning capstone project that uses six months of mobile money transaction history to predict whether a customer is likely to experience liquidity stress in the next 30 days.

## Problem

Mobile money transactions can contain early behavioural signals of financial pressure. This project explores whether transaction patterns, customer profiles, activity, and account balances can help identify customers at risk of near-term liquidity stress.

## Repository contents

| File | Description |
|---|---|
| Train (1).csv | Training dataset, including the target column liquidity_stress_next_30d. |
| Test.csv | Test dataset without the target column. |
| data_dictionary.csv | Feature names, data types, feature groups, and descriptions. |
| project description.txt | Original capstone challenge brief and evaluation criteria. |

## Target variable

liquidity_stress_next_30d is a binary classification target:
- 1: liquidity stress in the next 30 days.
- 0: no liquidity stress in the next 30 days.

The feature set includes customer profile attributes, activity rates, and six months of mobile money behaviour, including paybill and merchant payments, bank transfers, peer-to-peer transfers, deposits, withdrawals, and average daily balances.

## Evaluation

The challenge specifies two metrics:
- **Log Loss (60%)**: evaluates the quality of predicted probabilities and penalises confident incorrect predictions.
- **ROC-AUC (40%)**: evaluates how well the model ranks customers who experience liquidity stress above those who do not.

Because Log Loss is probability-sensitive, calibration and leakage prevention matter, not just classification accuracy.

## Getting started

Create and activate a Python virtual environment, then install common data science packages:

    pip install pandas numpy matplotlib seaborn scikit-learn jupyter

Load the datasets:

    import pandas as pd
    train = pd.read_csv("Train (1).csv")
    test = pd.read_csv("Test.csv")
    print(train.shape)
    print(test.shape)
    print(train.head())

## Suggested workflow

1. Inspect dataset dimensions, data types, missing values, duplicates, and target distribution.
2. Perform exploratory analysis of customer profiles and transaction behaviour.
3. Establish a stratified validation strategy that reflects the competition's evaluation setup.
4. Build a leakage-safe preprocessing and modelling pipeline.
5. Compare baseline and stronger models using both Log Loss and ROC-AUC.
6. Calibrate predicted probabilities where validation evidence supports it.
7. Generate test-set probabilities and prepare the required submission format.

## Responsible use

Financial-stress predictions should be treated as risk signals, not definitive judgments about a person. Any real-world use should include privacy safeguards, fairness checks, human oversight, and a process for customers to challenge or correct decisions. Confirm the dataset's license and redistribution permissions before using it outside the intended project.
