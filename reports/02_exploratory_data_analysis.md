# Financial Stress Prediction Capstone
## Exploratory Data Analysis (EDA)

### 1. Purpose

This stage explores transaction activity, recorded transaction values, balances, and their descriptive relationships with the target liquidity_stress_next_30d. The analysis uses the labelled training dataset only.

M1 is the most recent month and M6 is the oldest month. Results are descriptive and do not establish causality.

### 2. Transaction channels

The data dictionary contains seven transaction channels, each measured over six months:
- Paybill payments
- Merchant payments
- Transfers from bank
- Mobile-money sends
- Money received
- Cash deposits
- Cash withdrawals

### 3. Six-month transaction activity

Average transaction volumes are totals across six months per snapshot entry.

| Transaction channel | Mean volume | Median volume | No-activity rows | No-activity share |
|---|---:|---:|---:|---:|
| Money received | 37.14 | 26 | 458 | 1.15% |
| Mobile-money sends | 35.06 | 23 | 795 | 1.99% |
| Cash withdrawals | 29.83 | 21 | 132 | 0.33% |
| Cash deposits | 28.13 | 20 | 285 | 0.71% |
| Paybill payments | 19.17 | 12 | 2,085 | 5.21% |
| Merchant payments | 17.51 | 11 | 3,066 | 7.67% |
| Transfers from bank | 7.47 | 3 | 8,402 | 21.01% |

Transfer-from-bank activity has the highest share of zero activity. This is a valid possible customer behaviour and should not be converted into missing data.

### 4. No-activity groups and observed stress rates

| Transaction channel | Rows with no activity | Stress rate with no activity | Stress rate with activity |
|---|---:|---:|---:|
| Cash deposits | 285 | 29.47% | 14.90% |
| Money received | 458 | 27.51% | 14.86% |
| Transfers from bank | 8,402 | 18.22% | 14.14% |
| Merchant payments | 3,066 | 18.10% | 14.74% |
| Paybill payments | 2,085 | 16.93% | 14.89% |
| Mobile-money sends | 795 | 14.34% | 15.01% |
| Cash withdrawals | 132 | 12.12% | 15.01% |

The no-deposit and no-received groups have notably higher observed stress rates, but they are small groups (285 and 458 rows respectively). These differences should be investigated in validation and not treated as deterministic rules or causal effects.

### 5. Transaction values: means versus medians

For every transaction channel, the positive-target group has a higher six-month mean recorded transaction value than the negative-target group, while its median recorded value is lower. Examples:

| Channel | Mean value, no stress | Mean value, stress | Median value, no stress | Median value, stress |
|---|---:|---:|---:|---:|
| Paybill | 193,378.81 | 243,374.06 | 34,046.57 | 20,226.14 |
| Merchant payments | 124,632.70 | 154,190.97 | 19,403.30 | 11,179.70 |
| Mobile-money sends | 583,764.84 | 745,173.39 | 103,025.84 | 74,782.14 |
| Money received | 519,726.40 | 606,770.72 | 108,992.98 | 66,718.63 |
| Cash deposits | 688,390.35 | 776,448.73 | 148,642.33 | 86,156.10 |
| Cash withdrawals | 599,046.82 | 738,694.53 | 137,047.76 | 89,532.61 |

This mean/median reversal suggests skewed distributions and influential high-value observations. It would be misleading to conclude that stressed customers generally transact more based on means alone. Median, quantile, and distribution analysis should accompany averages.

### 6. Balance patterns across the six months

Mean daily average balances by target:

| Month | No stress | Stress |
|---|---:|---:|
| M1 (newest) | 14,798.98 | 14,034.57 |
| M2 | 14,705.55 | 14,068.62 |
| M3 | 14,763.95 | 13,901.63 |
| M4 | 13,749.78 | 20,162.58 |
| M5 | 13,807.86 | 20,488.77 |
| M6 (oldest) | 13,623.48 | 20,694.12 |

Median daily average balances by target:

| Month | No stress | Stress |
|---|---:|---:|
| M1 (newest) | 5,412.72 | 3,366.28 |
| M2 | 5,342.01 | 3,443.01 |
| M3 | 5,386.67 | 3,423.94 |
| M4 | 5,125.84 | 4,630.27 |
| M5 | 5,142.89 | 4,412.76 |
| M6 (oldest) | 5,112.72 | 4,553.08 |

The median balance is lower for the stress group in every month, with the largest separation in the most recent months. The much higher means for the stress group in older months, despite lower medians, indicate a strong upper tail. This is why mean-only analysis would be misleading.

### 7. Target rates across feature ranges

The training data was divided into quartiles for selected numerical variables. Observed stress rates:

| Feature | Lowest quartile | Second quartile | Third quartile | Highest quartile |
|---|---:|---:|---:|---:|
| ARPU | 17.07% | 15.14% | 12.54% | 15.25% |
| Age | 15.04% | 15.40% | 14.76% | 14.82% |
| 90-day activity rate | 17.95% | 14.99% | 13.12% | 13.94% |
| M1 daily average balance | 19.56% | 15.47% | 12.64% | 12.33% |
| M6 daily average balance | 14.69% | 16.18% | 11.07% | 18.06% |
| Total six-month transaction volume | 18.27% | 15.16% | 12.48% | 13.97% |

Lower recent balance and lower activity are associated with higher observed stress rates in these univariate comparisons. Some relationships are non-monotonic, so simple linear assumptions may not capture the patterns.

### 8. Rank correlations with the target

The largest absolute Spearman correlations are weak. The highest-ranked features include deposit volume/value and recent balance measures; the largest absolute coefficient is approximately 0.093.

This indicates that no single numerical feature has a strong monotonic relationship with the target. Predictive performance may depend on combinations of features, temporal changes, and nonlinear patterns. Correlation ranking is exploratory and must not be used as the sole feature-selection method.

### 9. Data integrity and modelling implications

- No exact duplicate feature vectors were found after excluding ID and the target.
- No persistent customer-level identifier is described in the data dictionary. We cannot confirm whether separate snapshot rows belong to the same real customer.
- ID should be retained for submission matching but excluded from model predictors.
- Zero values often indicate no activity, not missing data.
- Transaction value means are sensitive to extreme observations. Inspect distributions and use robust statistics before applying transformations or outlier handling.
- The relationship between balances and stress differs between means and medians. Preserve this distinction in the final interpretation.
- The evaluation must prioritize Log Loss (60%) and ROC-AUC (40%), not accuracy alone.

### 10. Conclusion

The exploratory analysis suggests that recent balance levels, activity frequency, and the distribution of deposits and receipts may carry useful predictive information. However, the observed relationships are not causal and some subgroup results are based on small counts.

The next stage is feature engineering and a leakage-aware validation design. Candidate features include six-month totals, recent-versus-old changes, transaction-channel mix, activity consistency, and robust balance summaries. Their usefulness must be established through validation rather than assumed from these descriptive results.
