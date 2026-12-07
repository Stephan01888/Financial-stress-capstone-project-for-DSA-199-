from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# Financial Stress Prediction Capstone
## 02. Exploratory Data Analysis (EDA)

This notebook explores how mobile-money transaction behaviour and balances vary across the six-month observation window and how those features are associated with the future liquidity-stress target.

These are descriptive analyses, not causal claims. The target is used only for exploration of the labelled training data. The test dataset is not used to make analytical conclusions.
""")
md("## 1. Load data and define transaction groups")
code("""from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50)
ROOT = Path.cwd()
if not (ROOT / "Train (1).csv").exists():
    ROOT = ROOT.parent
train = pd.read_csv(ROOT / "Train (1).csv")
dictionary = pd.read_csv(ROOT / "data_dictionary.csv")
TARGET = "liquidity_stress_next_30d"
months = range(1, 7)
transaction_groups = ["paybill", "merchantpay", "transfer_from_bank", "mm_send", "received", "deposit", "withdraw"]

print("Training shape:", train.shape)
print("Target rate:", round(train[TARGET].mean(), 4))
display(dictionary.groupby("feature_group").size().rename("number_of_columns").to_frame())
""")
md("## 2. Transaction activity across categories")
code("""rows = []
for group in transaction_groups:
    volume_cols = [f"m{m}_{group}_volume" for m in months]
    value_cols = [f"m{m}_{group}_total_value" for m in months]
    present_volume = [c for c in volume_cols if c in train]
    present_value = [c for c in value_cols if c in train]
    if present_volume:
        total_volume = train[present_volume].sum(axis=1)
        total_value = train[present_value].sum(axis=1) if present_value else pd.Series(0,index=train.index)
        rows.append({
            "transaction_group": group,
            "mean_6m_volume_per_snapshot": total_volume.mean(),
            "median_6m_volume_per_snapshot": total_volume.median(),
            "share_with_zero_volume_percent": total_volume.eq(0).mean()*100,
            "no_activity_rows": int(total_volume.eq(0).sum()),
            "activity_rows": int(total_volume.gt(0).sum()),
            "mean_6m_recorded_value_per_snapshot": total_value.mean(),
            "median_6m_recorded_value_per_snapshot": total_value.median(),
            "stress_rate_if_no_activity_percent": train.loc[total_volume.eq(0),TARGET].mean()*100 if total_volume.eq(0).any() else np.nan,
            "stress_rate_if_activity_percent": train.loc[total_volume.gt(0),TARGET].mean()*100 if total_volume.gt(0).any() else np.nan
        })
group_summary = pd.DataFrame(rows).set_index("transaction_group")
display(group_summary.round(2))
""")
md("## 3. Monthly transaction volume patterns")
code("""monthly_volume = {}
for group in transaction_groups:
    cols = [f"m{m}_{group}_volume" for m in months if f"m{m}_{group}_volume" in train]
    if cols:
        monthly_volume[group] = [train[c].mean() for c in cols]
volume_plot = pd.DataFrame(monthly_volume,index=[f"M{m}" for m in months])
display(volume_plot.round(3))
ax = volume_plot.plot(figsize=(12,5),marker="o")
ax.set_title("Average monthly transaction volume by transaction type")
ax.set_xlabel("Month (M1 newest, M6 oldest)")
ax.set_ylabel("Average transaction count per snapshot")
plt.tight_layout()
plt.show()
""")
md("## 4. Monthly transaction value patterns")
code("""monthly_value = {}
for group in transaction_groups:
    cols = [f"m{m}_{group}_total_value" for m in months if f"m{m}_{group}_total_value" in train]
    if cols:
        monthly_value[group] = [train[c].mean() for c in cols]
value_plot = pd.DataFrame(monthly_value,index=[f"M{m}" for m in months])
display(value_plot.round(2))
ax = value_plot.plot(figsize=(12,5),marker="o")
ax.set_title("Average monthly recorded transaction value by type")
ax.set_xlabel("Month (M1 newest, M6 oldest)")
ax.set_ylabel("Mean recorded value per snapshot")
plt.tight_layout()
plt.show()
print("Note: transaction values are shown by event type. Adding incoming and outgoing event values together would not represent net cash flow.")
""")
md("## 5. Compare transaction behaviour by target class")
code("""class_rows = []
for group in transaction_groups:
    vol_cols = [f"m{m}_{group}_volume" for m in months if f"m{m}_{group}_volume" in train]
    val_cols = [f"m{m}_{group}_total_value" for m in months if f"m{m}_{group}_total_value" in train]
    if vol_cols:
        temp = pd.DataFrame({
            "target": train[TARGET],
            "six_month_volume": train[vol_cols].sum(axis=1),
            "six_month_value": train[val_cols].sum(axis=1)
        })
        for target_value, part in temp.groupby("target"):
            class_rows.append({
                "transaction_group": group,
                "target": int(target_value),
                "mean_volume": part["six_month_volume"].mean(),
                "median_volume": part["six_month_volume"].median(),
                "mean_value": part["six_month_value"].mean(),
                "median_value": part["six_month_value"].median()
            })
class_comparison = pd.DataFrame(class_rows)
display(class_comparison.round(2))
""")
md("## 6. Compare balance trajectories by target")
code("""balance_cols = [f"m{m}_daily_avg_bal" for m in months]
balance_by_target = train.groupby(TARGET)[balance_cols].mean().T
balance_median_by_target = train.groupby(TARGET)[balance_cols].median().T
balance_by_target.index = [f"M{m}" for m in months]
balance_median_by_target.index = [f"M{m}" for m in months]
balance_by_target.columns = ["No stress (0)", "Stress (1)"]
balance_median_by_target.columns = ["No stress (0)", "Stress (1)"]
print("Mean daily average balances by target:")
display(balance_by_target.round(2))
print("Median daily average balances by target:")
display(balance_median_by_target.round(2))
ax = balance_by_target.plot(figsize=(9,4),marker="o")
ax.set_title("Mean daily average balance by target class")
ax.set_xlabel("Month (M1 newest, M6 oldest)")
ax.set_ylabel("Mean daily average balance")
plt.tight_layout()
plt.show()
""")
md("## 7. Examine target rates across feature ranges")
code("""analysis_features = ["arpu","age","x_90_d_activity_rate","m1_daily_avg_bal","m6_daily_avg_bal"]
# Total six-month transaction volume is a derived descriptive feature, not a source column.
all_volume_cols = [c for c in train.columns if c.endswith("_volume")]
train_eda = train.copy()
train_eda["total_volume_6m_all_types"] = train_eda[all_volume_cols].sum(axis=1)
analysis_features.append("total_volume_6m_all_types")

for feature in analysis_features:
    bands = pd.qcut(train_eda[feature],q=4,duplicates="drop")
    table = train_eda.groupby(bands,observed=False)[TARGET].agg(records="count",stress_rate="mean")
    table["stress_rate_percent"] = table["stress_rate"]*100
    print(f"Stress rate by quartile of {feature}:")
    display(table[["records","stress_rate_percent"]].round(2))
""")
md("## 8. Rank numerical features by association with the target")
code("""numeric = train.select_dtypes(include="number").drop(columns=[TARGET],errors="ignore")
spearman = numeric.corrwith(train[TARGET],method="spearman").dropna()
correlation_table = spearman.reindex(spearman.abs().sort_values(ascending=False).head(20).index).to_frame("spearman_correlation_with_target")
display(correlation_table.round(4))
print("These are univariate associations. Correlation does not establish causation and does not replace validation-based feature selection.")
""")
md("## 9. Check repeated feature vectors and identifier limitations")
code("""feature_columns = [c for c in train.columns if c not in ["ID",TARGET]]
duplicate_feature_vectors = int(train[feature_columns].duplicated().sum())
print("Rows with feature vectors identical to an earlier row (excluding ID and target):", duplicate_feature_vectors)
print("Unique snapshot IDs:", train["ID"].nunique())
print("The data dictionary describes ID as a unique snapshot-entry identifier, not a persistent customer key.")
print("Identical feature vectors do not prove that two rows belong to the same customer. A persistent customer identifier would be needed to confirm that.")
""")
md("## 10. EDA conclusions and modelling implications")
code("""print("EDA SUMMARY")
print("- The training target is imbalanced; use Log Loss and ROC-AUC as the main evaluation metrics.")
print("- Transaction behaviour is represented across seven channels and six months.")
print("- Zero transaction volumes can be meaningful no-activity observations.")
print("- Compare channels separately; incoming and outgoing values should not be casually netted or interpreted as cash balance.")
print("- The balance features have a broad spread; inspect skew and robust summaries before selecting transformations.")
print("- Feature-target associations are exploratory only. Confirm usefulness through cross-validation.")
print("- A persistent customer key is not supplied in the data dictionary; grouped validation cannot be justified from the available ID alone.")
""")
md("""## 11. Next step

The next stage is controlled feature engineering and a leakage-safe validation design. Candidate features include six-month totals, recent-versus-old changes, activity consistency, and category-specific transaction intensity. All transformations must be calculated using information available at the prediction point and fitted within training folds where appropriate.
""")

nb=nbf.v4.new_notebook(cells=cells)
nb.metadata={"kernelspec":{"display_name":"Python 3 (ipykernel)","language":"python","name":"python3"},"language_info":{"name":"python"}}
out=ROOT/"notebooks"/"02_exploratory_data_analysis.ipynb"
nbf.write(nb,out)
print(f"Created {len(cells)} cells: {out}")
