from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# Financial Stress Prediction Capstone
## 01. Data Understanding and Initial Quality Assessment

**Purpose:** Understand the supplied training and test datasets before cleaning, feature engineering, or model development.

**Prediction target:** liquidity_stress_next_30d
- 1 = liquidity stress within the next 30 days
- 0 = no liquidity stress within the next 30 days

The dataset contains six months of historical mobile-money behaviour. According to the data dictionary, M1 is the most recent month and M6 is the oldest. All findings below are calculated from the supplied CSV files. The original files are not modified.
""")
md("## 1. Import libraries and load the supplied data")
code("""from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 30)
ROOT = Path.cwd()
if not (ROOT / "Train (1).csv").exists():
    ROOT = ROOT.parent
train = pd.read_csv(ROOT / "Train (1).csv")
test = pd.read_csv(ROOT / "Test.csv")
data_dictionary = pd.read_csv(ROOT / "data_dictionary.csv")
TARGET = "liquidity_stress_next_30d"
ID_COL = "ID"

print(f"Training data: {train.shape[0]:,} rows × {train.shape[1]:,} columns")
print(f"Test data: {test.shape[0]:,} rows × {test.shape[1]:,} columns")
print(f"Data dictionary: {data_dictionary.shape[0]:,} definitions")
display(train.head())
""")
md("## 2. Understand the target and dataset schema")
code("""print("Target in training:", TARGET in train.columns)
print("Target in test:", TARGET in test.columns)
print("ID in both datasets:", ID_COL in train.columns and ID_COL in test.columns)
print("\\nTarget counts:")
display(train[TARGET].value_counts().sort_index().rename(index={0:"No stress (0)",1:"Stress (1)"}).to_frame("records"))
print("\\nTarget proportions (%):")
display((train[TARGET].value_counts(normalize=True).sort_index()*100).rename(index={0:"No stress (0)",1:"Stress (1)"}).round(2).to_frame("percent"))
display(data_dictionary.loc[data_dictionary["column_name"].isin([TARGET, ID_COL])])
""")
md("## 3. Check data quality and train/test consistency")
code("""train_missing, test_missing = train.isna().sum(), test.isna().sum()
quality_checks = pd.DataFrame({
    "check": ["Training missing cells","Test missing cells","Exact duplicate training rows","Exact duplicate test rows","Duplicate training IDs","Duplicate test IDs","Train/test ID overlap","Constant training columns","Constant test columns"],
    "result": [int(train_missing.sum()),int(test_missing.sum()),int(train.duplicated().sum()),int(test.duplicated().sum()),int(train[ID_COL].duplicated().sum()),int(test[ID_COL].duplicated().sum()),len(set(train[ID_COL].astype(str)) & set(test[ID_COL].astype(str))),int((train.nunique(dropna=False)<=1).sum()),int((test.nunique(dropna=False)<=1).sum())]
})
display(quality_checks)
print("Training columns with missing values:")
display(train_missing[train_missing.gt(0)].to_frame("missing_count"))
print("Test columns with missing values:")
display(test_missing[test_missing.gt(0)].to_frame("missing_count"))
train_features, test_features = set(train.columns)-{TARGET}, set(test.columns)
print("Features missing from test:", sorted(train_features-test_features))
print("Unexpected test features:", sorted(test_features-train_features))
dictionary_columns = set(data_dictionary["column_name"].astype(str))
print("Train columns absent from dictionary:", sorted(set(train.columns)-dictionary_columns))
print("Dictionary columns absent from train:", sorted(dictionary_columns-set(train.columns)))
""")
md("## 4. Examine target class balance")
code("""counts = train[TARGET].value_counts().sort_index()
percent = train[TARGET].value_counts(normalize=True).sort_index()*100
fig, axes = plt.subplots(1,2,figsize=(12,4))
axes[0].bar(["No stress (0)","Stress (1)"],[counts.get(0,0),counts.get(1,0)])
axes[0].set_title("Training records by target class")
axes[0].set_ylabel("Records")
for i,v in enumerate([counts.get(0,0),counts.get(1,0)]): axes[0].text(i,v,f"{v:,}",ha="center",va="bottom")
axes[1].bar(["No stress (0)","Stress (1)"],[percent.get(0,0),percent.get(1,0)])
axes[1].set_title("Target class proportions")
axes[1].set_ylabel("Percent")
for i,v in enumerate([percent.get(0,0),percent.get(1,0)]): axes[1].text(i,v,f"{v:.1f}%",ha="center",va="bottom")
plt.tight_layout()
plt.show()
print(f"Positive class rate: {train[TARGET].mean():.1%}")
print("Class imbalance means accuracy alone would be misleading.")
""")
md("## 5. Inspect feature types, cardinality, and numerical distributions")
code("""print("Data type counts:")
display(train.dtypes.astype(str).value_counts().rename("column_count").to_frame())
cardinality = pd.DataFrame({"dtype":train.dtypes.astype(str),"unique_values":train.nunique(dropna=False),"missing_values":train.isna().sum()}).sort_values(["unique_values","dtype"])
display(cardinality.head(25))
numeric_cols = train.select_dtypes(include="number").columns.drop(TARGET,errors="ignore")
display(train[numeric_cols].describe(percentiles=[.01,.05,.25,.50,.75,.95,.99]).T.head(30))
transaction_examples = [c for c in train.columns if c.endswith("_volume")][:12]
display((train[transaction_examples].eq(0).mean()*100).round(1).rename("zero_percent").to_frame())
""")
md("## 6. Explore customer profile categories against the target")
code("""profile_columns = ["gender","region","smartphone","segment","earning_pattern"]
for col in profile_columns:
    grouped = train.groupby(col,dropna=False)[TARGET].agg(records="count",stress_rate="mean")
    grouped["stress_rate_percent"] = grouped["stress_rate"]*100
    print(f"Target rate by {col}:")
    display(grouped[["records","stress_rate_percent"]].sort_values("stress_rate_percent",ascending=False).round(2))
fig, axes = plt.subplots(1,2,figsize=(13,4))
(train.groupby("segment")[TARGET].mean()*100).sort_values(ascending=False).plot(kind="bar",ax=axes[0],title="Stress rate by customer segment")
(train.groupby("earning_pattern")[TARGET].mean()*100).sort_values(ascending=False).plot(kind="bar",ax=axes[1],title="Stress rate by earning pattern")
axes[0].set_ylabel("Stress rate (%)")
axes[1].set_ylabel("Stress rate (%)")
plt.tight_layout()
plt.show()
""")
md("## 7. Examine average daily balance over six months")
code("""balance_cols = [f"m{i}_daily_avg_bal" for i in range(1,7)]
balance_summary = pd.DataFrame({"mean_balance":train[balance_cols].mean(),"median_balance":train[balance_cols].median()})
balance_summary.index = [f"M{i}" for i in range(1,7)]
display(balance_summary.round(2))
chronological = train[[f"m{i}_daily_avg_bal" for i in range(6,0,-1)]].mean()
chronological.index = [f"M{i}" for i in range(6,0,-1)]
plt.figure(figsize=(9,4))
plt.plot(chronological.index,chronological.values,marker="o")
plt.title("Mean daily average balance: oldest to most recent month")
plt.xlabel("Month")
plt.ylabel("Mean daily average balance")
plt.tight_layout()
plt.show()
""")
md("## 8. Initial findings and limitations")
code("""print("INITIAL DATA UNDERSTANDING FINDINGS")
print(f"Training records: {len(train):,}; test records: {len(test):,}.")
print(f"Predictor columns: {len(train.columns)-1}; target: {TARGET}.")
print(f"Positive target rate: {train[TARGET].mean():.1%}.")
print(f"Missing cells: train={int(train.isna().sum().sum()):,}; test={int(test.isna().sum().sum()):,}.")
print(f"Exact duplicate rows: train={int(train.duplicated().sum()):,}; test={int(test.duplicated().sum()):,}.")
print("M1 is most recent and M6 oldest, according to the data dictionary.")
print("ID is a unique snapshot-row identifier and should not be used as a predictive feature.")
print("Zero transaction values can represent no activity; they are not missing values.")
print("Profile-group differences are descriptive associations, not causal evidence.")
print("The dictionary does not identify a persistent customer-level grouping key. Repeated customer snapshots and grouped validation need clarification before modelling.")
""")
md("""## 9. Conclusion and next step

The files are structurally consistent and contain no missing cells or exact duplicate rows. The target has a 15% positive rate, so model evaluation must focus on probability quality and ranking rather than accuracy alone.

**Next phase:** exploratory analysis of transaction behaviour across paybill, merchant payments, bank transfers, deposits, withdrawals and balances. We will examine how these patterns vary over M1–M6 and how they relate to the target.

No model has been trained here, and no causal claims are made.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {"kernelspec":{"display_name":"Python 3 (ipykernel)","language":"python","name":"python3"},"language_info":{"name":"python"}}
out = ROOT / "notebooks" / "01_data_understanding.ipynb"
nbf.write(nb,out)
print(f"Created {len(cells)} cells: {out}")
