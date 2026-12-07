from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
train = pd.read_csv(ROOT / "Train (1).csv")
test = pd.read_csv(ROOT / "Test.csv")
dictionary = pd.read_csv(ROOT / "data_dictionary.csv")
target, id_col = "liquidity_stress_next_30d", "ID"
report = []
def section(title):
    report.append("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)

section("1. DATASET DIMENSIONS")
report += [f"Training shape: {train.shape}", f"Test shape: {test.shape}", f"Dictionary shape: {dictionary.shape}"]

section("2. TARGET AND IDENTIFIER")
report += [f"Target in train: {target in train.columns}", f"Target in test: {target in test.columns}",
           f"Train unique IDs: {train[id_col].nunique():,}; duplicate IDs: {train[id_col].duplicated().sum():,}",
           f"Test unique IDs: {test[id_col].nunique():,}; duplicate IDs: {test[id_col].duplicated().sum():,}",
           "Target counts:\n" + train[target].value_counts(dropna=False).sort_index().to_string(),
           "Target proportions:\n" + train[target].value_counts(normalize=True, dropna=False).sort_index().round(4).to_string(),
           f"Target missing: {train[target].isna().sum():,}; unique values: {sorted(train[target].dropna().unique().tolist())}"]

section("3. MISSING VALUES")
mt, ms = train.isna().sum(), test.isna().sum()
report += [f"Training missing cells: {int(mt.sum()):,} ({mt.sum()/train.size:.4%})",
           f"Test missing cells: {int(ms.sum()):,} ({ms.sum()/test.size:.4%})",
           "Training columns with missing values:\n" + (mt[mt>0].sort_values(ascending=False).to_string() if (mt>0).any() else "None"),
           "Test columns with missing values:\n" + (ms[ms>0].sort_values(ascending=False).to_string() if (ms>0).any() else "None")]

section("4. DUPLICATES AND CONSTANTS")
report += [f"Exact duplicate training rows: {train.duplicated().sum():,}",
           f"Exact duplicate test rows: {test.duplicated().sum():,}",
           f"Constant training columns: {train.nunique(dropna=False)[train.nunique(dropna=False)<=1].index.tolist()}",
           f"Constant test columns: {test.nunique(dropna=False)[test.nunique(dropna=False)<=1].index.tolist()}",
           f"Train-test ID overlap: {len(set(train[id_col].astype(str)) & set(test[id_col].astype(str))):,}"]

section("5. SCHEMA CONSISTENCY")
train_features, test_features = set(train.columns)-{target}, set(test.columns)
dict_cols = set(dictionary["column_name"].astype(str))
report += [f"Train features excluding target: {len(train_features)}; test columns: {len(test_features)}",
           f"Features missing from test: {sorted(train_features-test_features)}",
           f"Unexpected test columns: {sorted(test_features-train_features)}",
           f"Train columns absent from dictionary: {sorted(set(train.columns)-dict_cols)}",
           f"Dictionary columns absent from train: {sorted(dict_cols-set(train.columns))}"]

section("6. COLUMN TYPES AND CARDINALITY")
report += ["Dtype counts:\n"+train.dtypes.astype(str).value_counts().to_string(),
           "Lowest-cardinality columns:\n"+pd.DataFrame({"dtype":train.dtypes.astype(str),"unique":train.nunique(dropna=False)}).sort_values("unique").head(25).to_string()]

section("7. NUMERIC SUMMARY")
report.append(train.select_dtypes(include=np.number).describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).T.to_string())

section("8. CATEGORICAL SUMMARY")
for col in train.select_dtypes(include=["object","category","bool"]).columns:
    if col != id_col:
        report.append(f"\n{col} ({train[col].nunique(dropna=False)} categories):\n{train[col].value_counts(dropna=False).head(15).to_string()}")

section("9. TARGET RATE BY PROFILE")
for col in ["gender","region","smartphone","segment","earning_pattern"]:
    if col in train:
        report.append(f"\n{col}:\n"+train.groupby(col,dropna=False)[target].agg(["count","mean"]).sort_values("mean",ascending=False).to_string())

section("10. BALANCE TREND")
balance_cols=[f"m{i}_daily_avg_bal" for i in range(1,7) if f"m{i}_daily_avg_bal" in train]
report += ["Mean balances (M1 newest, M6 oldest):\n"+train[balance_cols].mean().to_string(),
           "Median balances:\n"+train[balance_cols].median().to_string()]

section("11. PRELIMINARY INTERPRETATION")
report += ["M1 is most recent; M6 is oldest, according to the data dictionary.",
           "Target 1 means liquidity stress within the next 30 days; 0 means no liquidity stress.",
           "ID is an identifier for matching predictions, not a predictive feature.",
           "Group differences are associations, not causal explanations.",
           "Investigate repeated underlying customers before choosing a validation split; if customer IDs repeat, use group-aware validation to prevent leakage."]

out=ROOT/"reports"; out.mkdir(exist_ok=True)
(out/"data_understanding_profile.txt").write_text("\n".join(report),encoding="utf-8")
summary={"train_shape":list(train.shape),"test_shape":list(test.shape),"dictionary_shape":list(dictionary.shape),
"target_counts":train[target].value_counts(dropna=False).to_dict(),"train_missing_cells":int(mt.sum()),"test_missing_cells":int(ms.sum()),
"train_duplicate_rows":int(train.duplicated().sum()),"test_duplicate_rows":int(test.duplicated().sum()),
"train_duplicate_ids":int(train[id_col].duplicated().sum()),"test_duplicate_ids":int(test[id_col].duplicated().sum()),
"train_test_id_overlap":len(set(train[id_col].astype(str))&set(test[id_col].astype(str)))}
(out/"data_understanding_summary.json").write_text(json.dumps(summary,indent=2,default=int),encoding="utf-8")
print("\n".join(report[:28]))
print(f"\nFULL REPORT: {out/'data_understanding_profile.txt'}")
