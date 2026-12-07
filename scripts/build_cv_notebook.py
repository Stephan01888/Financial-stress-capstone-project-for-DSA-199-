from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# Financial Stress Prediction Capstone
## 04. Cross-Validation and Baseline Model Selection

This notebook checks whether the initial holdout results are reasonably consistent across multiple stratified folds. It compares logistic regression and histogram gradient boosting using the assignment's primary metrics.

**Validation limitation:** the provided ID is a snapshot-entry identifier, not a documented persistent customer key. These folds are stratified by row. If customers have multiple snapshots, the results may be optimistic.
""")
md("## 1. Load data and prepare features")
code("""from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from IPython.display import display

ROOT = Path.cwd()
if not (ROOT / "Train (1).csv").exists():
    ROOT = ROOT.parent
train = pd.read_csv(ROOT / "Train (1).csv")
TARGET, ID_COL = "liquidity_stress_next_30d", "ID"
groups = ["paybill","merchantpay","transfer_from_bank","mm_send","received","deposit","withdraw"]
def engineer_features(frame):
    data = frame.drop(columns=[ID_COL,TARGET],errors="ignore").copy()
    for group in groups:
        vcols=[f"m{m}_{group}_volume" for m in range(1,7) if f"m{m}_{group}_volume" in frame]
        tcols=[f"m{m}_{group}_total_value" for m in range(1,7) if f"m{m}_{group}_total_value" in frame]
        if not vcols: continue
        recent_v=[f"m{m}_{group}_volume" for m in [1,2,3] if f"m{m}_{group}_volume" in frame]
        older_v=[f"m{m}_{group}_volume" for m in [4,5,6] if f"m{m}_{group}_volume" in frame]
        total_v=frame[vcols].sum(axis=1)
        recent=frame[recent_v].sum(axis=1)
        older=frame[older_v].sum(axis=1)
        data[f"{group}_volume_6m"]=total_v
        data[f"{group}_volume_recent_to_older_ratio"]=(recent+1)/(older+1)
        data[f"{group}_active_months"]=frame[vcols].gt(0).sum(axis=1)
        if tcols:
            total_t=frame[tcols].sum(axis=1)
            recent_t=frame[[f"m{m}_{group}_total_value" for m in [1,2,3] if f"m{m}_{group}_total_value" in frame]].sum(axis=1)
            older_t=frame[[f"m{m}_{group}_total_value" for m in [4,5,6] if f"m{m}_{group}_total_value" in frame]].sum(axis=1)
            data[f"{group}_value_6m"]=total_t
            data[f"{group}_value_recent_to_older_ratio"]=(recent_t+1)/(older_t+1)
            data[f"{group}_average_value_per_transaction"]=total_t.div(total_v.replace(0,np.nan)).fillna(0)
    balance=[f"m{m}_daily_avg_bal" for m in range(1,7)]
    data["balance_mean_6m"]=frame[balance].mean(axis=1)
    data["balance_median_6m"]=frame[balance].median(axis=1)
    data["balance_std_6m"]=frame[balance].std(axis=1)
    data["balance_recent_mean_3m"]=frame[["m1_daily_avg_bal","m2_daily_avg_bal","m3_daily_avg_bal"]].mean(axis=1)
    data["balance_older_mean_3m"]=frame[["m4_daily_avg_bal","m5_daily_avg_bal","m6_daily_avg_bal"]].mean(axis=1)
    data["balance_recent_minus_older"]=data["balance_recent_mean_3m"]-data["balance_older_mean_3m"]
    data["balance_recent_to_older_ratio"]=(data["balance_recent_mean_3m"]+1)/(data["balance_older_mean_3m"]+1)
    return data

X=engineer_features(train)
y=train[TARGET].astype(int)
numeric=X.select_dtypes(include="number").columns.tolist()
categorical=X.select_dtypes(exclude="number").columns.tolist()
print("Rows:",len(X),"Features:",X.shape[1],"Positive rate:",round(y.mean(),4))
""")
md("## 2. Define fold-safe preprocessing and models")
code("""linear_preprocessor=ColumnTransformer([
    ("numeric",Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())]),numeric),
    ("categorical",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical)
])
tree_preprocessor=ColumnTransformer([
    ("numeric",SimpleImputer(strategy="median"),numeric),
    ("categorical",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical)
])
models={
    "Logistic regression":Pipeline([("preprocess",linear_preprocessor),("model",LogisticRegression(max_iter=1000,C=1.0))]),
    "Histogram gradient boosting":Pipeline([("preprocess",tree_preprocessor),("model",HistGradientBoostingClassifier(max_iter=150,learning_rate=0.08,max_leaf_nodes=31,l2_regularization=1.0,early_stopping=True,random_state=42))])
}
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
scoring={"log_loss":"neg_log_loss","roc_auc":"roc_auc","brier":"neg_brier_score"}
""")
md("## 3. Run five-fold stratified cross-validation")
code("""fold_rows=[]
for model_name,model in models.items():
    print("Cross-validating:",model_name)
    result=cross_validate(model,X,y,cv=cv,scoring=scoring,return_train_score=False,n_jobs=1,error_score="raise")
    for fold in range(5):
        fold_rows.append({
            "model":model_name,
            "fold":fold+1,
            "log_loss":-result["test_log_loss"][fold],
            "roc_auc":result["test_roc_auc"][fold],
            "brier_score":-result["test_brier"][fold]
        })
fold_results=pd.DataFrame(fold_rows)
display(fold_results.round(5))
""")
md("## 4. Summarise mean and variability across folds")
code("""summary=fold_results.groupby("model").agg(
    log_loss_mean=("log_loss","mean"),
    log_loss_std=("log_loss","std"),
    roc_auc_mean=("roc_auc","mean"),
    roc_auc_std=("roc_auc","std"),
    brier_mean=("brier_score","mean"),
    brier_std=("brier_score","std")
).sort_values("log_loss_mean")
display(summary.round(5))
""")
md("## 5. Save cross-validation results")
code("""reports=ROOT/"reports"
reports.mkdir(exist_ok=True)
fold_results.to_csv(reports/"04_cross_validation_folds.csv",index=False)
summary.reset_index().to_csv(reports/"04_cross_validation_summary.csv",index=False)
print("Saved fold-level and summary metrics to reports/.")
""")
md("""## 6. Interpretation

Select models using the average Log Loss and ROC-AUC together, while examining fold-to-fold variability. A model with a slightly better average but unstable folds may be less reliable.

These results remain provisional because the supplied data does not identify repeated snapshots from the same customer. If the lecturer or dataset provider confirms that every row is an independent customer snapshot, stratified row-level cross-validation is more defensible. Otherwise, a persistent customer key is needed for grouped folds.

The next step after reviewing these results is targeted hyperparameter tuning and probability calibration, followed by training on all labelled rows and generating test probabilities.
""")

nb=nbf.v4.new_notebook(cells=cells)
nb.metadata={"kernelspec":{"display_name":"Python 3 (ipykernel)","language":"python","name":"python3"},"language_info":{"name":"python"}}
out=ROOT/"notebooks"/"04_cross_validation.ipynb"
nbf.write(nb,out)
print(f"Created {len(cells)} cells: {out}")
