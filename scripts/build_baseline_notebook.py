from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md("""# Financial Stress Prediction Capstone
## 03. Feature Engineering and Baseline Modelling

This notebook creates row-level features from the six-month historical window and compares simple baseline classifiers on a stratified holdout set.

**Important validation limitation:** the data dictionary provides a unique snapshot-entry ID but no persistent customer ID. The split below is therefore a provisional stratified row-level split. If multiple snapshots can belong to the same customer, this split may overestimate generalisation. The limitation must be disclosed unless the assignment provider supplies a stable customer key.
""")
md("## 1. Load data and modelling libraries")
code("""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss, roc_curve
import joblib

sns.set_theme(style="whitegrid")
ROOT = Path.cwd()
if not (ROOT / "Train (1).csv").exists():
    ROOT = ROOT.parent
train = pd.read_csv(ROOT / "Train (1).csv")
TARGET = "liquidity_stress_next_30d"
ID_COL = "ID"
print("Training shape:", train.shape)
print("Positive class rate:", train[TARGET].mean())
""")
md("## 2. Engineer features from the historical transaction window")
code("""TRANSACTION_GROUPS = ["paybill","merchantpay","transfer_from_bank","mm_send","received","deposit","withdraw"]
MONTHS = range(1,7)

def engineer_features(frame):
    data = frame.drop(columns=[ID_COL, TARGET], errors="ignore").copy()
    group_totals = []
    for group in TRANSACTION_GROUPS:
        volume_cols = [f"m{m}_{group}_volume" for m in MONTHS if f"m{m}_{group}_volume" in frame]
        value_cols = [f"m{m}_{group}_total_value" for m in MONTHS if f"m{m}_{group}_total_value" in frame]
        if not volume_cols:
            continue
        recent_volume_cols = [f"m{m}_{group}_volume" for m in [1,2,3] if f"m{m}_{group}_volume" in frame]
        older_volume_cols = [f"m{m}_{group}_volume" for m in [4,5,6] if f"m{m}_{group}_volume" in frame]
        total_volume = frame[volume_cols].sum(axis=1)
        recent_volume = frame[recent_volume_cols].sum(axis=1)
        older_volume = frame[older_volume_cols].sum(axis=1)
        data[f"{group}_volume_6m"] = total_volume
        data[f"{group}_volume_recent_3m"] = recent_volume
        data[f"{group}_volume_older_3m"] = older_volume
        data[f"{group}_volume_recent_to_older_ratio"] = (recent_volume + 1) / (older_volume + 1)
        data[f"{group}_active_months"] = frame[volume_cols].gt(0).sum(axis=1)
        group_totals.append(total_volume)
        if value_cols:
            total_value = frame[value_cols].sum(axis=1)
            recent_value_cols = [f"m{m}_{group}_total_value" for m in [1,2,3] if f"m{m}_{group}_total_value" in frame]
            older_value_cols = [f"m{m}_{group}_total_value" for m in [4,5,6] if f"m{m}_{group}_total_value" in frame]
            recent_value = frame[recent_value_cols].sum(axis=1)
            older_value = frame[older_value_cols].sum(axis=1)
            data[f"{group}_value_6m"] = total_value
            data[f"{group}_value_recent_to_older_ratio"] = (recent_value + 1) / (older_value + 1)
            data[f"{group}_average_value_per_transaction"] = total_value.div(total_volume.replace(0,np.nan)).fillna(0)
    if group_totals:
        group_total_frame = pd.concat(group_totals,axis=1)
        data["all_channels_volume_6m"] = group_total_frame.sum(axis=1)
        data["active_channels_count"] = group_total_frame.gt(0).sum(axis=1)
    balance_cols = [f"m{m}_daily_avg_bal" for m in MONTHS if f"m{m}_daily_avg_bal" in frame]
    recent_balance_cols = [f"m{m}_daily_avg_bal" for m in [1,2,3] if f"m{m}_daily_avg_bal" in frame]
    older_balance_cols = [f"m{m}_daily_avg_bal" for m in [4,5,6] if f"m{m}_daily_avg_bal" in frame]
    if balance_cols:
        data["balance_mean_6m"] = frame[balance_cols].mean(axis=1)
        data["balance_median_6m"] = frame[balance_cols].median(axis=1)
        data["balance_std_6m"] = frame[balance_cols].std(axis=1)
        data["balance_recent_mean_3m"] = frame[recent_balance_cols].mean(axis=1)
        data["balance_older_mean_3m"] = frame[older_balance_cols].mean(axis=1)
        data["balance_recent_minus_older"] = data["balance_recent_mean_3m"] - data["balance_older_mean_3m"]
        data["balance_recent_to_older_ratio"] = (data["balance_recent_mean_3m"] + 1) / (data["balance_older_mean_3m"] + 1)
    return data

X = engineer_features(train)
y = train[TARGET].astype(int)
print("Original predictors (excluding ID):", train.shape[1]-2)
print("Predictors after feature engineering:", X.shape[1])
print("New engineered features:", X.shape[1]-(train.shape[1]-2))
display(X.head())
""")
md("## 3. Define a stratified holdout set")
code("""X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print("Training fold:", X_train.shape, "positive rate:", round(y_train.mean(),4))
print("Validation fold:", X_valid.shape, "positive rate:", round(y_valid.mean(),4))
print("ID and target excluded from model predictors:", ID_COL not in X.columns and TARGET not in X.columns)
""")
md("## 4. Build preprocessing pipelines")
code("""numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

linear_preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

tree_preprocessor = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), numeric_features),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])
""")
md("## 5. Establish a dummy probability baseline")
code("""dummy = DummyClassifier(strategy="prior")
dummy.fit(X_train,y_train)
dummy_prob = dummy.predict_proba(X_valid)[:,1]
dummy_metrics = {
    "model":"Dummy prior baseline",
    "log_loss":log_loss(y_valid,dummy_prob),
    "roc_auc":roc_auc_score(y_valid,dummy_prob),
    "brier_score":brier_score_loss(y_valid,dummy_prob)
}
display(pd.DataFrame([dummy_metrics]).round(5))
""")
md("## 6. Train logistic regression")
code("""logistic_model = Pipeline([
    ("preprocess",linear_preprocessor),
    ("model",LogisticRegression(max_iter=1000,solver="lbfgs",C=1.0))
])
logistic_model.fit(X_train,y_train)
logistic_prob = logistic_model.predict_proba(X_valid)[:,1]
logistic_metrics = {
    "model":"Logistic regression",
    "log_loss":log_loss(y_valid,logistic_prob),
    "roc_auc":roc_auc_score(y_valid,logistic_prob),
    "brier_score":brier_score_loss(y_valid,logistic_prob)
}
display(pd.DataFrame([logistic_metrics]).round(5))
""")
md("## 7. Train histogram gradient boosting")
code("""hist_model = Pipeline([
    ("preprocess",tree_preprocessor),
    ("model",HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=42
    ))
])
hist_model.fit(X_train,y_train)
hist_prob = hist_model.predict_proba(X_valid)[:,1]
hist_metrics = {
    "model":"Histogram gradient boosting",
    "log_loss":log_loss(y_valid,hist_prob),
    "roc_auc":roc_auc_score(y_valid,hist_prob),
    "brier_score":brier_score_loss(y_valid,hist_prob)
}
display(pd.DataFrame([hist_metrics]).round(5))
""")
md("## 8. Compare models using assignment metrics")
code("""metrics = pd.DataFrame([dummy_metrics,logistic_metrics,hist_metrics]).set_index("model")
display(metrics.sort_values("log_loss").round(5))
print("Primary assignment metrics: Log Loss (60%) and ROC-AUC (40%).")
print("Brier score is included as a supplementary probability-calibration diagnostic.")
""")
md("## 9. Plot ROC curves")
code("""plt.figure(figsize=(7,6))
for name, probabilities in [
    ("Dummy prior",dummy_prob),
    ("Logistic regression",logistic_prob),
    ("Histogram gradient boosting",hist_prob)
]:
    fpr,tpr,_ = roc_curve(y_valid,probabilities)
    auc_value = roc_auc_score(y_valid,probabilities)
    plt.plot(fpr,tpr,label=f"{name} (AUC={auc_value:.3f})")
plt.plot([0,1],[0,1],linestyle="--",label="Random ranking")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("Validation ROC curves")
plt.legend()
plt.tight_layout()
plt.show()
""")
md("## 10. Save reproducible baseline results")
code("""reports_dir = ROOT / "reports"
reports_dir.mkdir(exist_ok=True)
metrics.reset_index().to_csv(reports_dir / "03_baseline_metrics.csv",index=False)
validation_predictions = pd.DataFrame({
    "actual":y_valid.to_numpy(),
    "dummy_probability":dummy_prob,
    "logistic_probability":logistic_prob,
    "hist_gradient_boosting_probability":hist_prob
})
validation_predictions.to_csv(reports_dir / "03_validation_predictions.csv",index=False)
print("Saved baseline metrics and validation probabilities to reports/.")
""")
md("""## 11. Interpretation and limitations

- The dummy prior model is the minimum probability baseline. A useful model should improve on its Log Loss and ROC-AUC.
- Logistic regression provides a relatively interpretable linear baseline after one-hot encoding and scaling.
- Histogram gradient boosting can capture nonlinear relationships and interactions.
- The validation split is stratified by target, but not grouped by customer because no persistent customer identifier is supplied. This is a material limitation.
- These are initial holdout results, not final leaderboard results. Further model tuning and cross-validation are required before choosing a final model.
- Do not calculate a weighted combined score until the competition's exact formula for combining Log Loss and ROC-AUC is confirmed.
""")

nb=nbf.v4.new_notebook(cells=cells)
nb.metadata={"kernelspec":{"display_name":"Python 3 (ipykernel)","language":"python","name":"python3"},"language_info":{"name":"python"}}
out=ROOT/"notebooks"/"03_feature_engineering_and_baseline.ipynb"
nbf.write(nb,out)
print(f"Created {len(cells)} cells: {out}")
