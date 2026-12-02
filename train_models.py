import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_excel("default of credit card clients.xls", header=1)
target_col = "default payment next month"
if "ID" in df.columns:
    df = df.drop(columns=["ID"])

# EDA charts
fig, ax = plt.subplots(figsize=(5, 4))
df[target_col].value_counts().plot(kind="bar", ax=ax, color=["#2b6cb0", "#c53030"])
ax.set_title("Target Class Counts (0 = No Default, 1 = Default)")
ax.set_xlabel("Default Next Month")
ax.set_ylabel("Number of Clients")
plt.tight_layout()
plt.savefig("eda_target.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
df.boxplot(column="LIMIT_BAL", by=target_col, ax=ax)
plt.suptitle("")
ax.set_title("Credit Limit (LIMIT_BAL) by Default Status")
ax.set_xlabel("Default Next Month")
ax.set_ylabel("Credit Limit (NT$)")
plt.tight_layout()
plt.savefig("eda_limit_default.png", dpi=150)
plt.close()

key_cols = ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "BILL_AMT1", "PAY_AMT1", target_col]
corr = df[key_cols].corr()
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(key_cols)))
ax.set_yticks(range(len(key_cols)))
ax.set_xticklabels(key_cols, rotation=45, ha="right")
ax.set_yticklabels(key_cols)
for i in range(len(key_cols)):
    for j in range(len(key_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax)
ax.set_title("Correlation Matrix (Key Features & Target)")
plt.tight_layout()
plt.savefig("eda_corr.png", dpi=150)
plt.close()

X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_cols = X_train.columns.tolist()
scaled_prep = ColumnTransformer(
    [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols)]
)
tree_prep = ColumnTransformer(
    [("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols)]
)

models = {
    "Dummy (Most Frequent)": Pipeline([("prep", tree_prep), ("clf", DummyClassifier(strategy="most_frequent"))]),
    "Logistic Regression": Pipeline([("prep", scaled_prep), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
    "Random Forest": Pipeline([("prep", tree_prep), ("clf", RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1))]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, pipe in models.items():
    cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["f1", "recall", "roc_auc"])
    pipe.fit(X_train, y_train)

    tr_preds = pipe.predict(X_train)
    tr_probs = pipe.predict_proba(X_train)[:, 1]
    te_preds = pipe.predict(X_test)
    te_probs = pipe.predict_proba(X_test)[:, 1]

    print(f"\n=== {name} ===")
    print(f"5-fold CV F1: {cv_res['test_f1'].mean():.4f} | Recall: {cv_res['test_recall'].mean():.4f} | ROC-AUC: {cv_res['test_roc_auc'].mean():.4f}")
    print(
        f"TRAIN (Seen) -> Precision: {precision_score(y_train, tr_preds, zero_division=0):.4f} | "
        f"Recall: {recall_score(y_train, tr_preds, zero_division=0):.4f} | "
        f"F1: {f1_score(y_train, tr_preds, zero_division=0):.4f} | "
        f"ROC-AUC: {roc_auc_score(y_train, tr_probs):.4f}"
    )
    print(
        f"TEST (Unseen) -> Precision: {precision_score(y_test, te_preds, zero_division=0):.4f} | "
        f"Recall: {recall_score(y_test, te_preds, zero_division=0):.4f} | "
        f"F1: {f1_score(y_test, te_preds, zero_division=0):.4f} | "
        f"ROC-AUC: {roc_auc_score(y_test, te_probs):.4f}"
    )
    print("Test Confusion Matrix:\n", confusion_matrix(y_test, te_preds))

rf_clf = models["Random Forest"].named_steps["clf"]
imp = pd.Series(rf_clf.feature_importances_, index=num_cols).sort_values(ascending=False)
print("\nTop 10 Random Forest Feature Importances:\n", imp.head(10))