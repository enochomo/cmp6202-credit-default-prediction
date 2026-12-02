# Credit Card Default Risk Prediction (CMP6202)

Binary classification pipeline predicting `default payment next month` using the UCI **Default of Credit Card Clients** dataset (`30,000` records, `22.12%` default rate).

## Dataset Source & Licence
- **Dataset:** Default of Credit Card Clients (UCI Machine Learning Repository, DOI: `10.24432/C55S3H`)
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)

## Repository Contents
- `train_models.py` — Generates exploratory charts (`eda_*.png`), runs a stratified `80/20` train/test split inside leakage-safe `ColumnTransformer` pipelines, evaluates Dummy, Logistic Regression, and Random Forest models using 5-fold stratified cross-validation and held-out test metrics, and prints feature importances.
- `eda_target.png`, `eda_limit_default.png`, `eda_corr.png` — Exploratory data analysis charts.
- `requirements.txt` — Python dependencies.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
