# Credit Risk Logistic Regression (90+ DPD Loan Default Prediction)

An end-to-end, modular Python credit risk modeling project that predicts the probability of retail loan default within a 90-day delinquency window (`default_90d`, i.e., **90+ Days Past Due**) using a reproducible synthetic dataset.

## Highlights

- **Reproducible Synthetic Dataset (`2,000` rows)**: Realistic retail borrower profiles with correlated numerical features (`credit_score`, `monthly_income`, `loan_amount`, `debt_to_income_ratio`, `num_previous_late_payments`, `loan_term_months`), categorical features (`employment_status`, `loan_purpose`, `housing_status`), and a calibrated ~15.9% default rate (`default_90d`).
- **Exploratory Data Analysis (EDA)**: Automated summary statistics, missing-value audit, class-balance report, and a 2×2 risk-factor chart ([`outputs/eda_risk_factors.png`](outputs/eda_risk_factors.png)).
- **Leak-Free Preprocessing**: Stratified 80/20 train/test split with `StandardScaler` + `OneHotEncoder(drop="first")` wrapped in a `scikit-learn` `ColumnTransformer` and `Pipeline`.
- **Dual Modeling & Interpretability**:
  - `scikit-learn` `LogisticRegression` for standardized coefficients, odds ratios, and percentage changes in default odds.
  - `statsmodels` `sm.Logit` (with constant intercept) for full statistical inference: standard errors, z-scores, p-values, 95% confidence intervals, and significance breakdown.
- **Credit Risk Evaluation & Thresholding**: Accuracy, Precision, Recall, F1-score, ROC-AUC, Brier Score (vs. naive base-rate benchmark), multi-threshold trade-off table (`0.20`, `0.25`, `0.50`), and annotated Confusion Matrix + ROC Curve ([`outputs/model_evaluation.png`](outputs/model_evaluation.png)).
- **Sample Scoring & CSV Exports**: Scores 3 mock borrower profiles (Low Risk, Borderline, High Risk) and exports full, train, test (with predicted probabilities), and mock prediction datasets to `data/*.csv`.

---

## Project Structure

```text
credit_risk_90dpd/
├── main.py                              # End-to-end CLI entry point
├── requirements.txt                     # Python dependencies
├── src/
│   ├── __init__.py
│   ├── config.py                        # Constants, paths, schema, default threshold (0.25)
│   ├── data_generation.py               # Reproducible synthetic dataset generator (seed=42)
│   ├── eda.py                           # Summary stats & 2x2 EDA risk-factor plots
│   ├── modeling.py                      # Stratified split, Pipeline, sklearn & statsmodels
│   ├── evaluation.py                    # Metrics, threshold comparison, CM & ROC plots
│   └── predict.py                       # 3 mock borrower profile predictions
├── data/
│   ├── credit_risk_synthetic_2000.csv   # Full 2,000-row dataset
│   ├── train_dataset.csv                # Stratified train split (1,600 rows)
│   ├── test_dataset.csv                 # Stratified test split (400 rows) + predicted PDs
│   └── mock_borrowers_predictions.csv   # Predictions for Low Risk, Borderline, High Risk
└── outputs/
    ├── eda_risk_factors.png             # EDA risk-factor plots
    └── model_evaluation.png             # Confusion Matrix & ROC Curve
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

*(Or directly: `pip install numpy pandas matplotlib seaborn scikit-learn statsmodels`)*

### 2. Run the end-to-end pipeline

```bash
# Run with default decision threshold (0.25) and save CSVs + PNG plots
python main.py

# Test an alternative probability cutoff (e.g., 0.20)
python main.py --threshold 0.20

# Also open interactive matplotlib windows
python main.py --show
```

---

## Key Results (Seed = 42, Test Set = 400 Borrowers)

### Statistical Significance (`statsmodels` `sm.Logit`, Pseudo $R^2 = 0.3006$)

- **Significantly increase default odds ($p < 0.05$)**: `num_previous_late_payments` ($p < 0.001$), `debt_to_income_ratio` ($p < 0.001$), `employment_status_unemployed` ($p < 0.001$), `employment_status_self-employed` ($p = 0.003$).
- **Significantly decrease default odds ($p < 0.05$)**: `credit_score` ($p < 0.001$).
- **Dropped reference baselines**: `employment_status='employed'`, `loan_purpose='auto'`, `housing_status='mortgage'`.

### Test-Set Performance & Threshold Comparison

- **ROC-AUC**: `0.8601` (threshold-independent)
- **Brier Score**: `0.0936` vs. naive base-rate benchmark `0.1344` (lower is better)

| Threshold | Accuracy | Precision | Recall | F1-Score | Flagged Defaults |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.20` | `0.8100` | `0.4412` | `0.7031` | `0.5422` | `102` |
| **`0.25` (default)** | `0.8375` | `0.4943` | `0.6719` | **`0.5695`** | `87` |
| `0.50` | `0.8700` | `0.6579` | `0.3906` | `0.4902` | `38` |

### Sample Mock Borrower Predictions (Threshold = `0.25`)

| Profile | Credit Score | DTI | Prior Late Payments | Employment | Predicted `default_90d` | Default Probability |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| **Low Risk** | `785` | `0.14` | `0` | `employed` | `0` (No Default) | **0.19%** |
| **Borderline** | `615` | `0.42` | `2` | `self-employed` | `1` (90+ DPD) | **57.97%** |
| **High Risk** | `505` | `0.62` | `4` | `unemployed` | `1` (90+ DPD) | **99.14%** |

---

## Visual Outputs

### Exploratory Data Analysis
![EDA Risk Factors](outputs/eda_risk_factors.png)

### Model Evaluation (Confusion Matrix & ROC Curve)
![Model Evaluation](outputs/model_evaluation.png)
