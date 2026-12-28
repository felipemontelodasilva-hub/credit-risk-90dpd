"""Sample predictions on brand-new mock borrower profiles."""

import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import CAT_COLS, DECISION_THRESHOLD, NUM_COLS


def get_mock_borrowers() -> pd.DataFrame:
    """Return 3 representative mock borrower profiles: Low Risk, Borderline, High Risk."""
    return pd.DataFrame(
        [
            {
                "profile": "Low Risk",
                "credit_score": 785,
                "monthly_income": 9_500.00,
                "loan_amount": 10_000,
                "debt_to_income_ratio": 0.14,
                "num_previous_late_payments": 0,
                "loan_term_months": 24,
                "employment_status": "employed",
                "loan_purpose": "home_improvement",
                "housing_status": "own",
            },
            {
                "profile": "Borderline",
                "credit_score": 615,
                "monthly_income": 4_100.00,
                "loan_amount": 22_000,
                "debt_to_income_ratio": 0.42,
                "num_previous_late_payments": 2,
                "loan_term_months": 48,
                "employment_status": "self-employed",
                "loan_purpose": "debt_consolidation",
                "housing_status": "rent",
            },
            {
                "profile": "High Risk",
                "credit_score": 505,
                "monthly_income": 2_300.00,
                "loan_amount": 32_000,
                "debt_to_income_ratio": 0.62,
                "num_previous_late_payments": 4,
                "loan_term_months": 60,
                "employment_status": "unemployed",
                "loan_purpose": "debt_consolidation",
                "housing_status": "rent",
            },
        ]
    )


def run_sample_predictions(
    pipeline: Pipeline,
    threshold: float = DECISION_THRESHOLD,
) -> pd.DataFrame:
    """Score the 3 mock borrower profiles and print predicted class & exact PD (%)."""
    print("\n" + "=" * 80)
    print(f"6. SAMPLE PREDICTIONS (3 MOCK BORROWER PROFILES | THRESHOLD = {threshold:.2f})")
    print("=" * 80)

    mock_df = get_mock_borrowers()
    X_mock = mock_df[NUM_COLS + CAT_COLS]

    probs = pipeline.predict_proba(X_mock)[:, 1]
    preds = (probs >= threshold).astype(int)

    results = mock_df[
        [
            "profile",
            "credit_score",
            "debt_to_income_ratio",
            "num_previous_late_payments",
            "employment_status",
        ]
    ].copy()
    results["pred_default_90d"] = preds
    results["default_prob_pct"] = (probs * 100.0).round(2)

    print("\n" + results.to_string(index=False))
    print("\nDetailed breakdown:")
    for row in results.itertuples(index=False):
        label = "DEFAULT (90+ DPD)" if row.pred_default_90d == 1 else "NO DEFAULT"
        print(
            f"  - {row.profile:<11} -> Predicted Class: {row.pred_default_90d} "
            f"({label:<17}) | Default Probability: {row.default_prob_pct:.2f}%"
        )

    return results
