"""Reproducible synthetic retail credit risk dataset generator (90+ DPD default)."""

import numpy as np
import pandas as pd

from src.config import N_SAMPLES, RANDOM_SEED


def generate_synthetic_credit_data(
    n_samples: int = N_SAMPLES,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Generate a reproducible synthetic retail credit risk dataset with realistic
    borrower feature correlations, ~10%-20% default rate, and random noise.

    Returns
    -------
    pd.DataFrame
        DataFrame with 6 numerical features, 3 categorical features, and
        binary target `default_90d` (1 = 90+ days past due, 0 = did not default).
    """
    rng = np.random.default_rng(seed)

    # --- Categorical features ---
    employment_status = rng.choice(
        ["employed", "self-employed", "unemployed"],
        size=n_samples,
        p=[0.72, 0.20, 0.08],
    )
    loan_purpose = rng.choice(
        ["debt_consolidation", "home_improvement", "auto", "education"],
        size=n_samples,
        p=[0.44, 0.20, 0.22, 0.14],
    )
    housing_status = rng.choice(
        ["own", "rent", "mortgage"],
        size=n_samples,
        p=[0.22, 0.43, 0.35],
    )

    # --- Numerical features ---
    # Credit score (300-850), slightly lower on average for unemployed/self-employed borrowers
    emp_score_shift = np.where(
        employment_status == "unemployed",
        -45,
        np.where(employment_status == "self-employed", -10, 0),
    )
    credit_score = np.clip(
        rng.normal(loc=665, scale=75, size=n_samples) + emp_score_shift,
        300,
        850,
    ).round().astype(int)

    # Monthly income (USD, right-skewed log-normal distribution)
    emp_income_mult = np.where(
        employment_status == "unemployed",
        0.55,
        np.where(employment_status == "self-employed", 1.05, 1.0),
    )
    monthly_income = np.clip(
        rng.lognormal(mean=8.45, sigma=0.45, size=n_samples) * emp_income_mult,
        1_200,
        25_000,
    ).round(2)

    # Loan amount (USD), mildly correlated with monthly income and rounded to nearest $100
    loan_amount = np.clip(
        monthly_income * rng.uniform(1.5, 5.5, size=n_samples)
        + rng.normal(0, 3_000, size=n_samples),
        1_500,
        60_000,
    )
    loan_amount = (np.round(loan_amount / 100) * 100).astype(int)

    # Loan term in months (standard retail installment terms)
    loan_term_months = rng.choice(
        [12, 24, 36, 48, 60],
        size=n_samples,
        p=[0.10, 0.18, 0.34, 0.20, 0.18],
    )

    # Debt-to-income ratio (0.05-0.75), inversely correlated with credit score
    base_dti = (
        0.28
        + 0.0008 * (665 - credit_score)
        + 0.015 * (loan_amount / (monthly_income * 12))
    )
    debt_to_income_ratio = np.clip(
        base_dti + rng.normal(0, 0.09, size=n_samples),
        0.05,
        0.75,
    ).round(3)

    # Previous late payments (Poisson count clipped to [0, 8], higher for lower credit scores)
    late_lambda = np.clip(0.35 + np.maximum(0, (680 - credit_score) / 110.0), 0.15, 4.0)
    num_previous_late_payments = np.clip(rng.poisson(lam=late_lambda), 0, 8)

    # --- Binary target: default_90d (90+ DPD) ---
    emp_effect = np.where(
        employment_status == "unemployed",
        1.25,
        np.where(employment_status == "self-employed", 0.35, 0.0),
    )
    purpose_effect = np.select(
        [
            loan_purpose == "debt_consolidation",
            loan_purpose == "education",
            loan_purpose == "home_improvement",
            loan_purpose == "auto",
        ],
        [0.40, 0.15, -0.25, 0.0],
        default=0.0,
    )
    housing_effect = np.select(
        [
            housing_status == "rent",
            housing_status == "mortgage",
            housing_status == "own",
        ],
        [0.45, 0.0, -0.35],
        default=0.0,
    )

    # Unobserved borrower-level risk noise
    noise = rng.normal(loc=0.0, scale=0.45, size=n_samples)

    # True underlying log-odds calibrated to yield ~15% default rate (within 10%-20%)
    log_odds = (
        -3.55
        - 0.0125 * (credit_score - 660)
        + 4.50 * (debt_to_income_ratio - 0.30)
        + 0.50 * num_previous_late_payments
        - 0.14 * ((monthly_income / 1_000) - 5.0)
        + 0.030 * ((loan_amount / 1_000) - 15.0)
        + 0.016 * (loan_term_months - 36)
        + emp_effect
        + purpose_effect
        + housing_effect
        + noise
    )

    true_prob = 1.0 / (1.0 + np.exp(-log_odds))
    default_90d = rng.binomial(n=1, p=true_prob)

    return pd.DataFrame(
        {
            "credit_score": credit_score,
            "monthly_income": monthly_income,
            "loan_amount": loan_amount,
            "debt_to_income_ratio": debt_to_income_ratio,
            "num_previous_late_payments": num_previous_late_payments,
            "loan_term_months": loan_term_months,
            "employment_status": employment_status,
            "loan_purpose": loan_purpose,
            "housing_status": housing_status,
            "default_90d": default_90d,
        }
    )
