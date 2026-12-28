"""Preprocessing pipeline and dual logistic regression modeling (scikit-learn & statsmodels)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import BinaryResultsWrapper
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALPHA,
    BASELINE_CATEGORIES,
    CAT_CATEGORIES,
    CAT_COLS,
    NUM_COLS,
    RANDOM_SEED,
    TARGET_COL,
    TEST_SIZE,
)


@dataclass
class ModelingResult:
    """Container for fitted models, train/test splits, and interpretability tables."""

    pipeline: Pipeline
    sm_result: BinaryResultsWrapper
    sk_coef_df: pd.DataFrame
    inference_df: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def build_pipeline() -> Pipeline:
    """
    Build a leak-free scikit-learn Pipeline combining:
      - StandardScaler for numerical features
      - OneHotEncoder(drop='first') for categorical features (avoids multicollinearity)
      - LogisticRegression classifier
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            (
                "cat",
                OneHotEncoder(
                    categories=CAT_CATEGORIES,
                    drop="first",
                    sparse_output=False,
                    handle_unknown="error",
                ),
                CAT_COLS,
            ),
        ],
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1_000, random_state=RANDOM_SEED)),
        ]
    )


def train_and_analyze_models(df: pd.DataFrame) -> ModelingResult:
    """
    Perform a stratified 80/20 train/test split, fit the scikit-learn Pipeline,
    print learned coefficients and odds ratios, and run statsmodels sm.Logit
    on the preprocessed training set for full statistical inference.
    """
    # --- Step 1: Stratified 80/20 Train/Test Split ---
    print("\n" + "=" * 80)
    print("2. PREPROCESSING & PIPELINE SETUP")
    print("=" * 80)

    X = df[NUM_COLS + CAT_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    print(f"Train set: {X_train.shape[0]:,} rows (default rate: {y_train.mean() * 100:.2f}%)")
    print(f"Test set:  {X_test.shape[0]:,} rows (default rate: {y_test.mean() * 100:.2f}%)")

    # --- Step 2: scikit-learn Logistic Regression ---
    print("\n" + "=" * 80)
    print("3. MODEL TRAINING (SCIKIT-LEARN LOGISTIC REGRESSION)")
    print("=" * 80)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    sk_model = pipeline.named_steps["classifier"]
    feature_names = list(fitted_preprocessor.get_feature_names_out())

    sk_coef_df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": sk_model.coef_[0],
            "odds_ratio": np.exp(sk_model.coef_[0]),
            "odds_change_%": (np.exp(sk_model.coef_[0]) - 1.0) * 100.0,
        }
    ).sort_values(by="coefficient", ascending=False)

    baselines_str = ", ".join(f"{k}='{v}'" for k, v in BASELINE_CATEGORIES.items())
    print(f"\nIntercept (log-odds at baseline): {sk_model.intercept_[0]:.4f}")
    print(f"Dropped reference baselines: {baselines_str}")
    print("Note: Numerical features are standardized (+1 unit = +1 standard deviation).\n")
    print(sk_coef_df.to_string(index=False, float_format=lambda x: f"{x:8.4f}"))

    # --- Step 3: statsmodels sm.Logit Statistical Inference ---
    print("\n" + "=" * 80)
    print("4. STATISTICAL INFERENCE (STATSMODELS sm.Logit)")
    print("=" * 80)

    # Reuse the already-fitted preprocessor on X_train only (no data leakage)
    X_train_processed = pd.DataFrame(
        fitted_preprocessor.transform(X_train),
        columns=feature_names,
        index=X_train.index,
    )
    X_train_sm = sm.add_constant(X_train_processed, has_constant="add")

    sm_result = sm.Logit(y_train, X_train_sm).fit(disp=False)
    print(sm_result.summary())

    conf_int = sm_result.conf_int(alpha=ALPHA)
    inference_df = pd.DataFrame(
        {
            "coef": sm_result.params,
            "std_err": sm_result.bse,
            "z_score": sm_result.tvalues,
            "p_value": sm_result.pvalues,
            "ci_2.5%": conf_int[0],
            "ci_97.5%": conf_int[1],
            "odds_ratio": np.exp(sm_result.params),
            "significant": sm_result.pvalues < ALPHA,
        }
    )

    predictors = inference_df.drop(index="const")
    sig_pos = predictors[(predictors["significant"]) & (predictors["coef"] > 0)].index.tolist()
    sig_neg = predictors[(predictors["significant"]) & (predictors["coef"] < 0)].index.tolist()
    nonsig = predictors[~predictors["significant"]].index.tolist()

    print(f"\nStatistical Significance Interpretation (alpha = {ALPHA}):")
    print(f"  Significantly INCREASE default odds (p < {ALPHA}): {', '.join(sig_pos) or 'None'}")
    print(f"  Significantly DECREASE default odds (p < {ALPHA}): {', '.join(sig_neg) or 'None'}")
    print(f"  Not statistically significant (p >= {ALPHA}):      {', '.join(nonsig) or 'None'}")

    return ModelingResult(
        pipeline=pipeline,
        sm_result=sm_result,
        sk_coef_df=sk_coef_df,
        inference_df=inference_df,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )
