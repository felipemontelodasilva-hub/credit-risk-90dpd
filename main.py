"""
End-to-End Credit Risk Logistic Regression Project (90+ DPD Loan Default)
=========================================================================

Required packages:
    pip install numpy pandas matplotlib seaborn scikit-learn statsmodels
    (or: pip install -r requirements.txt)

Usage:
    python main.py                     # Uses default threshold (0.25), saves CSVs & PNGs
    python main.py --threshold 0.20    # Custom decision threshold
    python main.py --show              # Also opens interactive matplotlib windows
"""

import argparse
import matplotlib
import pandas as pd

from src.config import (
    DATA_DIR,
    DECISION_THRESHOLD,
    FULL_DATASET_CSV,
    MOCK_PREDICTIONS_CSV,
    TARGET_COL,
    TEST_DATASET_CSV,
    TRAIN_DATASET_CSV,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end 90+ DPD credit risk logistic regression pipeline."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DECISION_THRESHOLD,
        help=f"Probability cutoff for predicting default_90d=1 (default: {DECISION_THRESHOLD:.2f}).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display interactive matplotlib windows in addition to saving PNGs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.threshold < 1.0:
        raise ValueError(f"--threshold must be between 0 and 1, got {args.threshold}")

    if not args.show:
        matplotlib.use("Agg")

    # Import modules after selecting matplotlib backend
    from src.data_generation import generate_synthetic_credit_data
    from src.eda import run_eda
    from src.evaluation import evaluate_model
    from src.modeling import train_and_analyze_models
    from src.predict import run_sample_predictions

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 120)

    # 1. Generate reproducible synthetic credit risk dataset (2,000 rows) and export CSV
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_credit_data()
    df.to_csv(FULL_DATASET_CSV, index=False)
    print(f"Saved full synthetic dataset ({len(df):,} rows) to: {FULL_DATASET_CSV}")

    # 2. Exploratory Data Analysis & risk-factor visualizations
    run_eda(df, show_plot=args.show)

    # 3. Stratified split, leak-free preprocessing, sklearn & statsmodels training
    modeling_result = train_and_analyze_models(df)

    # Export train & test split CSVs (including test predicted probabilities & classes)
    train_df = modeling_result.X_train.copy()
    train_df[TARGET_COL] = modeling_result.y_train.values
    train_df.to_csv(TRAIN_DATASET_CSV, index=False)

    test_df = modeling_result.X_test.copy()
    test_df[TARGET_COL] = modeling_result.y_test.values
    test_probs = modeling_result.pipeline.predict_proba(modeling_result.X_test)[:, 1]
    test_df["pred_prob_default_90d"] = test_probs.round(6)
    test_df["pred_default_90d"] = (test_probs >= args.threshold).astype(int)
    test_df.to_csv(TEST_DATASET_CSV, index=False)

    print(f"\nSaved train split ({len(train_df):,} rows) to: {TRAIN_DATASET_CSV}")
    print(f"Saved test split ({len(test_df):,} rows) to:  {TEST_DATASET_CSV}")

    # 4. Held-out test evaluation & Confusion Matrix / ROC Curve plots
    evaluate_model(
        pipeline=modeling_result.pipeline,
        X_test=modeling_result.X_test,
        y_test=modeling_result.y_test,
        y_train_base_rate=float(modeling_result.y_train.mean()),
        threshold=args.threshold,
        show_plot=args.show,
    )

    # 5. Predict default_90d class & probability (%) for 3 mock borrowers and export CSV
    mock_results = run_sample_predictions(modeling_result.pipeline, threshold=args.threshold)
    mock_results.to_csv(MOCK_PREDICTIONS_CSV, index=False)
    print(f"\nSaved mock borrower predictions to: {MOCK_PREDICTIONS_CSV}")


if __name__ == "__main__":
    main()
