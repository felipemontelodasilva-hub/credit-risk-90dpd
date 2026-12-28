"""Exploratory Data Analysis (EDA) summaries and risk-factor visualizations."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import CAT_COLS, EDA_PLOT_PATH, NUM_COLS, OUTPUT_DIR, TARGET_COL


def run_eda(
    df: pd.DataFrame,
    num_cols: list[str] = NUM_COLS,
    cat_cols: list[str] = CAT_COLS,
    target_col: str = TARGET_COL,
    plot_path: Path = EDA_PLOT_PATH,
    show_plot: bool = False,
) -> Path:
    """
    Print dataset diagnostics (shape, missing values, summary stats, class balance)
    and generate a 2x2 matplotlib/seaborn figure of key credit risk drivers.
    """
    sns.set_theme(style="whitegrid", context="notebook")

    print("=" * 80)
    print("1. EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 80)

    print(f"\nDataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    print("\nMissing values per column:")
    print(df.isna().sum().to_string())

    print("\nNumerical feature summary statistics:")
    summary_stats = df[num_cols].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    print(summary_stats.round(2))

    print("\nCategorical feature distributions:")
    for col in cat_cols:
        counts = df[col].value_counts()
        pcts = (df[col].value_counts(normalize=True) * 100).round(1)
        cat_summary = pd.DataFrame({"count": counts, "pct (%)": pcts})
        print(f"\n  [{col}]")
        print(cat_summary.to_string())

    default_counts = df[target_col].value_counts().sort_index()
    default_rate = df[target_col].mean() * 100
    print(f"\nTarget Class Balance ({target_col}):")
    print(f"  0 (No Default): {default_counts[0]:,} ({100 - default_rate:.2f}%)")
    print(f"  1 (90+ DPD):    {default_counts[1]:,} ({default_rate:.2f}%)")

    # --- 2x2 Risk-Factor Visualizations ---
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "Exploratory Data Analysis: Key Credit Risk Factors vs. 90+ DPD Default",
        fontsize=14,
        fontweight="bold",
    )

    # Panel 1: Credit score distribution by default status
    sns.histplot(
        data=df,
        x="credit_score",
        hue=target_col,
        stat="density",
        common_norm=False,
        kde=True,
        palette={0: "#2b6cb0", 1: "#c53030"},
        alpha=0.45,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Credit Score Distribution by Default Status")
    axes[0, 0].set_xlabel("Credit Score")
    axes[0, 0].legend(title="default_90d", labels=["1 (Default)", "0 (No Default)"])

    # Panel 2: Debt-to-income ratio boxplot by default status
    sns.boxplot(
        data=df,
        x=target_col,
        y="debt_to_income_ratio",
        hue=target_col,
        palette={0: "#2b6cb0", 1: "#c53030"},
        legend=False,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Debt-to-Income Ratio by Default Status")
    axes[0, 1].set_xlabel("default_90d (0 = No Default, 1 = 90+ DPD)")
    axes[0, 1].set_ylabel("Debt-to-Income Ratio")

    # Panel 3: Default rate by employment status
    emp_default = df.groupby("employment_status")[target_col].mean().sort_values() * 100
    sns.barplot(
        x=emp_default.index,
        y=emp_default.values,
        hue=emp_default.index,
        palette="Reds",
        legend=False,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("90+ DPD Default Rate by Employment Status")
    axes[1, 0].set_xlabel("Employment Status")
    axes[1, 0].set_ylabel("Default Rate (%)")
    for idx, val in enumerate(emp_default.values):
        axes[1, 0].text(idx, val + 0.8, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[1, 0].set_ylim(0, max(emp_default.values) * 1.20)

    # Panel 4: Default rate by number of previous late payments
    late_binned = df["num_previous_late_payments"].clip(upper=4)
    late_labels = late_binned.map({0: "0", 1: "1", 2: "2", 3: "3", 4: "4+"})
    late_default = (
        df.groupby(late_labels)[target_col].mean().reindex(["0", "1", "2", "3", "4+"]) * 100
    )
    sns.barplot(
        x=late_default.index,
        y=late_default.values,
        hue=late_default.index,
        palette="OrRd",
        legend=False,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("90+ DPD Default Rate by Previous Late Payments")
    axes[1, 1].set_xlabel("Number of Previous Late Payments")
    axes[1, 1].set_ylabel("Default Rate (%)")
    for idx, val in enumerate(late_default.values):
        axes[1, 1].text(idx, val + 1.0, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[1, 1].set_ylim(0, max(late_default.values) * 1.20)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(plot_path, dpi=150)
    print(f"\nSaved EDA visualization to: {plot_path}")
    if show_plot:
        plt.show()
    plt.close(fig)

    return plot_path
