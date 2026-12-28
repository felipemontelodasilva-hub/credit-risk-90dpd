"""Model evaluation metrics and visual diagnostics (Confusion Matrix & ROC Curve)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import DECISION_THRESHOLD, EVAL_PLOT_PATH, OUTPUT_DIR


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_train_base_rate: float,
    threshold: float = DECISION_THRESHOLD,
    plot_path: Path = EVAL_PLOT_PATH,
    show_plot: bool = False,
) -> dict[str, float]:
    """
    Evaluate the fitted classification pipeline on the held-out test set at the
    specified decision threshold. Reports Accuracy, Precision, Recall, F1-score,
    ROC-AUC, and Brier Score, compares common thresholds (0.20, 0.25, 0.50),
    and saves Confusion Matrix and ROC Curve plots.
    """
    sns.set_theme(style="whitegrid", context="notebook")

    print("\n" + "=" * 80)
    print(f"5. MODEL EVALUATION (HELD-OUT TEST SET | THRESHOLD = {threshold:.2f})")
    print("=" * 80)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "brier_score": float(brier_score_loss(y_test, y_prob)),
        "naive_brier_benchmark": float(
            brier_score_loss(y_test, np.full_like(y_prob, y_train_base_rate))
        ),
    }

    print(f"  Decision Threshold: {metrics['threshold']:.2f}")
    print(f"  Accuracy:           {metrics['accuracy']:.4f}")
    print(f"  Precision:          {metrics['precision']:.4f}")
    print(f"  Recall:             {metrics['recall']:.4f}")
    print(f"  F1-Score:           {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC:            {metrics['roc_auc']:.4f}  (threshold-independent)")
    print(
        f"  Brier Score:        {metrics['brier_score']:.4f}  "
        f"(Naive base-rate benchmark: {metrics['naive_brier_benchmark']:.4f}; lower is better)"
    )

    # Compact threshold trade-off table
    comparison_thresholds = sorted({0.20, 0.25, 0.50, round(threshold, 4)})
    rows = []
    for t in comparison_thresholds:
        preds_t = (y_prob >= t).astype(int)
        rows.append(
            {
                "threshold": t,
                "accuracy": accuracy_score(y_test, preds_t),
                "precision": precision_score(y_test, preds_t, zero_division=0),
                "recall": recall_score(y_test, preds_t, zero_division=0),
                "f1_score": f1_score(y_test, preds_t, zero_division=0),
                "flagged_defaults": int(preds_t.sum()),
            }
        )
    comparison_df = pd.DataFrame(rows)
    print("\nThreshold Comparison (Test Set):")
    print(
        comparison_df.to_string(
            index=False,
            formatters={
                "threshold": lambda v: f"{v:.2f}",
                "accuracy": lambda v: f"{v:.4f}",
                "precision": lambda v: f"{v:.4f}",
                "recall": lambda v: f"{v:.4f}",
                "f1_score": lambda v: f"{v:.4f}",
            },
        )
    )

    # --- 1x2 Evaluation Figure: Confusion Matrix & ROC Curve ---
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Test Set Model Evaluation (90+ DPD Default | Threshold = {threshold:.2f})",
        fontsize=13,
        fontweight="bold",
    )

    # Left: Annotated Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    cm_pct = cm / cm.sum() * 100.0
    annot_labels = np.array(
        [[f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
    )
    sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: No Default (0)", "Pred: Default (1)"],
        yticklabels=["Actual: No Default (0)", "Actual: Default (1)"],
        ax=axes[0],
    )
    axes[0].set_title(f"Confusion Matrix (Threshold = {threshold:.2f})")

    # Right: ROC Curve with active threshold operating point
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    tn, fp, fn, tp = cm.ravel()
    op_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    op_tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    axes[1].plot(
        fpr,
        tpr,
        color="#2b6cb0",
        lw=2.2,
        label=f"Logistic Regression (AUC = {metrics['roc_auc']:.3f})",
    )
    axes[1].scatter(
        [op_fpr],
        [op_tpr],
        color="#c53030",
        s=75,
        zorder=5,
        label=f"Threshold = {threshold:.2f} (TPR={op_tpr:.2f}, FPR={op_fpr:.2f})",
    )
    axes[1].plot(
        [0, 1],
        [0, 1],
        color="gray",
        lw=1.2,
        linestyle="--",
        label="Random Classifier (AUC = 0.500)",
    )
    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.02])
    axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].set_title("Receiver Operating Characteristic (ROC) Curve")
    axes[1].legend(loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(plot_path, dpi=150)
    print(f"\nSaved evaluation plots to: {plot_path}")
    if show_plot:
        plt.show()
    plt.close(fig)

    return metrics
