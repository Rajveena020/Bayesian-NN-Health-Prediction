"""Module 1: Shared evaluation harness used by all models."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, roc_auc_score, brier_score_loss,
    classification_report, roc_curve
)
from sklearn.calibration import calibration_curve


def evaluate_model(y_true, y_prob, model_name="Model"):
    """
    Compute core metrics from true labels and predicted probabilities.

    Returns dict with accuracy, AUC, Brier score, and ECE.
    """
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_prob),
        "brier_score": brier_score_loss(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob),
    }

    print(f"\n{'='*40}")
    print(f"  {model_name}")
    print(f"{'='*40}")
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  AUC:         {metrics['auc']:.4f}")
    print(f"  Brier Score: {metrics['brier_score']:.4f}")
    print(f"  ECE:         {metrics['ece']:.4f}")
    print(f"{'='*40}")

    return metrics


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Compute Expected Calibration Error."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        mask = (y_prob > bin_edges[i]) & (y_prob <= bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = y_true[mask].mean()
        bin_conf = y_prob[mask].mean()
        ece += mask.sum() * abs(bin_acc - bin_conf)

    return ece / len(y_true)


def plot_calibration_curve(y_true, y_prob, model_name="Model", ax=None, save_path=None):
    """Plot a reliability diagram."""
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")

    ax.plot(prob_pred, prob_true, marker="o", label=model_name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    return ax


def plot_roc_curve(y_true, y_prob, model_name="Model", ax=None, save_path=None):
    """Plot ROC curve."""
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")

    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    return ax