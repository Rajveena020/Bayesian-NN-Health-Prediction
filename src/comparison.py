"""Module 4: Head-to-head comparison of all models."""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from src.data_loader import load_heart_disease, preprocess
from src.evaluation import evaluate_model, plot_calibration_curve, plot_roc_curve
from src.baseline_xgboost import train_xgboost
from src.bnn_model import train_bnn_nuts, predict_bnn_nuts, train_bnn_svi, predict_bnn_svi, plot_uncertainty
from src.standard_nn import train_standard_nn, predict_standard_nn
import numpyro


def run_full_comparison():
    """Train all models and produce comparison figures and table."""
    numpyro.set_host_device_count(1)

    # ── Data ──
    X, y = load_heart_disease()
    data = preprocess(X, y)

    results = []

    # ── 1. XGBoost ──
    print("\n" + "=" * 60)
    print("  TRAINING: XGBoost")
    print("=" * 60)
    xgb_model = train_xgboost(data)
    xgb_prob = xgb_model.predict_proba(data["X_test"])[:, 1]
    results.append(evaluate_model(data["y_test"], xgb_prob, "XGBoost"))

    #  2. Standard NN
    print("\n" + "=" * 60)
    print("  TRAINING: Standard NN")
    print("=" * 60)
    nn_result, nn_guide = train_standard_nn(data)
    nn_prob = predict_standard_nn(nn_result, nn_guide, data["X_test"])
    results.append(evaluate_model(data["y_test"], nn_prob, "Standard NN"))

    # 3. BNN (NUTS) 
    print("\n" + "=" * 60)
    print("  TRAINING: BNN (NUTS)")
    print("=" * 60)
    mcmc = train_bnn_nuts(data, num_warmup=500, num_samples=1000)
    nuts_mean, nuts_std = predict_bnn_nuts(mcmc, data["X_test"])
    results.append(evaluate_model(data["y_test"], nuts_mean, "BNN (NUTS)"))

    # 4. BNN (SVI) 
    print("\n" + "=" * 60)
    print("  TRAINING: BNN (SVI)")
    print("=" * 60)
    svi_result, svi_guide = train_bnn_svi(data, num_steps=5000)
    svi_mean, svi_std = predict_bnn_svi(svi_result, svi_guide, data["X_test"])
    results.append(evaluate_model(data["y_test"], svi_mean, "BNN (SVI)"))

    # Comparison Table 
    df = pd.DataFrame(results)
    df = df.set_index("model")
    print("\n" + "=" * 60)
    print("  FINAL COMPARISON")
    print("=" * 60)
    print(df.to_string(float_format="%.4f"))
    df.to_csv("figures/comparison_table.csv")
    print("\nSaved: figures/comparison_table.csv")

    #  Combined Calibration Plot 
    fig, ax = plt.subplots(figsize=(8, 8))
    plot_calibration_curve(data["y_test"], xgb_prob, "XGBoost", ax=ax)
    plot_calibration_curve(data["y_test"], nn_prob, "Standard NN", ax=ax)
    plot_calibration_curve(data["y_test"], nuts_mean, "BNN (NUTS)", ax=ax)
    plot_calibration_curve(data["y_test"], svi_mean, "BNN (SVI)", ax=ax)
    ax.set_title("Calibration Comparison: All Models")
    plt.tight_layout()
    plt.savefig("figures/calibration_comparison.png", dpi=150)
    plt.close()
    print("Saved: figures/calibration_comparison.png")

    #  Combined ROC Plot 
    fig, ax = plt.subplots(figsize=(8, 8))
    plot_roc_curve(data["y_test"], xgb_prob, "XGBoost", ax=ax)
    plot_roc_curve(data["y_test"], nn_prob, "Standard NN", ax=ax)
    plot_roc_curve(data["y_test"], nuts_mean, "BNN (NUTS)", ax=ax)
    plot_roc_curve(data["y_test"], svi_mean, "BNN (SVI)", ax=ax)
    ax.set_title("ROC Comparison: All Models")
    plt.tight_layout()
    plt.savefig("figures/roc_comparison.png", dpi=150)
    plt.close()
    print("Saved: figures/roc_comparison.png")

    # ── Uncertainty Analysis (BNN only) ──
    plot_uncertainty(data["y_test"], nuts_mean, nuts_std, "BNN (NUTS)", save_path="figures/uncertainty_nuts_final.png")
    plot_uncertainty(data["y_test"], svi_mean, svi_std, "BNN (SVI)", save_path="figures/uncertainty_svi_final.png")

    # ── Bar Chart: Metrics Side by Side ──
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    models = df.index.tolist()
    x = np.arange(len(models))

    for i, (metric, title) in enumerate([
        ("accuracy", "Accuracy ↑"),
        ("auc", "AUC ↑"),
        ("brier_score", "Brier Score ↓"),
        ("ece", "ECE ↓"),
    ]):
        bars = axes[i].bar(x, df[metric], color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"])
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(models, rotation=30, ha="right")
        axes[i].set_title(title)
        axes[i].set_ylim(0, 1)
        for bar, val in zip(bars, df[metric]):
            axes[i].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    plt.suptitle("Model Comparison: Heart Disease Prediction", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("figures/metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: figures/metrics_comparison.png")

if __name__ == "__main__":
    run_full_comparison()