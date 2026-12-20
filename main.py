"""
Bayesian Neural Network for Tabular Health Prediction
=====================================================
End-to-end pipeline: data loading, XGBoost baseline, BNN (NUTS & SVI), standard NN control, and full comparison with uncertainty analysis.

"""

from src.comparison import run_full_comparison


if __name__ == "__main__":
    print("=" * 60)
    print("  Bayesian Neural Network for Tabular Health Prediction")
    print("=" * 60)
    run_full_comparison()
    