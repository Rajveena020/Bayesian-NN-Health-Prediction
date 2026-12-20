"""XGBoost baseline with SHAP explanations."""

import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
from sklearn.model_selection import GridSearchCV
from src.data_loader import load_heart_disease, preprocess
from src.evaluation import evaluate_model, plot_calibration_curve, plot_roc_curve


def train_xgboost(data):
    """Train XGBoost with cross-validated hyperparameter tuning."""
    param_grid = {
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.1, 0.2],
        "n_estimators": [100, 200, 300],
        "subsample": [0.8, 1.0],
    }

    base_model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42,
    )

    grid_search = GridSearchCV(
        base_model, param_grid,
        cv=5, scoring="roc_auc", n_jobs=-1, verbose=1
    )
    grid_search.fit(data["X_train"], data["y_train"])

    print(f"\nBest params: {grid_search.best_params_}")
    print(f"Best CV AUC:  {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


def explain_with_shap(model, data):
    """Generate SHAP summary and waterfall plots."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(data["X_test"])

    # Summary plot (global feature importance)
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        shap_values, features=data["X_test"],
        feature_names=data["feature_names"],
        show=False
    )
    plt.tight_layout()
    plt.savefig("figures/shap_summary.png", dpi=150)
    plt.close()
    print("Saved: figures/shap_summary.png")

    # Waterfall plot for a single patient (first test patient)
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.waterfall_plot(shap_values[0], show=False)
    plt.tight_layout()
    plt.savefig("figures/shap_waterfall_patient0.png", dpi=150)
    plt.close()
    print("Saved: figures/shap_waterfall_patient0.png")

    return shap_values


if __name__ == "__main__":
    # Load and preprocess
    X, y = load_heart_disease()
    data = preprocess(X, y)

    # Train
    model = train_xgboost(data)

    # Evaluate
    y_prob = model.predict_proba(data["X_test"])[:, 1]
    metrics = evaluate_model(data["y_test"], y_prob, model_name="XGBoost")

    # Calibration and ROC plots
    plot_calibration_curve(data["y_test"], y_prob, "XGBoost", save_path="figures/xgb_calibration.png")
    plt.close()
    plot_roc_curve(data["y_test"], y_prob, "XGBoost", save_path="figures/xgb_roc.png")
    plt.close()

    # SHAP
    shap_values = explain_with_shap(model, data)
