# Bayesian Neural Network for Tabular Health Prediction

Comparing Bayesian and standard approaches to cardiac risk prediction, with a focus on predictive uncertainty and calibration.

## Motivation

In clinical settings, knowing *how confident* a model is matters as much as the prediction itself. A model that says "this 
patient has a 70% risk, but I'm very uncertain" is more useful than one that says "70%" with false confidence. This project 
implements a Bayesian neural network that provides per-patient uncertainty estimates and compares it against standard baselines.

## Methods

| Model | Description |
|---|---|
| **XGBoost + SHAP** | Gradient-boosted trees with cross-validated tuning and SHAP feature explanations |
| **Standard NN** | Two-layer feed-forward network trained via MAP (point estimate, no uncertainty) |
| **BNN (NUTS)** | Same architecture with Bayesian weight priors, inferred via Hamiltonian Monte Carlo |
| **BNN (SVI)** | Same architecture with mean-field variational inference for scalable approximate posteriors |

All models are evaluated on the UCI Heart Disease dataset (303 patients, 13 clinical features, binary outcome).

## Results

| Model | Accuracy | AUC | Brier Score ↓ | ECE ↓ |
|---|---|---|---|---|
| XGBoost | 0.885 | 0.954 | 0.095 | 0.092 |
| Standard NN | 0.836 | 0.843 | 0.164 | 0.131 |
| BNN (NUTS) | 0.820 | 0.949 | 0.110 | 0.116 |
| BNN (SVI) | 0.902 | 0.951 | 0.103 | 0.167 |

Key findings:

- Both BNNs recover XGBoost-level discriminative power (AUC ~0.95) while also quantifying uncertainty per patient.
- The standard NN underperforms without Bayesian regularisation, particularly on AUC.
- Uncertainty estimates from the BNN are informative: high-uncertainty predictions are disproportionately incorrect, meaning the 
  model's "I'm not sure" signal is clinically meaningful.

## Project Structure

```
bayesian-health-prediction/
├── main.py                    # Runs the full pipeline
├── src/
│   ├── data_loader.py         # UCI Heart Disease loading and preprocessing
│   ├── evaluation.py          # Shared metrics: AUC, Brier, ECE, calibration curves
│   ├── baseline_xgboost.py    # XGBoost with GridSearchCV + SHAP
│   ├── bnn_model.py           # Bayesian NN (NUTS + SVI) with uncertainty analysis
│   ├── standard_nn.py         # Non-Bayesian NN control
│   └── comparison.py          # Head-to-head evaluation and figure generation
├── figures/                   # All generated plots
└── README.md
```

## Setup

```bash
git clone https://github.com/<your-username>/bayesian-health-prediction.git
cd bayesian-health-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install jax jaxlib numpyro xgboost shap scikit-learn pandas matplotlib seaborn ucimlrepo
```

## Usage

Run the full pipeline:

```bash
python main.py
```

Or run individual modules:

```bash
python -m src.data_loader          # Test data loading
python -m src.baseline_xgboost     # XGBoost + SHAP only
python -m src.bnn_model            # BNN (NUTS + SVI) only
python -m src.standard_nn          # Standard NN only
python -m src.comparison           # Full comparison
```

## Tech Stack

- **JAX / NumPyro** - Probabilistic programming and Bayesian inference
- **XGBoost / SHAP** - Gradient boosting baseline with interpretability
- **scikit-learn** - Preprocessing, evaluation, calibration utilities
- **Matplotlib / Seaborn** - Visualisation

## Generated Figures

| Figure | Description |
|---|---|
| `calibration_comparison.png` | Reliability diagrams for all four models |
| `roc_comparison.png` | ROC curves overlaid |
| `metrics_comparison.png` | Bar chart comparing accuracy, AUC, Brier, ECE |
| `uncertainty_nuts_final.png` | BNN (NUTS) uncertainty vs prediction correctness |
| `uncertainty_svi_final.png` | BNN (SVI) uncertainty vs prediction correctness |
| `shap_summary.png` | Global feature importance from XGBoost |
| `shap_waterfall_patient0.png` | Per-patient SHAP explanation |

## Dataset

[UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) - 303 patients from the Cleveland clinic, 13 
 clinical features (age, sex, chest pain type, blood pressure, cholesterol, etc.), binary target (presence of heart disease).

## License

MIT