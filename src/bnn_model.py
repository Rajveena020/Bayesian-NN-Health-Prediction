"""Bayesian Neural Network using NumPyro/JAX."""

import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO, Predictive, autoguide
import matplotlib.pyplot as plt
from src.data_loader import load_heart_disease, preprocess
from src.evaluation import evaluate_model, plot_calibration_curve, plot_roc_curve


# BNN Model Definition
def bnn_model(X, y=None, hidden1=32, hidden2=16):
    """
    Two-layer Bayesian neural network with priors on all weights and biases.
    Outputs probability of heart disease (binary classification).
    """
    n_features = X.shape[1]

    # Layer 1
    w1 = numpyro.sample("w1", dist.Normal(jnp.zeros((n_features, hidden1)), jnp.ones((n_features, hidden1))))
    b1 = numpyro.sample("b1", dist.Normal(jnp.zeros(hidden1), jnp.ones(hidden1)))
    h1 = jax.nn.relu(X @ w1 + b1)

    # Layer 2
    w2 = numpyro.sample("w2", dist.Normal(jnp.zeros((hidden1, hidden2)), jnp.ones((hidden1, hidden2))))
    b2 = numpyro.sample("b2", dist.Normal(jnp.zeros(hidden2), jnp.ones(hidden2)))
    h2 = jax.nn.relu(h1 @ w2 + b2)

    # Output layer
    w3 = numpyro.sample("w3", dist.Normal(jnp.zeros((hidden2, 1)), jnp.ones((hidden2, 1))))
    b3 = numpyro.sample("b3", dist.Normal(jnp.zeros(1), jnp.ones(1)))
    logits = (h2 @ w3 + b3).squeeze(-1)

    numpyro.sample("obs", dist.Bernoulli(logits=logits), obs=y)


# NUTS (MCMC) Inference 

def train_bnn_nuts(data, num_warmup=500, num_samples=1000, num_chains=1):
    """Run NUTS MCMC for exact posterior inference."""
    print("\n Training BNN with NUTS (MCMC)...")
    print(f"  Warmup: {num_warmup} | Samples: {num_samples} | Chains: {num_chains}")

    X_train = jnp.array(data["X_train"])
    y_train = jnp.array(data["y_train"])

    kernel = NUTS(bnn_model)
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples, num_chains=num_chains)
    mcmc.run(jax.random.PRNGKey(42), X_train, y_train)

    mcmc.print_summary(exclude_deterministic=True)

    return mcmc


def predict_bnn_nuts(mcmc, X, num_samples=1000):
    """
    Generate predictions from the NUTS posterior.
    Returns mean probability and standard deviation (uncertainty) per patient.
    """
    predictive = Predictive(bnn_model, mcmc.get_samples())
    predictions = predictive(jax.random.PRNGKey(0), X=jnp.array(X))["obs"]

    # predictions shape: (num_posterior_samples, num_patients)
    # Each sample is a 0/1 draw; mean across samples = predicted probability
    prob_mean = predictions.mean(axis=0)
    prob_std = predictions.std(axis=0)

    return np.array(prob_mean), np.array(prob_std)


# SVI (Variational) Inference 

def train_bnn_svi(data, num_steps=5000, lr=0.005):
    """Run SVI with a mean-field normal guide for fast approximate inference."""
    print("\n Training BNN with SVI (Variational Inference)...")
    print(f"  Steps: {num_steps} | Learning rate: {lr}")

    X_train = jnp.array(data["X_train"])
    y_train = jnp.array(data["y_train"])

    guide = autoguide.AutoNormal(bnn_model)
    optimizer = numpyro.optim.Adam(lr)
    svi = SVI(bnn_model, guide, optimizer, loss=Trace_ELBO())

    svi_result = svi.run(jax.random.PRNGKey(42), num_steps, X_train, y_train)

    # Print final ELBO loss
    losses = svi_result.losses
    print(f"  Final ELBO loss: {losses[-1]:.2f}")

    return svi_result, guide


def predict_bnn_svi(svi_result, guide, X, num_samples=1000):
    """Generate predictions from the SVI approximate posterior."""
    predictive = Predictive(bnn_model, guide=guide, params=svi_result.params, num_samples=num_samples)
    predictions = predictive(jax.random.PRNGKey(0), X=jnp.array(X))["obs"]

    prob_mean = predictions.mean(axis=0)
    prob_std = predictions.std(axis=0)

    return np.array(prob_mean), np.array(prob_std)


# Uncertainty Analysis 

def plot_uncertainty(y_true, prob_mean, prob_std, model_name="BNN", save_path=None):
    """
    Show that high-uncertainty predictions are more likely to be wrong.
    This is the key clinical insight.
    """
    y_pred = (prob_mean >= 0.5).astype(int)
    correct = (y_pred == y_true)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Uncertainty distribution for correct vs incorrect predictions
    axes[0].hist(prob_std[correct], bins=15, alpha=0.6, label="Correct", color="steelblue")
    axes[0].hist(prob_std[~correct], bins=15, alpha=0.6, label="Incorrect", color="salmon")
    axes[0].set_xlabel("Predictive Std Dev (Uncertainty)")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"{model_name}: Uncertainty by Prediction Correctness")
    axes[0].legend()

    # Plot 2: Accuracy vs uncertainty threshold
    thresholds = np.linspace(0, prob_std.max(), 20)
    accuracies = []
    fractions = []
    for t in thresholds:
        mask = prob_std <= t
        if mask.sum() > 0:
            accuracies.append(accuracy_from_mask(y_true, y_pred, mask))
            fractions.append(mask.mean())
        else:
            accuracies.append(np.nan)
            fractions.append(0)

    ax2 = axes[1]
    ax2.plot(thresholds, accuracies, marker="o", color="steelblue", label="Accuracy")
    ax2.set_xlabel("Uncertainty Threshold (keep only ≤ threshold)")
    ax2.set_ylabel("Accuracy", color="steelblue")
    ax2.set_title(f"{model_name}: Accuracy When Filtering by Uncertainty")

    ax2b = ax2.twinx()
    ax2b.plot(thresholds, fractions, marker="s", color="salmon", alpha=0.5, label="Fraction retained")
    ax2b.set_ylabel("Fraction of Patients Retained", color="salmon")

    ax2.legend(loc="lower right")
    ax2b.legend(loc="center right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    plt.close()


def accuracy_from_mask(y_true, y_pred, mask):
    """Helper: accuracy on the subset where mask is True."""
    return (y_pred[mask] == y_true[mask]).mean()


# Main 

if __name__ == "__main__":
    numpyro.set_host_device_count(1)

    # Load data
    X, y = load_heart_disease()
    data = preprocess(X, y)

    # --- NUTS ---
    mcmc = train_bnn_nuts(data, num_warmup=500, num_samples=1000)
    nuts_mean, nuts_std = predict_bnn_nuts(mcmc, data["X_test"])

    metrics_nuts = evaluate_model(data["y_test"], nuts_mean, model_name="BNN (NUTS)")
    plot_calibration_curve(data["y_test"], nuts_mean, "BNN (NUTS)", save_path="figures/bnn_nuts_calibration.png")
    plt.close()
    plot_roc_curve(data["y_test"], nuts_mean, "BNN (NUTS)", save_path="figures/bnn_nuts_roc.png")
    plt.close()
    plot_uncertainty(data["y_test"], nuts_mean, nuts_std, "BNN (NUTS)", save_path="figures/bnn_nuts_uncertainty.png")

    # --- SVI ---
    svi_result, guide = train_bnn_svi(data, num_steps=5000)
    svi_mean, svi_std = predict_bnn_svi(svi_result, guide, data["X_test"])

    metrics_svi = evaluate_model(data["y_test"], svi_mean, model_name="BNN (SVI)")
    plot_calibration_curve(data["y_test"], svi_mean, "BNN (SVI)", save_path="figures/bnn_svi_calibration.png")
    plt.close()
    plot_roc_curve(data["y_test"], svi_mean, "BNN (SVI)", save_path="figures/bnn_svi_roc.png")
    plt.close()
    plot_uncertainty(data["y_test"], svi_mean, svi_std, "BNN (SVI)", save_path="figures/bnn_svi_uncertainty.png")

