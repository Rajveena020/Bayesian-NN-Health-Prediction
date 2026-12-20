"""Standard (non-Bayesian) neural network as a control."""

import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO, Predictive, autoguide
from src.data_loader import load_heart_disease, preprocess
from src.evaluation import evaluate_model, plot_calibration_curve, plot_roc_curve
import matplotlib.pyplot as plt


def standard_nn_model(X, y=None, hidden1=32, hidden2=16):
    """
    Same architecture as the BNN but with delta (point-estimate) priors.
    This gives a standard NN trained via MAP - no weight uncertainty.
    """
    n_features = X.shape[1]

    w1 = numpyro.param("w1", jax.random.normal(jax.random.PRNGKey(0), (n_features, hidden1)) * 0.1)
    b1 = numpyro.param("b1", jnp.zeros(hidden1))
    h1 = jax.nn.relu(X @ w1 + b1)

    w2 = numpyro.param("w2", jax.random.normal(jax.random.PRNGKey(1), (hidden1, hidden2)) * 0.1)
    b2 = numpyro.param("b2", jnp.zeros(hidden2))
    h2 = jax.nn.relu(h1 @ w2 + b2)

    w3 = numpyro.param("w3", jax.random.normal(jax.random.PRNGKey(2), (hidden2, 1)) * 0.1)
    b3 = numpyro.param("b3", jnp.zeros(1))
    logits = (h2 @ w3 + b3).squeeze(-1)

    numpyro.sample("obs", dist.Bernoulli(logits=logits), obs=y)


def train_standard_nn(data, num_steps=5000, lr=0.005):
    """Train standard NN via MAP (maximum likelihood, no posterior)."""
    print("\n Training Standard NN (point estimate)...")

    X_train = jnp.array(data["X_train"])
    y_train = jnp.array(data["y_train"])

    guide = autoguide.AutoDelta(standard_nn_model)
    optimizer = numpyro.optim.Adam(lr)
    svi = SVI(standard_nn_model, guide, optimizer, loss=Trace_ELBO())

    svi_result = svi.run(jax.random.PRNGKey(42), num_steps, X_train, y_train)
    print(f"  Final loss: {svi_result.losses[-1]:.2f}")

    return svi_result, guide


def predict_standard_nn(svi_result, guide, X):
    """Single forward pass - no uncertainty, just point predictions."""
    predictive = Predictive(standard_nn_model, guide=guide, params=svi_result.params, num_samples=1)
    predictions = predictive(jax.random.PRNGKey(0), X=jnp.array(X))["obs"]

    prob_mean = predictions.mean(axis=0).astype(float)
    return np.array(prob_mean)


if __name__ == "__main__":
    X, y = load_heart_disease()
    data = preprocess(X, y)

    svi_result, guide = train_standard_nn(data)
    y_prob = predict_standard_nn(svi_result, guide, data["X_test"])

    metrics = evaluate_model(data["y_test"], y_prob, model_name="Standard NN")

    plot_calibration_curve(data["y_test"], y_prob, "Standard NN", save_path="figures/standard_nn_calibration.png")
    plt.close()
    plot_roc_curve(data["y_test"], y_prob, "Standard NN", save_path="figures/standard_nn_roc.png")
    plt.close()

    print("\nStandard NN complete.")