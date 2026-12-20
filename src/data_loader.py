""" Data loading and preprocessing for UCI Heart Disease dataset."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo


def load_heart_disease():
    """Fetch UCI Heart Disease dataset and return features + binary target."""
    dataset = fetch_ucirepo(id=45)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy().squeeze()

    # Original target is 0-4 (severity). Convert to binary: 0 = no disease, 1 = disease.
    y = (y > 0).astype(int)

    return X, y


def preprocess(X, y, test_size=0.2, val_size=0.1, random_state=42):
    """
    Handle missing values, encode categoricals, standardise, and split.

    Returns:
        dict with keys: X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_names
    """
    # --- Missing values ---
    # Fill numeric columns with median
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())

    # Fill categorical columns with mode
    cat_cols = X.select_dtypes(exclude=[np.number]).columns
    for col in cat_cols:
        X[col] = X[col].fillna(X[col].mode()[0])

    # --- One-hot encode any remaining object columns ---
    X = pd.get_dummies(X, drop_first=True).astype(float)
    feature_names = list(X.columns)

    # --- Stratified split: train / val / test ---
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val, stratify=y_temp, random_state=random_state
    )

    # --- Standardise using training set stats ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Convert targets to numpy
    y_train = y_train.values
    y_val = y_val.values
    y_test = y_test.values

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "scaler": scaler, "feature_names": feature_names,
    }


if __name__ == "__main__":
    X, y = load_heart_disease()
    print(f"Dataset shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")

    data = preprocess(X, y)
    print(f"\nTrain: {data['X_train'].shape[0]} | Val: {data['X_val'].shape[0]} | Test: {data['X_test'].shape[0]}")
    print(f"Features: {data['feature_names']}")