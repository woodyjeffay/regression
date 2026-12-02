from dataclasses import dataclass

import numpy as np
from sklearn.datasets import fetch_california_housing, load_breast_cancer


@dataclass
class Dataset:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]


def train_test_split(X, y, test_size=0.2, seed=0):
    """Shuffle the rows, then hold out a fraction for testing."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_size)
    test, train = idx[:n_test], idx[n_test:]
    return X[train], X[test], y[train], y[test]


def standardise(X_train, X_test):
    """Scale features to mean 0, std 1, using training statistics only."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    return (X_train - mean) / std, (X_test - mean) / std


def load(name: str, seed: int = 0) -> Dataset:
    if name == "housing":
        raw = fetch_california_housing()   # downloads once, then cached
    elif name == "cancer":
        raw = load_breast_cancer()
    else:
        raise ValueError(f"Unknown dataset: {name}")

    X_train, X_test, y_train, y_test = train_test_split(
        raw.data, raw.target.astype(float), seed=seed
    )
    X_train, X_test = standardise(X_train, X_test)
    return Dataset(X_train, X_test, y_train, y_test, list(raw.feature_names))