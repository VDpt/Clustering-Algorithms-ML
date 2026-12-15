"""
src/datasets.py
---------------
Benchmark synthetic dataset generation and preprocessing.
Returns StandardScaler-normalized arrays ready for clustering.

Datasets
--------
1. Spherical Blobs       — 4 compact, well-separated Gaussian clusters
2. Interleaving Moons    — 2 non-linear half-moon shapes
3. Varied Density + Outliers — 3 clusters with different spreads + noise
"""

import numpy as np
from sklearn.datasets import make_blobs, make_moons
from sklearn.preprocessing import StandardScaler


def make_spherical_blobs():
    """
    Four compact spherical blobs.
    Ideal for centroid-based methods (K-Means, K-Medoids, GMM).
    """
    X, y = make_blobs(n_samples=300, centers=4, cluster_std=0.6, random_state=42)
    X_scaled = StandardScaler().fit_transform(X)
    return X_scaled, y, "Spherical Blobs"


def make_moons_dataset():
    """
    Two interleaving half-moons (non-linearly separable).
    Ideal for density-based and spectral methods.
    """
    X, y = make_moons(n_samples=300, noise=0.07, random_state=42)
    X_scaled = StandardScaler().fit_transform(X)
    return X_scaled, y, "Interleaving Moons"


def make_varied_density():
    """
    Three clusters with varying density + 20 uniform random outliers.
    Tests robustness to noise and unequal cluster sizes.
    """
    X, y = make_blobs(
        n_samples=300,
        centers=3,
        cluster_std=[0.5, 1.5, 0.3],
        random_state=42,
    )
    rng = np.random.RandomState(42)
    outliers = rng.uniform(low=-8, high=8, size=(20, 2))
    X = np.vstack([X, outliers])
    y = np.concatenate([y, np.full(20, -1)])
    X_scaled = StandardScaler().fit_transform(X)
    return X_scaled, y, "Varied Density + Outliers"


def get_all_datasets():
    """Return list of (X_scaled, y_true, name) for all three datasets."""
    return [
        make_spherical_blobs(),
        make_moons_dataset(),
        make_varied_density(),
    ]
