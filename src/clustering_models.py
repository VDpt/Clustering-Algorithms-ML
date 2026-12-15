"""
src/clustering_models.py
------------------------
Modular, well-documented implementations of 7 clustering algorithms.

Mathematical Intuition
----------------------
1. K-Means
   Objective: minimize WCSS  J = Σ_k Σ_{x∈C_k} ‖x − μ_k‖²
   Iterates: (a) assign each point to nearest centroid,
             (b) recompute centroid as cluster mean.
   Complexity: O(n · k · d · iter)

2. K-Medoids
   Same objective as K-Means but μ_k must be an actual data point.
   More robust to outliers. Uses PAM (Partitioning Around Medoids).
   Complexity: O(n² · k · iter)

3. Agglomerative Clustering (Ward Linkage)
   Bottom-up: merge two clusters that minimise the increase in
   total within-cluster variance.
   Complexity: O(n² log n)

4. Divisive Clustering (Bisecting K-Means)
   Top-down: start with one cluster, repeatedly split the largest
   cluster using K-Means(k=2).
   Complexity: O(n · k · log n)

5. DBSCAN
   Core point: |N_ε(p)| ≥ min_samples.
   Clusters = connected components of core + border points.
   Noise points labeled −1. No need to specify k.
   Complexity: O(n log n) with spatial index

6. HDBSCAN
   Builds minimum spanning tree on mutual-reachability distances,
   extracts condensed cluster tree, selects persistent clusters.
   Handles varying density. Noise labeled −1.
   Complexity: O(n log n)

7. Gaussian Mixture Model (GMM)
   Model: p(x) = Σ_k π_k · N(x | μ_k, Σ_k)
   Fit via EM: E-step computes soft responsibilities,
               M-step updates π_k, μ_k, Σ_k.
   Returns hard labels = argmax of soft probabilities.
   Complexity: O(n · k · d² · iter)
"""

import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture

try:
    from sklearn_extra.cluster import KMedoids as _KMedoids
    KMEDOIDS_AVAILABLE = True
except ImportError:
    KMEDOIDS_AVAILABLE = False

try:
    import hdbscan as _hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    HDBSCAN_AVAILABLE = False


def run_kmeans(X, n_clusters=4, random_state=42):
    """
    K-Means Clustering.

    Parameters
    ----------
    X            : np.ndarray (n, d)
    n_clusters   : int  — number of clusters K
    random_state : int  — reproducibility seed

    Returns
    -------
    labels : np.ndarray (n,)
    model  : fitted KMeans
    """
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(X)
    return labels, model


def run_kmedoids(X, n_clusters=4, random_state=42):
    """
    K-Medoids Clustering.
    Cluster centers are real data points, not computed means.

    Parameters
    ----------
    X            : np.ndarray (n, d)
    n_clusters   : int
    random_state : int

    Returns
    -------
    labels : np.ndarray (n,)
    model  : fitted KMedoids (or KMeans fallback)
    """
    if KMEDOIDS_AVAILABLE:
        model = _KMedoids(n_clusters=n_clusters, random_state=random_state)
        labels = model.fit_predict(X)
        return labels, model
    else:
        print("  [WARNING] scikit-learn-extra not available — using KMeans as fallback")
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        labels = model.fit_predict(X)
        return labels, model


def run_agglomerative(X, n_clusters=4):
    """
    Agglomerative Clustering — Ward Linkage (Bottom-Up Hierarchical).

    Parameters
    ----------
    X          : np.ndarray (n, d)
    n_clusters : int

    Returns
    -------
    labels : np.ndarray (n,)
    model  : fitted AgglomerativeClustering
    """
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels = model.fit_predict(X)
    return labels, model


def run_divisive(X, n_clusters=4, random_state=42):
    """
    Divisive Clustering — Bisecting K-Means (Top-Down Hierarchical).
    Recursively splits the largest cluster using K-Means(k=2).

    Parameters
    ----------
    X            : np.ndarray (n, d)
    n_clusters   : int
    random_state : int

    Returns
    -------
    labels : np.ndarray (n,)
    model  : None (custom implementation, no sklearn object)
    """
    clusters = {0: np.arange(len(X))}
    next_id = 1
    while len(clusters) < n_clusters:
        largest_key = max(clusters, key=lambda k: len(clusters[k]))
        indices = clusters.pop(largest_key)
        km = KMeans(n_clusters=2, random_state=random_state, n_init=5)
        sub_labels = km.fit_predict(X[indices])
        clusters[next_id]     = indices[sub_labels == 0]
        clusters[next_id + 1] = indices[sub_labels == 1]
        next_id += 2
    labels = np.zeros(len(X), dtype=int)
    for cid, idx in enumerate(clusters.values()):
        labels[idx] = cid
    return labels, None


def run_dbscan(X, eps=0.3, min_samples=5):
    """
    DBSCAN — Density-Based Spatial Clustering of Applications with Noise.
    Does not require specifying k. Labels noise points as −1.

    Parameters
    ----------
    X           : np.ndarray (n, d)
    eps         : float — neighborhood radius ε
    min_samples : int   — min points to be a core point

    Returns
    -------
    labels : np.ndarray (n,)  — noise = −1
    model  : fitted DBSCAN
    """
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    return labels, model


def run_hdbscan(X, min_cluster_size=10, min_samples=5):
    """
    HDBSCAN — Hierarchical Density-Based Clustering.
    Automatically selects stable clusters from a density hierarchy.
    Handles clusters of varying density. Labels noise as −1.

    Parameters
    ----------
    X                : np.ndarray (n, d)
    min_cluster_size : int — minimum cluster size
    min_samples      : int — controls conservativeness of clustering

    Returns
    -------
    labels : np.ndarray (n,)  — noise = −1
    model  : fitted HDBSCAN (or DBSCAN fallback)
    """
    if HDBSCAN_AVAILABLE:
        model = _hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples
        )
        labels = model.fit_predict(X)
        return labels, model
    else:
        print("  [WARNING] hdbscan not available — using DBSCAN as fallback")
        model = DBSCAN(eps=0.3, min_samples=min_samples)
        labels = model.fit_predict(X)
        return labels, model


def run_gmm(X, n_components=4, random_state=42):
    """
    Gaussian Mixture Model (GMM) — Distribution-Based Clustering.
    Models data as a mixture of K Gaussians fit via EM algorithm.
    Returns hard cluster labels (argmax of soft probabilities).

    Parameters
    ----------
    X             : np.ndarray (n, d)
    n_components  : int — number of Gaussian components K
    random_state  : int

    Returns
    -------
    labels : np.ndarray (n,)
    model  : fitted GaussianMixture
    """
    model = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        random_state=random_state
    )
    model.fit(X)
    labels = model.predict(X)
    return labels, model


# ── Algorithm registry ──────────────────────────────────────────────────────
# Maps algorithm name → (function, [kwargs_for_dataset_0, _1, _2])
# Dataset order: 0=Spherical Blobs, 1=Moons, 2=Varied Density

ALGORITHM_CONFIGS = {
    "K-Means": (
        run_kmeans,
        [{"n_clusters": 4}, {"n_clusters": 2}, {"n_clusters": 3}]
    ),
    "K-Medoids": (
        run_kmedoids,
        [{"n_clusters": 4}, {"n_clusters": 2}, {"n_clusters": 3}]
    ),
    "Agglomerative": (
        run_agglomerative,
        [{"n_clusters": 4}, {"n_clusters": 2}, {"n_clusters": 3}]
    ),
    "Divisive": (
        run_divisive,
        [{"n_clusters": 4}, {"n_clusters": 2}, {"n_clusters": 3}]
    ),
    "DBSCAN": (
        run_dbscan,
        [
            {"eps": 0.4,  "min_samples": 5},
            {"eps": 0.3,  "min_samples": 5},
            {"eps": 0.5,  "min_samples": 5},
        ]
    ),
    "HDBSCAN": (
        run_hdbscan,
        [
            {"min_cluster_size": 10, "min_samples": 5},
            {"min_cluster_size": 10, "min_samples": 5},
            {"min_cluster_size": 10, "min_samples": 5},
        ]
    ),
    "GMM": (
        run_gmm,
        [{"n_components": 4}, {"n_components": 2}, {"n_components": 3}]
    ),
}

ALGO_NAMES = list(ALGORITHM_CONFIGS.keys())
