"""
clustering_algorithms.py
------------------------
Fundamentals Of Machine Learning - CHAPTER FOUR: UNSUPERVISED LEARNING

All 7 clustering algorithms with definitions and runnable examples.

Families:
  Centroid-based     : 1. K-Means       2. K-Medoids
  Hierarchical       : 3. Agglomerative 4. Divisive
  Density-based      : 5. DBSCAN        6. HDBSCAN
  Distribution-based : 7. GMM

Usage: python clustering_algorithms.py

Student : Rehima Ali  |  ID: 1619/16  |  Section B
Course  : Fundamentals Of Machine Learning - Chapter 4: Unsupervised Learning
"""

import numpy as np
from sklearn.datasets import make_blobs, make_moons
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from scipy.cluster.hierarchy import linkage

X_blobs, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.6, random_state=42)
X_moons, _ = make_moons(n_samples=300, noise=0.07, random_state=42)

# --------------------------------------------------
# 1. K-MEANS
# Definition: Partitions data into K clusters by assigning
# each point to the nearest centroid (mean) and recomputing
# centroids until convergence.
# Objective: minimise J = sum_k sum_{x in Ck} ||x - mu_k||^2
# --------------------------------------------------
print("1. K-MEANS")
km = KMeans(n_clusters=4, init="k-means++", random_state=42, n_init=10)
km_labels = km.fit_predict(X_blobs)
print(f"  Inertia (WCSS): {km.inertia_:.2f}")
print(f"  Labels (first 10): {km_labels[:10]}\n")

# --------------------------------------------------
# 2. K-MEDOIDS
# Definition: Like K-Means but the cluster centre must be an
# actual data point (medoid). More robust to outliers.
# Objective: minimise sum of distances to real medoid points.
# --------------------------------------------------
print("2. K-MEDOIDS")
try:
    from sklearn_extra.cluster import KMedoids
    kmed = KMedoids(n_clusters=4, random_state=42)
    kmed_labels = kmed.fit_predict(X_blobs)
    print(f"  Medoid indices: {kmed.medoid_indices_}")
    print(f"  Labels (first 10): {kmed_labels[:10]}\n")
except ImportError:
    print("  pip install scikit-learn-extra\n")

# --------------------------------------------------
# 3. AGGLOMERATIVE CLUSTERING
# Definition: Bottom-up hierarchical method. Starts with each
# point as its own cluster and merges the two closest clusters
# (Ward linkage) repeatedly until one cluster remains.
# Visualised as a dendrogram.
# --------------------------------------------------
print("3. AGGLOMERATIVE CLUSTERING")
agg = AgglomerativeClustering(n_clusters=4, linkage="ward")
agg_labels = agg.fit_predict(X_blobs)
Z = linkage(X_blobs[:60], method="ward")
print(f"  Clusters found: {len(set(agg_labels))}")
print(f"  Labels (first 10): {agg_labels[:10]}")
print(f"  First merge distance: {Z[0, 2]:.4f}\n")

# --------------------------------------------------
# 4. DIVISIVE CLUSTERING (Bisecting K-Means)
# Definition: Top-down hierarchical method. Starts with all
# points in one cluster and recursively splits the largest
# cluster using K-Means(k=2) until target clusters reached.
# --------------------------------------------------
print("4. DIVISIVE CLUSTERING")
def bisecting_kmeans(X, n_clusters):
    clusters = {0: np.arange(len(X))}
    nid = 1
    while len(clusters) < n_clusters:
        biggest = max(clusters, key=lambda k: len(clusters[k]))
        idx = clusters.pop(biggest)
        sub = KMeans(n_clusters=2, random_state=42, n_init=5).fit_predict(X[idx])
        clusters[nid] = idx[sub == 0]
        clusters[nid+1] = idx[sub == 1]
        nid += 2
    labels = np.zeros(len(X), dtype=int)
    for cid, idx in enumerate(clusters.values()):
        labels[idx] = cid
    return labels

div_labels = bisecting_kmeans(X_blobs, 4)
print(f"  Clusters found: {len(set(div_labels))}")
print(f"  Sizes: {[int((div_labels==i).sum()) for i in sorted(set(div_labels))]}")
print(f"  Labels (first 10): {div_labels[:10]}\n")

# --------------------------------------------------
# 5. DBSCAN
# Definition: Groups densely connected points. A point is a
# core point if it has >= min_samples neighbours within eps.
# Sparse-region points are labelled noise (-1).
# No need to specify K.
# --------------------------------------------------
print("5. DBSCAN")
db = DBSCAN(eps=0.3, min_samples=5)
db_labels = db.fit_predict(X_moons)
n_cl = len(set(db_labels)) - (1 if -1 in db_labels else 0)
print(f"  Clusters found: {n_cl}")
print(f"  Noise points : {list(db_labels).count(-1)}")
print(f"  Labels (first 10): {db_labels[:10]}\n")

# --------------------------------------------------
# 6. HDBSCAN
# Definition: Hierarchical DBSCAN. Builds a minimum spanning
# tree on mutual reachability distances, extracts a condensed
# cluster tree, and selects the most stable clusters.
# Handles varying density better than DBSCAN.
# --------------------------------------------------
print("6. HDBSCAN")
try:
    import hdbscan
    hdb = hdbscan.HDBSCAN(min_cluster_size=10, min_samples=5)
    hdb_labels = hdb.fit_predict(X_moons)
    n_hdb = len(set(hdb_labels)) - (1 if -1 in hdb_labels else 0)
    print(f"  Clusters found: {n_hdb}")
    print(f"  Noise points : {list(hdb_labels).count(-1)}")
    print(f"  Labels (first 10): {hdb_labels[:10]}\n")
except ImportError:
    print("  pip install hdbscan\n")

# --------------------------------------------------
# 7. GAUSSIAN MIXTURE MODEL (GMM)
# Definition: Models data as a mixture of K Gaussians:
#   p(x) = sum_k pi_k * N(x | mu_k, Sigma_k)
# Fit via Expectation-Maximisation (EM). Returns soft
# probabilities per cluster, not just hard labels.
# Handles elliptical shapes.
# --------------------------------------------------
print("7. GAUSSIAN MIXTURE MODEL (GMM)")
gmm = GaussianMixture(n_components=4, covariance_type="full", random_state=42)
gmm.fit(X_blobs)
gmm_labels = gmm.predict(X_blobs)
proba = gmm.predict_proba(X_blobs)
print(f"  Labels (first 10): {gmm_labels[:10]}")
print(f"  Soft probs point[0]: {proba[0].round(3)}\n")

print("-" * 50)
print("All 7 algorithms completed.")
print("Fundamentals Of Machine Learning - Chapter 4: Unsupervised Learning")
print("-" * 50)
