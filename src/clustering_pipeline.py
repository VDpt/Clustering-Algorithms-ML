"""
src/clustering_pipeline.py
--------------------------
Fundamentals Of Machine Learning — CHAPTER FOUR: UNSUPERVISED LEARNING

Clustering pipeline for the Student Engagement Profiles case study.
Clustering is unsupervised: no target labels are used during training.
Cluster validity is assessed with internal metrics (Silhouette, Inertia).

Steps
-----
1. Load features and standardise with StandardScaler (original values kept)
2. Elbow Method + Silhouette Analysis across K = 2…7 to select K = 3
3. Primary model : K-Means  (k-means++, K=3, random_state=42)
4. Validation    : Agglomerative Clustering (Ward) + GMM — same K=3
5. Post-clustering: inspect unscaled centroids, assign descriptive names
6. Save cluster summary statistics → results/cluster_profiles_summary.csv
7. Save annotated student records  → results/clustered_students.csv

Ethical note
------------
Cluster profiles describe observed engagement patterns in this dataset.
They must NOT be used to permanently label students or infer root causes.
Use profiles only to investigate where additional support may be needed.

Student : Rehima Ali  |  ID: 1619/16  |  Section B
Course  : Fundamentals Of Machine Learning — Chapter 4: Unsupervised Learning
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

RESULTS_DIR  = "results"
FIGURES_DIR  = os.path.join(RESULTS_DIR, "figures")
CSV_PROFILES = os.path.join(RESULTS_DIR, "cluster_profiles_summary.csv")
CSV_STUDENTS = os.path.join(RESULTS_DIR, "clustered_students.csv")

FEATURES = [
    "attendance_rate",
    "assignment_submission_rate",
    "platform_activity",
    "assessment_average",
]

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ── 1. Load & scale ───────────────────────────────────────────────────────────

def load_and_scale(csv_path: str = "data/student_engagement.csv"):
    """Return (df_original, X_scaled, scaler)."""
    df = pd.read_csv(csv_path, index_col="student_id")
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])
    return df, X_scaled, scaler


# ── 2. Optimal-K evaluation ───────────────────────────────────────────────────

def evaluate_optimal_k(X_scaled, k_range=range(2, 8)):
    """
    Compute inertia (Elbow) and Silhouette Score for each K.
    Returns two lists: inertias, silhouettes.
    """
    inertias    = []
    silhouettes = []
    for k in k_range:
        km  = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
        lbl = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, lbl))
    return list(k_range), inertias, silhouettes


# ── 3. Primary model: K-Means K=3 ────────────────────────────────────────────

def run_kmeans(X_scaled, n_clusters=3):
    model  = KMeans(n_clusters=n_clusters, init="k-means++",
                    random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    return labels, model


# ── 4. Validation models ──────────────────────────────────────────────────────

def run_agglomerative(X_scaled, n_clusters=3):
    model  = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels = model.fit_predict(X_scaled)
    return labels, model


def run_gmm(X_scaled, n_components=3):
    model  = GaussianMixture(n_components=n_components,
                             covariance_type="full", random_state=42)
    model.fit(X_scaled)
    labels = model.predict(X_scaled)
    return labels, model


# ── 5. Post-clustering: profile naming ───────────────────────────────────────

def _name_profiles(summary_df: pd.DataFrame) -> dict:
    """
    Programmatically assign descriptive profile names by inspecting
    the unscaled mean of each cluster across the 4 features.

    Rules (data-driven, applied AFTER clustering):
    - Highest mean platform_activity  → "Consistently Engaged"
    - Lowest  mean platform_activity  → "Low Platform Activity / Steady Attendance"
    - Middle                          → "Irregular Participation"

    These names describe the observed pattern, NOT a judgement of ability.
    """
    means = summary_df[("platform_activity", "mean")]
    ranked = means.rank()                     # 1=lowest, 3=highest

    name_map = {}
    for cluster_id, rank in ranked.items():
        if rank == ranked.max():
            name_map[cluster_id] = "Consistently Engaged"
        elif rank == ranked.min():
            name_map[cluster_id] = "Low Platform Activity / Steady Attendance"
        else:
            name_map[cluster_id] = "Irregular Participation"
    return name_map


# ── 6. Summary statistics ─────────────────────────────────────────────────────

def compute_cluster_summary(df_original: pd.DataFrame, labels: np.ndarray):
    """
    Compute mean, median, std, and count on ORIGINAL (unscaled) values.
    Returns (summary_df, name_map).
    """
    df = df_original[FEATURES].copy()
    df["cluster"] = labels

    summary = df.groupby("cluster")[FEATURES].agg(["mean", "median", "std"])
    counts  = df.groupby("cluster").size().rename("student_count")
    summary["student_count"] = counts

    name_map = _name_profiles(summary)

    print("\n[PROFILES] Post-clustering profile name assignments:")
    for cid, name in name_map.items():
        plat_mean = summary.loc[cid, ("platform_activity", "mean")]
        att_mean  = summary.loc[cid, ("attendance_rate",   "mean")]
        print(f"  Cluster {cid}: mean platform={plat_mean:.1f} | mean attendance={att_mean:.1f} → '{name}'")

    return summary, name_map


def save_summary(summary_df, name_map):
    summary_df.to_csv(CSV_PROFILES)
    print(f"[SAVED] {CSV_PROFILES}")


def save_clustered_students(df_original, labels, name_map):
    df = df_original.copy()
    df["cluster_id"]      = labels
    df["cluster_profile"] = df["cluster_id"].map(name_map)
    df.to_csv(CSV_STUDENTS)
    print(f"[SAVED] {CSV_STUDENTS}")
    return df


# ── 7. Validation comparison ──────────────────────────────────────────────────

def compare_models(X_scaled):
    """Print Silhouette Scores for all three models."""
    print("\n[VALIDATION] Silhouette Score comparison (K=3):")
    for name, (labels, _) in [
        ("K-Means",        run_kmeans(X_scaled)),
        ("Agglomerative",  run_agglomerative(X_scaled)),
        ("GMM",            run_gmm(X_scaled)),
    ]:
        sil = silhouette_score(X_scaled, labels)
        print(f"  {name:<18}: {sil:.4f}")


# ── 8. PCA projection ────────────────────────────────────────────────────────

def compute_pca(X_scaled):
    pca    = PCA(n_components=2, random_state=42)
    X_pca  = pca.fit_transform(X_scaled)
    var    = pca.explained_variance_ratio_
    return X_pca, var


# ── Full pipeline ─────────────────────────────────────────────────────────────

def run_full_pipeline(csv_path="data/student_engagement.csv"):
    print("Fundamentals Of Machine Learning — Chapter 4: Unsupervised Learning")
    print("Student Engagement Clustering Pipeline")

    # Load
    df_original, X_scaled, scaler = load_and_scale(csv_path)
    print(f"[DATA] Loaded {len(df_original)} students, {len(FEATURES)} features.")

    # Optimal K
    k_range, inertias, silhouettes = evaluate_optimal_k(X_scaled)
    best_k = k_range[int(np.argmax(silhouettes))]
    print(f"\n[K-SELECTION] Best K by Silhouette = {best_k}")
    print(f"  K  | Inertia  | Silhouette")
    for k, inn, sil in zip(k_range, inertias, silhouettes):
        marker = " ◄" if k == best_k else ""
        print(f"  {k}  | {inn:8.1f} | {sil:.4f}{marker}")

    # Clustering
    labels, km_model = run_kmeans(X_scaled, n_clusters=3)
    sil_final = silhouette_score(X_scaled, labels)
    print(f"\n[K-MEANS K=3] Silhouette Score = {sil_final:.4f}")

    # Validation
    compare_models(X_scaled)

    # Profile naming
    summary, name_map = compute_cluster_summary(df_original, labels)

    # Print summary table
    print("\n[SUMMARY TABLE] Cluster Profile Means (original scale):")
    print(f"  {'Profile':<42} {'Count':>6} {'Attend%':>8} {'Submit%':>8} {'Platform':>9} {'Assess%':>8}")
    print("  " + "-" * 85)
    for cid, name in name_map.items():
        row = summary.loc[cid]
        cnt = int(summary.loc[cid, "student_count"])
        print(f"  {name:<42} {cnt:>6} "
              f"{row[('attendance_rate','mean')]:>8.1f} "
              f"{row[('assignment_submission_rate','mean')]:>8.1f} "
              f"{row[('platform_activity','mean')]:>9.1f} "
              f"{row[('assessment_average','mean')]:>8.1f}")

    # Save
    save_summary(summary, name_map)
    df_clustered = save_clustered_students(df_original, labels, name_map)

    # PCA
    X_pca, pca_var = compute_pca(X_scaled)

    return {
        "df_original":  df_original,
        "df_clustered": df_clustered,
        "X_scaled":     X_scaled,
        "X_pca":        X_pca,
        "pca_var":      pca_var,
        "labels":       labels,
        "km_model":     km_model,
        "scaler":       scaler,
        "summary":      summary,
        "name_map":     name_map,
        "k_range":      k_range,
        "inertias":     inertias,
        "silhouettes":  silhouettes,
    }
