"""
src/visualize.py
----------------
Fundamentals Of Machine Learning — CHAPTER FOUR: UNSUPERVISED LEARNING

Generates four publication-quality figures (300 DPI) for the Student
Engagement Profiles case study.  All figures illustrate unsupervised
clustering concepts: K selection, cluster separation, feature distributions,
and dimensionality reduction via PCA.

Uses matplotlib.use('Agg') for headless rendering (no GUI required).
Figures are also displayed inline when run inside a Jupyter notebook.

Output files  →  results/figures/
----------------------------------
01_optimal_k_elbow_silhouette.png   Elbow curve + Silhouette scores (K=2…7)
02_cluster_profiles_radar_or_bar.png Grouped bar of unscaled feature means
03_engagement_scatter_matrix.png    PCA projection + two pairwise scatters
04_feature_distributions_boxplot.png Boxplots per feature per cluster profile

Student : Rehima Ali  |  ID: 1619/16  |  Section B
Course  : Fundamentals Of Machine Learning — Chapter 4: Unsupervised Learning
"""

import os
import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings("ignore")

FIGURES_DIR = os.path.join("results", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

FEATURES = [
    "attendance_rate",
    "assignment_submission_rate",
    "platform_activity",
    "assessment_average",
]

FEATURE_LABELS = [
    "Attendance Rate (%)",
    "Assignment Submission (%)",
    "Platform Activity (sessions/wk)",
    "Assessment Average (%)",
]

PALETTE = {
    "Consistently Engaged":                     "#2196F3",   # blue
    "Irregular Participation":                  "#FF9800",   # orange
    "Low Platform Activity / Steady Attendance": "#4CAF50",  # green
}
DEFAULT_COLORS = ["#2196F3", "#FF9800", "#4CAF50"]


def _profile_color(name: str, idx: int) -> str:
    return PALETTE.get(name, DEFAULT_COLORS[idx % len(DEFAULT_COLORS)])


# ── Figure 01: Elbow + Silhouette ────────────────────────────────────────────

def plot_optimal_k(k_range, inertias, silhouettes):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Optimal Number of Clusters — K Selection Analysis",
                 fontsize=13, fontweight="bold")

    # Elbow
    ax1.plot(k_range, inertias, "o-", color="#1565C0", linewidth=2.2,
             markersize=7, markerfacecolor="white", markeredgewidth=2)
    ax1.axvline(x=3, color="red", linestyle="--", linewidth=1.4,
                label="Selected K=3")
    ax1.set_title("Elbow Method — Inertia", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (K)", fontsize=10)
    ax1.set_ylabel("Inertia (WCSS)", fontsize=10)
    ax1.set_xticks(k_range)
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3, linestyle="--")
    sns.despine(ax=ax1)

    # Silhouette
    colors = ["#E53935" if k == 3 else "#1565C0" for k in k_range]
    bars = ax2.bar(k_range, silhouettes, color=colors, alpha=0.85,
                   edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, silhouettes):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.004,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_title("Silhouette Score", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Number of Clusters (K)", fontsize=10)
    ax2.set_ylabel("Silhouette Score", fontsize=10)
    ax2.set_xticks(k_range)
    ax2.set_ylim(0, max(silhouettes) * 1.18)
    red_patch = mpatches.Patch(color="#E53935", label="Selected K=3")
    ax2.legend(handles=[red_patch], fontsize=9)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    sns.despine(ax=ax2)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "01_optimal_k_elbow_silhouette.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {path}")


# ── Figure 02: Grouped Bar — Profile Comparison ───────────────────────────────

def plot_cluster_profiles_bar(summary, name_map):
    profile_means = {}
    for cid, name in name_map.items():
        profile_means[name] = [
            summary.loc[cid, (feat, "mean")] for feat in FEATURES
        ]

    profiles   = list(profile_means.keys())
    n_profiles = len(profiles)
    n_features = len(FEATURES)
    x          = np.arange(n_features)
    bar_width  = 0.25

    # Normalise to [0,100] for fair visual comparison
    # platform_activity max=25, others max=100
    scale_factors = [1.0, 1.0, 4.0, 1.0]   # platform * 4 → comparable scale

    fig, ax = plt.subplots(figsize=(13, 5.5))
    fig.suptitle(
        "Student Engagement Profile Comparison\n"
        "(Unscaled Feature Means per Cluster — platform sessions × 4 for visual scale)",
        fontsize=12, fontweight="bold"
    )

    for i, (name, vals) in enumerate(profile_means.items()):
        scaled_vals = [v * s for v, s in zip(vals, scale_factors)]
        offset = (i - n_profiles / 2 + 0.5) * bar_width
        color  = _profile_color(name, i)
        bars   = ax.bar(x + offset, scaled_vals, bar_width,
                        label=name, color=color, alpha=0.88,
                        edgecolor="white", linewidth=0.5)
        for bar, raw in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{raw:.1f}", ha="center", va="bottom",
                    fontsize=7.5, rotation=45)

    ax.set_xticks(x)
    ax.set_xticklabels(FEATURE_LABELS, fontsize=9)
    ax.set_ylabel("Feature Mean Value (platform ×4 for scale)", fontsize=9)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    sns.despine(ax=ax)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "02_cluster_profiles_radar_or_bar.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {path}")


# ── Figure 03: PCA + Scatter Matrix ──────────────────────────────────────────

def plot_scatter_matrix(df_original, labels, name_map, X_pca, pca_var, km_model, scaler):
    from src.clustering_pipeline import FEATURES

    unique_clusters = sorted(set(labels))
    profile_order   = [name_map[c] for c in unique_clusters]
    color_map       = {c: _profile_color(name_map[c], i)
                       for i, c in enumerate(unique_clusters)}

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Student Engagement Cluster Visualisation",
                 fontsize=13, fontweight="bold")

    # ── Panel A: PCA 2-D projection ──────────────────────────────────────────
    ax = axes[0]
    for c in unique_clusters:
        mask = labels == c
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   color=color_map[c], s=28, alpha=0.75,
                   label=name_map[c], edgecolors="none")
    # Centroids in PCA space
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)
    pca.fit(scaler.transform(df_original[FEATURES]))
    centers_pca = pca.transform(km_model.cluster_centers_)
    ax.scatter(centers_pca[:, 0], centers_pca[:, 1],
               c="red", marker="*", s=180, zorder=6,
               edgecolors="black", linewidths=0.6, label="Centroid")
    ax.set_title(f"PCA Projection\n(Var explained: {sum(pca_var)*100:.1f}%)",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca_var[0]*100:.1f}%)", fontsize=9)
    ax.set_ylabel(f"PC2 ({pca_var[1]*100:.1f}%)", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    sns.despine(ax=ax)

    # ── Panel B: Attendance vs Platform Activity ──────────────────────────────
    ax = axes[1]
    for c in unique_clusters:
        mask = labels == c
        ax.scatter(df_original["attendance_rate"][mask],
                   df_original["platform_activity"][mask],
                   color=color_map[c], s=28, alpha=0.75,
                   label=name_map[c], edgecolors="none")
    # Centroids (original scale via inverse transform)
    centers_orig = scaler.inverse_transform(km_model.cluster_centers_)
    feat_idx = {f: i for i, f in enumerate(FEATURES)}
    ax.scatter(centers_orig[:, feat_idx["attendance_rate"]],
               centers_orig[:, feat_idx["platform_activity"]],
               c="red", marker="*", s=180, zorder=6,
               edgecolors="black", linewidths=0.6)
    ax.set_xlabel("Attendance Rate (%)", fontsize=9)
    ax.set_ylabel("Platform Activity (sessions/wk)", fontsize=9)
    ax.set_title("Attendance vs Platform Activity", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7)
    sns.despine(ax=ax)

    # ── Panel C: Submission Rate vs Assessment Average ────────────────────────
    ax = axes[2]
    for c in unique_clusters:
        mask = labels == c
        ax.scatter(df_original["assignment_submission_rate"][mask],
                   df_original["assessment_average"][mask],
                   color=color_map[c], s=28, alpha=0.75,
                   label=name_map[c], edgecolors="none")
    ax.scatter(centers_orig[:, feat_idx["assignment_submission_rate"]],
               centers_orig[:, feat_idx["assessment_average"]],
               c="red", marker="*", s=180, zorder=6,
               edgecolors="black", linewidths=0.6)
    ax.set_xlabel("Assignment Submission Rate (%)", fontsize=9)
    ax.set_ylabel("Assessment Average (%)", fontsize=9)
    ax.set_title("Submission Rate vs Assessment Average", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7)
    sns.despine(ax=ax)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "03_engagement_scatter_matrix.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {path}")


# ── Figure 04: Boxplots ───────────────────────────────────────────────────────

def plot_boxplots(df_clustered, name_map):
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    fig.suptitle(
        "Feature Distributions by Cluster Profile\n"
        "(Interquartile Range and Spread)",
        fontsize=12, fontweight="bold"
    )

    # Build a long-form df with profile names
    df = df_clustered.copy()
    df["Profile"] = df["cluster_profile"]

    profile_order  = ["Consistently Engaged",
                      "Irregular Participation",
                      "Low Platform Activity / Steady Attendance"]
    palette        = {name: _profile_color(name, i)
                      for i, name in enumerate(profile_order)}

    for ax, feat, label in zip(axes, FEATURES, FEATURE_LABELS):
        profiles_present = [p for p in profile_order if p in df["Profile"].values]
        sns.boxplot(
            data=df, x="Profile", y=feat,
            order=profiles_present,
            palette=palette,
            ax=ax,
            linewidth=1.2,
            flierprops=dict(marker="o", markersize=4,
                            markerfacecolor="grey", alpha=0.5)
        )
        ax.set_title(label, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(label, fontsize=8.5)
        ax.set_xticklabels(ax.get_xticklabels(),
                           rotation=20, ha="right", fontsize=7.5)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        sns.despine(ax=ax)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "04_feature_distributions_boxplot.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {path}")


# ── Dispatcher: Student Engagement mini-case ─────────────────────────────────

def generate_all_figures(pipeline_output: dict):
    """Generate all four figures for the student engagement mini-case."""
    p = pipeline_output
    print("\n[VIZ] Generating engagement figures...")
    plot_optimal_k(p["k_range"], p["inertias"], p["silhouettes"])
    plot_cluster_profiles_bar(p["summary"], p["name_map"])
    plot_scatter_matrix(p["df_original"], p["labels"], p["name_map"],
                        p["X_pca"], p["pca_var"], p["km_model"], p["scaler"])
    plot_boxplots(p["df_clustered"], p["name_map"])
    print("[VIZ] All engagement figures saved.\n")


# ── Benchmark helpers (used by generate_benchmark_figures) ───────────────────

def _scatter_cluster_bench(ax, X, labels, title="", model=None):
    """Scatter plot coloured by cluster label for benchmark grid."""
    _pal = sns.color_palette("tab10", 10)
    unique_labels = sorted(set(labels))
    for lbl in unique_labels:
        mask = labels == lbl
        if lbl == -1:
            ax.scatter(X[mask, 0], X[mask, 1], c="black", marker="x",
                       s=22, linewidths=0.9, alpha=0.75, zorder=4)
        else:
            rgb = _pal[int(lbl) % len(_pal)]
            ax.scatter(X[mask, 0], X[mask, 1],
                       c=[rgb], s=16, alpha=0.78, edgecolors="none", zorder=3)
    if model is not None and hasattr(model, "cluster_centers_"):
        c = model.cluster_centers_
        ax.scatter(c[:, 0], c[:, 1], c="red", marker="*",
                   s=140, zorder=6, edgecolors="black", linewidths=0.5)
    if model is not None and hasattr(model, "means_"):
        c = model.means_
        ax.scatter(c[:, 0], c[:, 1], c="red", marker="*",
                   s=140, zorder=6, edgecolors="black", linewidths=0.5)
    n_found = len(set(labels)) - (1 if -1 in labels else 0)
    ax.set_title(f"{title}\n(k={n_found})", fontsize=7.5, pad=3)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_clustering_grid(results, models, datasets):
    """7-row × 3-col subplot grid: all algorithms across all datasets."""
    from src.clustering_models import ALGO_NAMES as _ALGO_NAMES
    n_algos    = len(_ALGO_NAMES)
    n_datasets = len(datasets)
    fig, axes  = plt.subplots(n_algos, n_datasets,
                              figsize=(4.8 * n_datasets, 3.0 * n_algos))
    fig.suptitle(
        "Clustering Algorithm Comparison — Chapter 4: Unsupervised Learning\n"
        "Fundamentals Of Machine Learning  |  Rehima Ali  |  1619/16  |  Section B",
        fontsize=11, fontweight="bold", y=1.005
    )
    for row, algo in enumerate(_ALGO_NAMES):
        for col, (X, y_true, ds_name) in enumerate(datasets):
            ax     = axes[row, col]
            labels = results.get((ds_name, algo), np.zeros(len(X), dtype=int))
            model  = models.get((ds_name, algo), None)
            _scatter_cluster_bench(ax, X, labels,
                                   title=ds_name if row == 0 else "",
                                   model=model)
            if col == 0:
                ax.set_ylabel(algo, fontsize=9, fontweight="bold", labelpad=5)
    plt.tight_layout(rect=[0, 0, 1, 0.998])
    path = os.path.join(FIGURES_DIR, "01_clustering_grid_comparison.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {path}")


def plot_dendrogram(datasets):
    """Ward linkage dendrogram on the Spherical Blobs dataset."""
    from scipy.cluster.hierarchy import dendrogram as _dendrogram, linkage as _linkage
    X, _, ds_name = datasets[0]
    Z   = _linkage(X[:80], method="ward")
    fig, ax = plt.subplots(figsize=(14, 5))
    _dendrogram(Z, ax=ax, color_threshold=2.5,
                leaf_rotation=90, leaf_font_size=7,
                above_threshold_color="grey")
    ax.set_title(
        f"Agglomerative Clustering — Ward Linkage Dendrogram\n"
        f"Dataset: {ds_name} (80-point sample)",
        fontsize=12, fontweight="bold"
    )
    ax.set_xlabel("Sample Index", fontsize=10)
    ax.set_ylabel("Merge Distance (Ward)", fontsize=10)
    ax.axhline(y=2.5, color="red", linestyle="--", linewidth=1.3,
               label="Cut threshold (k=4)")
    ax.legend(fontsize=9)
    sns.despine(ax=ax)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "02_hierarchical_dendrogram.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {path}")


def plot_metrics_bars(df_metrics):
    """Grouped bar charts for all 4 benchmark metrics."""
    from src.clustering_models import ALGO_NAMES as _ALGO_NAMES
    metric_cols   = ["Silhouette_Score", "Davies_Bouldin",
                     "Calinski_Harabasz", "Runtime_sec"]
    metric_labels = [
        "Silhouette Score (↑ better)",
        "Davies-Bouldin Index (↓ better)",
        "Calinski-Harabasz Score (↑ better)",
        "Runtime — seconds (↓ better)",
    ]
    datasets_list = df_metrics["Dataset"].unique()
    n_ds     = len(datasets_list)
    fig, axes = plt.subplots(len(metric_cols), 1,
                             figsize=(13, 5 * len(metric_cols)))
    fig.suptitle("Clustering Algorithm Performance — Chapter 4: Unsupervised Learning",
                 fontsize=12, fontweight="bold", y=1.005)
    colors    = sns.color_palette("Set2", n_ds)
    x         = np.arange(len(_ALGO_NAMES))
    bar_width = 0.24
    for m_idx, (metric, m_label) in enumerate(zip(metric_cols, metric_labels)):
        ax = axes[m_idx]
        for d_idx, ds_name in enumerate(datasets_list):
            sub    = df_metrics[df_metrics["Dataset"] == ds_name]
            values = []
            for algo in _ALGO_NAMES:
                row = sub[sub["Algorithm"] == algo]
                if len(row) > 0 and row[metric].values[0] is not None:
                    val = float(row[metric].values[0])
                    values.append(0.0 if np.isnan(val) else val)
                else:
                    values.append(0.0)
            offset = (d_idx - n_ds / 2 + 0.5) * bar_width
            bars   = ax.bar(x + offset, values, bar_width,
                            label=ds_name, color=colors[d_idx],
                            alpha=0.87, edgecolor="white", linewidth=0.5)
            for bar, val in zip(bars, values):
                if abs(val) > 0.001:
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.005 * max(values, default=1),
                            f"{val:.2f}", ha="center", va="bottom",
                            fontsize=6.0, rotation=45)
        ax.set_xticks(x)
        ax.set_xticklabels(_ALGO_NAMES, fontsize=9)
        ax.set_ylabel(m_label, fontsize=9)
        ax.set_title(m_label, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        sns.despine(ax=ax)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "03_metrics_benchmark_bars.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {path}")


def plot_gmm_contours():
    """GMM confidence ellipses and soft probability on Spherical Blobs."""
    from src.datasets import make_spherical_blobs
    from matplotlib.patches import Ellipse
    X, y_true, ds_name = make_spherical_blobs()
    from sklearn.mixture import GaussianMixture as _GMM
    gmm         = _GMM(n_components=4, covariance_type="full", random_state=42)
    gmm.fit(X)
    proba        = gmm.predict_proba(X)
    hard_labels  = gmm.predict(X)
    max_proba    = proba.max(axis=1)

    def _ellipse(ax, mean, cov, color, n_std, alpha):
        vals, vecs = np.linalg.eigh(cov)
        order      = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        theta      = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        w, h       = 2 * n_std * np.sqrt(vals)
        for fc, ec, a in [(color, color, alpha), ("none", color, 0.8)]:
            ax.add_patch(Ellipse(xy=mean, width=w, height=h, angle=theta,
                                 facecolor=fc, edgecolor=ec,
                                 alpha=a, linewidth=1.5, zorder=2))

    _pal = sns.color_palette("tab10", 10)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Gaussian Mixture Model — Soft Assignments & Confidence Ellipses\n"
        f"Dataset: {ds_name}",
        fontsize=12, fontweight="bold"
    )
    for k in range(4):
        mask  = hard_labels == k
        color = _pal[k % len(_pal)]
        axes[0].scatter(X[mask, 0], X[mask, 1], color=[color], s=22,
                        alpha=max_proba[mask].clip(0.3, 1.0), edgecolors="none")
        _ellipse(axes[0], gmm.means_[k], gmm.covariances_[k], color, 1.0, 0.12)
        _ellipse(axes[0], gmm.means_[k], gmm.covariances_[k], color, 2.0, 0.07)
    axes[0].scatter(gmm.means_[:, 0], gmm.means_[:, 1],
                    c="red", marker="*", s=160, zorder=6,
                    edgecolors="black", linewidths=0.6, label="Mean")
    axes[0].set_title("Soft Assignment (opacity = P(cluster|x))", fontsize=10)
    axes[0].legend(fontsize=8)
    sns.despine(ax=axes[0])

    sc = axes[1].scatter(X[:, 0], X[:, 1], c=max_proba,
                         cmap="YlOrRd", s=22, alpha=0.85, edgecolors="none")
    for k in range(4):
        _ellipse(axes[1], gmm.means_[k], gmm.covariances_[k],
                 _pal[k % len(_pal)], 2.0, 0.10)
    axes[1].scatter(gmm.means_[:, 0], gmm.means_[:, 1],
                    c="blue", marker="*", s=160, zorder=6,
                    edgecolors="black", linewidths=0.6, label="Mean")
    fig.colorbar(sc, ax=axes[1], shrink=0.85).set_label("Max Soft Probability", fontsize=9)
    axes[1].set_title("Confidence Map: max P(k|x)", fontsize=10)
    axes[1].legend(fontsize=8)
    sns.despine(ax=axes[1])

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "04_gmm_soft_probabilities.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {path}")


# ── Dispatcher: 7-algorithm benchmark ────────────────────────────────────────

def generate_benchmark_figures(results, models, datasets, df_metrics):
    """Generate all four figures for the seven-algorithm benchmark."""
    print("\n[VIZ] Generating benchmark figures...")
    plot_clustering_grid(results, models, datasets)
    plot_dendrogram(datasets)
    plot_metrics_bars(df_metrics)
    plot_gmm_contours()
    print("[VIZ] All benchmark figures saved.\n")
