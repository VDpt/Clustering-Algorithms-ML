"""
pca_medical.py
--------------
Fundamentals Of Machine Learning — Dimensionality Reduction
PCA applied to a synthetic medical patient health indicators dataset.

Student : Rehima Ali  |  ID: 1619/16  |  Section B
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ── 1. Build the dataset ──────────────────────────────────────────────────────
data = {
    "Systolic_BP":  [120, 145, 130, 160, 118, 155, 125, 140],
    "Heart_Rate":   [ 72,  88,  76,  95,  70,  91,  74,  85],
    "Cholesterol":  [190, 240, 210, 270, 185, 260, 195, 230],
    "Blood_Sugar":  [ 95, 130, 105, 150,  90, 142,  98, 125],
    "BMI":          [22.5, 28.3, 24.1, 32.0, 21.8, 30.5, 23.0, 27.1],
}
patients = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]

df = pd.DataFrame(data, index=patients)

print("=" * 55)
print("ORIGINAL DATASET (5 features, 8 patients)")
print("=" * 55)
print(df.to_string())

# ── 2. Standardise features ───────────────────────────────────────────────────
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df)

print("\nStandardised data (mean=0, std=1 per column):")
print(pd.DataFrame(X_scaled, columns=df.columns, index=patients).round(3).to_string())

# ── 3. Inspect all principal components ──────────────────────────────────────
pca_full = PCA(n_components=None, random_state=42)
pca_full.fit(X_scaled)
evr   = pca_full.explained_variance_ratio_
cumev = np.cumsum(evr)

print("\nExplained Variance per Principal Component:")
print(f"  {'PC':<6} {'Eigenvalue':>12} {'Var Ratio':>10} {'Cumulative':>12}")
print("  " + "-" * 44)
for i, (ev, r, c) in enumerate(
        zip(pca_full.explained_variance_, evr, cumev), 1):
    print(f"  PC{i:<4} {ev:>12.4f} {r*100:>9.2f}% {c*100:>11.2f}%")

# ── 4. Reduce to 2 components ─────────────────────────────────────────────────
pca2      = PCA(n_components=2, random_state=42)
X_reduced = pca2.fit_transform(X_scaled)

df_reduced = pd.DataFrame(X_reduced, columns=["PC1", "PC2"], index=patients)
print("\nREDUCED DATASET (2 principal components):")
print(df_reduced.round(4).to_string())
print(f"\nTotal variance retained: {pca2.explained_variance_ratio_.sum()*100:.2f}%")

# ── 5. Loadings ───────────────────────────────────────────────────────────────
loadings = pd.DataFrame(
    pca2.components_.T,
    index=df.columns,
    columns=["PC1_loading", "PC2_loading"]
)
print("\nPrincipal Component Loadings:")
print(loadings.round(4).to_string())

# ── 6. Figures ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle("PCA — Medical Patient Health Indicators\n"
             "Fundamentals Of Machine Learning | Rehima Ali | 1619/16",
             fontsize=11, fontweight="bold")

# Scree plot
axes[0].bar(range(1, len(evr)+1), evr*100, color="#1565C0", alpha=0.8,
            edgecolor="white", label="Individual")
axes[0].plot(range(1, len(cumev)+1), cumev*100, "ro-",
             linewidth=2, markersize=6, label="Cumulative")
axes[0].axhline(y=95, color="green", linestyle="--", linewidth=1.2,
                label="95% threshold")
axes[0].set_xlabel("Principal Component")
axes[0].set_ylabel("Explained Variance (%)")
axes[0].set_title("Scree Plot — Variance per PC")
axes[0].legend(fontsize=8)
axes[0].set_xticks(range(1, len(evr)+1))
axes[0].grid(axis="y", alpha=0.3, linestyle="--")

# Patient scatter in PCA 2D space
high_risk = ["P4", "P6", "P2"]
colors = ["#E53935" if p in high_risk else "#1E88E5" for p in patients]
axes[1].scatter(X_reduced[:, 0], X_reduced[:, 1],
                c=colors, s=130, edgecolors="black", linewidths=0.6, zorder=3)
for i, name in enumerate(patients):
    axes[1].annotate(name, (X_reduced[i, 0]+0.07, X_reduced[i, 1]+0.04), fontsize=9)
axes[1].axhline(0, color="grey", linewidth=0.6, linestyle="--")
axes[1].axvline(0, color="grey", linewidth=0.6, linestyle="--")
axes[1].set_xlabel(f"PC1 ({evr[0]*100:.1f}% variance)")
axes[1].set_ylabel(f"PC2 ({evr[1]*100:.1f}% variance)")
axes[1].set_title("Patients in PCA 2D Space\n(red = high clinical risk)")
axes[1].grid(alpha=0.3, linestyle="--")

from matplotlib.patches import Patch
axes[1].legend(handles=[
    Patch(color="#E53935", label="High-risk (P2, P4, P6)"),
    Patch(color="#1E88E5", label="Lower-risk"),
], fontsize=8)

plt.tight_layout()
plt.savefig("pca_medical_result.png", dpi=150, bbox_inches="tight")
print("\nFigure saved -> pca_medical_result.png")
print("\nDone.")
