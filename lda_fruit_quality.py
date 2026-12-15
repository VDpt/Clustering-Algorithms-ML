"""
lda_fruit_quality.py
--------------------
Fundamentals Of Machine Learning — Dimensionality Reduction
LDA applied to a synthetic fruit quality inspection dataset.
LDA is supervised: it uses Grade labels to find maximally
discriminative projection axes.

Student : Rehima Ali  |  ID: 1619/16  |  Section B
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# ── 1. Build the labelled dataset ─────────────────────────────────────────────
data = {
    "Weight_g":    [182,175,178,190, 155,160,158,162, 128,122,130,125],
    "Diameter_mm": [ 74, 72, 73, 76,  68, 69, 68, 70,  61, 59, 62, 60],
    "Firmness_N":  [8.5,8.1,8.3,8.8, 6.8,7.0,6.9,7.2, 4.2,3.9,4.5,4.1],
    "Sugar_pct":   [14.2,13.8,14.0,14.9, 11.5,12.0,11.8,12.2, 8.5,8.0,8.8,8.2],
}
labels = ["A","A","A","A", "B","B","B","B", "C","C","C","C"]
fruits  = [f"F{i:02d}" for i in range(1, 13)]

df = pd.DataFrame(data, index=fruits)
y  = np.array(labels)

print("=" * 62)
print("ORIGINAL DATASET (4 features, 12 fruits, 3 quality grades)")
print("=" * 62)
print(df.to_string())
print(f"\nLabels: {list(zip(fruits, labels))}\n")

# ── 2. Standardise ────────────────────────────────────────────────────────────
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df)

print("Class Means (standardised):")
for grade in ["A", "B", "C"]:
    idx   = y == grade
    cmean = X_scaled[idx].mean(axis=0)
    print(f"  Grade {grade}: {np.round(cmean, 3)}")

# ── 3. Fit LDA (supervised — passes labels y) ─────────────────────────────────
lda   = LinearDiscriminantAnalysis(n_components=2)
X_lda = lda.fit_transform(X_scaled, y)   # <-- y required

# ── 4. Show results ───────────────────────────────────────────────────────────
df_lda          = pd.DataFrame(X_lda, columns=["LD1", "LD2"], index=fruits)
df_lda["Grade"] = labels

print("\n" + "=" * 50)
print("REDUCED DATASET (2 LDA discriminant components)")
print("=" * 50)
print(df_lda.round(4).to_string())

evr = lda.explained_variance_ratio_
print(f"\nLD1 explains: {evr[0]*100:.2f}% of between-class variance")
print(f"LD2 explains: {evr[1]*100:.2f}% of between-class variance")
print(f"Total       : {evr.sum()*100:.2f}%")

scalings = pd.DataFrame(
    lda.scalings_,
    index=df.columns,
    columns=["LD1_coef", "LD2_coef"]
)
print("\nLinear Discriminant Coefficients:")
print(scalings.round(4).to_string())

# ── 5. Figure ─────────────────────────────────────────────────────────────────
color_map  = {"A": "#2196F3", "B": "#FF9800", "C": "#F44336"}
marker_map = {"A": "o",       "B": "s",       "C": "^"}

fig, ax = plt.subplots(figsize=(9, 6))
for grade in ["A", "B", "C"]:
    idx = y == grade
    ax.scatter(X_lda[idx, 0], X_lda[idx, 1],
               c=color_map[grade], marker=marker_map[grade],
               s=130, edgecolors="black", linewidths=0.6,
               label=f"Grade {grade}", zorder=3)
    for fi, (x1, x2) in zip(np.array(fruits)[idx], X_lda[idx]):
        ax.annotate(fi, (x1+0.08, x2+0.04), fontsize=8)

ax.axhline(0, color="grey", linewidth=0.6, linestyle="--")
ax.axvline(0, color="grey", linewidth=0.6, linestyle="--")
ax.set_xlabel(f"LD1 ({evr[0]*100:.1f}% between-class variance)", fontsize=10)
ax.set_ylabel(f"LD2 ({evr[1]*100:.1f}% between-class variance)", fontsize=10)
ax.set_title("LDA — Fruit Quality Grades in 2D Discriminant Space\n"
             "Fundamentals Of Machine Learning | Rehima Ali | 1619/16",
             fontsize=11, fontweight="bold")
ax.legend(fontsize=10, title="Quality Grade")
ax.grid(alpha=0.3, linestyle="--")

plt.tight_layout()
plt.savefig("lda_fruit_quality_result.png", dpi=150, bbox_inches="tight")
print("\nFigure saved -> lda_fruit_quality_result.png")
print("\nDone.")
