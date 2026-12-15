"""
src/evaluate.py
---------------
Run all 7 clustering algorithms across all 3 benchmark datasets.
Compute evaluation metrics:
  - Silhouette Score      : measures intra-cluster cohesion vs inter-cluster
                            separation. Range [âˆ’1, 1]. Higher is better.
  - Davies-Bouldin Index  : ratio of within-cluster scatter to between-cluster
                            separation. Lower is better.
  - Calinski-Harabasz Score: ratio of between-cluster to within-cluster
                            dispersion. Higher is better.
  - Execution Time (sec)  : wall-clock time for fit_predict.

Saves results to: results/metrics_comparison.csv
Prints formatted summary tables to the terminal.
"""

import time
import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

from src.datasets import get_all_datasets
from src.clustering_models import ALGORITHM_CONFIGS, ALGO_NAMES

RESULTS_DIR = "results"
CSV_PATH    = os.path.join(RESULTS_DIR, "metrics_comparison.csv")


def _safe_metric(func, X, labels):
    """
    Compute a clustering metric safely.
    Returns NaN if fewer than 2 valid (non-noise) clusters exist.
    Noise points (label == -1) are excluded from metric computation.
    """
    valid_labels = labels[labels != -1]
    unique       = np.unique(valid_labels)
    if len(unique) < 2:
        return float("nan")
    mask = labels != -1
    if mask.sum() < 2:
        return float("nan")
    try:
        return float(func(X[mask], labels[mask]))
    except Exception:
        return float("nan")


def run_all_evaluations():
    """
    Execute every algorithm on every dataset, collect metrics, and
    return a pandas DataFrame with one row per (dataset, algorithm).
    Also saves the DataFrame to CSV.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    datasets = get_all_datasets()
    rows     = []

    for ds_idx, (X, y_true, ds_name) in enumerate(datasets):
        print(f"\n{'='*68}")
        print(f"  Dataset [{ds_idx+1}/3]: {ds_name}  |  Shape: {X.shape}")
        print(f"{'='*68}")
        header = f"  {'Algorithm':<18} {'K Found':>8} {'Silhouette':>12} {'DB-Index':>10} {'CH-Score':>11} {'Time(s)':>9}"
        print(header)
        print("  " + "-" * 66)

        for algo_name in ALGO_NAMES:
            func, kwargs_list = ALGORITHM_CONFIGS[algo_name]
            kwargs = kwargs_list[ds_idx]

            t0 = time.perf_counter()
            labels, model = func(X, **kwargs)
            elapsed = time.perf_counter() - t0

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            sil = _safe_metric(silhouette_score,       X, labels)
            db  = _safe_metric(davies_bouldin_score,   X, labels)
            ch  = _safe_metric(calinski_harabasz_score, X, labels)

            sil_str = f"{sil:.4f}" if not np.isnan(sil) else "   N/A"
            db_str  = f"{db:.4f}"  if not np.isnan(db)  else "   N/A"
            ch_str  = f"{ch:.2f}"  if not np.isnan(ch)  else "     N/A"

            print(f"  {algo_name:<18} {n_clusters:>8} {sil_str:>12} {db_str:>10} {ch_str:>11} {elapsed:>9.4f}")

            rows.append({
                "Dataset":           ds_name,
                "Algorithm":         algo_name,
                "N_Clusters_Found":  n_clusters,
                "Silhouette_Score":  round(sil, 4) if not np.isnan(sil) else None,
                "Davies_Bouldin":    round(db,  4) if not np.isnan(db)  else None,
                "Calinski_Harabasz": round(ch,  2) if not np.isnan(ch)  else None,
                "Runtime_sec":       round(elapsed, 4),
            })

    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    print(f"\n[INFO] Metrics table saved â†’ {CSV_PATH}\n")
    return df


def get_results_with_labels():
    """
    Re-run all algorithms and return cluster labels + models for visualization.

    Returns
    -------
    results  : dict  {(ds_name, algo_name): labels_array}
    models   : dict  {(ds_name, algo_name): model_object}
    datasets : list  [(X, y_true, ds_name), ...]
    """
    datasets = get_all_datasets()
    results  = {}
    models   = {}

    for ds_idx, (X, y_true, ds_name) in enumerate(datasets):
        for algo_name in ALGO_NAMES:
            func, kwargs_list = ALGORITHM_CONFIGS[algo_name]
            kwargs = kwargs_list[ds_idx]
            labels, model = func(X, **kwargs)
            results[(ds_name, algo_name)] = labels
            models[(ds_name, algo_name)]  = model

    return results, models, datasets

