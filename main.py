"""
main.py
-------
Fundamentals Of Machine Learning — CHAPTER FOUR: UNSUPERVISED LEARNING

Entry point for the seven-algorithm clustering benchmark.
Runs all seven clustering algorithms across three synthetic benchmark
datasets, computes internal validity metrics, and saves figures and CSV.

For the Student Engagement mini-case run:
    python student_engagement.py

Usage
-----
    python main.py

Outputs
-------
    results/metrics_comparison.csv
    results/figures/01_clustering_grid_comparison.png
    results/figures/02_hierarchical_dendrogram.png
    results/figures/03_metrics_benchmark_bars.png
    results/figures/04_gmm_soft_probabilities.png

Student : Rehima Ali  |  ID: 1619/16  |  Section B
Course  : Fundamentals Of Machine Learning — Chapter 4: Unsupervised Learning
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.evaluate  import run_all_evaluations, get_results_with_labels
from src.visualize import generate_benchmark_figures


def main():
    print("Fundamentals Of Machine Learning — Chapter 4: Unsupervised Learning")
    print("Seven Clustering Algorithms — Benchmark Analysis")
    print("Student: Rehima Ali  |  ID: 1619/16  |  Section B")
    print("-" * 60)

    # Evaluate all 7 algorithms on all 3 datasets, save CSV
    df_metrics = run_all_evaluations()

    # Re-collect labels + models for visualisation
    print("\nCollecting models for visualisation...")
    results, models, datasets = get_results_with_labels()

    # Generate and save all 4 figures
    generate_benchmark_figures(results, models, datasets, df_metrics)

    print("-" * 60)
    print("Done. All outputs saved to results/")


if __name__ == "__main__":
    main()
