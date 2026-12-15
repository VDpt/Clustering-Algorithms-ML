"""
student_engagement.py
---------------------
Fundamentals Of Machine Learning — CHAPTER FOUR: UNSUPERVISED LEARNING

Mini Case: Student Engagement Profiles Using Clustering Analysis

Standalone entry-point for the student engagement case study.
Runs data generation, K selection, K-Means clustering, post-hoc
profile naming, metric evaluation, and figure generation without
any Jupyter dependency.

Usage
-----
    python student_engagement.py

Outputs
-------
    data/student_engagement.csv
    results/clustered_students.csv
    results/cluster_profiles_summary.csv
    results/figures/01_optimal_k_elbow_silhouette.png
    results/figures/02_cluster_profiles_radar_or_bar.png
    results/figures/03_engagement_scatter_matrix.png
    results/figures/04_feature_distributions_boxplot.png

Student : Rehima Ali  |  ID: 1619/16  |  Section B
Course  : Fundamentals Of Machine Learning — Chapter 4: Unsupervised Learning
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.data_generator      import generate_student_data, save_data
from src.clustering_pipeline import run_full_pipeline
from src.visualize           import generate_all_figures


SUPPORT_RECOMMENDATIONS = {
    "Consistently Engaged": [
        "Offer advanced or enrichment content to sustain motivation.",
        "Engage as peer mentors or study group leaders.",
        "Provide early access to challenging assessments and stretch goals.",
    ],
    "Irregular Participation": [
        "Schedule regular check-in meetings to understand barriers.",
        "Provide flexible submission deadlines or catch-up opportunities.",
        "Send targeted reminders via LMS.",
        "Investigate whether personal, social, or academic factors are involved.",
    ],
    "Low Platform Activity / Steady Attendance": [
        "Investigate why the LMS is under-used (connectivity, preference, awareness).",
        "Offer blended or offline alternatives for students who prefer in-person learning.",
        "Provide a brief LMS orientation to lower digital barriers.",
        "Do not assume disengagement — attendance and submission rates are strong.",
    ],
}


def print_recommendations(name_map):
    print("\nEDUCATOR SUPPORT RECOMMENDATIONS BY CLUSTER PROFILE")
    print("-" * 60)
    print("Ethical note: profiles describe observed engagement patterns only.")
    print("Do not use cluster labels to permanently categorise students")
    print("or infer root causes. Use to investigate support needs only.")
    print("-" * 60)
    seen = set()
    for name in name_map.values():
        if name in seen:
            continue
        seen.add(name)
        print(f"\nProfile: '{name}'")
        for rec in SUPPORT_RECOMMENDATIONS.get(name, []):
            print(f"  - {rec}")


def main():
    print("Fundamentals Of Machine Learning — Chapter 4: Unsupervised Learning")
    print("Mini Case: Student Engagement Profiles Using Clustering Analysis")
    print(f"Student: Rehima Ali  |  ID: 1619/16  |  Section B")
    print("-" * 60)

    # Generate and save dataset (300 unlabelled students)
    df = generate_student_data(random_state=42)
    save_data(df)

    # Run full clustering pipeline: K selection, K-Means, validation, naming
    output = run_full_pipeline("data/student_engagement.csv")

    # Generate all four figures
    generate_all_figures(output)

    # Print educator recommendations
    print_recommendations(output["name_map"])

    print("\nDone. All outputs saved to results/")


if __name__ == "__main__":
    main()
