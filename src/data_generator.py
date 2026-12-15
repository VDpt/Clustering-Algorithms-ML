"""
src/data_generator.py
---------------------
Fundamentals Of Machine Learning — CHAPTER FOUR: UNSUPERVISED LEARNING

Generates a synthetic dataset of 300 students with four engagement features.
The data has no target labels — it is passed directly to the clustering
pipeline, which discovers structure without supervision.

Features
--------
attendance_rate           : % of classes attended             [40 – 100]
assignment_submission_rate: % of assignments submitted         [30 – 100]
platform_activity         : LMS sessions per week             [ 0 –  25]
assessment_average        : Mean assessment score (%)         [45 –  98]

Underlying patterns used for data generation (not for clustering)
-----------------------------------------------------------------
Group A — consistently high engagement across all four features
Group B — moderate, inconsistent engagement across all features
Group C — high physical attendance and submissions, low LMS usage

The clustering pipeline discovers these patterns from the raw unlabelled data
and assigns profile names after examining the resulting cluster centroids.

Student : Rehima Ali  |  ID: 1619/16  |  Section B
Course  : Fundamentals Of Machine Learning — Chapter 4: Unsupervised Learning
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = "data"
CSV_PATH = os.path.join(DATA_DIR, "student_engagement.csv")


def generate_student_data(random_state: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(random_state)
    n   = 100          # students per synthetic profile

    # ── Profile A: Consistently Engaged ──────────────────────────────────────
    att_a  = rng.normal(90, 5,  n).clip(75, 100)
    sub_a  = rng.normal(92, 4,  n).clip(78, 100)
    plat_a = rng.normal(18, 3,  n).clip(10,  25)
    ass_a  = rng.normal(85, 6,  n).clip(70,  98)

    # ── Profile B: Irregular Participation ───────────────────────────────────
    att_b  = rng.normal(65, 10, n).clip(40,  85)
    sub_b  = rng.normal(60, 12, n).clip(30,  85)
    plat_b = rng.normal(10, 4,  n).clip( 2,  20)
    ass_b  = rng.normal(65, 9,  n).clip(45,  85)

    # ── Profile C: Low Platform Activity / Steady Attendance ─────────────────
    att_c  = rng.normal(85, 6,  n).clip(68, 100)
    sub_c  = rng.normal(84, 7,  n).clip(65, 100)
    plat_c = rng.normal( 4, 2,  n).clip( 0,  10)
    ass_c  = rng.normal(76, 7,  n).clip(55,  95)

    # ── Combine & shuffle ────────────────────────────────────────────────────
    data = pd.DataFrame({
        "attendance_rate":           np.concatenate([att_a,  att_b,  att_c]),
        "assignment_submission_rate": np.concatenate([sub_a,  sub_b,  sub_c]),
        "platform_activity":         np.concatenate([plat_a, plat_b, plat_c]),
        "assessment_average":        np.concatenate([ass_a,  ass_b,  ass_c]),
    })

    data = data.sample(frac=1, random_state=random_state).reset_index(drop=True)
    data.index.name = "student_id"
    data = data.round(2)
    return data


def save_data(df: pd.DataFrame, path: str = CSV_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path)
    print(f"[DATA] Saved {len(df)} student records → {path}")


if __name__ == "__main__":
    df = generate_student_data()
    save_data(df)
    print(df.describe().round(2))
