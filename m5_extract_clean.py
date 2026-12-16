"""Member 5 - Dataset -> features_raw.csv -> features_clean.csv."""
import os
import sys

import pandas as pd
from sklearn.impute import SimpleImputer

from m1_settings_leaf_mask import DATASET_DIR, FEATURE_NAMES, IMAGE_TYPES, load_and_preprocess
from m4_analyze_demo import analyze


def step_extract():
    """Extract features from every image in dataset/<class>/ -> features_raw.csv"""
    rows = []
    for label in sorted(os.listdir(DATASET_DIR)):
        folder = os.path.join(DATASET_DIR, label)
        if not os.path.isdir(folder):
            continue
        files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith(IMAGE_TYPES)]
        print(f"{label}: {len(files)} images")
        for file in files:
            path = os.path.join(folder, file)
            img = load_and_preprocess(path)
            result = analyze(img) if img is not None else None
            if result is None:
                print(f"  [skip] {path}")
                continue
            rows.append({"path": path, "label": label, **result["features"]})
    if not rows:
        sys.exit(f"No images processed. Check the '{DATASET_DIR}/' folder.")
    df = pd.DataFrame(rows, columns=["path", "label"] + FEATURE_NAMES)
    df.to_csv("features_raw.csv", index=False)
    print(f"Saved {len(df)} rows x {len(FEATURE_NAMES)} features -> features_raw.csv")


def step_clean():
    """Data cleaning (Sec 2): duplicates, missing values, outliers."""
    df = pd.read_csv("features_raw.csv")
    print("Rows at start:", len(df))

    before = len(df)                                           # 1) duplicates
    df = df.drop_duplicates(subset=FEATURE_NAMES).reset_index(drop=True)
    print("Duplicates removed:", before - len(df))

    print("Missing values:", int(df[FEATURE_NAMES].isna().sum().sum()))   # 2) missing -> mean
    df[FEATURE_NAMES] = SimpleImputer(strategy="mean").fit_transform(df[FEATURE_NAMES])

    clipped = 0                                                # 3) outliers: only extreme (3 x IQR)
    for col in FEATURE_NAMES:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        low, high = q1 - 3 * iqr, q3 + 3 * iqr
        clipped += int(((df[col] < low) | (df[col] > high)).sum())
        df[col] = df[col].clip(low, high)
    print("Extreme outlier values clipped:", clipped)

    df.to_csv("features_clean.csv", index=False)
    print("Rows at end:", len(df), "-> features_clean.csv")
