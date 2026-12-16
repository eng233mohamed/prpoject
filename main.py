"""Member 7 - Predict one leaf + command line. Usage: see README.md"""
import sys

import cv2
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from m1_settings_leaf_mask import FEATURE_NAMES, load_and_preprocess, severity_label
from m3_demo_data import make_demo_dataset
from m4_analyze_demo import analyze, step_segment
from m5_extract_clean import step_clean, step_extract
from m6_train_regress import step_regress, step_train

USAGE = "Commands: demo | segment <img> | extract | clean | train | regress | predict <img> | all"


def step_predict(path):
    """Recognize ONE new leaf image (the full pipeline) -> prediction_result.png"""
    bundle = joblib.load("leaf_model.joblib")
    img = load_and_preprocess(path)                           # preprocessing
    if img is None:
        sys.exit("Cannot read the image.")
    result = analyze(img)                                     # segmentation + features
    if result is None:
        sys.exit("No leaf found in the image.")
    x = pd.DataFrame([result["features"]])[FEATURE_NAMES]
    label = bundle["model"].predict(x)[0]                     # classification
    ratio = result["features"]["disease_ratio"]
    severity = severity_label(ratio)                          # decision
    print(f"Prediction: {label}   |   diseased area: {ratio:.1f}% ({severity})")

    overlay = img.copy()
    overlay[result["disease_mask"] > 0] = (0, 0, 255)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    for ax, (title, im) in zip(axes, [("Input", img), ("K-means clusters", result["cluster_vis"]),
                                      ("Diseased area (red)", overlay)]):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{label} - {ratio:.1f}% infected ({severity})", fontsize=14)
    plt.tight_layout()
    plt.savefig("prediction_result.png", dpi=120)
    plt.show()


def main():
    if len(sys.argv) < 2:
        print(USAGE)
        return
    cmd = sys.argv[1].lower()
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if cmd == "demo":
        make_demo_dataset()
    elif cmd == "segment" and arg:
        step_segment(arg)
    elif cmd == "extract":
        step_extract()
    elif cmd == "clean":
        step_clean()
    elif cmd == "train":
        step_train()
    elif cmd == "regress":
        step_regress()
    elif cmd == "predict" and arg:
        step_predict(arg)
    elif cmd == "all":
        step_extract()
        step_clean()
        step_train()
        step_regress()
    else:
        print(USAGE)


if __name__ == "__main__":
    main()
