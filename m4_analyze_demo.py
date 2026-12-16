"""Member 4 - Full image analysis (all features) and segmentation demo."""
import sys

import cv2
import matplotlib.pyplot as plt

from m1_settings_leaf_mask import load_and_preprocess, quadtree_leaves, segment_leaf
from m2_kmeans_glcm_chain import chain_histogram, glcm_features, kmeans_disease


def analyze(img):
    """Segmentation + feature extraction on a preprocessed image (None if no leaf)."""
    seg = segment_leaf(img)
    if seg is None:
        return None
    leaf_mask, contour = seg
    disease_mask, cluster_vis = kmeans_disease(img, leaf_mask)

    feats = glcm_features(img, leaf_mask)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[leaf_mask > 0]
    feats.update(mean_h=float(hsv[:, 0].mean()), mean_s=float(hsv[:, 1].mean()),
                 mean_v=float(hsv[:, 2].mean()))
    feats["disease_ratio"] = 100.0 * float((disease_mask > 0).sum()) / float((leaf_mask > 0).sum())
    n, _, stats, _ = cv2.connectedComponentsWithStats(disease_mask)
    feats["n_spots"] = int(sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 20))
    for i, v in enumerate(chain_histogram(contour)):
        feats[f"chain_{i}"] = float(v)
    feats["quadtree_leaves"] = int(quadtree_leaves(disease_mask))
    return {"leaf_mask": leaf_mask, "disease_mask": disease_mask,
            "cluster_vis": cluster_vis, "features": feats}


def step_segment(path):
    """See preprocessing + segmentation on ONE image -> segmentation_demo.png"""
    img = load_and_preprocess(path)
    if img is None:
        sys.exit("Cannot read the image.")
    result = analyze(img)
    if result is None:
        sys.exit("No leaf found in the image.")
    overlay = img.copy()
    overlay[result["disease_mask"] > 0] = (0, 0, 255)               # diseased = red
    ratio = result["features"]["disease_ratio"]
    print(f"Diseased area: {ratio:.1f}%   spots: {result['features']['n_spots']}")

    panels = [("1. Preprocessed", img), ("2. Leaf mask (Otsu)", result["leaf_mask"]),
              ("3. K-means clusters", result["cluster_vis"]), (f"4. Diseased = {ratio:.1f}%", overlay)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB), cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("segmentation_demo.png", dpi=120)
    plt.show()
