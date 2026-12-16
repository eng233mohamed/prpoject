"""Member 1 - Settings, preprocessing, leaf/background segmentation (Otsu), severity label."""
import cv2
import numpy as np


DATASET_DIR = "dataset"        # dataset/<class_name>/*.jpg
IMG_SIZE = 256
K_CLUSTERS = 3                 # k for K-means (Lab 5)
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")
X_COL = "glcm_contrast"        # feature used in the regression (try "mean_h", ...)

FEATURE_NAMES = (
    ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation", "glcm_entropy",
     "mean_h", "mean_s", "mean_v",
     "disease_ratio", "n_spots"]
    + [f"chain_{i}" for i in range(8)]
    + ["quadtree_leaves"]
)


def load_and_preprocess(path):
    """Read an image, resize to 256x256 and smooth it (noise removal)."""
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return cv2.GaussianBlur(img, (5, 5), 0)


def segment_leaf(img):
    """Stage 1: separate the leaf from the background (Otsu on saturation)."""
    saturation = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    _, mask = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < 0.01 * IMG_SIZE * IMG_SIZE:
        return None
    leaf_mask = np.zeros_like(mask)
    cv2.drawContours(leaf_mask, [biggest], -1, 255, -1)      # filled leaf
    return leaf_mask, biggest


def severity_label(ratio):
    if ratio < 1:
        return "No visible disease"
    if ratio < 10:
        return "Mild"
    if ratio < 30:
        return "Moderate"
    return "Severe"


def quadtree_leaves(mask):
    """Number of leaves in the quadtree of a binary mask (Sec 3)."""
    def rec(block):
        if block.size == 1 or block.min() == block.max():
            return 1
        h = block.shape[0] // 2
        return sum(rec(block[r:r + h, c:c + h]) for r in (0, h) for c in (0, h))
    small = cv2.resize(mask, (64, 64), interpolation=cv2.INTER_NEAREST) > 0
    return rec(small)
