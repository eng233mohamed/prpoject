"""Member 2 - K-means disease detection, GLCM texture and chain code."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn.cluster import KMeans

from m1_settings_leaf_mask import K_CLUSTERS


def kmeans_disease(img, leaf_mask, k=K_CLUSTERS, seed=42):
    """Stage 2: K-means on the leaf colours (Lab colour space).
    A cluster is 'healthy' if its mean colour is green, otherwise 'diseased'."""
    idx = np.where(leaf_mask > 0)
    pixels = img[idx]                                              # N x 3 (BGR)
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB)
    lab = lab.reshape(-1, 3).astype(np.float32)

    rng = np.random.RandomState(seed)
    sample = lab[rng.choice(len(lab), min(len(lab), 5000), replace=False)]
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(sample)
    labels = km.predict(lab)

    is_diseased = np.zeros(k, dtype=bool)
    cluster_bgr = np.zeros((k, 3), dtype=np.uint8)
    for c in range(k):
        if not np.any(labels == c):
            continue
        cluster_bgr[c] = pixels[labels == c].mean(axis=0).astype(np.uint8)
        h, s, v = cv2.cvtColor(cluster_bgr[c].reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
        is_green = 35 <= h <= 90 and s >= 40                 # OpenCV hue: 0-179
        is_diseased[c] = not is_green

    disease_mask = np.zeros(leaf_mask.shape, np.uint8)
    disease_mask[idx] = is_diseased[labels].astype(np.uint8) * 255
    disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    cluster_vis = np.full(img.shape, 255, np.uint8)               # for plotting
    cluster_vis[idx] = cluster_bgr[labels]
    return disease_mask, cluster_vis


def glcm_features(img, leaf_mask):
    """Texture features from the Gray Level Co-occurrence Matrix (Lab 4)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x, y, w, h = cv2.boundingRect(leaf_mask)
    g = gray[y:y + h, x:x + w].copy()
    inside = leaf_mask[y:y + h, x:x + w] > 0
    g[~inside] = int(g[inside].mean())              # neutral background
    g = (g // 8).astype(np.uint8)                   # 256 -> 32 gray levels
    glcm = graycomatrix(g, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    entropy = float(-(glcm * np.log2(glcm + 1e-12)).sum(axis=(0, 1)).mean())
    return {
        "glcm_contrast": float(graycoprops(glcm, "contrast").mean()),
        "glcm_homogeneity": float(graycoprops(glcm, "homogeneity").mean()),
        "glcm_energy": float(graycoprops(glcm, "energy").mean()),
        "glcm_correlation": float(graycoprops(glcm, "correlation").mean()),
        "glcm_entropy": entropy,
    }


# Freeman 8-direction chain code (Sec 3): 0=E 1=NE 2=N 3=NW 4=W 5=SW 6=S 7=SE
_DIRS = {(1, 0): 0, (1, -1): 1, (0, -1): 2, (-1, -1): 3,
         (-1, 0): 4, (-1, 1): 5, (0, 1): 6, (1, 1): 7}


def chain_histogram(contour):
    """Chain code of the leaf boundary -> normalized histogram of 8 directions."""
    pts = contour[:, 0, :]
    codes = []
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        step = (int(b[0] - a[0]), int(b[1] - a[1]))
        if step in _DIRS:
            codes.append(_DIRS[step])
    return np.bincount(codes, minlength=8) / max(len(codes), 1)
