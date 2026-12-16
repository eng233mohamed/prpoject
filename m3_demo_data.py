"""Member 3 - Synthetic demo dataset (healthy / leaf_spot / blight)."""
import os
import sys

import cv2
import numpy as np

from m1_settings_leaf_mask import DATASET_DIR


def make_demo_dataset(out=DATASET_DIR, per_class=40):
    """Create SYNTHETIC leaves (healthy / leaf_spot / blight) to test the code."""
    if os.path.isdir(out) and os.listdir(out):
        sys.exit(f"'{out}' already exists and is not empty. Delete or rename it first.")
    rng = np.random.RandomState(0)

    def make_leaf(kind):
        img = np.full((256, 256, 3), 225, np.uint8)
        img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        leaf = np.zeros((256, 256), np.uint8)
        center = (int(128 + rng.randint(-10, 10)), int(128 + rng.randint(-10, 10)))
        axes = (int(rng.randint(70, 90)), int(rng.randint(48, 62)))
        angle = int(rng.randint(0, 180))
        cv2.ellipse(leaf, center, axes, angle, 0, 360, 255, -1)
        base = np.array([55, 135, 45]) + rng.randint(-12, 12, 3)            # green (BGR)
        layer = np.clip(base + rng.normal(0, 7, img.shape), 0, 255).astype(np.uint8)
        img[leaf > 0] = layer[leaf > 0]
        vein = np.zeros_like(leaf)
        dx, dy = np.cos(np.radians(angle)) * axes[0], np.sin(np.radians(angle)) * axes[0]
        cv2.line(vein, (int(center[0] - dx), int(center[1] - dy)),
                 (int(center[0] + dx), int(center[1] + dy)), 255, 2)
        img[(vein > 0) & (leaf > 0)] = (base * 0.7).astype(np.uint8)

        spots = np.zeros_like(leaf)
        if kind == "leaf_spot":                       # many small brown spots
            for _ in range(rng.randint(12, 30)):
                p = (int(center[0] + rng.randint(-60, 60)), int(center[1] + rng.randint(-45, 45)))
                cv2.circle(spots, p, int(rng.randint(3, 7)), 255, -1)
            color = np.array([30, 60, 110])
        elif kind == "blight":                        # few big yellow-brown patches
            for _ in range(rng.randint(2, 5)):
                p = (int(center[0] + rng.randint(-50, 50)), int(center[1] + rng.randint(-35, 35)))
                cv2.ellipse(spots, p, (int(rng.randint(15, 32)), int(rng.randint(12, 26))),
                            int(rng.randint(0, 180)), 0, 360, 255, -1)
            color = np.array([35, 105, 150])
        if kind != "healthy":
            spots &= leaf
            paint = np.clip(color + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
            img[spots > 0] = paint[spots > 0]
        return cv2.GaussianBlur(img, (3, 3), 0)

    for name in ["healthy", "leaf_spot", "blight"]:
        os.makedirs(os.path.join(out, name), exist_ok=True)
        for i in range(per_class):
            cv2.imwrite(os.path.join(out, name, f"{name}_{i:03d}.jpg"), make_leaf(name))
    print(f"Created {per_class * 3} synthetic images in '{out}/'")
