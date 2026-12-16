# Leaf Disease Recognition

Recognizes plant leaf diseases from an image and estimates how severe the infection is.

**Pipeline:** Acquisition -> Preprocessing -> Segmentation -> Feature Extraction -> Classification -> Decision

## Install

```
pip install numpy pandas matplotlib opencv-python scikit-image scikit-learn joblib
```

## Data

Put images in `dataset/<class_name>/*.jpg` (for example PlantVillage from Kaggle):

```
dataset/
  healthy/      leaf1.jpg ...
  leaf_spot/    ...
  blight/       ...
```

No dataset yet? Generate synthetic leaves to test the code: `python main.py demo`

## Usage

```
python main.py demo               # make synthetic test images
python main.py segment leaf.jpg   # see the segmentation  -> segmentation_demo.png
python main.py extract            # dataset -> features_raw.csv
python main.py clean              # -> features_clean.csv
python main.py train              # -> leaf_model.joblib, confusion_matrix.png
python main.py regress            # linear regression     -> severity_regression.png
python main.py predict leaf.jpg   # recognize one leaf    -> prediction_result.png
python main.py all                # extract + clean + train + regress
```

Run the commands in this order the first time: `extract` -> `clean` -> `train` -> `predict`.

## Files and team members

All files must stay in the same folder (they import each other).

| Member | File | What it contains |
|---|---|---|
| 1 | `m1_settings_leaf_mask.py` | Settings and feature names, `load_and_preprocess`, `segment_leaf` (Otsu on saturation + morphology + biggest contour), `severity_label`, `quadtree_leaves` |
| 2 | `m2_kmeans_glcm_chain.py` | `kmeans_disease` (K-means in Lab space, healthy vs diseased), `glcm_features` (texture), `chain_histogram` (Freeman chain code) |
| 3 | `m3_demo_data.py` | `make_demo_dataset` (synthetic healthy / leaf_spot / blight leaves) |
| 4 | `m4_analyze_demo.py` | `analyze` (runs segmentation + all features on one image), `step_segment` (4-panel segmentation figure) |
| 5 | `m5_extract_clean.py` | `step_extract` (images -> `features_raw.csv`), `step_clean` (duplicates, missing values, outliers -> `features_clean.csv`) |
| 6 | `m6_train_regress.py` | `step_train` (KNN vs SVM, best model saved), `step_regress` (simple linear regression: feature vs diseased area %) |
| 7 | `main.py` | `step_predict` (full pipeline on one new leaf) and the command-line interface |

## How the files connect

```
m1 (settings, leaf mask)
 |-- m2 (K-means, GLCM, chain code)
 |      \
 |       m4 (analyze, segmentation demo)
 |        |-- m5 (extract, clean)
 |        \-- main (predict, CLI)
 |-- m3 (demo data) ------------------- main
 \-- m6 (train, regress) -------------- main
```

## Features used for classification (19)

- **Texture (GLCM):** contrast, homogeneity, energy, correlation, entropy
- **Colour (HSV mean inside the leaf):** mean_h, mean_s, mean_v
- **Disease:** disease_ratio (% of leaf area), n_spots
- **Shape (chain code):** 8 direction frequencies of the leaf boundary
- **Structure:** quadtree_leaves of the disease mask

## Severity decision

| Diseased area | Label |
|---|---|
| < 1% | No visible disease |
| 1% - 10% | Mild |
| 10% - 30% | Moderate |
| >= 30% | Severe |

## Known limits

- Leaf segmentation uses saturation + Otsu, so it works best on plain white/grey backgrounds (like PlantVillage). Coloured soil or strong shadows can break it.
- Only the largest object in the image is treated as the leaf.
