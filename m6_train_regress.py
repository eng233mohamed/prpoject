"""Member 6 - Classification (KNN / SVM) and linear regression."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, mean_squared_error)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from m1_settings_leaf_mask import FEATURE_NAMES, X_COL


def step_train():
    """Train KNN and SVM, keep the best -> leaf_model.joblib, confusion_matrix.png"""
    df = pd.read_csv("features_clean.csv")
    X, y = df[FEATURE_NAMES], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"Train: {len(X_train)}   Test: {len(X_test)}")

    models = {
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (rbf)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10)),
    }
    scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        scores[name] = accuracy_score(y_test, model.predict(X_test))
        print(f"{name}: test accuracy = {scores[name]:.3f}")

    best_name = max(scores, key=scores.get)
    best = models[best_name]
    pred = best.predict(X_test)
    print(f"\nBest model: {best_name}")
    print(classification_report(y_test, pred))
    cv = cross_val_score(best, X, y, cv=5)
    print(f"5-fold CV accuracy: {cv.mean():.3f} +/- {cv.std():.3f}")

    labels = sorted(y.unique())
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred, labels=labels),
                           display_labels=labels).plot(cmap="Blues")
    plt.title(f"Confusion matrix - {best_name}")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=120)
    joblib.dump({"model": best, "name": best_name}, "leaf_model.joblib")
    print("Saved leaf_model.joblib and confusion_matrix.png")


def step_regress():
    """Simple Linear Regression (Lab 6): x = one feature, y = diseased area %."""
    df = pd.read_csv("features_clean.csv")
    x = np.array(df[X_COL]).reshape(-1, 1)                    # step 4: x, y as 2D arrays
    y = np.array(df["disease_ratio"]).reshape(-1, 1)

    model = LinearRegression()                                # step 5: create + fit
    model.fit(x, y)
    print("intercept (b0):", model.intercept_)                # step 6: results
    print("slope (b1):", model.coef_)
    print("R^2:", model.score(x, y))
    y_pred = model.predict(x)                                 # step 7: predict
    print("MSE:", mean_squared_error(y, y_pred))

    order = np.argsort(x[:, 0])                               # step 8: visualize
    plt.figure()
    plt.scatter(x, y, alpha=0.6)
    plt.plot(x[order], y_pred[order], color="k")
    plt.xlabel(X_COL)
    plt.ylabel("Diseased area (%)")
    plt.title(f"Severity vs {X_COL}")
    plt.savefig("severity_regression.png", dpi=120)
    plt.show()
