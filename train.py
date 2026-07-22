#!/usr/bin/env python3
"""Train and evaluate classifiers on the Iris dataset.

Usage:
  python train.py --data Iris.csv

Outputs:
  - models/best_model.pkl
  - outputs/plots/*.png
  - outputs/metrics.txt
"""
import argparse
import logging
from pathlib import Path
import joblib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.decomposition import PCA


LOG = logging.getLogger("iris_trainer")


def ensure_dirs():
    Path("models").mkdir(exist_ok=True)
    Path("outputs/plots").mkdir(parents=True, exist_ok=True)


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def basic_eda(df: pd.DataFrame, out_dir: Path):
    sns.set(style="whitegrid")
    pair_plot = sns.pairplot(df.drop(columns=["Id"]).rename(columns={"Species": "species"}),
                             hue="species", corner=True)
    pair_plot.fig.suptitle("Pairplot of Iris features", y=1.02)
    pair_plot.savefig(out_dir / "plots/pairplot.png")
    plt.close("all")


def prepare_features(df: pd.DataFrame):
    X = df[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]].values
    y = df["Species"].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    return X, y_enc, le


def compare_models(X, y):
    models = {
        "LogisticRegression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=200))]),
        "SVC": Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True))]),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    results = {}
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
        results[name] = (scores.mean(), scores.std())
        LOG.info("%s CV accuracy: %.4f ± %.4f", name, scores.mean(), scores.std())
    return results


def train_best(X_train, y_train):
    # Choose RandomForest for robustness by default
    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))])
    pipeline.fit(X_train, y_train)
    return pipeline


def plot_pca(X, y, le, out_dir: Path):
    pca = PCA(n_components=2)
    Xp = pca.fit_transform(StandardScaler().fit_transform(X))
    dfp = pd.DataFrame({"PC1": Xp[:, 0], "PC2": Xp[:, 1], "label": le.inverse_transform(y)})
    plt.figure(figsize=(6, 5))
    sns.scatterplot(data=dfp, x="PC1", y="PC2", hue="label", palette="deep")
    plt.title("PCA (2 components)")
    plt.tight_layout()
    plt.savefig(out_dir / "plots/pca.png")
    plt.close()


def plot_confusion(cm, labels, out_dir: Path):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "plots/confusion_matrix.png")
    plt.close()


def save_metrics(report: str, acc: float, out_dir: Path):
    with open(out_dir / "metrics.txt", "w") as fh:
        fh.write(f"Accuracy: {acc:.4f}\n\n")
        fh.write(report)


def main():
    parser = argparse.ArgumentParser(description="Train Iris classifier and produce evaluation plots.")
    parser.add_argument("--data", type=Path, default=Path("Iris.csv"), help="Path to Iris CSV file")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Output directory for plots and metrics")
    parser.add_argument("--save-model", type=Path, default=Path("models/best_model.pkl"), help="Path to save trained model")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    ensure_dirs()

    LOG.info("Loading data from %s", args.data)
    df = load_data(args.data)

    LOG.info("Running basic EDA and saving plots")
    basic_eda(df, args.output)

    X, y, le = prepare_features(df)

    LOG.info("Comparing baseline models with cross-validation")
    compare_models(X, y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    LOG.info("Training best model on training set")
    model = train_best(X_train, y_train)

    LOG.info("Evaluating on test set")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=le.classes_)
    LOG.info("Test accuracy: %.4f", acc)

    LOG.info("Saving model to %s", args.save_model)
    joblib.dump({"model": model, "label_encoder": le}, args.save_model)

    LOG.info("Saving metrics and plots to %s", args.output)
    save_metrics(report, acc, args.output)
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion(cm, le.classes_, args.output)
    plot_pca(X, y, le, args.output)

    LOG.info("All done. Outputs are in '%s' and model in '%s'", args.output, args.save_model)


if __name__ == "__main__":
    main()
