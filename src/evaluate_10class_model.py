"""Evaluate the trained 10-class model on the untouched validation and test sets.

Saves reports and confusion matrix plot to outputs/evaluation_10class/.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from tensorflow.keras.models import load_model


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "processed" / "dataset_10class.npz"
LABEL_PATH = PROJECT_DIR / "data" / "processed" / "label_classes_10class.json"
MANIFEST_PATH = PROJECT_DIR / "data" / "processed" / "split_manifest_10class.json"
MODEL_PATH = PROJECT_DIR / "models" / "isl_10class_best.keras"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "evaluation_10class"


def plot_confusion_matrix(matrix, class_names, output_path):
    """Save a readable annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("10-Class ISL Test Confusion Matrix")

    thresh = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = int(matrix[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=9,
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(DATA_PATH)
    X_val = data["X_val"]
    y_val = data["y_val"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        manifest = json.load(file)
    test_files = manifest["test_files"]

    model = load_model(MODEL_PATH)

    val_probs = model.predict(X_val, verbose=0)
    val_preds = np.argmax(val_probs, axis=1)
    val_acc = float(accuracy_score(y_val, val_preds))

    test_probs = model.predict(X_test, verbose=0)
    test_preds = np.argmax(test_probs, axis=1)
    test_conf = np.max(test_probs, axis=1)

    labels = np.arange(len(class_names))
    report = classification_report(
        y_test,
        test_preds,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, test_preds, labels=labels)

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_test, test_preds, labels=labels, zero_division=0
    )
    per_class_df = pd.DataFrame({
        "class": class_names,
        "precision": np.round(prec, 4),
        "recall": np.round(rec, 4),
        "f1_score": np.round(f1, 4),
        "support": sup.astype(int),
    })
    per_class_df.to_csv(OUTPUT_DIR / "per_class_metrics.csv", index=False)

    pred_rows = []
    for i in range(len(y_test)):
        pred_rows.append({
            "file": test_files[i] if i < len(test_files) else f"test_{i}",
            "actual": class_names[int(y_test[i])],
            "predicted": class_names[int(test_preds[i])],
            "confidence": round(float(test_conf[i]), 4),
            "correct": bool(y_test[i] == test_preds[i]),
        })
    pd.DataFrame(pred_rows).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    metrics = {
        "model_path": str(MODEL_PATH),
        "val_samples": int(len(y_val)),
        "val_accuracy": val_acc,
        "test_samples": int(len(y_test)),
        "test_accuracy": float(accuracy_score(y_test, test_preds)),
        "precision_macro": float(precision_score(y_test, test_preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, test_preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, test_preds, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_test, test_preds, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, test_preds, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, test_preds, average="weighted", zero_division=0)),
    }

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    with open(OUTPUT_DIR / "classification_report.txt", "w", encoding="utf-8") as file:
        file.write(report)

    np.save(OUTPUT_DIR / "confusion_matrix.npy", matrix)
    np.savetxt(OUTPUT_DIR / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
    plot_confusion_matrix(matrix, class_names, OUTPUT_DIR / "confusion_matrix.png")

    print("\n========== 10-CLASS UNTOUCHED EVALUATION RESULTS ==========")
    print(f"Validation accuracy ({len(y_val)} samples): {val_acc * 100:.2f}%")
    print(f"Test accuracy ({len(y_test)} samples):       {metrics['test_accuracy'] * 100:.2f}%")
    print(f"Macro F1:                           {metrics['f1_macro'] * 100:.2f}%")
    print(f"Weighted F1:                        {metrics['f1_weighted'] * 100:.2f}%")
    print("\n--- CLASSIFICATION REPORT ---")
    print(report)
    print("--- CONFUSION MATRIX ---")
    print(matrix)
    print("\nEvaluation artifacts saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
