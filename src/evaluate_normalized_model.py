import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras.models import load_model


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = (
    PROJECT_DIR / "data" / "processed"
    / "lstm_dataset_normalized.npz"
)
LABEL_FILE = (
    PROJECT_DIR / "data" / "processed"
    / "label_classes_normalized.json"
)
MODEL_FILE = (
    PROJECT_DIR / "models" / "isl_lstm_normalized_best.keras"
)
OUTPUT_DIR = PROJECT_DIR / "outputs" / "evaluation"


def main():
    data = np.load(DATA_FILE)
    X_test = data["X_test"]
    y_test = data["y_test"]

    with open(LABEL_FILE, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    model = load_model(MODEL_FILE)
    probabilities = model.predict(X_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    labels = np.arange(len(class_names))
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=class_names,
        zero_division=0
    )
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    metrics = {
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "precision_weighted": float(
            precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),
        "recall_weighted": float(
            recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),
        "test_samples": int(len(y_test)),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    with open(
        OUTPUT_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    np.save(OUTPUT_DIR / "confusion_matrix.npy", matrix)
    np.savetxt(
        OUTPUT_DIR / "confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d"
    )

    print(json.dumps(metrics, indent=4))
    print("\nClassification report:")
    print(report)
    print("\nOutputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
