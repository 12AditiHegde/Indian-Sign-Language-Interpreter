from pathlib import Path
import json
import numpy as np
import tensorflow as tf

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
    PROJECT_DIR / "models"
    / "isl_lstm_normalized.keras"
)

HISTORY_FILE = (
    PROJECT_DIR / "models"
    / "training_history_normalized.json"
)


def main():

    print("Loading dataset...")

    data = np.load(DATA_FILE)

    X_train = data["X_train"]
    X_val = data["X_val"]
    X_test = data["X_test"]

    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    with open(LABEL_FILE, "r") as f:
        class_names = json.load(f)

    print("Loading trained model...")

    model = tf.keras.models.load_model(MODEL_FILE)

    print("\n========== MODEL ACCURACY ==========")

    train_loss, train_acc = model.evaluate(
        X_train, y_train, verbose=0
    )

    val_loss, val_acc = model.evaluate(
        X_val, y_val, verbose=0
    )

    test_loss, test_acc = model.evaluate(
        X_test, y_test, verbose=0
    )

    print(f"Training accuracy: {train_acc * 100:.2f}%")
    print(f"Validation accuracy: {val_acc * 100:.2f}%")
    print(f"Testing accuracy: {test_acc * 100:.2f}%")

    print("\n========== PREDICTION DISTRIBUTION ==========")

    predictions = model.predict(X_test, verbose=0)

    predicted_labels = np.argmax(predictions, axis=1)

    prediction_counts = np.bincount(
        predicted_labels,
        minlength=len(class_names)
    )

    for index, word in enumerate(class_names):

        print(
            f"{word:12s}: {prediction_counts[index]} predictions"
        )

    print("\n========== TRAINING HISTORY ==========")

    with open(HISTORY_FILE, "r") as f:
        history = json.load(f)

    best_epoch = int(np.argmin(history["val_loss"]))

    print("Total epochs:", len(history["loss"]))
    print("Best epoch:", best_epoch + 1)

    print(
        "Best training accuracy:",
        f"{history['accuracy'][best_epoch] * 100:.2f}%"
    )

    print(
        "Best validation accuracy:",
        f"{history['val_accuracy'][best_epoch] * 100:.2f}%"
    )

    print(
        "Best validation loss:",
        f"{history['val_loss'][best_epoch]:.4f}"
    )

    print("\nAnalysis completed!")


if __name__ == "__main__":
    main()
