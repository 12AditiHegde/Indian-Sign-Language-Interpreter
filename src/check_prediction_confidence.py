
import numpy as np
import tensorflow as tf
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

data = np.load(
    PROJECT_DIR / "data/processed/lstm_dataset_masked.npz"
)

model = tf.keras.models.load_model(
    PROJECT_DIR / "models/isl_lstm_masked.keras"
)

X_test = data["X_test"]
y_test = data["y_test"]

probabilities = model.predict(X_test, verbose=0)

predictions = np.argmax(probabilities, axis=1)
confidence = np.max(probabilities, axis=1)

correct = predictions == y_test

print("\nPREDICTION CONFIDENCE ANALYSIS")
print("Total samples:", len(y_test))
print("Correct predictions:", correct.sum())
print("Incorrect predictions:", (~correct).sum())

print(
    "Average confidence on correct predictions:",
    round(float(confidence[correct].mean()), 4)
    if correct.any() else "N/A"
)

print(
    "Average confidence on incorrect predictions:",
    round(float(confidence[~correct].mean()), 4)
    if (~correct).any() else "N/A"
)

print("\nFIRST 15 PREDICTIONS")

for i in range(min(15, len(y_test))):
    print(
        f"Actual: {y_test[i]:2d} | "
        f"Predicted: {predictions[i]:2d} | "
        f"Confidence: {confidence[i]:.4f} | "
        f"{'Correct' if correct[i] else 'Wrong'}"
    )
