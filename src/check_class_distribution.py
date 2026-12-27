
import numpy as np
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "processed" / "lstm_dataset_masked.npz"
LABEL_PATH = PROJECT_DIR / "data" / "processed" / "label_classes_masked.json"

data = np.load(DATA_PATH)

with open(LABEL_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

print("\n===== CLASS DISTRIBUTION =====\n")

for index, word in enumerate(class_names):

    train_count = np.sum(data["y_train"] == index)
    val_count = np.sum(data["y_val"] == index)
    test_count = np.sum(data["y_test"] == index)

    print(
        f"{word:12} | "
        f"Train: {train_count:2} | "
        f"Validation: {val_count:2} | "
        f"Test: {test_count:2}"
    )

print("\n===== CHECK COMPLETED =====")
