
import numpy as np
import json
from pathlib import Path
from tensorflow.keras.models import load_model

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "isl_lstm_masked.keras"
DATA_PATH = PROJECT_DIR / "data" / "processed" / "lstm_dataset_masked.npz"
LABEL_PATH = PROJECT_DIR / "data" / "processed" / "label_classes_masked.json"

model = load_model(MODEL_PATH)

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

data = np.load(DATA_PATH)

X_test = data["X_test"]
y_test = data["y_test"]

drink_index = class_names.index("drink")

# Find DRINK samples in the unseen test set
drink_positions = np.where(y_test == drink_index)[0]

print("DRINK samples in test set:", len(drink_positions))

if len(drink_positions) == 0:
    print("No DRINK sample found in test set.")
    exit()

# Test the first unseen DRINK sample
sample_position = int(drink_positions[0])

sample = X_test[sample_position:sample_position + 1]

predictions = model.predict(sample, verbose=0)[0]

top_indices = np.argsort(predictions)[-5:][::-1]

print("\n===== UNSEEN DRINK SAMPLE =====")
print("Actual label: DRINK")

for rank, index in enumerate(top_indices, start=1):
    print(
        f"{rank}. {class_names[index]}: "
        f"{predictions[index] * 100:.2f}%"
    )
