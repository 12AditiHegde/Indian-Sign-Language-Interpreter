
import numpy as np
import json
from pathlib import Path
from tensorflow.keras.models import load_model

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "isl_lstm_masked.keras"
LABEL_PATH = PROJECT_DIR / "data" / "processed" / "label_classes_masked.json"

SAMPLE_PATH = (
    PROJECT_DIR
    / "data"
    / "selected_20_words"
    / "drink"
    / "drink__CISLR__00011__6X8mSzwuKWw_1.npy"
)

SEQUENCE_LENGTH = 160
PADDING_VALUE = -1.0

print("Loading model...")
model = load_model(MODEL_PATH)

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

print("Loading DRINK sample...")
landmarks = np.load(SAMPLE_PATH)

print("Original shape:", landmarks.shape)

# Prepare sample exactly like the training pipeline
total_frames = landmarks.shape[0]

if total_frames > SEQUENCE_LENGTH:
    indices = np.linspace(
        0, total_frames - 1, SEQUENCE_LENGTH
    ).astype(int)

    landmarks = landmarks[indices]

elif total_frames < SEQUENCE_LENGTH:
    padding = np.full(
        (SEQUENCE_LENGTH - total_frames, 2, 21, 3),
        PADDING_VALUE,
        dtype=np.float32
    )

    landmarks = np.concatenate(
        [landmarks, padding],
        axis=0
    )

model_input = landmarks.reshape(1, SEQUENCE_LENGTH, 126)
model_input = model_input.astype(np.float32)

print("Model input shape:", model_input.shape)

predictions = model.predict(model_input, verbose=0)[0]

top_indices = np.argsort(predictions)[-5:][::-1]

print("\n===== TRAINING SAMPLE TEST =====")
print("Actual label: DRINK")

for rank, index in enumerate(top_indices, start=1):
    print(
        f"{rank}. {class_names[index]}: "
        f"{predictions[index] * 100:.2f}%"
    )
