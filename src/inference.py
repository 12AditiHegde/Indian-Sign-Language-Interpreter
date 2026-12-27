from collections import deque
import json
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

try:
    from .preprocessing import (
        FEATURES_PER_FRAME,
        SEQUENCE_LENGTH,
        normalize_frame,
    )
except ImportError:
    from preprocessing import (
        FEATURES_PER_FRAME,
        SEQUENCE_LENGTH,
        normalize_frame,
    )


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = (
    PROJECT_DIR / "models" / "isl_lstm_normalized_best.keras"
)
LABEL_PATH = (
    PROJECT_DIR / "data" / "processed"
    / "label_classes_normalized.json"
)


def load_inference_assets():
    model = load_model(MODEL_PATH)

    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    expected_input_shape = (None, SEQUENCE_LENGTH, FEATURES_PER_FRAME)
    expected_output_shape = (None, len(class_names))

    if tuple(model.input_shape) != expected_input_shape:
        raise ValueError(
            f"Unexpected model input shape: {model.input_shape}; "
            f"expected {expected_input_shape}"
        )

    if tuple(model.output_shape) != expected_output_shape:
        raise ValueError(
            f"Unexpected model output shape: {model.output_shape}; "
            f"expected {expected_output_shape}"
        )

    return model, class_names


def extract_frame_landmarks(results):
    frame_data = np.zeros((2, 21, 3), dtype=np.float32)

    if not results.multi_hand_landmarks or not results.multi_handedness:
        return frame_data

    for hand_landmarks, handedness in zip(
        results.multi_hand_landmarks,
        results.multi_handedness
    ):
        label = handedness.classification[0].label
        hand_index = 1 if label == "Left" else 0

        for point_index, landmark in enumerate(hand_landmarks.landmark):
            frame_data[hand_index, point_index] = [
                landmark.x,
                landmark.y,
                landmark.z
            ]

    return frame_data


def extract_normalized_frame(results):
    return normalize_frame(extract_frame_landmarks(results))


def predict_sequence(model, sequence):
    sequence = np.asarray(sequence, dtype=np.float32)

    if sequence.shape != (SEQUENCE_LENGTH, FEATURES_PER_FRAME):
        raise ValueError(
            "Expected a full sequence with shape "
            f"({SEQUENCE_LENGTH}, {FEATURES_PER_FRAME}), "
            f"got {sequence.shape}"
        )

    model_input = sequence.reshape(
        1,
        SEQUENCE_LENGTH,
        FEATURES_PER_FRAME
    )

    probabilities = model.predict(model_input, verbose=0)[0]

    if probabilities.shape != (20,):
        raise ValueError(
            f"Expected 20 probabilities, got {probabilities.shape}"
        )

    return probabilities.astype(np.float32)


class PredictionStabilizer:
    def __init__(self, class_names, history_size=5, threshold=0.35):
        self.class_names = class_names
        self.history = deque(maxlen=history_size)
        self.threshold = threshold

    def update(self, probabilities):
        probabilities = np.asarray(probabilities, dtype=np.float32)

        if probabilities.shape != (len(self.class_names),):
            raise ValueError(
                "Expected probabilities for "
                f"{len(self.class_names)} classes"
            )

        self.history.append(probabilities)
        averaged = np.mean(np.stack(self.history), axis=0)
        top_indices = np.argsort(averaged)[-3:][::-1]

        top_predictions = [
            {
                "word": self.class_names[int(index)],
                "confidence": float(averaged[index]),
            }
            for index in top_indices
        ]

        top_confidence = top_predictions[0]["confidence"]
        is_stable = (
            len(self.history) == self.history.maxlen
            and top_confidence >= self.threshold
        )

        return {
            "is_stable": is_stable,
            "top_predictions": top_predictions,
            "word": (
                top_predictions[0]["word"] if is_stable else None
            ),
            "confidence": top_confidence,
        }
