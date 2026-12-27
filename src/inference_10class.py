"""Real-time 10-class inference utilities using shared preprocessing_10class.py."""

from collections import deque
import json
from pathlib import Path
from threading import Event, Lock, Thread
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

try:
    from .preprocessing_10class import (
        FEATURES_PER_FRAME,
        SEQUENCE_LENGTH,
        extract_frame_landmarks,
        preprocess_sequence,
    )
except ImportError:
    from preprocessing_10class import (
        FEATURES_PER_FRAME,
        SEQUENCE_LENGTH,
        extract_frame_landmarks,
        preprocess_sequence,
    )


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "isl_10class_best.keras"
LABEL_PATH = PROJECT_DIR / "data" / "processed" / "label_classes_10class.json"

DISPLAY_NAMES = {
    "hello": "Hello",
    "thank_you": "Thank you",
    "okay": "Okay",
    "hospital": "Hospital",
    "school": "School",
    "sit": "Sit",
    "friend": "Friend",
    "market": "Market",
    "yes": "Yes",
    "help": "Help",
}


def format_sign_label(raw_label):
    """Format internal class name for UI display."""
    if raw_label is None:
        return None
    return DISPLAY_NAMES.get(raw_label, raw_label.replace("_", " ").title())


def configure_tensorflow_threads(intra_op=2, inter_op=1):
    """Bound TensorFlow CPU threads so WebRTC encoding and MediaPipe are not starved."""
    try:
        tf.config.threading.set_intra_op_parallelism_threads(intra_op)
        tf.config.threading.set_inter_op_parallelism_threads(inter_op)
    except RuntimeError:
        # Runtime already initialized in current process
        pass


def load_10class_assets():
    """Load the 10-class Keras model and matching label list."""
    configure_tensorflow_threads(intra_op=2, inter_op=1)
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


_PREDICT_FN_CACHE = {}
_CACHE_LOCK = Lock()


def build_fast_predict_fn(model):
    """Build and warm up a @tf.function inference callable for batch-1 sequences."""
    input_spec = tf.TensorSpec(
        shape=(1, SEQUENCE_LENGTH, FEATURES_PER_FRAME),
        dtype=tf.float32,
    )

    @tf.function(input_signature=[input_spec], reduce_retracing=True)
    def _compiled_forward(batch_x):
        return model(batch_x, training=False)

    dummy = tf.zeros((1, SEQUENCE_LENGTH, FEATURES_PER_FRAME), dtype=tf.float32)
    _ = _compiled_forward(dummy).numpy()

    def _predict_fn(model_input):
        tensor_x = tf.convert_to_tensor(model_input, dtype=tf.float32)
        return _compiled_forward(tensor_x).numpy()

    return _predict_fn


def get_fast_predict_fn(model):
    """Return a cached warmed-up @tf.function callable (falling back to model.predict)."""
    key = id(model)
    with _CACHE_LOCK:
        cached = _PREDICT_FN_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        fn = build_fast_predict_fn(model)
    except Exception:
        fn = lambda model_input: model.predict(model_input, verbose=0)

    with _CACHE_LOCK:
        _PREDICT_FN_CACHE[key] = fn
    return fn


def predict_raw_window(model, raw_window, trim_active=True, predict_fn=None):
    """Preprocess a raw (T, 2, 21, 3) landmark window and predict class probabilities."""
    features, info = preprocess_sequence(
        raw_window,
        target_length=SEQUENCE_LENGTH,
        trim_active=trim_active,
    )
    model_input = features.reshape(1, SEQUENCE_LENGTH, FEATURES_PER_FRAME)
    fn = predict_fn or get_fast_predict_fn(model)
    probabilities = fn(model_input)[0]
    return probabilities.astype(np.float32), info


class PredictionStabilizer:
    """Short probability-smoothing stabilizer with uncertainty gating."""

    def __init__(self, class_names, history_size=3, threshold=0.55):
        self.class_names = list(class_names)
        self.history = deque(maxlen=history_size)
        self.threshold = float(threshold)

    def clear(self):
        self.history.clear()

    def update(self, probabilities):
        probabilities = np.asarray(probabilities, dtype=np.float32)

        if probabilities.shape != (len(self.class_names),):
            raise ValueError(
                f"Expected {len(self.class_names)} probabilities, "
                f"got {probabilities.shape}"
            )

        self.history.append(probabilities)
        averaged = np.mean(np.stack(self.history), axis=0)
        top_indices = np.argsort(averaged)[-3:][::-1]

        top_predictions = [
            {
                "raw_word": self.class_names[int(idx)],
                "word": format_sign_label(self.class_names[int(idx)]),
                "confidence": float(averaged[idx]),
            }
            for idx in top_indices
        ]

        top_conf = top_predictions[0]["confidence"]
        is_confident = top_conf >= self.threshold

        return {
            "is_confident": is_confident,
            "top_predictions": top_predictions,
            "raw_word": top_predictions[0]["raw_word"] if is_confident else None,
            "word": (
                top_predictions[0]["word"]
                if is_confident
                else "Uncertain gesture"
            ),
            "confidence": top_conf,
        }


class SlidingWindowSignPredictor:
    """Real-time 48-frame sliding-window recognizer with dropout tolerance."""

    def __init__(
        self,
        model,
        class_names,
        window_size=SEQUENCE_LENGTH,
        min_predict_frames=28,
        prediction_stride=7,
        min_detected_frames=20,
        max_consecutive_missing=10,
        no_hand_streak_threshold=6,
        history_size=2,
        confidence_threshold=0.62,
        async_inference=False,
    ):
        self.model = model
        self.class_names = list(class_names)
        self.window_size = int(window_size)
        self.min_predict_frames = int(min_predict_frames)
        self.prediction_stride = int(prediction_stride)
        self.min_detected_frames = int(min_detected_frames)
        self.max_consecutive_missing = int(max_consecutive_missing)
        self.no_hand_streak_threshold = int(no_hand_streak_threshold)
        self.async_inference = bool(async_inference)
        self._predict_fn = get_fast_predict_fn(self.model)

        self.stabilizer = PredictionStabilizer(
            self.class_names,
            history_size=history_size,
            threshold=confidence_threshold,
        )
        self.sequence = deque(maxlen=self.window_size)
        self.missing_streak = 0
        self.frames_since_pred = 0
        self.last_result = self.empty_result()

        self._state_lock = Lock()
        self._job_lock = Lock()
        self._job_event = Event()
        self._stop_event = Event()
        self._pending_job = None
        self._generation = 0
        self._active = True
        self._worker_thread = None

        if self.async_inference:
            self._worker_thread = Thread(
                target=self._inference_worker,
                name="isl-10class-inference",
                daemon=True,
            )
            self._worker_thread.start()

    def empty_result(self, status="waiting"):
        return {
            "status": status,
            "word": None,
            "raw_word": None,
            "confidence": 0.0,
            "is_confident": False,
            "top_predictions": [],
            "hand_detected": False,
            "hands_visible": 0,
            "frame_count": 0,
            "detected_in_window": 0,
            "missing_streak": 0,
            "inference_ms": 0.0,
        }

    def get_result(self):
        """Return a thread-safe snapshot of the latest prediction state."""
        with self._state_lock:
            return dict(self.last_result)

    def reset(self, status="waiting"):
        with self._state_lock:
            self._generation += 1
            self.sequence.clear()
            self.missing_streak = 0
            self.frames_since_pred = 0
            self.stabilizer.clear()
            self.last_result = self.empty_result(status=status)
        with self._job_lock:
            self._pending_job = None

    def set_active(self, active, status="waiting"):
        """Atomically enable/disable collection and clear any in-flight predictions."""
        with self._state_lock:
            self._active = bool(active)
            self._generation += 1
            self.sequence.clear()
            self.missing_streak = 0
            self.frames_since_pred = 0
            self.stabilizer.clear()
            self.last_result = self.empty_result(status=status)
        with self._job_lock:
            self._pending_job = None

    def stop(self):
        """Stop the dedicated background inference thread cleanly."""
        self._stop_event.set()
        self._job_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)

    def _apply_prediction(self, probs, inference_ms, job_gen):
        with self._state_lock:
            if (
                not self._active
                or job_gen != self._generation
                or self.missing_streak >= self.no_hand_streak_threshold
            ):
                return
            stab = self.stabilizer.update(probs)
            self.last_result = {
                "status": "predicted" if stab["is_confident"] else "uncertain",
                "word": stab["word"],
                "raw_word": stab["raw_word"],
                "confidence": stab["confidence"],
                "is_confident": stab["is_confident"],
                "top_predictions": stab["top_predictions"],
                "hand_detected": self.missing_streak == 0,
                "hands_visible": self.last_result.get("hands_visible", 0),
                "frame_count": len(self.sequence),
                "detected_in_window": self.last_result.get("detected_in_window", 0),
                "missing_streak": self.missing_streak,
                "inference_ms": round(float(inference_ms), 2),
            }

    def _inference_worker(self):
        while not self._stop_event.is_set():
            self._job_event.wait(timeout=0.5)
            self._job_event.clear()

            while not self._stop_event.is_set():
                with self._job_lock:
                    job = self._pending_job
                    self._pending_job = None

                if job is None:
                    break

                window_arr, job_gen = job
                t0 = time.perf_counter()
                probs, _ = predict_raw_window(
                    self.model,
                    window_arr,
                    trim_active=True,
                    predict_fn=self._predict_fn,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._apply_prediction(probs, elapsed_ms, job_gen)

    def process_mediapipe_results(self, results):
        """Update sliding buffer with one frame; run or schedule inference."""
        hands_visible = (
            len(results.multi_hand_landmarks)
            if results.multi_hand_landmarks
            else 0
        )
        hand_detected = hands_visible > 0
        job_to_run = None

        with self._state_lock:
            if not self._active:
                return self.empty_result(status="waiting")

            if hand_detected:
                frame_landmarks = extract_frame_landmarks(results)
                self.sequence.append(frame_landmarks)
                self.missing_streak = 0
                self.frames_since_pred += 1
            else:
                self.missing_streak += 1
                if len(self.sequence) == 0:
                    self.last_result = self.empty_result(status="no_hand")
                    return dict(self.last_result)

                if self.missing_streak > self.max_consecutive_missing:
                    self._generation += 1
                    self.sequence.clear()
                    self.missing_streak = 0
                    self.frames_since_pred = 0
                    self.stabilizer.clear()
                    self.last_result = self.empty_result(status="no_hand")
                    with self._job_lock:
                        self._pending_job = None
                    return dict(self.last_result)

                # Temporary dropout: keep sequence intact with zero frame
                self.sequence.append(np.zeros((2, 21, 3), dtype=np.float32))
                self.frames_since_pred += 1

            window_arr = np.asarray(self.sequence, dtype=np.float32)
            detected_in_window = int(
                np.any(window_arr != 0, axis=(1, 2, 3)).sum()
            )
            frame_count = len(self.sequence)

            # Avoid predicting when no hand is currently visible
            if not hand_detected:
                result = dict(self.last_result)
                result["hand_detected"] = False
                result["hands_visible"] = 0
                result["frame_count"] = frame_count
                result["detected_in_window"] = detected_in_window
                result["missing_streak"] = self.missing_streak
                if self.missing_streak >= self.no_hand_streak_threshold:
                    result["status"] = "no_hand"
                    result["word"] = None
                    result["is_confident"] = False
                self.last_result = result
                return dict(result)

            if frame_count < self.min_predict_frames or detected_in_window < self.min_detected_frames:
                self.last_result = {
                    "status": "collecting",
                    "word": None,
                    "raw_word": None,
                    "confidence": 0.0,
                    "is_confident": False,
                    "top_predictions": self.last_result.get("top_predictions", []),
                    "hand_detected": True,
                    "hands_visible": hands_visible,
                    "frame_count": frame_count,
                    "detected_in_window": detected_in_window,
                    "missing_streak": 0,
                    "inference_ms": self.last_result.get("inference_ms", 0.0),
                }
                return dict(self.last_result)

            should_predict = (
                self.last_result.get("status") not in ("predicted", "uncertain")
                or self.frames_since_pred >= self.prediction_stride
            )

            if should_predict:
                self.frames_since_pred = 0
                self.last_result["hand_detected"] = True
                self.last_result["hands_visible"] = hands_visible
                self.last_result["frame_count"] = frame_count
                self.last_result["detected_in_window"] = detected_in_window
                self.last_result["missing_streak"] = 0
                job_to_run = (window_arr, self._generation)
            else:
                self.last_result["hand_detected"] = True
                self.last_result["hands_visible"] = hands_visible
                self.last_result["frame_count"] = frame_count
                self.last_result["detected_in_window"] = detected_in_window
                self.last_result["missing_streak"] = 0

        if job_to_run is not None:
            if self.async_inference:
                with self._job_lock:
                    self._pending_job = job_to_run
                self._job_event.set()
            else:
                win_arr, job_gen = job_to_run
                t0 = time.perf_counter()
                probs, _ = predict_raw_window(
                    self.model,
                    win_arr,
                    trim_active=True,
                    predict_fn=self._predict_fn,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._apply_prediction(probs, elapsed_ms, job_gen)

        with self._state_lock:
            return dict(self.last_result)
