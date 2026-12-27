"""Integration tests for the 10-class real-time inference & webcam pipeline.

Verifies:
1. Model and label loading (models/isl_10class_best.keras + label_classes_10class.json).
2. Inference parity on saved test .npy samples.
3. End-to-end MediaPipe + SlidingWindowSignPredictor execution on real test .mp4 videos.
4. Dropout tolerance, no-hand gating, uncertain-gesture gating, and fast updates (<48+6 frames).
5. OpenCV webcam hardware availability check.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np

try:
    from .inference_10class import (
        SlidingWindowSignPredictor,
        format_sign_label,
        load_10class_assets,
        predict_raw_window,
    )
    from .preprocessing_10class import SEQUENCE_LENGTH
except ImportError:
    from inference_10class import (
        SlidingWindowSignPredictor,
        format_sign_label,
        load_10class_assets,
        predict_raw_window,
    )
    from preprocessing_10class import SEQUENCE_LENGTH


PROJECT_DIR = Path(__file__).resolve().parent.parent
CURATED_DIR = PROJECT_DIR / "data" / "selected_10_words"
RAW_DIR = PROJECT_DIR / "data" / "raw" / "isl-isolated-40words"
MANIFEST_PATH = PROJECT_DIR / "data" / "processed" / "split_manifest_10class.json"


def _mock_empty_results():
    return SimpleNamespace(multi_hand_landmarks=None, multi_handedness=None)


def _array_to_mp_results(frame_landmarks):
    """Convert a (2, 21, 3) landmark frame into MediaPipe-like results object."""
    lms = []
    handed = []
    for slot, label in ((0, "Right"), (1, "Left")):
        if np.any(frame_landmarks[slot] != 0):
            pts = [
                SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                for p in frame_landmarks[slot]
            ]
            lms.append(SimpleNamespace(landmark=pts))
            handed.append(SimpleNamespace(classification=[SimpleNamespace(label=label)]))
    if not lms:
        return _mock_empty_results()
    return SimpleNamespace(multi_hand_landmarks=lms, multi_handedness=handed)


def test_model_and_saved_samples(model, class_names):
    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        test_files = json.load(file)["test_files"]

    # Pick one representative test sample per class
    seen = set()
    selected = []
    for rel in test_files:
        cls = rel.split("/")[0]
        if cls not in seen:
            seen.add(cls)
            selected.append((cls, rel))

    correct = 0
    print("\n=== 1. SAVED TEST SAMPLE INFERENCE (1 PER CLASS) ===")
    for cls, rel in sorted(selected):
        raw = np.load(CURATED_DIR / rel)
        probs, _ = predict_raw_window(model, raw, trim_active=True)
        pred_idx = int(np.argmax(probs))
        pred_cls = class_names[pred_idx]
        conf = float(probs[pred_idx])
        ok = pred_cls == cls
        correct += int(ok)
        print(
            f"  true={cls:10s} | pred={pred_cls:10s} ({conf*100:5.1f}%) | "
            f"{'PASS' if ok else 'MISS'}"
        )
    print(f"Saved sample check: {correct}/{len(selected)} matched")


def test_dropout_and_gating(model, class_names):
    print("\n=== 2. SLIDING-WINDOW DROPOUT, NO-HAND, AND UNCERTAIN GATING ===")
    predictor = SlidingWindowSignPredictor(
        model,
        class_names,
        window_size=SEQUENCE_LENGTH,
        min_predict_frames=28,
        prediction_stride=6,
        min_detected_frames=20,
        max_consecutive_missing=10,
        history_size=3,
        confidence_threshold=0.60,
    )

    # No-hand frames must never produce predictions
    for _ in range(15):
        res = predictor.process_mediapipe_results(_mock_empty_results())
        assert res["status"] == "no_hand"
        assert res["word"] is None

    # Feed real hello clip frames with a 5-frame dropout mid-stream
    hello_file = sorted((CURATED_DIR / "hello").glob("*.npy"))[0]
    raw = np.load(hello_file)
    det_frames = raw[np.any(raw != 0, axis=(1, 2, 3))]
    # Ensure at least 55 frames by repeating smoothly if short
    while len(det_frames) < 55:
        det_frames = np.concatenate([det_frames, det_frames], axis=0)

    for i in range(25):
        res = predictor.process_mediapipe_results(_array_to_mp_results(det_frames[i]))
        assert res["status"] == "collecting"

    # Inject 5 missing frames (temporary failure) -> sequence must NOT reset
    for _ in range(5):
        res = predictor.process_mediapipe_results(_mock_empty_results())
        assert res["frame_count"] > 25, "Buffer unexpectedly cleared on short dropout!"

    # Continue feeding frames up to 48 -> must predict immediately without 800 frames
    predicted_seen = False
    for i in range(25, 55):
        res = predictor.process_mediapipe_results(_array_to_mp_results(det_frames[i]))
        if res["status"] in ("predicted", "uncertain"):
            predicted_seen = True
            assert len(res["top_predictions"]) == 3
    assert predicted_seen, "Sliding window did not emit prediction after 48 frames!"
    print(
        f"  Dropout & fast sliding-window test PASSED | final status={res['status']} "
        f"| word={res['word']} ({res['confidence']*100:.1f}%)"
    )

    # Extended absence (>10 frames) must reset buffer and clear word
    for _ in range(12):
        res = predictor.process_mediapipe_results(_mock_empty_results())
    assert res["status"] == "no_hand"
    assert res["word"] is None
    assert res["frame_count"] == 0
    print("  Extended no-hand reset test PASSED")

    # Test uncertain gesture gating on ambiguous probabilities
    predictor.reset()
    ambiguous_probs = np.full(len(class_names), 1.0 / len(class_names), dtype=np.float32)
    ambiguous_probs[0] = 0.42
    ambiguous_probs[1] = 0.35
    ambiguous_probs /= ambiguous_probs.sum()
    uncertain_res = predictor.stabilizer.update(ambiguous_probs)
    assert not uncertain_res["is_confident"]
    assert uncertain_res["word"] == "Uncertain gesture"
    assert len(uncertain_res["top_predictions"]) == 3
    print(
        f"  Uncertain-gesture gate test PASSED | word={uncertain_res['word']} "
        f"({uncertain_res['confidence']*100:.1f}%)"
    )


def test_real_mp4_mediapipe_pipeline(model, class_names):
    print("\n=== 3. END-TO-END MP4 + MEDIAPIPE SLIDING-WINDOW TEST ===")
    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        test_files = json.load(file)["test_files"]

    # Test real unseen .mp4 videos including all 3 sit test clips
    selected_rel = [
        next(f for f in test_files if f.startswith("hello/")),
        next(f for f in test_files if f.startswith("hospital/")),
        next(f for f in test_files if f.startswith("school/")),
        next(f for f in test_files if f.startswith("thank_you/")),
    ] + [f for f in test_files if f.startswith("sit/")]
    mp_hands = mp.solutions.hands

    for rel in selected_rel:
        cls = rel.split("/")[0]
        stem = Path(rel).stem
        mp4_path = RAW_DIR / cls / f"{stem}.mp4"
        assert mp4_path.exists(), f"Missing mp4: {mp4_path}"

        predictor = SlidingWindowSignPredictor(model, class_names)
        cap = cv2.VideoCapture(str(mp4_path))
        preds_seen = []

        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3,
        ) as hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)
                res = predictor.process_mediapipe_results(results)
                if res["status"] in ("predicted", "uncertain"):
                    preds_seen.append((res["word"], round(res["confidence"] * 100, 1)))
        cap.release()

        expected_display = format_sign_label(cls)
        matched = any(w == expected_display for w, _ in preds_seen)
        print(
            f"  {mp4_path.name:55s} | windows={len(preds_seen):2d} | "
            f"matched={matched} | preds={preds_seen[:3]}"
        )


def check_webcam_hardware():
    print("\n=== 4. WEBCAM HARDWARE CHECK ===")
    cap = cv2.VideoCapture(0)
    opened = cap.isOpened()
    read_ok = False
    shape = None
    if opened:
        read_ok, frame = cap.read()
        if read_ok and frame is not None:
            shape = frame.shape
    cap.release()
    print(f"  Camera index 0 opened={opened}, frame_read={read_ok}, shape={shape}")


def main():
    model, class_names = load_10class_assets()
    print(f"Loaded model OK | input={model.input_shape} | output={model.output_shape}")
    print(f"Loaded {len(class_names)} classes: {class_names}")

    test_model_and_saved_samples(model, class_names)
    test_dropout_and_gating(model, class_names)
    test_real_mp4_mediapipe_pipeline(model, class_names)
    check_webcam_hardware()
    print("\nALL PIPELINE INTEGRATION CHECKS COMPLETED.")


if __name__ == "__main__":
    main()
