
import os
import cv2
import mediapipe as mp

# Original dataset folder
DATASET_PATH = "data/raw/isl-isolated-40words"

# Exact video to test
VIDEO_NAME = (
    "please__ISL500__00471__Please__session124__clip001.mp4"
)

# Search for the video
video_path = None

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        video_path = os.path.join(root, VIDEO_NAME)
        break

if video_path is None:
    print("ERROR: Video not found!")
    print("Please check the filename and dataset folder.")
    raise SystemExit

print("\nVIDEO FOUND:")
print(video_path)

mp_hands = mp.solutions.hands

# Confidence values to compare
confidence_values = [0.3, 0.2, 0.1]

print("\nHAND DETECTION COMPARISON")
print("=" * 60)

for confidence in confidence_values:

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Could not open video.")
        raise SystemExit

    total_frames = 0
    detected_frames = 0
    total_hands = 0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=confidence,
        min_tracking_confidence=confidence
    ) as hands:

        while True:
            success, frame = cap.read()

            if not success:
                break

            total_frames += 1

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                detected_frames += 1
                total_hands += len(
                    results.multi_hand_landmarks
                )

    cap.release()

    detection_rate = (
        detected_frames / total_frames * 100
        if total_frames > 0 else 0
    )

    print(f"\nConfidence: {confidence}")
    print(f"Total frames: {total_frames}")
    print(f"Frames with hands: {detected_frames}")
    print(f"Total detected hands: {total_hands}")
    print(f"Detection rate: {detection_rate:.2f}%")

print("\nTEST COMPLETED")