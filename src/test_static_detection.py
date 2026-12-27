
import os
import cv2
import mediapipe as mp

DATASET_PATH = "data/raw/isl-isolated-40words"

VIDEO_NAME = "please__ISL500__00309__Please__000001.mp4"

TARGET_FRAMES = [25, 45, 55, 58]
CONFIDENCE_LEVELS = [0.3, 0.2, 0.1]

video_path = None

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        video_path = os.path.join(root, VIDEO_NAME)
        break

if video_path is None:
    print("ERROR: Video not found!")
    raise SystemExit

cap = cv2.VideoCapture(video_path)

frames = {}
frame_number = 0

while True:
    success, frame = cap.read()

    if not success:
        break

    frame_number += 1

    if frame_number in TARGET_FRAMES:
        frames[frame_number] = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

cap.release()

mp_hands = mp.solutions.hands

print("\nSTATIC IMAGE DETECTION RESULTS")
print("=" * 55)

for confidence in CONFIDENCE_LEVELS:

    print(f"\nConfidence: {confidence}")

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=confidence
    ) as hands:

        for number in TARGET_FRAMES:

            if number not in frames:
                print(f"Frame {number}: NOT FOUND")
                continue

            results = hands.process(frames[number])

            if results.multi_hand_landmarks:
                count = len(results.multi_hand_landmarks)
                print(f"Frame {number}: DETECTED ({count} hand)")
            else:
                print(f"Frame {number}: NOT DETECTED")

print("\nTEST COMPLETED")
