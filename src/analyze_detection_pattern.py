
import os
import cv2
import mediapipe as mp

DATASET_PATH = "data/raw/isl-isolated-40words"

VIDEO_NAME = (
    "please__ISL500__00471__Please__session124__clip001.mp4"
)

# Find video
video_path = None

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        video_path = os.path.join(root, VIDEO_NAME)
        break

if video_path is None:
    print("ERROR: Video not found!")
    raise SystemExit

mp_hands = mp.solutions.hands

detection_pattern = []

cap = cv2.VideoCapture(video_path)

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
) as hands:

    frame_number = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        detected = (
            results.multi_hand_landmarks is not None
            and len(results.multi_hand_landmarks) > 0
        )

        detection_pattern.append(detected)

cap.release()

# Analyse consecutive detection periods
detected_periods = []
missed_periods = []

current_status = detection_pattern[0]
start_frame = 1

for i in range(1, len(detection_pattern)):

    if detection_pattern[i] != current_status:

        period = (start_frame, i, i - start_frame)

        if current_status:
            detected_periods.append(period)
        else:
            missed_periods.append(period)

        current_status = detection_pattern[i]
        start_frame = i + 1

# Last period
period = (
    start_frame,
    len(detection_pattern),
    len(detection_pattern) - start_frame + 1
)

if current_status:
    detected_periods.append(period)
else:
    missed_periods.append(period)

print("\nDETECTION PATTERN ANALYSIS")
print("=" * 60)

print("Total frames:", len(detection_pattern))
print("Detected frames:", sum(detection_pattern))
print("Missed frames:", len(detection_pattern) - sum(detection_pattern))

print("\nDETECTED PERIODS")
for start, end, length in detected_periods:
    print(f"Frames {start}-{end}: {length} frames")

print("\nMISSED PERIODS")
for start, end, length in missed_periods:
    print(f"Frames {start}-{end}: {length} frames")

if detected_periods:
    print(
        "\nLongest detection period:",
        max(p[2] for p in detected_periods),
        "frames"
    )

if missed_periods:
    print(
        "Longest missed period:",
        max(p[2] for p in missed_periods),
        "frames"
    )

print("\nANALYSIS COMPLETED")
