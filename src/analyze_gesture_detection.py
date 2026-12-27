
import os
import cv2
import mediapipe as mp

# Original dataset folder
DATASET_PATH = "data/raw/isl-isolated-40words"

# Third PLEASE video
VIDEO_NAME = (
    "please__ISL500__00228__Please__session105__clip001.mp4"
)

# Find the video automatically
video_path = None

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        video_path = os.path.join(root, VIDEO_NAME)
        break

if video_path is None:
    print("ERROR: Video not found!")
    print("Check the filename and dataset folder.")
    raise SystemExit

print("\nVIDEO FOUND:")
print(video_path)

mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Cannot open video!")
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

detection_pattern = []

# Run MediaPipe hand detection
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

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        detected = bool(results.multi_hand_landmarks)

        detection_pattern.append(detected)

cap.release()

# Display detection timeline
print("\nPLEASE 00228 DETECTION TIMELINE")
print("=" * 65)

for start in range(0, len(detection_pattern), 10):

    group = detection_pattern[start:start + 10]

    detected_count = sum(group)

    first_frame = start + 1
    last_frame = start + len(group)

    pattern = "".join(
        "D" if value else "-"
        for value in group
    )

    print(
        f"Frames {first_frame:3d}-{last_frame:3d} | "
        f"Detected: {detected_count}/{len(group)} | "
        f"Pattern: {pattern}"
    )

# Final summary
detected_total = sum(detection_pattern)
missed_total = len(detection_pattern) - detected_total

print("\nSUMMARY")
print("Total frames:", len(detection_pattern))
print("Detected frames:", detected_total)
print("Missed frames:", missed_total)

if detection_pattern:
    rate = detected_total / len(detection_pattern) * 100
    print("Overall detection rate:", round(rate, 2), "%")

print("\nD = Hand detected")
print("- = No hand detected")

print("\nANALYSIS COMPLETED")
