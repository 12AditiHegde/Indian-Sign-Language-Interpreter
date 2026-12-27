
import os
import cv2
import mediapipe as mp

DATASET_PATH = "data/raw/isl-isolated-40words"

VIDEO_NAME = (
    "today__ISL500__00480__Today__session102__clip018.mp4"
)

# Find the video
video_path = None

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        video_path = os.path.join(root, VIDEO_NAME)
        break

if video_path is None:
    print("ERROR: Video not found!")
    raise SystemExit

print("VIDEO FOUND:", video_path)

mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

detection_pattern = []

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

        detected = bool(results.multi_hand_landmarks)

        detection_pattern.append(detected)

cap.release()

print("\nTODAY GESTURE DETECTION TIMELINE")
print("=" * 60)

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

detected_total = sum(detection_pattern)

print("\nSUMMARY")
print("Total frames:", total_frames)
print("Detected frames:", detected_total)
print("Missed frames:", total_frames - detected_total)

if total_frames:
    print(
        "Overall detection rate:",
        round(detected_total / total_frames * 100, 2),
        "%"
    )

print("\nD = Hand detected")
print("- = No hand detected")

print("\nANALYSIS COMPLETED")
