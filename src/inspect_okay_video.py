
import cv2
import mediapipe as mp
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "data" / "raw" / "isl-isolated-40words"

VIDEO_NAME = "okay__INCLUDE__00594__MVI_0095.mp4"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "okay_inspection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Find the video
matches = list(DATASET_ROOT.rglob(VIDEO_NAME))

if not matches:
    print("ERROR: Video not found:", VIDEO_NAME)
    print("Check the dataset folder and filename.")
    raise SystemExit

video_path = matches[0]
print("Video found:", video_path)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    print("ERROR: Could not open video.")
    raise SystemExit

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)

print("Total frames:", total_frames)
print("FPS:", fps)

detected_frames = []
frame_number = 0

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
) as hands:

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        detected = results.multi_hand_landmarks is not None

        if detected:
            detected_frames.append(frame_number)

        # Save every 5th frame for visual inspection
        if frame_number % 5 == 0 or frame_number == 1:
            display = frame.copy()

            if detected:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        display,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

            status = "HAND DETECTED" if detected else "NO HAND DETECTED"
            color = (0, 255, 0) if detected else (0, 0, 255)

            cv2.putText(
                display,
                status,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            output_path = OUTPUT_DIR / f"frame_{frame_number:03d}.jpg"
            cv2.imwrite(str(output_path), display)

cap.release()

print("\nINSPECTION COMPLETE")
print("Total frames:", frame_number)
print("Detected frames:", len(detected_frames))

if frame_number:
    print("Detection rate:", round(
        len(detected_frames) / frame_number * 100, 2
    ), "%")

print("Saved inspection frames in:", OUTPUT_DIR)
