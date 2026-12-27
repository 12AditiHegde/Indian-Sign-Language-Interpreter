
import os
import cv2
import mediapipe as mp

DATASET_PATH = "data/raw/isl-isolated-40words"

VIDEO_NAME = (
    "please__ISL500__00309__Please__000001.mp4"
)

OUTPUT_DIR = "outputs/please_00309_inspection"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Find video
video_path = None

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        video_path = os.path.join(root, VIDEO_NAME)
        break

if video_path is None:
    print("ERROR: Video not found!")
    raise SystemExit

# Frames selected from the estimated gesture period
frames_to_extract = [25, 45, 55, 58]

cap = cv2.VideoCapture(video_path)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

frame_number = 0

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
) as hands:

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        if frame_number not in frames_to_extract:
            # Keep tracking state consistent
            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )
            hands.process(rgb)
            continue

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            status = "HAND DETECTED"

            for hand in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )
        else:
            status = "NO HAND DETECTED"

        cv2.putText(
            frame,
            status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if results.multi_hand_landmarks
            else (0, 0, 255),
            2
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            f"frame_{frame_number}.jpg"
        )

        cv2.imwrite(output_path, frame)
        print(f"Saved frame {frame_number}: {status}")

cap.release()

print("\nINSPECTION FRAMES SAVED")
print("Folder:", OUTPUT_DIR)
