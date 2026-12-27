
import cv2
import mediapipe as mp
import os

VIDEO_PATH = None
DATASET_PATH = "data/raw/isl-isolated-40words"
VIDEO_NAME = "please__ISL500__00309__Please__000001.mp4"

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        VIDEO_PATH = os.path.join(root, VIDEO_NAME)
        break

if VIDEO_PATH is None:
    print("Video not found!")
    raise SystemExit

cap = cv2.VideoCapture(VIDEO_PATH)

frame = None

for frame_number in range(1, 46):
    success, current_frame = cap.read()

    if not success:
        break

    if frame_number == 45:
        frame = current_frame

cap.release()

if frame is None:
    print("Frame 45 not found!")
    raise SystemExit

mp_hands = mp.solutions.hands

print("\nFRAME 45 ENLARGEMENT TEST")
print("=" * 40)

for scale in [1.0, 1.5, 2.0]:

    height, width = frame.shape[:2]

    resized = cv2.resize(
        frame,
        (int(width * scale), int(height * scale))
    )

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.3
    ) as hands:

        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            print(f"Scale {scale}x: HAND DETECTED")
        else:
            print(f"Scale {scale}x: NO HAND DETECTED")

print("\nTEST COMPLETED")
