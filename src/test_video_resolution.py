
import os
import cv2
import mediapipe as mp

DATASET_PATH = "data/raw/isl-isolated-40words"

VIDEO_NAME = (
    "please__ISL500__00471__Please__session124__clip001.mp4"
)

# Find original video
video_path = None

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        video_path = os.path.join(root, VIDEO_NAME)
        break

if video_path is None:
    print("ERROR: Video not found!")
    raise SystemExit

print("\nVIDEO:", video_path)

# Read video information
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Cannot open video!")
    raise SystemExit

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

cap.release()

print("\nORIGINAL VIDEO INFORMATION")
print("Width:", width)
print("Height:", height)
print("FPS:", fps)
print("Total frames:", total_frames)

mp_hands = mp.solutions.hands

# Compare original and enlarged frames
tests = [
    ("Original", 1.0),
    ("1.5x Enlarged", 1.5),
    ("2x Enlarged", 2.0)
]

print("\nRESOLUTION DETECTION TEST")
print("=" * 60)

for test_name, scale in tests:

    cap = cv2.VideoCapture(video_path)

    detected_frames = 0
    frame_count = 0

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

            frame_count += 1

            if scale != 1.0:
                new_width = int(width * scale)
                new_height = int(height * scale)

                frame = cv2.resize(
                    frame,
                    (new_width, new_height),
                    interpolation=cv2.INTER_CUBIC
                )

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                detected_frames += 1

    cap.release()

    rate = (
        detected_frames / frame_count * 100
        if frame_count else 0
    )

    print(f"\n{test_name}")
    print("Frames:", frame_count)
    print("Detected:", detected_frames)
    print(f"Detection rate: {rate:.2f}%")

print("\nTEST COMPLETED")
