
import os
import cv2
import mediapipe as mp

DATASET_PATH = "data/raw/isl-isolated-40words"

VIDEO_NAME = "please__ISL500__00309__Please__000001.mp4"

TARGET_FRAMES = [25, 45, 55, 58]

OUTPUT_DIR = "outputs/multiple_crop_test"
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

# Read selected frames
cap = cv2.VideoCapture(video_path)

frames = {}
frame_number = 0

while True:
    success, frame = cap.read()

    if not success:
        break

    frame_number += 1

    if frame_number in TARGET_FRAMES:
        frames[frame_number] = frame

cap.release()

mp_hands = mp.solutions.hands

print("\nMULTIPLE FRAME CROPPING TEST")
print("=" * 50)

for number in TARGET_FRAMES:

    if number not in frames:
        print(f"Frame {number}: NOT FOUND")
        continue

    frame = frames[number]
    height, width = frame.shape[:2]

    # Central crop to reduce surrounding background
    cropped = frame[
        int(height * 0.10):height,
        int(width * 0.20):int(width * 0.80)
    ]

    tests = {
        "Original": frame,
        "Cropped": cropped
    }

    print(f"\nFRAME {number}")

    for test_name, image in tests.items():

        rgb = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        with mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.3
        ) as hands:

            results = hands.process(rgb)

        if results.multi_hand_landmarks:
            status = "DETECTED"
        else:
            status = "NOT DETECTED"

        print(f"{test_name}: {status}")

        output_path = os.path.join(
            OUTPUT_DIR,
            f"frame_{number}_{test_name}.jpg"
        )

        cv2.imwrite(output_path, image)

print("\nTEST COMPLETED")
print("Results saved in:", OUTPUT_DIR)
