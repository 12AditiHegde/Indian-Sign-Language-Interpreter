
import cv2
import mediapipe as mp
import os

DATASET_PATH = "data/raw/isl-isolated-40words"
VIDEO_NAME = "please__ISL500__00309__Please__000001.mp4"

video_path = None

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        video_path = os.path.join(root, VIDEO_NAME)
        break

if video_path is None:
    print("Video not found!")
    raise SystemExit

cap = cv2.VideoCapture(video_path)

frame = None

for number in range(1, 46):
    success, current = cap.read()
    if not success:
        break
    if number == 45:
        frame = current

cap.release()

if frame is None:
    print("Frame not found!")
    raise SystemExit

height, width = frame.shape[:2]
print("Frame dimensions:", width, "x", height)

# Crop around the visible hand in frame 45
crop = frame[150:420, 280:500]

# Enlarge the cropped region
enlarged_crop = cv2.resize(
    crop, None, fx=2, fy=2,
    interpolation=cv2.INTER_CUBIC
)

tests = {
    "Original": frame,
    "Cropped": crop,
    "Cropped_2x": enlarged_crop
}

os.makedirs("outputs/hand_crop_test", exist_ok=True)

mp_hands = mp.solutions.hands

for name, image in tests.items():

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.3
    ) as hands:

        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            print(f"{name}: HAND DETECTED")
        else:
            print(f"{name}: NO HAND DETECTED")

    cv2.imwrite(
        f"outputs/hand_crop_test/{name}.jpg",
        image
    )

print("\nTEST COMPLETED")
