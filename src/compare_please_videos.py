
import os
import cv2
import mediapipe as mp

DATASET_PATH = "data/raw/isl-isolated-40words"

VIDEOS = {
    "PLEASE_00309": {
        "name": "please__ISL500__00309__Please__000001.mp4",
        "frame": 45
    },
    "PLEASE_00228": {
        "name": "please__ISL500__00228__Please__session105__clip001.mp4",
        "frame": 75
    }
}

mp_hands = mp.solutions.hands

for label, info in VIDEOS.items():

    video_path = None

    for root, dirs, files in os.walk(DATASET_PATH):
        if info["name"] in files:
            video_path = os.path.join(root, info["name"])
            break

    if video_path is None:
        print(f"{label}: VIDEO NOT FOUND")
        continue

    cap = cv2.VideoCapture(video_path)

    target = info["frame"]
    frame = None

    for number in range(1, target + 1):
        success, current_frame = cap.read()

        if not success:
            break

        if number == target:
            frame = current_frame

    cap.release()

    if frame is None:
        print(f"{label}: FRAME NOT FOUND")
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    print(f"\n{label} - Frame {target}")

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.3
    ) as hands:

        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            print("HAND DETECTED")
        else:
            print("NO HAND DETECTED")

    os.makedirs("outputs/please_comparison", exist_ok=True)

    cv2.imwrite(
        f"outputs/please_comparison/{label}.jpg",
        frame
    )

print("\nCOMPARISON COMPLETED")
