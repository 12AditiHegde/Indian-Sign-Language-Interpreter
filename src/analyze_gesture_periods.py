
import os
import cv2
import mediapipe as mp

DATASET_PATH = "data/raw/isl-isolated-40words"

# Manually identified gesture periods.
# Frame numbers are inclusive and start from 1.
VIDEOS = [
    {
        "name": "PLEASE 00471",
        "file": "please__ISL500__00471__Please__session124__clip001.mp4",
        "start": 51,
        "end": 90
    },
    {
        "name": "PLEASE 00309",
        "file": "please__ISL500__00309__Please__000001.mp4",
        "start": 11,
        "end": 60
    },
    {
        "name": "PLEASE 00228",
        "file": "please__ISL500__00228__Please__session105__clip001.mp4",
        "start": 51,
        "end": 100
    }
]

mp_hands = mp.solutions.hands


def find_video(filename):
    for root, dirs, files in os.walk(DATASET_PATH):
        if filename in files:
            return os.path.join(root, filename)
    return None


def analyse_video(video_info):

    video_path = find_video(video_info["file"])

    if video_path is None:
        print("VIDEO NOT FOUND:", video_info["file"])
        return None

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Cannot open:", video_path)
        return None

    start = video_info["start"]
    end = video_info["end"]

    detected = 0
    gesture_frames = 0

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

            if start <= frame_number <= end:

                gesture_frames += 1

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb)

                if results.multi_hand_landmarks:
                    detected += 1

            else:
                # Process frames outside the gesture too,
                # so MediaPipe tracking follows the video.
                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )
                hands.process(rgb)

    cap.release()

    if gesture_frames == 0:
        return None

    rate = detected / gesture_frames * 100

    return gesture_frames, detected, rate


print("\nGESTURE-PERIOD DETECTION RESULTS")
print("=" * 65)

for video in VIDEOS:

    result = analyse_video(video)

    if result is None:
        continue

    total, detected, rate = result

    print(f"\n{video['name']}")
    print(f"Gesture frames: {total}")
    print(f"Detected frames: {detected}")
    print(f"Missed frames: {total - detected}")
    print(f"Gesture detection rate: {rate:.2f}%")

print("\nANALYSIS COMPLETED")
