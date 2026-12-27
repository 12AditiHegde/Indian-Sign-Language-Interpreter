
import cv2
import mediapipe as mp
import csv
from pathlib import Path

DATASET_PATH = Path("data/raw/isl-isolated-40words")
OUTPUT_PATH = Path("data/processed/detection_settings_comparison.csv")

CLASSES = ["teacher", "come", "what"]

SETTINGS = [
    ("A", 0.5, 0.5),
    ("B", 0.3, 0.5),
    ("C", 0.3, 0.3),
]

mp_hands = mp.solutions.hands


def test_video(video_path, detection_confidence, tracking_confidence):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Could not open:", video_path.name)
        return None, None

    total_frames = 0
    detected_frames = 0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=detection_confidence,
        min_tracking_confidence=tracking_confidence
    ) as hands:

        while True:
            success, frame = cap.read()

            if not success:
                break

            total_frames += 1

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                detected_frames += 1

    cap.release()

    if total_frames == 0:
        return None, None

    detection_rate = (
        detected_frames / total_frames
    ) * 100

    return total_frames, detection_rate


results_list = []

for class_name in CLASSES:
    class_folder = DATASET_PATH / class_name
    videos = sorted(class_folder.glob("*.mp4"))

    print(f"\nTesting class: {class_name}")
    print("Videos found:", len(videos))

    for video_path in videos:
        for setting_name, detection_conf, tracking_conf in SETTINGS:

            total_frames, rate = test_video(
                video_path,
                detection_conf,
                tracking_conf
            )

            if rate is None:
                continue

            results_list.append({
                "class": class_name,
                "video": video_path.name,
                "setting": setting_name,
                "detection_confidence": detection_conf,
                "tracking_confidence": tracking_conf,
                "total_frames": total_frames,
                "detection_rate": round(rate, 2)
            })

            print(
                f"{video_path.name} | "
                f"Setting {setting_name} | "
                f"Detection: {rate:.2f}%"
            )

OUTPUT_PATH.parent.mkdir(
    parents=True, exist_ok=True
)

with open(
    OUTPUT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "class",
            "video",
            "setting",
            "detection_confidence",
            "tracking_confidence",
            "total_frames",
            "detection_rate"
        ]
    )

    writer.writeheader()
    writer.writerows(results_list)

print("\nTesting completed!")
print("Results saved to:", OUTPUT_PATH)
