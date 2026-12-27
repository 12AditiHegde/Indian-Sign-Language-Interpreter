
import cv2
import mediapipe as mp
import csv
from pathlib import Path

dataset_path = Path("data/raw/isl-isolated-40words")
report_path = Path("data/processed/detection_comparison.csv")

VIDEOS_PER_CLASS = 3

mp_hands = mp.solutions.hands

settings = [
    (0.5, 0.5),
    (0.3, 0.3)
]

results_report = []

for class_folder in sorted(dataset_path.iterdir()):

    if not class_folder.is_dir() or class_folder.name == ".cache":
        continue

    word = class_folder.name
    video_files = sorted(class_folder.rglob("*.mp4"))

    selected_videos = video_files[:VIDEOS_PER_CLASS]

    print(f"\nTesting class: {word}")

    for video_path in selected_videos:

        print("Video:", video_path.name)

        for detection_confidence, tracking_confidence in settings:

            cap = cv2.VideoCapture(str(video_path))

            if not cap.isOpened():
                print("Could not open:", video_path.name)
                cap.release()
                continue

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

                    detection = hands.process(rgb_frame)

                    if detection.multi_hand_landmarks:
                        detected_frames += 1

            cap.release()

            detection_rate = (
                detected_frames / total_frames * 100
                if total_frames > 0 else 0
            )

            results_report.append({
                "class": word,
                "video": video_path.name,
                "confidence": detection_confidence,
                "total_frames": total_frames,
                "detected_frames": detected_frames,
                "detection_rate": round(detection_rate, 2)
            })

            print(
                f"Confidence {detection_confidence}: "
                f"{detected_frames}/{total_frames} "
                f"({detection_rate:.2f}%)"
            )

report_path.parent.mkdir(parents=True, exist_ok=True)

with open(report_path, "w", newline="", encoding="utf-8") as file:

    fieldnames = [
        "class",
        "video",
        "confidence",
        "total_frames",
        "detected_frames",
        "detection_rate"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results_report)

print("\n===================================")
print("DETECTION COMPARISON COMPLETED")
print("Videos tested:", len(set(r["video"] for r in results_report)))
print("Results saved to:", report_path)
print("===================================")