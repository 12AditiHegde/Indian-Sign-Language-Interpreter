
import cv2
import mediapipe as mp
import csv
from pathlib import Path

DATASET_PATH = Path("data/raw/isl-isolated-40words")
OUTPUT_PATH = Path("data/processed/frame_resizing_results.csv")

VIDEOS = [
    ("friend", "friend__INCLUDE__00561__MVI_5147.mp4"),
    ("water", "water__CISLR__00010__5FSC6Og1RBQ_2.mp4"),
    ("okay", "okay__INCLUDE__00594__MVI_0095.mp4"),
    ("market", "market__INCLUDE__00533__MVI_3408.mp4"),
]

SCALES = [1.0, 1.5, 2.0]

mp_hands = mp.solutions.hands


def test_video(video_path, scale):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Could not open:", video_path)
        return None, None

    total_frames = 0
    detected_frames = 0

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

            total_frames += 1

            if scale != 1.0:
                height, width = frame.shape[:2]

                new_width = int(width * scale)
                new_height = int(height * scale)

                frame = cv2.resize(
                    frame,
                    (new_width, new_height),
                    interpolation=cv2.INTER_CUBIC
                )

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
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

for class_name, filename in VIDEOS:

    video_path = DATASET_PATH / class_name / filename

    print("\nTesting:", filename)

    for scale in SCALES:

        total_frames, rate = test_video(
            video_path,
            scale
        )

        if rate is None:
            continue

        results_list.append({
            "class": class_name,
            "video": filename,
            "scale": scale,
            "total_frames": total_frames,
            "detection_rate": round(rate, 2)
        })

        print(
            f"Scale: {scale}x | "
            f"Detection rate: {rate:.2f}%"
        )


OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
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
            "scale",
            "total_frames",
            "detection_rate"
        ]
    )

    writer.writeheader()
    writer.writerows(results_list)

print("\nResizing experiment completed!")
print("Results saved to:", OUTPUT_PATH)
