
import cv2
import mediapipe as mp
import numpy as np
import csv
from pathlib import Path

# =====================================
# 1. PATHS
# =====================================

DATASET_PATH = Path("data/raw/isl-isolated-40words")

OUTPUT_PATH = Path("outputs/landmarks_v2")

REPORT_PATH = Path(
    "data/processed/landmark_quality_report_v2.csv"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

# =====================================
# 2. MEDIAPIPE SETTINGS
# =====================================

mp_hands = mp.solutions.hands

DETECTION_CONFIDENCE = 0.3
TRACKING_CONFIDENCE = 0.3

# =====================================
# 3. PROCESS ONE VIDEO
# =====================================

def process_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Could not open:", video_path.name)
        return None

    all_frames = []

    try:
        # Fresh tracker for every video
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE
        ) as hands:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                # Keep original resolution
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb_frame)

                frame_data = np.zeros(
                    (2, 21, 3),
                    dtype=np.float32
                )

                if (
                    results.multi_hand_landmarks
                    and results.multi_handedness
                ):

                    for hand_landmarks, handedness in zip(
                        results.multi_hand_landmarks,
                        results.multi_handedness
                    ):

                        label = (
                            handedness.classification[0].label
                        )

                        # Same mapping as original pipeline
                        if label == "Left":
                            hand_index = 1
                        else:
                            hand_index = 0

                        for point_index, landmark in enumerate(
                            hand_landmarks.landmark
                        ):

                            frame_data[hand_index, point_index] = [
                                landmark.x,
                                landmark.y,
                                landmark.z
                            ]

                all_frames.append(frame_data)

    finally:
        cap.release()

    if not all_frames:
        return None

    return np.array(all_frames, dtype=np.float32)


# =====================================
# 4. FIND ALL VIDEOS
# =====================================

video_files = sorted(
    DATASET_PATH.glob("*/*.mp4")
)

print("FULL DATASET EXTRACTION")
print("-----------------------")
print("Videos found:", len(video_files))
print("Detection confidence:", DETECTION_CONFIDENCE)
print("Tracking confidence:", TRACKING_CONFIDENCE)

# =====================================
# 5. PROCESS ALL VIDEOS
# =====================================

successful = 0
failed = 0
report_rows = []

for index, video_path in enumerate(video_files, start=1):

    class_name = video_path.parent.name

    print(
        f"\n[{index}/{len(video_files)}] "
        f"Processing: {video_path.name}"
    )

    landmarks = process_video(video_path)

    if landmarks is None:

        print("Extraction failed!")
        failed += 1

        report_rows.append({
            "class": class_name,
            "filename": video_path.name,
            "total_frames": 0,
            "detected_frames": 0,
            "missing_frames": 0,
            "detection_rate": 0,
            "status": "Failed"
        })

        continue

    total_frames = len(landmarks)

    detected_frames = int(
        np.any(
            landmarks != 0,
            axis=(1, 2, 3)
        ).sum()
    )

    missing_frames = total_frames - detected_frames

    detection_rate = (
        detected_frames / total_frames
    ) * 100

    # Save in separate class folder
    class_output = OUTPUT_PATH / class_name
    class_output.mkdir(parents=True, exist_ok=True)

    output_file = (
        class_output / f"{video_path.stem}.npy"
    )

    np.save(output_file, landmarks)

    successful += 1

    report_rows.append({
        "class": class_name,
        "filename": video_path.name,
        "total_frames": total_frames,
        "detected_frames": detected_frames,
        "missing_frames": missing_frames,
        "detection_rate": round(detection_rate, 2),
        "status": "Success"
    })

    print("Shape:", landmarks.shape)
    print("Detection rate:", round(detection_rate, 2), "%")
    print("Saved:", output_file)


# =====================================
# 6. SAVE QUALITY REPORT
# =====================================

fieldnames = [
    "class",
    "filename",
    "total_frames",
    "detected_frames",
    "missing_frames",
    "detection_rate",
    "status"
]

with open(
    REPORT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(report_rows)


# =====================================
# 7. FINAL REPORT
# =====================================

print("\n========== EXTRACTION SUMMARY ==========")

print("Total videos:", len(video_files))
print("Successfully processed:", successful)
print("Failed videos:", failed)

print("\nLandmark output:", OUTPUT_PATH)
print("Quality report:", REPORT_PATH)

print("\nFULL DATASET EXTRACTION COMPLETED!")
