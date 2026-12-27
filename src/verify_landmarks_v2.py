
import numpy as np
import pandas as pd
from pathlib import Path

LANDMARK_PATH = Path("outputs/landmarks_v2")
REPORT_PATH = Path("data/processed/landmark_verification_v2.csv")

files = sorted(LANDMARK_PATH.glob("*/*.npy"))

valid_files = 0
invalid_files = 0
files_with_no_hands = 0

total_frames = 0
frames_with_no_hands = 0
frames_with_one_hand = 0
frames_with_two_hands = 0

report = []

print("\n========== V2 LANDMARK VERIFICATION ==========\n")

for file in files:
    try:
        data = np.load(file)

        if (
            data.ndim != 4
            or data.shape[1:] != (2, 21, 3)
            or data.shape[0] == 0
            or not np.isfinite(data).all()
        ):
            invalid_files += 1
            status = "Invalid"
            frame_count = 0
            detected_frames = 0
            detection_rate = 0

        else:
            valid_files += 1
            status = "Valid"

            detected = np.any(data != 0, axis=(2, 3))
            hands_per_frame = detected.sum(axis=1)

            frame_count = len(data)
            no_hands = int(np.sum(hands_per_frame == 0))
            one_hand = int(np.sum(hands_per_frame == 1))
            two_hands = int(np.sum(hands_per_frame == 2))

            detected_frames = one_hand + two_hands
            detection_rate = detected_frames / frame_count * 100

            if detected_frames == 0:
                files_with_no_hands += 1

            total_frames += frame_count
            frames_with_no_hands += no_hands
            frames_with_one_hand += one_hand
            frames_with_two_hands += two_hands

        report.append({
            "class": file.parent.name,
            "filename": file.name,
            "status": status,
            "frames": frame_count,
            "detected_frames": detected_frames,
            "detection_rate": round(detection_rate, 2)
        })

    except Exception as error:
        invalid_files += 1
        report.append({
            "class": file.parent.name,
            "filename": file.name,
            "status": f"Error: {error}",
            "frames": 0,
            "detected_frames": 0,
            "detection_rate": 0
        })

detected_total = frames_with_one_hand + frames_with_two_hands

overall_rate = (
    detected_total / total_frames * 100
    if total_frames else 0
)

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(report).to_csv(REPORT_PATH, index=False)

print("Total files:", len(files))
print("Valid files:", valid_files)
print("Invalid files:", invalid_files)
print("Files with no detected hands:", files_with_no_hands)
print("Total frames:", total_frames)
print("Frames with no hands:", frames_with_no_hands)
print("Frames with one hand:", frames_with_one_hand)
print("Frames with two hands:", frames_with_two_hands)
print("Frames with detected hands:", detected_total)
print(f"Overall detection rate: {overall_rate:.2f}%")
print("\nReport saved to:", REPORT_PATH)
print("\n========== VERIFICATION COMPLETED ==========")
