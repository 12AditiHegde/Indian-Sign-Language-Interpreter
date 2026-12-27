
import numpy as np
import csv
from pathlib import Path

# =====================================
# 1. DATASET LOCATIONS
# =====================================

landmarks_path = Path("outputs/landmarks")
report_path = Path("data/processed/landmark_quality_report.csv")

report_path.parent.mkdir(parents=True, exist_ok=True)

print("STARTING FULL LANDMARK QUALITY CHECK")
print("-------------------------------------")

# =====================================
# 2. COUNTERS
# =====================================

total_files = 0
valid_files = 0
invalid_files = 0
empty_files = 0
no_hand_files = 0
invalid_value_files = 0
wrong_shape_files = 0
unreadable_files = 0

total_classes = 0

all_results = []

# =====================================
# 3. CHECK CLASS FOLDERS
# =====================================

if not landmarks_path.exists():
    print("ERROR: Landmark folder not found!")
    raise SystemExit

for class_folder in sorted(landmarks_path.iterdir()):

    if not class_folder.is_dir():
        continue

    npy_files = sorted(class_folder.glob("*.npy"))

    if not npy_files:
        continue

    total_classes += 1

    print(f"\nChecking class: {class_folder.name}")

    for file_path in npy_files:

        total_files += 1

        try:
            data = np.load(file_path, allow_pickle=False)

            # Check shape
            if data.ndim != 4 or data.shape[1:] != (2, 21, 3):
                print("Wrong shape:", file_path.name)
                wrong_shape_files += 1
                invalid_files += 1
                continue

            total_frames = data.shape[0]

            # Check empty arrays
            if total_frames == 0:
                print("Empty file:", file_path.name)
                empty_files += 1
                invalid_files += 1
                continue

            # Check NaN and infinity
            if not np.isfinite(data).all():
                print("Invalid coordinates:", file_path.name)
                invalid_value_files += 1
                invalid_files += 1
                continue

            # Identify detected hands in every frame
            # Shape becomes: (frames, 2)
            detected_hands = np.any(
                data != 0,
                axis=(2, 3)
            )

            # Number of hands detected in each frame
            hands_per_frame = detected_hands.sum(axis=1)

            no_hand_frames = int(
                np.sum(hands_per_frame == 0)
            )

            one_hand_frames = int(
                np.sum(hands_per_frame == 1)
            )

            two_hand_frames = int(
                np.sum(hands_per_frame == 2)
            )

            detected_frames = (
                one_hand_frames + two_hand_frames
            )

            detection_rate = (
                detected_frames / total_frames
            ) * 100

            if detected_frames == 0:
                print("No hands detected:", file_path.name)
                no_hand_files += 1
                invalid_files += 1
            else:
                valid_files += 1

            # Save individual video results
            all_results.append({
                "class": class_folder.name,
                "filename": file_path.name,
                "total_frames": total_frames,
                "no_hand_frames": no_hand_frames,
                "one_hand_frames": one_hand_frames,
                "two_hand_frames": two_hand_frames,
                "detected_frames": detected_frames,
                "detection_rate": round(detection_rate, 2)
            })

        except Exception as error:
            print("Could not read:", file_path.name, error)
            unreadable_files += 1
            invalid_files += 1

# =====================================
# 4. SAVE CSV REPORT
# =====================================

fieldnames = [
    "class",
    "filename",
    "total_frames",
    "no_hand_frames",
    "one_hand_frames",
    "two_hand_frames",
    "detected_frames",
    "detection_rate"
]

with open(
    report_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(all_results)

# =====================================
# 5. FINAL REPORT
# =====================================

print("\n========== QUALITY REPORT ==========")

print("Total classes:", total_classes)
print("Total files:", total_files)
print("Valid files:", valid_files)
print("Invalid files:", invalid_files)

print("\nProblems:")
print("Empty files:", empty_files)
print("Files with no detected hands:", no_hand_files)
print("Files with invalid values:", invalid_value_files)
print("Files with wrong shapes:", wrong_shape_files)
print("Unreadable files:", unreadable_files)

# Overall frame statistics
if all_results:

    total_frames = sum(
        row["total_frames"] for row in all_results
    )

    no_hand_frames = sum(
        row["no_hand_frames"] for row in all_results
    )

    one_hand_frames = sum(
        row["one_hand_frames"] for row in all_results
    )

    two_hand_frames = sum(
        row["two_hand_frames"] for row in all_results
    )

    detected_frames = one_hand_frames + two_hand_frames

    overall_rate = (
        detected_frames / total_frames
    ) * 100

    print("\n========== FRAME STATISTICS ==========")

    print("Total frames:", total_frames)
    print("Frames with no hands:", no_hand_frames)
    print("Frames with one hand:", one_hand_frames)
    print("Frames with two hands:", two_hand_frames)
    print("Frames with detected hands:", detected_frames)

    print("Overall detection rate:", round(overall_rate, 2), "%")

print("\nCSV report saved to:", report_path)
print("\nQuality check completed!")
