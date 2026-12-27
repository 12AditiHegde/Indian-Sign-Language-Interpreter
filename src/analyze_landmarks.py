
import csv
import numpy as np
from pathlib import Path

# Project paths
landmarks_path = Path("outputs/landmarks")
exclusion_file = Path("data/processed/excluded_samples.csv")

# Step 1: Read excluded filenames
with open(exclusion_file, "r", encoding="utf-8-sig", newline="") as file:
    rows = [
        row for row in csv.reader(file)
        if any(value.strip() for value in row)
    ]

if not rows:
    raise ValueError("Exclusion CSV is empty!")

headers = [value.strip() for value in rows[0]]

if "filename" not in headers:
    raise ValueError(f"Filename column missing. Found: {headers}")

filename_index = headers.index("filename")

excluded_files = {
    row[filename_index].strip()
    for row in rows[1:]
    if len(row) > filename_index
}

# Step 2: Initialize counters
all_frames = []
total_files = 0
files_with_hands = 0
files_with_two_hands = 0
no_hand_frames = 0
total_frames = 0

print("\nLANDMARK DATA ANALYSIS")
print("=" * 45)

# Step 3: Analyze landmark files
for class_folder in sorted(landmarks_path.iterdir()):

    if not class_folder.is_dir():
        continue

    for file_path in sorted(class_folder.glob("*.npy")):

        # Skip excluded samples
        if file_path.name in excluded_files:
            continue

        data = np.load(file_path)

        # Expected shape: (frames, 2, 21, 3)
        if data.ndim != 4 or data.shape[1:] != (2, 21, 3):
            print("Invalid shape:", file_path.name)
            continue

        total_files += 1

        frames = data.shape[0]
        total_frames += frames
        all_frames.append(frames)

        # Check whether each hand has any non-zero landmarks
        # Result shape: (frames, 2)
        detected_hands = np.any(data != 0, axis=(2, 3))

        # Number of detected hands in each frame
        hands_per_frame = np.sum(detected_hands, axis=1)

        # Count each video only once
        if np.any(hands_per_frame >= 1):
            files_with_hands += 1

        if np.any(hands_per_frame == 2):
            files_with_two_hands += 1

        # Count frames where neither hand was detected
        no_hand_frames += np.sum(hands_per_frame == 0)

# Step 4: Display report
print("\n========== ANALYSIS REPORT ==========")

print("Usable files analyzed:", total_files)
print("Total frames:", total_frames)

if all_frames:
    print("Minimum frames:", min(all_frames))
    print("Maximum frames:", max(all_frames))
    print("Average frames:", round(np.mean(all_frames), 2))

print("Files with at least one detected hand:", files_with_hands)
print("Files with two detected hands:", files_with_two_hands)
print("Frames with no detected hands:", no_hand_frames)

print("\nAnalysis completed!")