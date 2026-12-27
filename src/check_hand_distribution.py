
import numpy as np
from pathlib import Path

dataset_path = Path("data/selected_20_words")

left_detected = 0
right_detected = 0
both_detected = 0
neither_detected = 0
total_frames = 0

for class_folder in dataset_path.iterdir():
    if not class_folder.is_dir():
        continue

    for file in class_folder.glob("*.npy"):
        landmarks = np.load(file)

        # Shape: frames, 2 hands, 21 landmarks, 3 coordinates
        left = np.any(landmarks[:, 0, :, :] != 0, axis=(1, 2))
        right = np.any(landmarks[:, 1, :, :] != 0, axis=(1, 2))

        left_detected += np.sum(left)
        right_detected += np.sum(right)
        both_detected += np.sum(left & right)
        neither_detected += np.sum(~left & ~right)

        total_frames += len(landmarks)

print("\nHAND DETECTION DISTRIBUTION")
print("=" * 45)
print("Total frames:", total_frames)
print("First hand detected:", left_detected)
print("Second hand detected:", right_detected)
print("Both hands detected:", both_detected)
print("Neither hand detected:", neither_detected)

print("\nDetection percentages:")
print("First hand:", round(left_detected / total_frames * 100, 2), "%")
print("Second hand:", round(right_detected / total_frames * 100, 2), "%")
print("Both hands:", round(both_detected / total_frames * 100, 2), "%")
print("=" * 45)
