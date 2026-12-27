
import numpy as np
from pathlib import Path

dataset_path = Path("data/selected_20_words")

total_videos = 0
total_nan = 0
total_inf = 0
total_zero_frames = 0
total_frames = 0

all_values = []

for class_folder in sorted(dataset_path.iterdir()):
    if not class_folder.is_dir():
        continue

    for file in class_folder.glob("*.npy"):
        landmarks = np.load(file)
        total_videos += 1
        total_frames += landmarks.shape[0]

        total_nan += np.isnan(landmarks).sum()
        total_inf += np.isinf(landmarks).sum()

        zero_frames = np.all(landmarks == 0, axis=(1, 2, 3))
        total_zero_frames += np.sum(zero_frames)

        valid_values = landmarks[np.isfinite(landmarks)]
        if valid_values.size:
            all_values.append(valid_values)

all_values = np.concatenate(all_values)

print("\nLANDMARK INTEGRITY REPORT")
print("=" * 45)
print("Total videos:", total_videos)
print("Total frames:", total_frames)
print("NaN values:", total_nan)
print("Infinite values:", total_inf)
print("Completely zero frames:", total_zero_frames)
print("Minimum coordinate:", np.min(all_values))
print("Maximum coordinate:", np.max(all_values))
print("Mean coordinate:", np.mean(all_values))
print("Standard deviation:", np.std(all_values))
print("=" * 45)
print("Integrity check completed!")
