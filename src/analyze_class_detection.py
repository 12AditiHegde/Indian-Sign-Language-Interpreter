
import os
import glob
import numpy as np

DATASET_PATH = "data/selected_20_words"

print("\nCLASS-WISE HAND DETECTION ANALYSIS")
print("=" * 65)

class_results = []

for class_name in sorted(os.listdir(DATASET_PATH)):

    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    files = glob.glob(os.path.join(class_path, "*.npy"))

    total_frames = 0
    detected_frames = 0

    for file_path in files:
        landmarks = np.load(file_path)

        for frame in landmarks:
            total_frames += 1

            # Check whether at least one hand is detected
            if np.any(frame != 0):
                detected_frames += 1

    if total_frames == 0:
        continue

    detection_rate = (
        detected_frames / total_frames
    ) * 100

    class_results.append(
        (class_name, len(files), detection_rate)
    )

# Show weakest detection classes first
class_results.sort(key=lambda x: x[2])

print(
    f"{'WORD':<15} {'VIDEOS':<10} {'DETECTION RATE':<15}"
)
print("-" * 65)

for word, videos, rate in class_results:
    print(f"{word:<15} {videos:<10} {rate:.2f}%")

print("=" * 65)
