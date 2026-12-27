
import os
import glob
import numpy as np

DATASET_PATH = "data/selected_20_words"

print("\nLOW-DETECTION VIDEO ANALYSIS")
print("=" * 75)

for class_name in sorted(os.listdir(DATASET_PATH)):

    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    results = []

    for file_path in glob.glob(
        os.path.join(class_path, "*.npy")
    ):
        landmarks = np.load(file_path)

        total_frames = len(landmarks)

        if total_frames == 0:
            continue

        detected = sum(
            np.any(frame != 0)
            for frame in landmarks
        )

        rate = detected / total_frames * 100

        results.append(
            (os.path.basename(file_path), rate)
        )

    results.sort(key=lambda x: x[1])

    if results:
        average = np.mean([r[1] for r in results])

        if average < 50:
            print(f"\nCLASS: {class_name}")
            print(f"Average detection: {average:.2f}%")
            print("Three lowest-detection videos:")

            for filename, rate in results[:3]:
                print(f"  {rate:6.2f}%  {filename}")

print("\nAnalysis complete.")
