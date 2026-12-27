
import numpy as np
from pathlib import Path

DATASET_PATH = Path("data/selected_20_words")

print("\nSELECTED DATASET QUALITY REPORT")
print("=" * 65)
print(f"{'Class':<15} {'Videos':<10} {'Avg Detection':<18}")
print("-" * 65)

for class_folder in sorted(DATASET_PATH.iterdir()):
    if not class_folder.is_dir():
        continue

    files = list(class_folder.glob("*.npy"))
    detection_rates = []

    for file in files:
        landmarks = np.load(file)

        # A frame is detected if at least one landmark
        # contains a non-zero coordinate.
        detected = np.any(landmarks != 0, axis=(1, 2, 3))
        rate = np.mean(detected) * 100
        detection_rates.append(rate)

    average = np.mean(detection_rates) if detection_rates else 0

    print(
        f"{class_folder.name:<15} "
        f"{len(files):<10} "
        f"{average:.2f}%"
    )

print("=" * 65)
print("Dataset quality check completed!")
