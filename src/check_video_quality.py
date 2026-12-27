
import numpy as np
from pathlib import Path

DATASET_PATH = Path("data/selected_20_words")

print("\nVIDEO QUALITY DISTRIBUTION")
print("=" * 65)
print(f"{'Class':<15} {'Good':<10} {'Moderate':<12} {'Poor':<10}")
print("-" * 65)

for class_folder in sorted(DATASET_PATH.iterdir()):
    if not class_folder.is_dir():
        continue

    good = moderate = poor = 0

    for file in class_folder.glob("*.npy"):
        landmarks = np.load(file)
        detected = np.any(landmarks != 0, axis=(1, 2, 3))
        rate = np.mean(detected) * 100

        if rate >= 70:
            good += 1
        elif rate >= 40:
            moderate += 1
        else:
            poor += 1

    print(
        f"{class_folder.name:<15} "
        f"{good:<10} {moderate:<12} {poor:<10}"
    )

print("=" * 65)
print("Good: >=70% | Moderate: 40–69.99% | Poor: <40%")
