
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "selected_20_words"

print("\n===== LANDMARK QUALITY REPORT =====\n")

for folder in sorted(DATA_DIR.iterdir()):

    if not folder.is_dir():
        continue

    detected_percentages = []

    for file_path in folder.glob("*.npy"):

        landmarks = np.load(file_path)

        # A frame is detected if at least one hand has landmarks
        # that are not all zero.
        detected = np.any(landmarks != 0, axis=(1, 2, 3))

        percentage = np.mean(detected) * 100
        detected_percentages.append(percentage)

    if detected_percentages:
        print(
            f"{folder.name:12} | "
            f"Videos: {len(detected_percentages):2} | "
            f"Average detection: "
            f"{np.mean(detected_percentages):.2f}%"
        )

print("\n===== REPORT COMPLETED =====")
