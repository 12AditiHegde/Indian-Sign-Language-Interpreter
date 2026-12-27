
import numpy as np
from pathlib import Path

filename = "okay__INCLUDE__00594__MVI_0095.npy"

folders = [
    Path("outputs/landmarks"),
    Path("outputs/landmarks_v2")
]

for folder in folders:
    file_path = folder / "okay" / filename

    print("\n" + "=" * 50)
    print("Folder:", folder)

    if not file_path.exists():
        print("File not found!")
        continue

    data = np.load(file_path)

    detected_hands = np.any(data != 0, axis=(2, 3))
    hands_per_frame = np.sum(detected_hands, axis=1)

    total_frames = len(data)
    detected_frames = np.sum(hands_per_frame > 0)

    percentage = detected_frames / total_frames * 100

    print("Shape:", data.shape)
    print("Total frames:", total_frames)
    print("Detected frames:", detected_frames)
    print(f"Detection percentage: {percentage:.2f}%")

print("\nComparison completed!")
