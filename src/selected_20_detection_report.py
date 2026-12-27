
import numpy as np
from pathlib import Path

landmarks_path = Path("data/selected_20_words")

print("\nSELECTED 20 SIGNS - V2 DETECTION REPORT")
print("=" * 65)

for class_folder in sorted(landmarks_path.iterdir()):
    if not class_folder.is_dir():
        continue

    files = list(class_folder.glob("*.npy"))

    total_videos = 0
    total_frames = 0
    detected_frames = 0

    for file_path in files:
        data = np.load(file_path)

        detected_hands = np.any(data != 0, axis=(2, 3))
        hands_per_frame = np.sum(detected_hands, axis=1)

        total_videos += 1
        total_frames += len(data)
        detected_frames += int(np.sum(hands_per_frame > 0))

    percentage = (
        detected_frames / total_frames * 100
        if total_frames else 0
    )

    print(
        f"{class_folder.name:12} | "
        f"Videos: {total_videos:3} | "
        f"Detection: {percentage:6.2f}%"
    )

print("\nReport completed!")
