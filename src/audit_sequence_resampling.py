
from pathlib import Path
import numpy as np

DATA_DIR = Path("data/selected_20_words")
SEQUENCE_LENGTH = 160

print("\nSEQUENCE RESAMPLING AUDIT")
print("=" * 65)

total_videos = 0
videos_with_duplicates = 0
total_original_frames = 0
total_selected_frames = 0

for word_folder in sorted(DATA_DIR.iterdir()):
    if not word_folder.is_dir():
        continue

    for file_path in sorted(word_folder.glob("*.npy")):
        landmarks = np.load(file_path)
        original_frames = len(landmarks)

        if original_frames == 0:
            continue

        indices = np.linspace(
            0,
            original_frames - 1,
            SEQUENCE_LENGTH
        ).astype(int)

        unique_frames = len(np.unique(indices))
        duplicates = SEQUENCE_LENGTH - unique_frames

        total_videos += 1
        total_original_frames += original_frames
        total_selected_frames += unique_frames

        if duplicates > 0:
            videos_with_duplicates += 1

        print(
            f"{word_folder.name:12} | "
            f"Original: {original_frames:3} | "
            f"Unique: {unique_frames:3} | "
            f"Repeated: {duplicates:3}"
        )

print("\n========== SUMMARY ==========")
print("Total videos:", total_videos)
print("Videos with repeated frames:", videos_with_duplicates)
print("Total original frames:", total_original_frames)
print("Total unique selected frames:", total_selected_frames)
print(
    "Repeated-frame percentage:",
    round(
        (total_videos * SEQUENCE_LENGTH - total_selected_frames)
        / (total_videos * SEQUENCE_LENGTH) * 100,
        2
    ),
    "%"
)

print("\nAudit completed!")
