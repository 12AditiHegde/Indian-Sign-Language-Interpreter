from pathlib import Path
import numpy as np

try:
    from .preprocessing import normalize_video
except ImportError:
    from preprocessing import normalize_video

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_DIR / "data" / "selected_20_words"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "normalized_landmarks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    total_files = 0
    successful_files = 0
    failed_files = 0

    print("Starting landmark normalization...\n")

    for word_folder in sorted(INPUT_DIR.iterdir()):

        if not word_folder.is_dir():
            continue

        word = word_folder.name

        output_word_folder = OUTPUT_DIR / word
        output_word_folder.mkdir(parents=True, exist_ok=True)

        files = sorted(word_folder.glob("*.npy"))

        print(f"Processing {word}: {len(files)} videos")

        for file_path in files:

            total_files += 1

            try:

                landmarks = np.load(file_path)

                normalized = normalize_video(landmarks)

                if normalized.shape != (
                    len(landmarks), 2, 21, 6
                ):
                    raise ValueError("Unexpected output shape")

                if not np.isfinite(normalized).all():
                    raise ValueError("Invalid numerical values")

                output_path = output_word_folder / file_path.name

                np.save(output_path, normalized)

                successful_files += 1

            except Exception as error:

                failed_files += 1

                print(f"FAILED: {file_path.name}")
                print("Reason:", error)

    print("\n========== FINAL RESULTS ==========")

    print("Total files:", total_files)
    print("Successfully processed:", successful_files)
    print("Failed files:", failed_files)

    print("\nOutput folder:")
    print(OUTPUT_DIR)

    if successful_files == total_files:
        print("\nAll videos normalized successfully!")


if __name__ == "__main__":
    main()
