
from pathlib import Path
import shutil

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Source and destination folders
SOURCE_DIR = PROJECT_DIR / "outputs" / "landmarks_v2"
DESTINATION_DIR = PROJECT_DIR / "data" / "selected_20_words"

# Finalized 20 selected signs
SELECTED_WORDS = [
    "hospital",
    "okay",
    "hello",
    "thank_you",
    "school",
    "friend",
    "market",
    "sister",
    "mother",
    "where",
    "tea",
    "drink",
    "father",
    "student",
    "please",
    "sit",
    "help",
    "yes",
    "today",
    "go"
]

# Exclude these two unsuitable samples
EXCLUDED_FILES = {
    "friend__INCLUDE__00560__MVI_5146.npy",
    "yes__CISLR__00034__MXmTYGHWvvE.npy"
}


def main():

    if not SOURCE_DIR.exists():
        print("ERROR: Source landmark folder not found!")
        return

    DESTINATION_DIR.mkdir(parents=True, exist_ok=True)

    total_copied = 0
    missing_classes = []

    print("\n========== SELECTING 20 ISL WORDS ==========\n")

    for word in SELECTED_WORDS:

        source_folder = SOURCE_DIR / word
        destination_folder = DESTINATION_DIR / word

        if not source_folder.exists():
            print(f"WARNING: Missing class folder: {word}")
            missing_classes.append(word)
            continue

        destination_folder.mkdir(parents=True, exist_ok=True)

        copied_count = 0

        for file_path in source_folder.glob("*.npy"):

            if file_path.name in EXCLUDED_FILES:
                print(f"Excluded: {file_path.name}")
                continue

            shutil.copy2(
                file_path,
                destination_folder / file_path.name
            )

            copied_count += 1
            total_copied += 1

        print(f"{word}: {copied_count} files copied")

    print("\n========== SUMMARY ==========")
    print(f"Selected words: {len(SELECTED_WORDS)}")
    print(f"Total files copied: {total_copied}")
    print(f"Missing classes: {missing_classes}")
    print(f"Destination: {DESTINATION_DIR}")
    print("Original V2 files have not been modified.")
    print("=============================")


if __name__ == "__main__":
    main()
