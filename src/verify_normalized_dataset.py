from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

ORIGINAL_DIR = PROJECT_DIR / "data" / "selected_20_words"
NORMALIZED_DIR = PROJECT_DIR / "outputs" / "normalized_landmarks"

total = 0
correct_shapes = 0
invalid_values = 0
missing_files = 0
incorrect_missing_hands = 0

for word_folder in sorted(ORIGINAL_DIR.iterdir()):

    if not word_folder.is_dir():
        continue

    for original_file in word_folder.glob("*.npy"):

        total += 1

        normalized_file = (
            NORMALIZED_DIR / word_folder.name / original_file.name
        )

        if not normalized_file.exists():
            missing_files += 1
            print("MISSING:", original_file.name)
            continue

        original = np.load(original_file)
        normalized = np.load(normalized_file)

        # Check output shape
        expected_shape = (len(original), 2, 21, 6)

        if normalized.shape == expected_shape:
            correct_shapes += 1
        else:
            print("INCORRECT SHAPE:", original_file.name)

        # Check invalid numerical values
        if not np.isfinite(normalized).all():
            invalid_values += 1
            print("INVALID VALUES:", original_file.name)

        # Check missing hands separately
        missing_mask = np.all(original == 0, axis=(2, 3))

        if not np.all(normalized[missing_mask] == 0):
            incorrect_missing_hands += 1
            print("MISSING HAND ERROR:", original_file.name)


print("\n========== VERIFICATION RESULTS ==========")

print("Total original videos:", total)
print("Correct output shapes:", correct_shapes)
print("Missing normalized files:", missing_files)
print("Files with invalid values:", invalid_values)
print("Incorrect missing-hand handling:", incorrect_missing_hands)

if (
    total == 450
    and correct_shapes == 450
    and missing_files == 0
    and invalid_values == 0
    and incorrect_missing_hands == 0
):
    print("\nDATASET VERIFICATION SUCCESSFUL!")

else:
    print("\nPLEASE CHECK THE DATASET.")


