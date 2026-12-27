from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

SELECTED_DIR = PROJECT_DIR / "data" / "selected_20_words"
ORIGINAL_DIR = PROJECT_DIR / "outputs" / "landmarks_v2"

matched = 0
missing = 0
different = 0

for word_folder in sorted(SELECTED_DIR.iterdir()):
    if not word_folder.is_dir():
        continue

    for selected_file in word_folder.glob("*.npy"):
        original_file = ORIGINAL_DIR / word_folder.name / selected_file.name

        if not original_file.exists():
            missing += 1
            print("MISSING:", selected_file.name)
            continue

        selected = np.load(selected_file)
        original = np.load(original_file)

        if np.array_equal(selected, original):
            matched += 1
        else:
            different += 1
            print("DIFFERENT:", selected_file.name)

print("\n--- VERIFICATION RESULTS ---")
print("Identical files:", matched)
print("Missing original files:", missing)
print("Different files:", different)