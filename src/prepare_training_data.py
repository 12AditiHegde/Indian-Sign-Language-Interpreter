
import csv
from pathlib import Path

landmarks_path = Path("outputs/landmarks")
exclusion_file = Path("data/processed/excluded_samples.csv")

# Read CSV and skip blank rows
with open(exclusion_file, "r", encoding="utf-8-sig", newline="") as file:
    rows = [
        row for row in csv.reader(file)
        if any(value.strip() for value in row)
    ]

if not rows:
    raise ValueError("The exclusion CSV is empty!")

headers = [value.strip() for value in rows[0]]

if "filename" not in headers:
    raise ValueError(f"Filename column not found. Headers: {headers}")

filename_index = headers.index("filename")

excluded_files = {
    row[filename_index].strip()
    for row in rows[1:]
    if len(row) > filename_index
}

print("Excluded files loaded:", len(excluded_files))

print("\nDATASET PREPARATION REPORT")
print("-" * 40)

total_classes = 0
total_usable = 0
total_excluded = 0

for class_folder in sorted(landmarks_path.iterdir()):
    if not class_folder.is_dir():
        continue

    total_classes += 1
    landmark_files = list(class_folder.glob("*.npy"))

    excluded_count = sum(
        1 for file in landmark_files
        if file.name in excluded_files
    )

    usable_count = len(landmark_files) - excluded_count

    total_usable += usable_count
    total_excluded += excluded_count

    print(
        f"{class_folder.name}: "
        f"{usable_count} usable, {excluded_count} excluded"
    )

print("\n========== FINAL REPORT ==========")
print("Total classes:", total_classes)
print("Usable landmark files:", total_usable)
print("Excluded landmark files:", total_excluded)
print("Total landmark files:", total_usable + total_excluded)
