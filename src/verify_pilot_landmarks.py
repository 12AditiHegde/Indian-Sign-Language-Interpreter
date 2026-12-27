
import numpy as np
from pathlib import Path

PILOT_PATH = Path("outputs/landmarks_pilot")

print("PILOT LANDMARK VERIFICATION")
print("---------------------------")

total_files = 0
valid_files = 0
invalid_files = 0

for class_folder in sorted(PILOT_PATH.iterdir()):

    if not class_folder.is_dir():
        continue

    for file_path in sorted(class_folder.glob("*.npy")):

        total_files += 1

        try:
            data = np.load(
                file_path,
                allow_pickle=False
            )

            if data.ndim != 4:
                print("Wrong dimensions:", file_path.name)
                invalid_files += 1
                continue

            if data.shape[1:] != (2, 21, 3):
                print("Wrong shape:", file_path.name)
                invalid_files += 1
                continue

            if data.shape[0] == 0:
                print("Empty file:", file_path.name)
                invalid_files += 1
                continue

            if not np.isfinite(data).all():
                print("Invalid values:", file_path.name)
                invalid_files += 1
                continue

            valid_files += 1

            print(
                file_path.name,
                "| Shape:", data.shape,
                "| Valid"
            )

        except Exception as error:

            print("Could not read:", file_path.name, error)
            invalid_files += 1


print("\n========== FINAL REPORT ==========")
print("Total files:", total_files)
print("Valid files:", valid_files)
print("Invalid files:", invalid_files)

print("\nVerification completed!")
