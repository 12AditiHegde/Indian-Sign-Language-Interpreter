
from pathlib import Path

# Location of our downloaded dataset
dataset_path = Path("data/raw/isl-isolated-40words")

# Check whether the dataset folder exists
if not dataset_path.exists():
    print("Dataset folder not found!")
else:
    total_videos = 0
    total_json = 0
    total_classes = 0

    print("ISL DATASET INSPECTION")
    print("----------------------")

    # Check each class folder
    for class_folder in sorted(dataset_path.iterdir()):

        if not class_folder.is_dir() or class_folder.name == ".cache":
            continue

        videos = list(class_folder.rglob("*.mp4"))
        json_files = list(class_folder.rglob("*.json"))

        if videos:
            total_classes += 1
            total_videos += len(videos)
            total_json += len(json_files)

            print(
                f"{class_folder.name}: "
                f"{len(videos)} videos, {len(json_files)} JSON files"
            )

    print("\n----------------------")
    print("TOTAL CLASSES:", total_classes)
    print("TOTAL VIDEOS:", total_videos)
    print("TOTAL JSON FILES:", total_json)
