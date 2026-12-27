
import csv
import numpy as np
from pathlib import Path

landmarks_path = Path("outputs/landmarks_v2")
video_results = []

for class_folder in sorted(landmarks_path.iterdir()):
    if not class_folder.is_dir():
        continue

    for file_path in sorted(class_folder.glob("*.npy")):
        data = np.load(file_path)

        detected_hands = np.any(data != 0, axis=(2, 3))
        hands_per_frame = np.sum(detected_hands, axis=1)

        total_frames = len(data)
        detected_frames = int(np.sum(hands_per_frame > 0))

        percentage = detected_frames / total_frames * 100

        video_results.append({
            "class": class_folder.name,
            "filename": file_path.name,
            "total_frames": total_frames,
            "detected_frames": detected_frames,
            "detection_percentage": round(percentage, 2)
        })

video_results.sort(key=lambda x: x["detection_percentage"])

print("\nV2 HAND DETECTION QUALITY REPORT")
print("=" * 65)
print("Total videos analyzed:", len(video_results))

print("\nLOWEST 20 DETECTION VIDEOS")
print("-" * 65)

for result in video_results[:20]:
    print(
        f"{result['class']:12} | "
        f"{result['detection_percentage']:6.2f}% | "
        f"{result['detected_frames']}/{result['total_frames']} | "
        f"{result['filename']}"
    )

excellent = sum(r["detection_percentage"] >= 80 for r in video_results)
moderate = sum(50 <= r["detection_percentage"] < 80 for r in video_results)
poor = sum(r["detection_percentage"] < 50 for r in video_results)

print("\nQUALITY SUMMARY")
print("Good (80% or above):", excellent)
print("Moderate (50%-79.99%):", moderate)
print("Poor (below 50%):", poor)

report_path = Path("data/processed/hand_detection_report_v2.csv")

with open(report_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=video_results[0].keys())
    writer.writeheader()
    writer.writerows(video_results)

print("\nReport saved to:", report_path)
