
import os
import cv2

DATASET_PATH = "data/raw/isl-isolated-40words"

VIDEO_NAME = (
    "please__ISL500__00471__Please__session124__clip001.mp4"
)

OUTPUT_DIR = "outputs/comparison_frames"

os.makedirs(OUTPUT_DIR, exist_ok=True)

video_path = None

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        video_path = os.path.join(root, VIDEO_NAME)
        break

if video_path is None:
    print("ERROR: Video not found!")
    raise SystemExit

cap = cv2.VideoCapture(video_path)

frames_to_extract = [30, 67, 120]

for frame_number in frames_to_extract:

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)

    success, frame = cap.read()

    if success:
        output_path = os.path.join(
            OUTPUT_DIR,
            f"frame_{frame_number}.jpg"
        )

        cv2.imwrite(output_path, frame)

        print("Saved:", output_path)

    else:
        print("Could not read frame:", frame_number)

cap.release()

print("\nFRAME EXTRACTION COMPLETED")