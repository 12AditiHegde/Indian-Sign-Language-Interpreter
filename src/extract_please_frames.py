
import os
import cv2

DATASET_PATH = "data/raw/isl-isolated-40words"

VIDEO_NAME = "please__ISL500__00309__Please__000001.mp4"

OUTPUT_DIR = "outputs/please_motion_frames"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Find the video
video_path = None

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        video_path = os.path.join(root, VIDEO_NAME)
        break

if video_path is None:
    print("ERROR: Video not found!")
    raise SystemExit

cap = cv2.VideoCapture(video_path)

start_frame = 51
end_frame = 60

frame_number = 0
saved_count = 0

while True:
    success, frame = cap.read()

    if not success:
        break

    frame_number += 1

    if start_frame <= frame_number <= end_frame:

        output_path = os.path.join(
            OUTPUT_DIR,
            f"frame_{frame_number}.jpg"
        )

        cv2.imwrite(output_path, frame)

        saved_count += 1
        print(f"Saved frame {frame_number}")

    if frame_number >= end_frame:
        break

cap.release()

print("\nFRAME EXTRACTION COMPLETED")
print("Total frames saved:", saved_count)
print("Output folder:", OUTPUT_DIR)
