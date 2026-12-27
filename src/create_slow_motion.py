
import os
import cv2

DATASET_PATH = "data/raw/isl-isolated-40words"

VIDEO_NAME = "please__ISL500__00309__Please__000001.mp4"

OUTPUT_DIR = "outputs/slow_motion"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "please_00309_slow_motion.mp4"
)

# Find original video
video_path = None

for root, dirs, files in os.walk(DATASET_PATH):
    if VIDEO_NAME in files:
        video_path = os.path.join(root, VIDEO_NAME)
        break

if video_path is None:
    print("ERROR: Original video not found!")
    raise SystemExit

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Could not open video!")
    raise SystemExit

original_fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Half the original FPS = half-speed playback
slow_fps = original_fps * 0.5

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    slow_fps,
    (width, height)
)

frame_count = 0

while True:
    success, frame = cap.read()

    if not success:
        break

    writer.write(frame)
    frame_count += 1

cap.release()
writer.release()

print("\nSLOW MOTION VIDEO CREATED")
print("Original FPS:", original_fps)
print("Slow motion FPS:", slow_fps)
print("Frames:", frame_count)
print("Output:", OUTPUT_PATH)
