
import cv2
from pathlib import Path

dataset_path = Path("data/raw/isl-isolated-40words")

failed_videos = [
    "friend__INCLUDE__00560__MVI_5146.mp4",
    "yes__CISLR__00034__MXmTYGHWvvE.mp4"
]

for video_name in failed_videos:
    print("\nLooking for:", video_name)

    matches = list(dataset_path.rglob(video_name))

    if not matches:
        print("Video not found!")
        continue

    video_path = matches[0]
    print("Opening:", video_path)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Could not open video!")
        continue

    while True:
        success, frame = cap.read()

        if not success:
            break

        cv2.imshow("Inspect Failed Video - Press Q for next video", frame)

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

print("\nFinished inspecting both videos!")
