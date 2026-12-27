
import cv2
from pathlib import Path

# Dataset folder
dataset_path = Path("data/raw/isl-isolated-40words")

# Three videos with very low hand detection
video_names = [
    "friend__INCLUDE__00561__MVI_5147.mp4",
    "water__CISLR__00010__5FSC6Og1RBQ_2.mp4",
    "okay__INCLUDE__00594__MVI_0095.mp4"
]

for video_name in video_names:

    print("\nSearching for:", video_name)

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

        cv2.imshow("Low Detection Video - Press Q for next", frame)

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

print("\nInspection completed!")
