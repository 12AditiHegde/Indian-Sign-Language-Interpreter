
import cv2
from pathlib import Path

# Select another word
word = "hello"

# Locate the word's folder
video_path = Path("data/raw/isl-isolated-40words") / word

# Find the first video
video_files = list(video_path.glob("*.mp4"))

if not video_files:
    print("No video found!")
else:
    video_file = video_files[0]
    print("Testing video:", video_file.name)

    cap = cv2.VideoCapture(str(video_file))

    if not cap.isOpened():
        print("Could not open video!")
    else:
        print("FPS:", cap.get(cv2.CAP_PROP_FPS))
        print("Total frames:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

        while True:
            success, frame = cap.read()

            if not success:
                break

            cv2.imshow("ISL Video - Hello", frame)

            if cv2.waitKey(30) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("Video test completed!")
