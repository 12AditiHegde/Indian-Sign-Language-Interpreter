from pathlib import Path
import cv2
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

REPORT_FILE = PROJECT_DIR / "outputs" / "individual_video_quality.csv"

VIDEO_DIR = PROJECT_DIR / "data" / "raw" / "isl-isolated-40words"


def main():

    df = pd.read_csv(REPORT_FILE)

    # Select the lowest detection video
    row = df.iloc[0]

    word = row["Class"]
    filename = Path(row["Filename"]).with_suffix(".mp4").name

    video_path = VIDEO_DIR / word / filename

    print("Selected class:", word)
    print("Video:", filename)
    print("Detection rate:", row["Detection Rate (%)"], "%")
    print("Detected frames:", row["Detected Frames"])
    print("Longest continuous detection:", row["Longest Continuous Detection"])

    if not video_path.exists():
        print("\nVideo not found:", video_path)
        return

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Unable to open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    print("\nPlaying original video...")
    print("Press Q to close the video.")

    while True:

        success, frame = cap.read()

        if not success:
            break

        cv2.putText(
            frame,
            f"Class: {word}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Low Quality Video Review", frame)

        delay = max(1, int(1000 / fps)) if fps > 0 else 33

        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
