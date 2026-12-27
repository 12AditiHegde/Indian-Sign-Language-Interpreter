from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "selected_20_words"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def longest_detection_run(detected_frames):
    """Find the longest continuous run of detected frames."""

    longest = 0
    current = 0

    for detected in detected_frames:

        if detected:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    return longest


def analyze_video(file_path):

    landmarks = np.load(file_path)

    total_frames = len(landmarks)

    if total_frames == 0:
        return None

    # Check whether each hand has detected landmarks
    detected_hands = np.any(
        landmarks != 0,
        axis=(2, 3)
    )

    # A frame is detected if at least one hand is detected
    detected_frames = np.any(
        detected_hands,
        axis=1
    )

    detected_count = int(np.sum(detected_frames))

    detection_rate = (
        detected_count / total_frames
    ) * 100

    longest_run = longest_detection_run(detected_frames)

    if detection_rate >= 70:
        quality = "Good"
    elif detection_rate >= 40:
        quality = "Moderate"
    else:
        quality = "Poor"

    return {
        "Class": file_path.parent.name,
        "Filename": file_path.name,
        "Total Frames": total_frames,
        "Detected Frames": detected_count,
        "Missing Frames": total_frames - detected_count,
        "Detection Rate (%)": round(detection_rate, 2),
        "Longest Continuous Detection": longest_run,
        "Quality": quality
    }


def main():

    results = []

    print("Analyzing individual videos...\n")

    for word_folder in sorted(DATA_DIR.iterdir()):

        if not word_folder.is_dir():
            continue

        files = sorted(word_folder.glob("*.npy"))

        for file_path in files:

            result = analyze_video(file_path)

            if result is not None:
                results.append(result)

    df = pd.DataFrame(results)

    # Sort by lowest detection rate first
    df = df.sort_values(
        by="Detection Rate (%)",
        ascending=True
    )

    output_file = OUTPUT_DIR / "individual_video_quality.csv"

    df.to_csv(output_file, index=False)

    print("\n========== ANALYSIS SUMMARY ==========")

    print("Total videos:", len(df))

    print("\nQuality distribution:")
    print(df["Quality"].value_counts())

    print("\n========== 20 LOWEST DETECTION VIDEOS ==========")

    print(
        df.head(20).to_string(index=False)
    )

    print("\n========== REPORT SAVED ==========")

    print(output_file)


if __name__ == "__main__":
    main()
