from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "selected_20_words"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_video(file_path):

    landmarks = np.load(file_path)

    total_frames = len(landmarks)

    if total_frames == 0:
        return None

    # Detect whether each hand has landmarks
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

    # Find the longest continuous detection segment
    longest_run = 0
    current_run = 0
    best_start = -1
    best_end = -1
    current_start = -1

    for index, detected in enumerate(detected_frames):

        if detected:

            if current_run == 0:
                current_start = index

            current_run += 1

            if current_run > longest_run:

                longest_run = current_run
                best_start = current_start
                best_end = index

        else:
            current_run = 0

    detection_rate = (
        detected_count / total_frames
    ) * 100

    longest_segment_percentage = (
        longest_run / total_frames
    ) * 100

    return {
        "Class": file_path.parent.name,
        "Filename": file_path.name,
        "Total Frames": total_frames,
        "Detected Frames": detected_count,
        "Detection Rate (%)": round(detection_rate, 2),
        "Longest Segment Frames": longest_run,
        "Segment Start Frame": best_start + 1 if best_start >= 0 else 0,
        "Segment End Frame": best_end + 1 if best_end >= 0 else 0,
        "Segment Coverage (%)": round(longest_segment_percentage, 2)
    }


def main():

    results = []

    print("Analyzing active signing segments...\n")

    for word_folder in sorted(DATA_DIR.iterdir()):

        if not word_folder.is_dir():
            continue

        files = sorted(word_folder.glob("*.npy"))

        for file_path in files:

            result = analyze_video(file_path)

            if result is not None:
                results.append(result)

    df = pd.DataFrame(results)

    # Sort by longest continuous detection segment
    df = df.sort_values(
        by="Longest Segment Frames",
        ascending=False
    )

    output_file = OUTPUT_DIR / "active_segment_report.csv"

    df.to_csv(output_file, index=False)

    print("========== ANALYSIS SUMMARY ==========")

    print("Total videos:", len(df))

    print(
        "Average longest segment:",
        round(df["Longest Segment Frames"].mean(), 2),
        "frames"
    )

    print(
        "Average segment coverage:",
        round(df["Segment Coverage (%)"].mean(), 2),
        "%"
    )

    print("\n========== 20 LONGEST DETECTION SEGMENTS ==========")

    print(
        df.head(20).to_string(index=False)
    )

    print("\n========== 20 SHORTEST DETECTION SEGMENTS ==========")

    print(
        df.tail(20).to_string(index=False)
    )

    print("\nReport saved at:")
    print(output_file)


if __name__ == "__main__":
    main()
