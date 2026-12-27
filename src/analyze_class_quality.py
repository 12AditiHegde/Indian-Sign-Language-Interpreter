from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "selected_20_words"

OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

GOOD_THRESHOLD = 70
MODERATE_THRESHOLD = 40


def analyze_video(file_path):

    landmarks = np.load(file_path)

    total_frames = len(landmarks)

    if total_frames == 0:
        return 0.0

    # A frame is detected if at least one hand has landmarks
    detected_frames = np.any(
        np.any(landmarks != 0, axis=(2, 3)),
        axis=1
    )

    detection_rate = (
        np.sum(detected_frames) / total_frames
    ) * 100

    return detection_rate


def main():

    results = []

    print("Starting class quality analysis...\n")

    for word_folder in sorted(DATA_DIR.iterdir()):

        if not word_folder.is_dir():
            continue

        word = word_folder.name

        files = sorted(word_folder.glob("*.npy"))

        detection_rates = []

        for file_path in files:

            rate = analyze_video(file_path)

            detection_rates.append(rate)

        if not detection_rates:
            continue

        average_rate = np.mean(detection_rates)

        good = sum(
            rate >= GOOD_THRESHOLD
            for rate in detection_rates
        )

        moderate = sum(
            MODERATE_THRESHOLD <= rate < GOOD_THRESHOLD
            for rate in detection_rates
        )

        poor = sum(
            rate < MODERATE_THRESHOLD
            for rate in detection_rates
        )

        results.append({
            "Class": word,
            "Total Videos": len(files),
            "Average Detection (%)": round(average_rate, 2),
            "Good Videos": good,
            "Moderate Videos": moderate,
            "Poor Videos": poor
        })

    df = pd.DataFrame(results)

    print("\n========== CLASS QUALITY REPORT ==========\n")

    print(df.to_string(index=False))

    output_file = OUTPUT_DIR / "class_quality_report.csv"

    df.to_csv(output_file, index=False)

    print("\n========== OVERALL SUMMARY ==========")

    print("Total classes:", len(df))
    print("Total videos:", df["Total Videos"].sum())
    print("Good videos:", df["Good Videos"].sum())
    print("Moderate videos:", df["Moderate Videos"].sum())
    print("Poor videos:", df["Poor Videos"].sum())

    print("\nReport saved at:")
    print(output_file)


if __name__ == "__main__":
    main()
