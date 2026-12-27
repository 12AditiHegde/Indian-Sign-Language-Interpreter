
from pathlib import Path
import numpy as np
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "selected_20_words"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    records = []

    print("\n========== LSTM SEQUENCE INSPECTION ==========\n")

    # Check every selected word folder
    for word_folder in sorted(DATA_DIR.iterdir()):

        if not word_folder.is_dir():
            continue

        word = word_folder.name

        for file_path in word_folder.glob("*.npy"):

            try:
                landmarks = np.load(file_path)

                if landmarks.ndim != 4:
                    print(f"Invalid shape: {file_path.name} {landmarks.shape}")
                    continue

                frames = landmarks.shape[0]

                records.append({
                    "word": word,
                    "filename": file_path.name,
                    "frames": frames,
                    "shape": str(landmarks.shape)
                })

            except Exception as error:
                print(f"Error reading {file_path.name}: {error}")

    if not records:
        print("ERROR: No valid landmark files found.")
        return

    # Create DataFrame
    df = pd.DataFrame(records)

    # Save detailed report
    report_path = OUTPUT_DIR / "sequence_length_report.csv"
    df.to_csv(report_path, index=False)

    # Overall statistics
    print("TOTAL FILES:", len(df))
    print("\nOVERALL SEQUENCE LENGTH STATISTICS")

    print(df["frames"].describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95]
    ))

    print("\nSEQUENCE LENGTH BY WORD")

    summary = df.groupby("word")["frames"].agg(
        ["count", "min", "median", "max", "mean"]
    )

    print(summary.to_string())

    # Suggested sequence lengths
    print("\nPERCENTILE-BASED SEQUENCE LENGTHS")

    for percentile in [50, 75, 90, 95]:
        value = int(np.percentile(df["frames"], percentile))
        print(f"{percentile}th percentile: {value} frames")

    print("\nReport saved to:", report_path)
    print("\n========== INSPECTION COMPLETED ==========")


if __name__ == "__main__":
    main()
