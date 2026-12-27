"""Curate a clean 10-class landmark subset from outputs/landmarks_v2.

Copies the 10 target gesture classes into data/selected_10_words while
preserving all existing raw, v2, and 20-class files untouched, and excludes
the documented unusable samples.
"""

import csv
import json
import shutil
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw" / "isl-isolated-40words"
SOURCE_DIR = PROJECT_DIR / "outputs" / "landmarks_v2"
DEST_DIR = PROJECT_DIR / "data" / "selected_10_words"
EXCLUDED_CSV = PROJECT_DIR / "data" / "processed" / "excluded_samples.csv"
REPORT_DIR = PROJECT_DIR / "outputs" / "quality_10class"

TARGET_CLASSES = [
    "hello",
    "thank_you",
    "okay",
    "hospital",
    "school",
    "sit",
    "friend",
    "market",
    "yes",
    "help",
]

DOCUMENTED_EXCLUDED = {
    "friend__INCLUDE__00560__MVI_5146.npy": (
        "Hands are interlocked; landmarks are not reliably visible"
    ),
    "yes__CISLR__00034__MXmTYGHWvvE.npy": (
        "Only head nodding; no hand gestures"
    ),
}


def load_excluded_samples():
    """Load documented excluded filenames and reasons."""
    excluded = dict(DOCUMENTED_EXCLUDED)
    if EXCLUDED_CSV.exists():
        with open(EXCLUDED_CSV, "r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                filename = (row.get("filename") or "").strip()
                reason = (row.get("reason") or "").strip()
                if filename:
                    excluded[filename] = reason or excluded.get(filename, "Excluded")
    return excluded


def validate_landmark_array(file_path):
    """Validate shape, dtype, and finiteness of a landmark .npy file."""
    landmarks = np.load(file_path)
    if landmarks.ndim != 4 or landmarks.shape[1:] != (2, 21, 3):
        raise ValueError(
            f"Unexpected shape {landmarks.shape} in {file_path.name}"
        )
    if len(landmarks) == 0:
        raise ValueError(f"Empty sequence in {file_path.name}")
    if not np.isfinite(landmarks).all():
        raise ValueError(f"Non-finite values in {file_path.name}")
    return landmarks.shape


def curate_dataset():
    """Copy verified landmark files for the 10 target classes."""
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"Source directory not found: {SOURCE_DIR}")

    excluded = load_excluded_samples()
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "source_dir": str(SOURCE_DIR),
        "destination_dir": str(DEST_DIR),
        "classes": {},
        "excluded_files": [],
        "total_raw_videos": 0,
        "total_source_landmarks": 0,
        "total_curated_landmarks": 0,
    }

    for class_name in TARGET_CLASSES:
        raw_class_dir = RAW_DIR / class_name
        src_class_dir = SOURCE_DIR / class_name
        dst_class_dir = DEST_DIR / class_name

        if not src_class_dir.exists():
            raise FileNotFoundError(
                f"Missing v2 landmark folder for class '{class_name}': {src_class_dir}"
            )

        dst_class_dir.mkdir(parents=True, exist_ok=True)

        # Remove stale files only inside the new destination folder if re-run
        for existing in dst_class_dir.glob("*.npy"):
            existing.unlink()

        raw_count = len(list(raw_class_dir.glob("*.mp4"))) if raw_class_dir.exists() else 0
        src_files = sorted(src_class_dir.glob("*.npy"))

        copied_count = 0
        excluded_in_class = []

        for src_file in src_files:
            if src_file.name in excluded:
                entry = {
                    "class": class_name,
                    "filename": src_file.name,
                    "reason": excluded[src_file.name],
                }
                summary["excluded_files"].append(entry)
                excluded_in_class.append(src_file.name)
                continue

            validate_landmark_array(src_file)
            shutil.copy2(src_file, dst_class_dir / src_file.name)
            copied_count += 1

        summary["total_raw_videos"] += raw_count
        summary["total_source_landmarks"] += len(src_files)
        summary["total_curated_landmarks"] += copied_count
        summary["classes"][class_name] = {
            "raw_videos": raw_count,
            "source_landmarks": len(src_files),
            "curated_landmarks": copied_count,
            "excluded": excluded_in_class,
        }

        print(
            f"{class_name:10s} | raw={raw_count:2d} | v2={len(src_files):2d} | "
            f"curated={copied_count:2d} | excluded={len(excluded_in_class)}"
        )

    manifest_path = REPORT_DIR / "curation_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nCuration complete.")
    print(f"Total raw videos:       {summary['total_raw_videos']}")
    print(f"Total v2 landmarks:     {summary['total_source_landmarks']}")
    print(f"Total curated samples:  {summary['total_curated_landmarks']}")
    print(f"Excluded samples:       {len(summary['excluded_files'])}")
    print(f"Curated folder:         {DEST_DIR}")
    print(f"Manifest saved:         {manifest_path}")


if __name__ == "__main__":
    curate_dataset()
