"""Comprehensive dataset quality verification for the 10-class curated ISL subset.

Verifies:
1. File integrity, shape, NaN/Inf, duplicate detection, and correspondence with raw videos.
2. Hand detection quality across full video and active gesture segment.
3. Active gesture segmentation (start/end bounds, internal gaps, motion coverage).
4. Left/right hand slot assignment consistency and MediaPipe handedness-flip events.
5. Detailed per-video, per-class, and summary reports in outputs/quality_10class/.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw" / "isl-isolated-40words"
CURATED_DIR = PROJECT_DIR / "data" / "selected_10_words"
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

MAX_GAP_TO_BRIDGE = 5


def extract_active_segment_bounds(detected_mask, max_gap=MAX_GAP_TO_BRIDGE):
    """Find the dominant continuous active gesture segment [start, end] inclusive.

    Bridges short internal dropouts up to `max_gap` frames, then selects the
    connected component containing the most detected frames.
    """
    n_frames = len(detected_mask)
    detected_indices = np.where(detected_mask)[0]
    if len(detected_indices) == 0:
        return None

    bridged = detected_mask.copy()
    for idx in range(len(detected_indices) - 1):
        gap = int(detected_indices[idx + 1] - detected_indices[idx] - 1)
        if 0 < gap <= max_gap:
            bridged[detected_indices[idx] : detected_indices[idx + 1] + 1] = True

    components = []
    in_comp = False
    comp_start = 0
    for i, val in enumerate(bridged):
        if val and not in_comp:
            comp_start = i
            in_comp = True
        elif not val and in_comp:
            components.append((comp_start, i - 1))
            in_comp = False
    if in_comp:
        components.append((comp_start, n_frames - 1))

    best_start, best_end = max(
        components,
        key=lambda c: int(detected_mask[c[0] : c[1] + 1].sum()),
    )

    # Trim any leading/trailing undetected frames inside the chosen bounds
    seg_indices = np.where(detected_mask[best_start : best_end + 1])[0]
    start = best_start + int(seg_indices[0])
    end = best_start + int(seg_indices[-1])
    return start, end


def compute_slot_motion(landmarks, slot_mask, slot_idx):
    """Compute cumulative wrist and fingertip displacement across detected frames."""
    idx = np.where(slot_mask)[0]
    if len(idx) < 2:
        return 0.0, 0.0

    pts = landmarks[idx, slot_idx]
    wrist_disp = float(
        np.linalg.norm(np.diff(pts[:, 0, :2], axis=0), axis=1).sum()
    )
    rel = pts - pts[:, 0:1, :]
    tips = rel[:, [4, 8, 12, 16, 20], :2]
    tip_disp = float(
        np.linalg.norm(np.diff(tips, axis=0), axis=2).mean(axis=1).sum()
    )
    return wrist_disp, tip_disp


def detect_handedness_flips(landmarks, h0_mask, h1_mask, start, end):
    """Count sudden single-hand slot swaps (slot0 <-> slot1) with nearby wrist coords."""
    flips = 0
    for t in range(start + 1, end + 1):
        prev_only_0 = h0_mask[t - 1] and not h1_mask[t - 1]
        curr_only_1 = h1_mask[t] and not h0_mask[t]
        prev_only_1 = h1_mask[t - 1] and not h0_mask[t - 1]
        curr_only_0 = h0_mask[t] and not h1_mask[t]

        if prev_only_0 and curr_only_1:
            dist = float(
                np.linalg.norm(landmarks[t - 1, 0, 0, :2] - landmarks[t, 1, 0, :2])
            )
            if dist < 0.15:
                flips += 1
        elif prev_only_1 and curr_only_0:
            dist = float(
                np.linalg.norm(landmarks[t - 1, 1, 0, :2] - landmarks[t, 0, 0, :2])
            )
            if dist < 0.15:
                flips += 1
    return flips


def max_internal_gap(mask):
    """Return longest run of False inside mask."""
    max_gap = 0
    cur = 0
    for val in mask:
        if not val:
            cur += 1
            max_gap = max(max_gap, cur)
        else:
            cur = 0
    return max_gap


def analyze_file(file_path, class_name):
    """Run all integrity, segmentation, motion, and handedness checks on one clip."""
    landmarks = np.load(file_path)
    if landmarks.ndim != 4 or landmarks.shape[1:] != (2, 21, 3):
        raise ValueError(f"Invalid shape {landmarks.shape} for {file_path}")
    if not np.isfinite(landmarks).all():
        raise ValueError(f"Non-finite values in {file_path}")

    file_hash = hashlib.md5(landmarks.tobytes()).hexdigest()
    source = file_path.name.split("__")[1] if "__" in file_path.name else "unknown"

    h0_mask = np.any(landmarks[:, 0] != 0, axis=(1, 2))
    h1_mask = np.any(landmarks[:, 1] != 0, axis=(1, 2))
    det_mask = h0_mask | h1_mask

    total_frames = len(landmarks)
    total_detected = int(det_mask.sum())
    full_det_rate = (total_detected / total_frames) * 100.0 if total_frames else 0.0

    bounds = extract_active_segment_bounds(det_mask)
    if bounds is None:
        return None, file_hash

    start, end = bounds
    seg_len = end - start + 1
    seg_det_mask = det_mask[start : end + 1]
    seg_detected = int(seg_det_mask.sum())
    seg_det_rate = (seg_detected / seg_len) * 100.0
    seg_max_gap = max_internal_gap(seg_det_mask)

    # Check if any detected frames were dropped outside the dominant segment
    outside_detected = total_detected - seg_detected

    # Active-segment hand slot stats
    seg_h0 = h0_mask[start : end + 1]
    seg_h1 = h1_mask[start : end + 1]
    h0_frac = float(seg_h0.sum()) / max(seg_detected, 1)
    h1_frac = float(seg_h1.sum()) / max(seg_detected, 1)
    both_frac = float((seg_h0 & seg_h1).sum()) / max(seg_detected, 1)

    w0_full, t0_full = compute_slot_motion(landmarks, h0_mask, 0)
    w1_full, t1_full = compute_slot_motion(landmarks, h1_mask, 1)

    seg_slice = landmarks[start : end + 1]
    w0_seg, t0_seg = compute_slot_motion(seg_slice, seg_h0, 0)
    w1_seg, t1_seg = compute_slot_motion(seg_slice, seg_h1, 1)

    total_motion_full = w0_full + w1_full
    total_motion_seg = w0_seg + w1_seg
    motion_coverage = (
        (total_motion_seg / total_motion_full) * 100.0
        if total_motion_full > 1e-6
        else 100.0
    )

    if w0_seg >= w1_seg * 1.25 and h0_frac > 0.2:
        dominant_slot = "slot0_right"
    elif w1_seg >= w0_seg * 1.25 and h1_frac > 0.2:
        dominant_slot = "slot1_left"
    elif h0_frac > 0.8 and h1_frac < 0.2:
        dominant_slot = "slot0_right"
    elif h1_frac > 0.8 and h0_frac < 0.2:
        dominant_slot = "slot1_left"
    else:
        dominant_slot = "both_active"

    flips = detect_handedness_flips(landmarks, h0_mask, h1_mask, start, end)

    flags = []
    if seg_detected < 15:
        flags.append("short_active(<15)")
    if seg_det_rate < 80.0:
        flags.append("low_active_det(<80%)")
    if total_motion_seg < 0.35:
        flags.append("low_motion(<0.35)")
    if flips > 0:
        flags.append(f"handedness_flip({flips})")
    if outside_detected > 10:
        flags.append(f"outside_det({outside_detected})")

    row = {
        "class": class_name,
        "filename": file_path.name,
        "source": source,
        "raw_frames": total_frames,
        "total_detected": total_detected,
        "full_det_rate_pct": round(full_det_rate, 2),
        "active_start": start,
        "active_end": end,
        "active_len": seg_len,
        "active_detected": seg_detected,
        "active_det_rate_pct": round(seg_det_rate, 2),
        "active_max_gap": seg_max_gap,
        "outside_detected": outside_detected,
        "slot0_frac": round(h0_frac, 3),
        "slot1_frac": round(h1_frac, 3),
        "both_slots_frac": round(both_frac, 3),
        "slot0_wrist_motion": round(w0_seg, 3),
        "slot1_wrist_motion": round(w1_seg, 3),
        "total_wrist_motion": round(total_motion_seg, 3),
        "motion_coverage_pct": round(motion_coverage, 1),
        "dominant_slot": dominant_slot,
        "handedness_flips": flips,
        "flags": "; ".join(flags) if flags else "OK",
    }
    return row, file_hash


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    seen_hashes = {}
    duplicates = []
    missing_raw_matches = []

    for class_name in TARGET_CLASSES:
        curated_class_dir = CURATED_DIR / class_name
        raw_class_dir = RAW_DIR / class_name

        if not curated_class_dir.exists():
            raise FileNotFoundError(
                f"Curated folder missing: {curated_class_dir}. "
                "Run curate_10class_landmarks.py first."
            )

        npy_files = sorted(curated_class_dir.glob("*.npy"))
        for npy_file in npy_files:
            raw_mp4 = raw_class_dir / f"{npy_file.stem}.mp4"
            if not raw_mp4.exists():
                missing_raw_matches.append(str(npy_file))

            row, file_hash = analyze_file(npy_file, class_name)
            if row is None:
                raise ValueError(f"Zero detections in curated file: {npy_file}")

            if file_hash in seen_hashes:
                duplicates.append((seen_hashes[file_hash], str(npy_file)))
            else:
                seen_hashes[file_hash] = str(npy_file)

            rows.append(row)

    df = pd.DataFrame(rows)
    per_video_csv = REPORT_DIR / "video_quality_report.csv"
    df.to_csv(per_video_csv, index=False)

    # Class-level aggregation
    class_summary_rows = []
    for class_name in TARGET_CLASSES:
        cdf = df[df["class"] == class_name]
        dom_counts = cdf["dominant_slot"].value_counts().to_dict()
        flagged_cnt = int((cdf["flags"] != "OK").sum())
        class_summary_rows.append({
            "class": class_name,
            "videos": len(cdf),
            "raw_len_min": int(cdf["raw_frames"].min()),
            "raw_len_max": int(cdf["raw_frames"].max()),
            "full_det_avg_pct": round(float(cdf["full_det_rate_pct"].mean()), 2),
            "active_len_min": int(cdf["active_len"].min()),
            "active_len_med": int(cdf["active_len"].median()),
            "active_len_max": int(cdf["active_len"].max()),
            "active_det_avg_pct": round(float(cdf["active_det_rate_pct"].mean()), 2),
            "active_det_min_pct": round(float(cdf["active_det_rate_pct"].min()), 2),
            "avg_max_gap": round(float(cdf["active_max_gap"].mean()), 2),
            "avg_motion_coverage_pct": round(float(cdf["motion_coverage_pct"].mean()), 1),
            "handedness_flip_videos": int((cdf["handedness_flips"] > 0).sum()),
            "total_flips": int(cdf["handedness_flips"].sum()),
            "slot0_right_dom": dom_counts.get("slot0_right", 0),
            "slot1_left_dom": dom_counts.get("slot1_left", 0),
            "both_active_dom": dom_counts.get("both_active", 0),
            "flagged_videos": flagged_cnt,
        })

    class_df = pd.DataFrame(class_summary_rows)
    class_csv = REPORT_DIR / "class_quality_summary.csv"
    class_df.to_csv(class_csv, index=False)

    # Source-level summary
    source_rows = []
    for source, sdf in df.groupby("source"):
        source_rows.append({
            "source": source,
            "videos": len(sdf),
            "raw_frames_avg": round(float(sdf["raw_frames"].mean()), 1),
            "full_det_avg_pct": round(float(sdf["full_det_rate_pct"].mean()), 2),
            "active_len_avg": round(float(sdf["active_len"].mean()), 1),
            "active_det_avg_pct": round(float(sdf["active_det_rate_pct"].mean()), 2),
            "handedness_flip_videos": int((sdf["handedness_flips"] > 0).sum()),
        })
    source_df = pd.DataFrame(source_rows)
    source_csv = REPORT_DIR / "source_quality_summary.csv"
    source_df.to_csv(source_csv, index=False)

    flagged_df = df[df["flags"] != "OK"]
    flagged_csv = REPORT_DIR / "flagged_videos.csv"
    flagged_df.to_csv(flagged_csv, index=False)

    summary_json = {
        "total_curated_videos": int(len(df)),
        "num_classes": len(TARGET_CLASSES),
        "duplicate_files": duplicates,
        "missing_raw_matches": missing_raw_matches,
        "overall_full_det_avg_pct": round(float(df["full_det_rate_pct"].mean()), 2),
        "overall_active_det_avg_pct": round(float(df["active_det_rate_pct"].mean()), 2),
        "active_len_range": [int(df["active_len"].min()), int(df["active_len"].max())],
        "active_len_median": int(df["active_len"].median()),
        "total_flagged_videos": int(len(flagged_df)),
        "total_handedness_flip_videos": int((df["handedness_flips"] > 0).sum()),
        "reports": {
            "video_quality_report": str(per_video_csv),
            "class_quality_summary": str(class_csv),
            "source_quality_summary": str(source_csv),
            "flagged_videos": str(flagged_csv),
        },
    }

    summary_path = REPORT_DIR / "quality_summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary_json, file, indent=4)

    print("\n========== 10-CLASS QUALITY VERIFICATION SUMMARY ==========")
    print(f"Total verified videos:        {len(df)}")
    print(f"Duplicate landmark arrays:    {len(duplicates)}")
    print(f"Missing raw .mp4 matches:     {len(missing_raw_matches)}")
    print(f"Avg full-video detection:     {summary_json['overall_full_det_avg_pct']}%")
    print(f"Avg active-segment detection: {summary_json['overall_active_det_avg_pct']}%")
    print(
        f"Active length range (med):    "
        f"{summary_json['active_len_range'][0]}-{summary_json['active_len_range'][1]} "
        f"(median {summary_json['active_len_median']})"
    )
    print(f"Videos with handedness flips: {summary_json['total_handedness_flip_videos']}")
    print(f"Flagged videos:               {summary_json['total_flagged_videos']}")

    print("\n--- CLASS SUMMARY ---")
    print(class_df.to_string(index=False))

    print("\n--- SOURCE SUMMARY ---")
    print(source_df.to_string(index=False))

    if len(flagged_df) > 0:
        print("\n--- FLAGGED VIDEOS ---")
        cols = [
            "class",
            "filename",
            "raw_frames",
            "active_len",
            "active_detected",
            "active_det_rate_pct",
            "active_max_gap",
            "total_wrist_motion",
            "handedness_flips",
            "flags",
        ]
        print(flagged_df[cols].to_string(index=False))

    print("\nReports written to:", REPORT_DIR)


if __name__ == "__main__":
    main()
