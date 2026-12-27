"""Test and diagnose 10-class preprocessing across all 280 curated samples.

Generates:
- Per-video and per-class preprocessing diagnostics in outputs/preprocessing_10class/
- Before/after handedness flip count verification
- Active-gesture trimming and short-gap interpolation validation
- Camera translation/scale invariance unit tests for training-inference parity
- Diagnostic PNG visualizations (class distributions and before/after examples)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .preprocessing_10class import (
        DEFAULT_CLASSES,
        FEATURES_PER_FRAME,
        SEQUENCE_LENGTH,
        compute_frame_motion_energy,
        find_active_gesture_bounds,
        interpolate_short_gaps,
        preprocess_sequence,
        stabilize_handedness,
    )
except ImportError:
    from preprocessing_10class import (
        DEFAULT_CLASSES,
        FEATURES_PER_FRAME,
        SEQUENCE_LENGTH,
        compute_frame_motion_energy,
        find_active_gesture_bounds,
        interpolate_short_gaps,
        preprocess_sequence,
        stabilize_handedness,
    )


PROJECT_DIR = Path(__file__).resolve().parent.parent
CURATED_DIR = PROJECT_DIR / "data" / "selected_10_words"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "preprocessing_10class"
PLOT_DIR = OUTPUT_DIR / "plots"


def count_single_hand_flips(landmarks):
    """Count single-hand slot swaps (slot0 <-> slot1 within <0.15 wrist dist)."""
    h0 = np.any(landmarks[:, 0] != 0, axis=(1, 2))
    h1 = np.any(landmarks[:, 1] != 0, axis=(1, 2))
    flips = 0
    for t in range(1, len(landmarks)):
        if h0[t - 1] and not h1[t - 1] and h1[t] and not h0[t]:
            if np.linalg.norm(landmarks[t - 1, 0, 0, :2] - landmarks[t, 1, 0, :2]) < 0.15:
                flips += 1
        elif h1[t - 1] and not h0[t - 1] and h0[t] and not h1[t]:
            if np.linalg.norm(landmarks[t - 1, 1, 0, :2] - landmarks[t, 0, 0, :2]) < 0.15:
                flips += 1
    return flips


def verify_invariance_and_parity():
    """Test translation/scale invariance and finite output on a real sample."""
    sample_file = sorted((CURATED_DIR / "hello").glob("*.npy"))[0]
    raw = np.load(sample_file)

    feat_orig, _ = preprocess_sequence(raw, trim_active=True)

    # Shift camera position and zoom non-zero landmarks (simulate webcam framing diff)
    shifted = raw.copy()
    mask = np.any(shifted != 0, axis=-1, keepdims=True)
    shifted = np.where(mask, shifted * 0.7 + np.array([0.15, -0.10, 0.02], dtype=np.float32), 0.0)
    feat_shifted, _ = preprocess_sequence(shifted, trim_active=True)

    max_diff = float(np.max(np.abs(feat_orig - feat_shifted)))
    assert feat_orig.shape == (SEQUENCE_LENGTH, FEATURES_PER_FRAME)
    assert np.isfinite(feat_orig).all()
    assert max_diff < 1e-4, f"Invariance test failed: max_diff={max_diff}"
    return max_diff


def plot_sample_diagnostics(raw, file_label, out_path):
    """Plot raw vs stabilized/trimmed motion and hand-slot presence for one clip."""
    stabilized, swaps = stabilize_handedness(raw)
    start, end, meta = find_active_gesture_bounds(stabilized)
    interp, n_interp = interpolate_short_gaps(stabilized[start : end + 1])
    motion = compute_frame_motion_energy(stabilized)

    raw_h0 = np.any(raw[:, 0] != 0, axis=(1, 2)).astype(int)
    raw_h1 = np.any(raw[:, 1] != 0, axis=(1, 2)).astype(int)
    stab_h0 = np.any(stabilized[:, 0] != 0, axis=(1, 2)).astype(int)
    stab_h1 = np.any(stabilized[:, 1] != 0, axis=(1, 2)).astype(int)

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

    t_axis = np.arange(len(raw))
    axes[0].plot(t_axis, raw_h0, label="Raw slot 0 (Right)", alpha=0.85)
    axes[0].plot(t_axis, raw_h1 * 0.85, label="Raw slot 1 (Left)", alpha=0.85)
    axes[0].set_ylabel("Raw Slots")
    axes[0].set_title(
        f"{file_label} | Swaps fixed: {swaps} | Active [{start}:{end}] "
        f"({end - start + 1}f, cov={meta['motion_coverage_pct']}%) | Interp slots: {n_interp}"
    )
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(t_axis, stab_h0, label="Stabilized slot 0", alpha=0.85)
    axes[1].plot(t_axis, stab_h1 * 0.85, label="Stabilized slot 1", alpha=0.85)
    axes[1].axvspan(start, end, color="green", alpha=0.18, label="Active window")
    axes[1].set_ylabel("Stabilized")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(t_axis, motion, color="tab:orange", label="Scale-norm motion energy")
    axes[2].axvspan(start, end, color="green", alpha=0.18, label="Active window")
    axes[2].set_ylabel("Motion")
    axes[2].set_xlabel("Frame index")
    axes[2].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_class_summary(df, out_dir):
    """Save class-level active length and detection quality visualizations."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    classes = DEFAULT_CLASSES
    raw_means = [df[df["class"] == c]["raw_frames"].mean() for c in classes]
    act_means = [df[df["class"] == c]["active_len"].mean() for c in classes]
    x = np.arange(len(classes))
    width = 0.38

    axes[0].bar(x - width / 2, raw_means, width, label="Raw frames")
    axes[0].bar(x + width / 2, act_means, width, label="Trimmed active frames")
    axes[0].axhline(SEQUENCE_LENGTH, color="red", linestyle="--", label=f"Target={SEQUENCE_LENGTH}")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes, rotation=35, ha="right")
    axes[0].set_ylabel("Mean Frame Count")
    axes[0].set_title("Raw vs Active-Trimmed Frame Lengths")
    axes[0].legend()

    det_after = [df[df["class"] == c]["active_det_rate_after_interp_pct"].mean() for c in classes]
    cov_means = [df[df["class"] == c]["motion_coverage_pct"].mean() for c in classes]
    axes[1].bar(x - width / 2, det_after, width, label="Active det rate after interp (%)")
    axes[1].bar(x + width / 2, cov_means, width, label="Motion coverage (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(classes, rotation=35, ha="right")
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("Active Detection & Motion Coverage by Class")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_dir / "class_preprocessing_summary.png", dpi=130)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    invariance_diff = verify_invariance_and_parity()

    rows = []
    failed_samples = []
    all_features = []

    for class_name in DEFAULT_CLASSES:
        class_dir = CURATED_DIR / class_name
        files = sorted(class_dir.glob("*.npy"))

        for file_path in files:
            try:
                raw = np.load(file_path)
                flips_before = count_single_hand_flips(raw)
                stabilized, swaps_fixed = stabilize_handedness(raw)
                flips_after = count_single_hand_flips(stabilized)

                features, info = preprocess_sequence(raw, trim_active=True)

                if features.shape != (SEQUENCE_LENGTH, FEATURES_PER_FRAME):
                    raise ValueError(f"Wrong feature shape: {features.shape}")
                if not np.isfinite(features).all():
                    raise ValueError("Non-finite values in output features")

                nonzero_frames = int(np.any(features != 0, axis=1).sum())
                if nonzero_frames == 0:
                    raise ValueError("All-zero feature sequence")

                all_features.append(features)

                status = "OK"
                warnings = []
                if info["active_det_rate_after_interp_pct"] < 80.0:
                    warnings.append("low_active_det(<80%)")
                if info["motion_coverage_pct"] < 70.0:
                    warnings.append("low_motion_cov(<70%)")
                if info["active_len"] < 12:
                    warnings.append("very_short(<12)")
                if warnings:
                    status = "; ".join(warnings)

                rows.append({
                    "class": class_name,
                    "filename": file_path.name,
                    "source": file_path.name.split("__")[1] if "__" in file_path.name else "unknown",
                    "raw_frames": info["raw_frames"],
                    "active_start": info["active_start"],
                    "active_end": info["active_end"],
                    "active_len": info["active_len"],
                    "active_detected_after_interp": info["active_detected_after_interp"],
                    "active_det_rate_after_interp_pct": info["active_det_rate_after_interp_pct"],
                    "interpolated_slots": info["interpolated_slots"],
                    "resampled_detected_frames": info["resampled_detected_frames"],
                    "flips_before": flips_before,
                    "flips_after": flips_after,
                    "swaps_fixed": swaps_fixed,
                    "seg_method": info["seg_method"],
                    "motion_coverage_pct": info["motion_coverage_pct"],
                    "feature_abs_max": round(float(np.max(np.abs(features))), 3),
                    "status": status,
                })

            except Exception as error:
                failed_samples.append({
                    "class": class_name,
                    "filename": file_path.name,
                    "error": str(error),
                })

    df = pd.DataFrame(rows)
    per_video_csv = OUTPUT_DIR / "preprocessing_video_report.csv"
    df.to_csv(per_video_csv, index=False)

    # Class statistics
    class_stats = []
    for class_name in DEFAULT_CLASSES:
        cdf = df[df["class"] == class_name]
        class_stats.append({
            "class": class_name,
            "samples": len(cdf),
            "raw_len_med": int(cdf["raw_frames"].median()),
            "active_len_min": int(cdf["active_len"].min()),
            "active_len_med": int(cdf["active_len"].median()),
            "active_len_max": int(cdf["active_len"].max()),
            "active_det_avg_pct": round(float(cdf["active_det_rate_after_interp_pct"].mean()), 2),
            "active_det_min_pct": round(float(cdf["active_det_rate_after_interp_pct"].min()), 2),
            "motion_cov_avg_pct": round(float(cdf["motion_coverage_pct"].mean()), 2),
            "motion_cov_min_pct": round(float(cdf["motion_coverage_pct"].min()), 2),
            "flips_before_total": int(cdf["flips_before"].sum()),
            "flips_after_total": int(cdf["flips_after"].sum()),
            "swaps_fixed_total": int(cdf["swaps_fixed"].sum()),
            "interp_slots_total": int(cdf["interpolated_slots"].sum()),
            "warnings_count": int((cdf["status"] != "OK").sum()),
        })

    class_df = pd.DataFrame(class_stats)
    class_csv = OUTPUT_DIR / "preprocessing_class_summary.csv"
    class_df.to_csv(class_csv, index=False)

    # Global feature sanity check
    stacked = np.stack(all_features, axis=0) if all_features else np.empty((0,))
    summary = {
        "total_tested": len(rows) + len(failed_samples),
        "succeeded": len(rows),
        "failed": len(failed_samples),
        "failed_samples": failed_samples,
        "invariance_max_diff": invariance_diff,
        "feature_tensor_shape": list(stacked.shape),
        "sequence_length": SEQUENCE_LENGTH,
        "features_per_frame": FEATURES_PER_FRAME,
        "overall_active_det_after_interp_pct": round(float(df["active_det_rate_after_interp_pct"].mean()), 2),
        "overall_motion_coverage_pct": round(float(df["motion_coverage_pct"].mean()), 2),
        "flips_before_total": int(df["flips_before"].sum()),
        "flips_after_total": int(df["flips_after"].sum()),
        "swaps_fixed_total": int(df["swaps_fixed"].sum()),
        "warnings_count": int((df["status"] != "OK").sum()),
    }

    with open(OUTPUT_DIR / "preprocessing_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # Save visualizations
    plot_class_summary(df, PLOT_DIR)

    diagnostic_examples = [
        ("market", "market__INCLUDE__00530__MVI_3405.npy"),
        ("school", "school__INCLUDE__00490__MVI_3371.npy"),
        ("okay", "okay__INCLUDE__00595__MVI_0096.npy"),
        ("friend", "friend__ISL500__00220__Friend__session104__clip020.npy"),
        ("sit", "sit__ISL500__00475__Sit__session138__clip009.npy"),
        ("yes", "yes__ISL500__00106__Yes__session105__clip014.npy"),
    ]
    for cls, fname in diagnostic_examples:
        fpath = CURATED_DIR / cls / fname
        if fpath.exists():
            plot_sample_diagnostics(
                np.load(fpath),
                f"{cls} / {fname}",
                PLOT_DIR / f"{cls}_{fpath.stem}.png",
            )

    print("\n========== 10-CLASS PREPROCESSING TEST RESULTS ==========")
    print(f"Total tested:                 {summary['total_tested']}")
    print(f"Succeeded:                    {summary['succeeded']}")
    print(f"Failed:                       {summary['failed']}")
    print(f"Output feature shape:         {summary['feature_tensor_shape']}")
    print(f"Camera invariance max diff:   {invariance_diff:.2e}")
    print(f"Single-hand flips before:     {summary['flips_before_total']}")
    print(f"Single-hand flips after:      {summary['flips_after_total']}")
    print(f"Total slot swaps corrected:   {summary['swaps_fixed_total']}")
    print(f"Avg active detection (interp):{summary['overall_active_det_after_interp_pct']}%")
    print(f"Avg motion coverage:          {summary['overall_motion_coverage_pct']}%")
    print(f"Samples with warnings:        {summary['warnings_count']}")

    print("\n--- PER-CLASS STATISTICS ---")
    print(class_df.to_string(index=False))

    warn_df = df[df["status"] != "OK"]
    if len(warn_df) > 0:
        print("\n--- WARNING SAMPLES ---")
        print(
            warn_df[
                [
                    "class",
                    "filename",
                    "raw_frames",
                    "active_len",
                    "active_det_rate_after_interp_pct",
                    "motion_coverage_pct",
                    "status",
                ]
            ].to_string(index=False)
        )

    if failed_samples:
        print("\n--- FAILED SAMPLES ---")
        print(failed_samples)

    print("\nDiagnostics & plots saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
