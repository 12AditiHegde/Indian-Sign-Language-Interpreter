"""Prepare the 10-class dataset with strict leak-free splitting and train-only augmentation.

Workflow:
1. Load the 280 curated landmark files from data/selected_10_words/.
2. Perform a stratified 70% / 15% / 15% split at the VIDEO FILE level BEFORE any
   augmentation or feature processing.
3. Verify zero overlap between train, val, and test file sets and confirm all
   10 classes appear in every split.
4. Process validation and test clips cleanly with preprocessing_10class.py
   (untouched, zero augmentation).
5. Apply deterministic landmark-level augmentations ONLY to training clips, then
   extract invariant features with the exact same preprocessing_10class.py logic.
6. Save dataset_10class.npz, label_classes_10class.json, and split_manifest_10class.json
   under data/processed/.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

try:
    from .preprocessing_10class import (
        DEFAULT_CLASSES,
        FEATURES_PER_FRAME,
        SEQUENCE_LENGTH,
        compute_invariant_features,
        find_active_gesture_bounds,
        interpolate_short_gaps,
        preprocess_sequence,
        resample_sequence,
        stabilize_handedness,
    )
except ImportError:
    from preprocessing_10class import (
        DEFAULT_CLASSES,
        FEATURES_PER_FRAME,
        SEQUENCE_LENGTH,
        compute_invariant_features,
        find_active_gesture_bounds,
        interpolate_short_gaps,
        preprocess_sequence,
        resample_sequence,
        stabilize_handedness,
    )


PROJECT_DIR = Path(__file__).resolve().parent.parent
CURATED_DIR = PROJECT_DIR / "data" / "selected_10_words"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

DATASET_PATH = PROCESSED_DIR / "dataset_10class.npz"
LABEL_PATH = PROCESSED_DIR / "label_classes_10class.json"
MANIFEST_PATH = PROCESSED_DIR / "split_manifest_10class.json"

RANDOM_STATE = 42


def collect_curated_files():
    """Collect sorted (file_path, label_index, class_name) entries."""
    class_names = sorted(DEFAULT_CLASSES)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    items = []
    for class_name in class_names:
        class_dir = CURATED_DIR / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing curated class folder: {class_dir}")
        files = sorted(class_dir.glob("*.npy"))
        if not files:
            raise ValueError(f"No .npy files found in {class_dir}")
        for fpath in files:
            items.append((fpath, class_to_idx[class_name], class_name))

    return items, class_names


def _extract_stabilized_active(raw_landmarks):
    """Run stabilization, active-gesture bounds, and short-gap interpolation."""
    stabilized, _ = stabilize_handedness(raw_landmarks)
    start, end, _ = find_active_gesture_bounds(stabilized)
    trimmed = stabilized[start : end + 1]
    interpolated, _ = interpolate_short_gaps(trimmed)
    return interpolated


def _augment_active_landmarks(active_seq, rng, mode):
    """Apply realistic landmark-level augmentation on an active (T, 2, 21, 3) clip."""
    seq = active_seq.copy()
    n_frames = len(seq)
    present = np.any(seq != 0, axis=-1, keepdims=True)  # (T, 2, 21, 1)

    if mode == "mirror_swap":
        # Simulate mirrored webcam or opposite dominant hand: flip X and swap slots
        seq[..., 0] = np.where(present[..., 0], 1.0 - seq[..., 0], 0.0)
        seq = seq[:, [1, 0], :, :]
    elif mode == "time_warp_fast":
        # Non-linear time warp + slight edge crop
        crop_l = min(2, max(0, n_frames // 12))
        crop_r = min(2, max(0, n_frames // 12))
        if n_frames - crop_l - crop_r >= 12:
            seq = seq[crop_l : n_frames - crop_r]
        gamma = float(rng.uniform(0.82, 0.94))
        idx = np.round((np.linspace(0.0, 1.0, len(seq)) ** gamma) * (len(seq) - 1)).astype(int)
        seq = seq[idx]
    elif mode == "time_warp_slow":
        gamma = float(rng.uniform(1.06, 1.22))
        idx = np.round((np.linspace(0.0, 1.0, n_frames) ** gamma) * (n_frames - 1)).astype(int)
        seq = seq[idx]
    elif mode == "rotate_jitter":
        angle = float(rng.uniform(-8.0, 8.0)) * np.pi / 180.0
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        # Rotate around active hand centroid so trajectory orientation varies slightly
        pts_xy = seq[..., :2][present[..., 0]]
        center = pts_xy.mean(axis=0) if len(pts_xy) else np.array([0.5, 0.5], dtype=np.float32)
        shifted = seq[..., :2] - center
        rx = shifted[..., 0] * cos_a - shifted[..., 1] * sin_a + center[0]
        ry = shifted[..., 0] * sin_a + shifted[..., 1] * cos_a + center[1]
        seq[..., 0] = np.where(present[..., 0], rx, 0.0)
        seq[..., 1] = np.where(present[..., 0], ry, 0.0)
        noise = rng.normal(0.0, 0.0025, size=seq.shape).astype(np.float32)
        seq = np.where(present, seq + noise, 0.0)
    elif mode == "jitter_dropout":
        noise = rng.normal(0.0, 0.003, size=seq.shape).astype(np.float32)
        seq = np.where(present, seq + noise, 0.0)
        # Drop 1-2 frames on a random active hand to simulate webcam flicker
        if n_frames > 10:
            drop_t = int(rng.integers(1, n_frames - 1))
            drop_slot = int(rng.integers(0, 2))
            seq[drop_t, drop_slot] = 0.0
            seq, _ = interpolate_short_gaps(seq)
    elif mode == "mirror_jitter":
        seq[..., 0] = np.where(present[..., 0], 1.0 - seq[..., 0], 0.0)
        seq = seq[:, [1, 0], :, :]
        noise = rng.normal(0.0, 0.0025, size=seq.shape).astype(np.float32)
        present_swapped = np.any(seq != 0, axis=-1, keepdims=True)
        seq = np.where(present_swapped, seq + noise, 0.0)

    resampled = resample_sequence(seq, target_length=SEQUENCE_LENGTH)
    return compute_invariant_features(resampled)


def build_split_arrays(items, indices, augment=False, rng=None):
    """Build (X, y, filenames) for a split; augment only when augment=True."""
    X_list = []
    y_list = []
    file_list = []

    aug_modes = [
        "time_warp_fast",
        "time_warp_slow",
        "rotate_jitter",
        "jitter_dropout",
        "mirror_swap",
        "mirror_jitter",
    ]

    for idx in indices:
        fpath, label_idx, class_name = items[idx]
        raw = np.load(fpath)
        clean_feat, _ = preprocess_sequence(raw, trim_active=True)

        X_list.append(clean_feat)
        y_list.append(label_idx)
        file_list.append(f"{class_name}/{fpath.name}")

        if augment:
            active_seq = _extract_stabilized_active(raw)
            for mode in aug_modes:
                aug_feat = _augment_active_landmarks(active_seq, rng, mode)
                if not np.isfinite(aug_feat).all():
                    raise ValueError(f"Non-finite augmented features for {fpath.name} ({mode})")
                X_list.append(aug_feat)
                y_list.append(label_idx)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    return X, y, file_list


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    items, class_names = collect_curated_files()
    n_total = len(items)
    all_indices = np.arange(n_total)
    all_labels = np.asarray([item[1] for item in items], dtype=np.int64)

    # Stratified 70 / 15 / 15 split on original files BEFORE any augmentation
    train_idx, temp_idx, y_train_orig, y_temp = train_test_split(
        all_indices,
        all_labels,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=all_labels,
    )
    val_idx, test_idx, y_val_orig, y_test_orig = train_test_split(
        temp_idx,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    # Strict leakage and class-representation assertions
    set_train = set(train_idx.tolist())
    set_val = set(val_idx.tolist())
    set_test = set(test_idx.tolist())
    assert set_train.isdisjoint(set_val)
    assert set_train.isdisjoint(set_test)
    assert set_val.isdisjoint(set_test)
    assert len(set_train) + len(set_val) + len(set_test) == n_total

    for split_name, split_y in (("train", y_train_orig), ("val", y_val_orig), ("test", y_test_orig)):
        present_classes = set(np.unique(split_y).tolist())
        assert len(present_classes) == len(class_names), (
            f"Not all classes present in {split_name}: {present_classes}"
        )

    rng = np.random.default_rng(RANDOM_STATE)
    X_train, y_train, train_files = build_split_arrays(items, train_idx, augment=True, rng=rng)
    X_val, y_val, val_files = build_split_arrays(items, val_idx, augment=False)
    X_test, y_test, test_files = build_split_arrays(items, test_idx, augment=False)

    # Verify zero filename overlap
    assert set(train_files).isdisjoint(set(val_files))
    assert set(train_files).isdisjoint(set(test_files))
    assert set(val_files).isdisjoint(set(test_files))

    # Verify finite values and expected shapes
    for name, arr in (("X_train", X_train), ("X_val", X_val), ("X_test", X_test)):
        assert arr.ndim == 3 and arr.shape[1:] == (SEQUENCE_LENGTH, FEATURES_PER_FRAME), (
            f"Unexpected shape for {name}: {arr.shape}"
        )
        assert np.isfinite(arr).all(), f"Non-finite values in {name}"

    np.savez_compressed(
        DATASET_PATH,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )

    with open(LABEL_PATH, "w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=4)

    per_class_counts = {}
    for idx, cls in enumerate(class_names):
        per_class_counts[cls] = {
            "train_orig": int((y_train_orig == idx).sum()),
            "train_augmented": int((y_train == idx).sum()),
            "val": int((y_val == idx).sum()),
            "test": int((y_test == idx).sum()),
        }

    manifest = {
        "random_state": RANDOM_STATE,
        "sequence_length": SEQUENCE_LENGTH,
        "features_per_frame": FEATURES_PER_FRAME,
        "total_original_videos": n_total,
        "split_counts_original": {
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files),
        },
        "split_counts_final": {
            "train_with_augmentation": int(len(X_train)),
            "val_untouched": int(len(X_val)),
            "test_untouched": int(len(X_test)),
        },
        "per_class_counts": per_class_counts,
        "class_names": class_names,
        "train_files": train_files,
        "val_files": val_files,
        "test_files": test_files,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print("========== 10-CLASS DATASET PREPARED ==========")
    print(f"Original videos: {n_total} (train={len(train_files)}, val={len(val_files)}, test={len(test_files)})")
    print(f"X_train (augmented): {X_train.shape}")
    print(f"X_val (untouched):   {X_val.shape}")
    print(f"X_test (untouched):  {X_test.shape}")
    print("\nPer-class split distribution:")
    for cls, counts in per_class_counts.items():
        print(
            f"  {cls:10s} | orig_train={counts['train_orig']:2d} -> aug_train={counts['train_augmented']:3d} "
            f"| val={counts['val']:2d} | test={counts['test']:2d}"
        )
    print(f"\nSaved dataset:  {DATASET_PATH}")
    print(f"Saved labels:   {LABEL_PATH}")
    print(f"Saved manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
