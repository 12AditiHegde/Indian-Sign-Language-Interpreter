"""Dedicated preprocessing pipeline for the 10-class Indian Sign Language model.

Provides unified landmark sequence preprocessing shared between offline dataset
preparation and real-time webcam inference:
1. Temporal hand-slot stabilization to fix MediaPipe Left/Right flips.
2. Motion-aware active gesture segmentation to remove idle/stationary frames.
3. Short-gap linear interpolation (<= MAX_INTERP_GAP frames) per hand slot.
4. Uniform temporal resampling to SEQUENCE_LENGTH frames (no -1 padding).
5. Camera- and position-invariant feature extraction (hand shape, centered wrist
   trajectory, temporal velocities, and inter-hand relative geometry).
"""

from pathlib import Path
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent.parent

SEQUENCE_LENGTH = 48
MAX_INTERP_GAP = 6
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
FEATURES_PER_FRAME = 168  # 2 * (60 shape + 1 mask + 3 pos + 3 w_vel + 15 tip_vel) + 4 inter-hand

DEFAULT_CLASSES = [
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


def extract_frame_landmarks(results):
    """Extract raw (2, 21, 3) landmarks from MediaPipe Hands results.

    Maps MediaPipe 'Left' to slot 1 and 'Right' to slot 0 to match dataset
    extraction; avoids overwriting slot 0/1 if duplicate labels occur in a frame.
    """
    frame_data = np.zeros((2, 21, 3), dtype=np.float32)

    if not results.multi_hand_landmarks or not results.multi_handedness:
        return frame_data

    used_slots = set()
    for hand_landmarks, handedness in zip(
        results.multi_hand_landmarks,
        results.multi_handedness,
    ):
        label = handedness.classification[0].label
        preferred_slot = 1 if label == "Left" else 0
        slot = preferred_slot if preferred_slot not in used_slots else (1 - preferred_slot)
        if slot in used_slots:
            continue
        used_slots.add(slot)

        for point_index, landmark in enumerate(hand_landmarks.landmark):
            frame_data[slot, point_index] = [
                landmark.x,
                landmark.y,
                landmark.z,
            ]

    return frame_data


def _hand_present_masks(landmarks):
    """Return boolean masks (h0, h1, any_det) for shape (T, 2, 21, 3)."""
    h0 = np.any(landmarks[:, 0] != 0, axis=(1, 2))
    h1 = np.any(landmarks[:, 1] != 0, axis=(1, 2))
    return h0, h1, (h0 | h1)


def _hand_scale(hand):
    """Return max 2D XY distance from wrist (landmark 0)."""
    wrist = hand[0, :2]
    dists = np.linalg.norm(hand[:, :2] - wrist, axis=1)
    return float(np.max(dists))


def stabilize_handedness(landmarks, max_lookback=8, flip_dist_thresh=0.15):
    """Correct frame-to-frame MediaPipe Left/Right slot swaps via wrist tracking.

    Preserves physical hand continuity across frames without mutating input array.
    """
    landmarks = np.asarray(landmarks, dtype=np.float32).copy()
    if landmarks.ndim != 4 or landmarks.shape[1:] != (2, 21, 3):
        raise ValueError(f"Expected (T, 2, 21, 3), got {landmarks.shape}")

    n_frames = len(landmarks)
    if n_frames == 0:
        return landmarks

    last_wrist = [None, None]
    last_seen = [-999, -999]
    swaps_corrected = 0

    for t in range(n_frames):
        p0 = bool(np.any(landmarks[t, 0] != 0))
        p1 = bool(np.any(landmarks[t, 1] != 0))

        recent0 = last_wrist[0] is not None and (t - last_seen[0] <= max_lookback)
        recent1 = last_wrist[1] is not None and (t - last_seen[1] <= max_lookback)

        if p0 and p1:
            w0 = landmarks[t, 0, 0, :2]
            w1 = landmarks[t, 1, 0, :2]
            if recent0 and recent1:
                keep_cost = float(
                    np.linalg.norm(w0 - last_wrist[0])
                    + np.linalg.norm(w1 - last_wrist[1])
                )
                swap_cost = float(
                    np.linalg.norm(w0 - last_wrist[1])
                    + np.linalg.norm(w1 - last_wrist[0])
                )
                if swap_cost + 0.03 < keep_cost:
                    landmarks[t, [0, 1]] = landmarks[t, [1, 0]]
                    swaps_corrected += 1
            elif recent0 and not recent1:
                d0_to_0 = float(np.linalg.norm(w0 - last_wrist[0]))
                d1_to_0 = float(np.linalg.norm(w1 - last_wrist[0]))
                if d1_to_0 + 0.03 < d0_to_0:
                    landmarks[t, [0, 1]] = landmarks[t, [1, 0]]
                    swaps_corrected += 1
            elif recent1 and not recent0:
                d1_to_1 = float(np.linalg.norm(w1 - last_wrist[1]))
                d0_to_1 = float(np.linalg.norm(w0 - last_wrist[1]))
                if d0_to_1 + 0.03 < d1_to_1:
                    landmarks[t, [0, 1]] = landmarks[t, [1, 0]]
                    swaps_corrected += 1

        elif p0 and not p1:
            w0 = landmarks[t, 0, 0, :2]
            if recent1:
                d_to_1 = float(np.linalg.norm(w0 - last_wrist[1]))
                d_to_0 = (
                    float(np.linalg.norm(w0 - last_wrist[0]))
                    if recent0
                    else float("inf")
                )
                if (not recent0 and d_to_1 < flip_dist_thresh) or (
                    recent0 and d_to_1 + 0.03 < d_to_0 and d_to_1 < flip_dist_thresh
                ):
                    landmarks[t, 1] = landmarks[t, 0]
                    landmarks[t, 0] = 0.0
                    swaps_corrected += 1

        elif p1 and not p0:
            w1 = landmarks[t, 1, 0, :2]
            if recent0:
                d_to_0 = float(np.linalg.norm(w1 - last_wrist[0]))
                d_to_1 = (
                    float(np.linalg.norm(w1 - last_wrist[1]))
                    if recent1
                    else float("inf")
                )
                if (not recent1 and d_to_0 < flip_dist_thresh) or (
                    recent1 and d_to_0 + 0.03 < d_to_1 and d_to_0 < flip_dist_thresh
                ):
                    landmarks[t, 0] = landmarks[t, 1]
                    landmarks[t, 1] = 0.0
                    swaps_corrected += 1

        # Update tracking memory after any swap correction
        if np.any(landmarks[t, 0] != 0):
            last_wrist[0] = landmarks[t, 0, 0, :2].copy()
            last_seen[0] = t
        if np.any(landmarks[t, 1] != 0):
            last_wrist[1] = landmarks[t, 1, 0, :2].copy()
            last_seen[1] = t

    return landmarks, swaps_corrected


def _remove_isolated_blips(det_mask, max_blip_len=2, min_separation=6):
    """Suppress short isolated detection spikes separated by large zero gaps."""
    cleaned = det_mask.copy()
    n = len(cleaned)
    i = 0
    while i < n:
        if cleaned[i]:
            j = i
            while j < n and cleaned[j]:
                j += 1
            run_len = j - i
            left_gap = i
            k = i - 1
            while k >= 0 and not cleaned[k]:
                k -= 1
            left_gap = i - 1 - k if k >= 0 else i
            k = j
            while k < n and not cleaned[k]:
                k += 1
            right_gap = k - j if k < n else (n - j)

            if run_len <= max_blip_len and left_gap >= min_separation and right_gap >= min_separation:
                cleaned[i:j] = False
            i = j
        else:
            i += 1
    return cleaned


def compute_frame_motion_energy(landmarks):
    """Compute scale-normalized per-frame motion energy across both hands."""
    n_frames = len(landmarks)
    motion = np.zeros(n_frames, dtype=np.float32)
    h0, h1, _ = _hand_present_masks(landmarks)

    scales = []
    for slot, mask in ((0, h0), (1, h1)):
        for t in np.where(mask)[0]:
            s = _hand_scale(landmarks[t, slot])
            if s > 1e-4:
                scales.append(s)
    med_scale = float(np.median(scales)) if scales else 0.1
    med_scale = max(med_scale, 1e-3)

    for slot, mask in ((0, h0), (1, h1)):
        idx = np.where(mask)[0]
        for k in range(1, len(idx)):
            t_prev, t_curr = int(idx[k - 1]), int(idx[k])
            dt = t_curr - t_prev
            if dt > 3:
                continue
            pts_prev = landmarks[t_prev, slot]
            pts_curr = landmarks[t_curr, slot]
            s_curr = max(_hand_scale(pts_curr), med_scale * 0.5, 1e-3)

            wrist_vel = float(
                np.linalg.norm(pts_curr[0, :2] - pts_prev[0, :2])
            ) / (s_curr * dt)

            rel_prev = (pts_prev - pts_prev[0:1]) / max(_hand_scale(pts_prev), 1e-3)
            rel_curr = (pts_curr - pts_curr[0:1]) / s_curr
            tip_vel = float(
                np.linalg.norm(
                    rel_curr[list(FINGERTIP_INDICES), :2]
                    - rel_prev[list(FINGERTIP_INDICES), :2],
                    axis=1,
                ).mean()
            ) / dt

            frame_e = wrist_vel + 0.5 * tip_vel
            motion[t_curr] = max(motion[t_curr], frame_e)

    return motion


def find_active_gesture_bounds(landmarks, pad_frames=2, min_active_frames=12):
    """Locate [start, end] inclusive of the active gesture using motion & presence.

    Avoids selecting long stationary resting-hand tails while keeping complete
    two-phase gestures across short occlusion gaps.
    """
    n_frames = len(landmarks)
    if n_frames == 0:
        raise ValueError("Empty landmark sequence")

    _, _, det_raw = _hand_present_masks(landmarks)
    if not det_raw.any():
        return 0, n_frames - 1, {"method": "empty_fallback", "motion_coverage_pct": 0.0}

    det_clean = _remove_isolated_blips(det_raw)
    if not det_clean.any():
        det_clean = det_raw

    motion = compute_frame_motion_energy(landmarks)
    # Smooth motion energy over a 5-frame window
    kernel = np.ones(5, dtype=np.float32) / 5.0
    motion_smooth = np.convolve(motion, kernel, mode="same")

    det_motion = motion_smooth[det_clean]
    peak_90 = float(np.percentile(det_motion, 90)) if len(det_motion) else 0.0
    motion_thresh = max(0.035, 0.14 * peak_90)

    active_motion = det_clean & (motion_smooth >= motion_thresh)

    # Fallback for very steady/static signs: use detected frames
    if int(active_motion.sum()) < min(8, int(det_clean.sum())):
        active_indices = np.where(det_clean)[0]
        method = "presence_fallback"
    else:
        # Bridge gaps up to 12 frames between active motion bursts so two-part
        # gestures (e.g. occlusion during hand overlap) are preserved together.
        act_idx = np.where(active_motion)[0]
        bridged = active_motion.copy()
        for i in range(len(act_idx) - 1):
            if act_idx[i + 1] - act_idx[i] - 1 <= 12:
                bridged[act_idx[i] : act_idx[i + 1] + 1] = True

        # Find components and keep all components carrying >= 20% of total motion
        comps = []
        in_c = False
        s = 0
        for i, val in enumerate(bridged):
            if val and not in_c:
                s = i
                in_c = True
            elif not val and in_c:
                comps.append((s, i - 1))
                in_c = False
        if in_c:
            comps.append((s, n_frames - 1))

        total_motion = float(motion.sum())
        if total_motion > 1e-6 and len(comps) > 1:
            comp_motions = [float(motion[a : b + 1].sum()) for a, b in comps]
            max_comp_m = max(comp_motions)
            keep_comps = [
                c for c, m in zip(comps, comp_motions) if m >= 0.20 * max_comp_m
            ]
            # Span from earliest kept motion component to latest kept motion component
            start = keep_comps[0][0]
            end = keep_comps[-1][1]
        else:
            best = max(comps, key=lambda c: float(motion[c[0] : c[1] + 1].sum()))
            start, end = best
        active_indices = np.arange(start, end + 1)
        method = "motion_envelope"

    start = max(0, int(active_indices[0]) - pad_frames)
    end = min(n_frames - 1, int(active_indices[-1]) + pad_frames)

    # Trim outer all-zero frames so boundary frames actually have detections
    det_in_window = np.where(det_clean[start : end + 1])[0]
    if len(det_in_window) > 0:
        start = start + int(det_in_window[0])
        end = start + int(det_in_window[-1] - det_in_window[0])

    # Expand slightly inside detected frames if window is shorter than min_active_frames
    if (end - start + 1) < min_active_frames and int(det_clean.sum()) >= min_active_frames:
        all_det = np.where(det_clean)[0]
        start = max(int(all_det[0]), min(start, int(all_det[-1]) - min_active_frames + 1))
        end = min(int(all_det[-1]), start + min_active_frames - 1)

    total_m = float(motion.sum())
    seg_m = float(motion[start : end + 1].sum())
    motion_cov = (seg_m / total_m * 100.0) if total_m > 1e-6 else 100.0

    return start, end, {
        "method": method,
        "motion_coverage_pct": round(motion_cov, 2),
        "motion_thresh": round(motion_thresh, 4),
    }


def interpolate_short_gaps(landmarks, max_gap=MAX_INTERP_GAP):
    """Linearly interpolate only short internal missing-hand gaps per slot."""
    landmarks = np.asarray(landmarks, dtype=np.float32).copy()
    n_frames = len(landmarks)
    if n_frames < 3:
        return landmarks, 0

    interpolated_frames = 0
    for slot in (0, 1):
        present = np.any(landmarks[:, slot] != 0, axis=(1, 2))
        idx = np.where(present)[0]
        if len(idx) < 2:
            continue

        for k in range(len(idx) - 1):
            a = int(idx[k])
            b = int(idx[k + 1])
            gap = b - a - 1
            if 1 <= gap <= max_gap:
                for step in range(1, gap + 1):
                    alpha = step / (gap + 1)
                    landmarks[a + step, slot] = (
                        (1.0 - alpha) * landmarks[a, slot]
                        + alpha * landmarks[b, slot]
                    )
                    interpolated_frames += 1

    return landmarks, interpolated_frames


def resample_sequence(landmarks, target_length=SEQUENCE_LENGTH):
    """Uniformly resample a (T, 2, 21, 3) landmark clip to target_length frames."""
    n_frames = len(landmarks)
    if n_frames == 0:
        raise ValueError("Cannot resample empty sequence")
    if n_frames == target_length:
        return landmarks.astype(np.float32)

    indices = np.linspace(0, n_frames - 1, target_length)
    # Use nearest-neighbor when upsampling across large missing boundaries so
    # zero-padded missing hand slots do not smear into real landmarks.
    res_idx = np.round(indices).astype(int)
    return landmarks[res_idx].astype(np.float32)


def compute_invariant_features(landmarks_seq):
    """Convert (T, 2, 21, 3) landmarks to (T, 168) camera/position-invariant features."""
    landmarks_seq = np.asarray(landmarks_seq, dtype=np.float32)
    if landmarks_seq.ndim != 4 or landmarks_seq.shape[1:] != (2, 21, 3):
        raise ValueError(f"Expected (T, 2, 21, 3), got {landmarks_seq.shape}")

    n_frames = len(landmarks_seq)
    h0, h1, _ = _hand_present_masks(landmarks_seq)

    # Sequence-level reference origin and hand scale for camera/framing invariance
    all_wrists = []
    all_scales = []
    for slot, mask in ((0, h0), (1, h1)):
        for t in np.where(mask)[0]:
            all_wrists.append(landmarks_seq[t, slot, 0])
            s = _hand_scale(landmarks_seq[t, slot])
            if s > 1e-4:
                all_scales.append(s)

    if all_wrists:
        seq_origin = np.mean(np.stack(all_wrists, axis=0), axis=0).astype(np.float32)
    else:
        seq_origin = np.zeros(3, dtype=np.float32)

    seq_scale = float(np.median(all_scales)) if all_scales else 1.0
    seq_scale = max(seq_scale, 1e-3)

    # Per-slot normalized shape (T, 20, 3), presence (T, 1), centered wrist (T, 3)
    slot_features = []
    centered_wrists = np.zeros((n_frames, 2, 3), dtype=np.float32)
    present_flags = np.zeros((n_frames, 2), dtype=np.float32)

    for slot, mask in ((0, h0), (1, h1)):
        shape_seq = np.zeros((n_frames, 20, 3), dtype=np.float32)
        tip_rel_seq = np.zeros((n_frames, len(FINGERTIP_INDICES), 3), dtype=np.float32)
        wrist_pos_seq = np.zeros((n_frames, 3), dtype=np.float32)
        pres_seq = np.zeros((n_frames, 1), dtype=np.float32)

        for t in np.where(mask)[0]:
            hand = landmarks_seq[t, slot]
            scale = _hand_scale(hand)
            if scale < 1e-5:
                continue
            wrist = hand[0]
            rel = (hand[1:] - wrist) / scale
            shape_seq[t] = rel
            tip_rel_seq[t] = (hand[list(FINGERTIP_INDICES)] - wrist) / scale
            wrist_pos_seq[t] = (wrist - seq_origin) / seq_scale
            pres_seq[t, 0] = 1.0

        centered_wrists[:, slot] = wrist_pos_seq
        present_flags[:, slot] = pres_seq[:, 0]

        # Frame-to-frame velocities (only across consecutive valid frames)
        wrist_vel = np.zeros((n_frames, 3), dtype=np.float32)
        tip_vel = np.zeros((n_frames, len(FINGERTIP_INDICES), 3), dtype=np.float32)
        for t in range(1, n_frames):
            if pres_seq[t, 0] > 0.5 and pres_seq[t - 1, 0] > 0.5:
                wrist_vel[t] = wrist_pos_seq[t] - wrist_pos_seq[t - 1]
                tip_vel[t] = tip_rel_seq[t] - tip_rel_seq[t - 1]

        combined_slot = np.concatenate(
            [
                shape_seq.reshape(n_frames, 60),
                pres_seq,
                wrist_pos_seq,
                wrist_vel,
                tip_vel.reshape(n_frames, 15),
            ],
            axis=1,
        )
        slot_features.append(combined_slot)

    # Inter-hand relative geometry (4 dims)
    both_present = (
        (present_flags[:, 0] > 0.5) & (present_flags[:, 1] > 0.5)
    ).astype(np.float32)
    inter_hand_vec = np.zeros((n_frames, 3), dtype=np.float32)
    both_idx = np.where(both_present > 0.5)[0]
    if len(both_idx) > 0:
        inter_hand_vec[both_idx] = (
            centered_wrists[both_idx, 1] - centered_wrists[both_idx, 0]
        )

    features = np.concatenate(
        [
            slot_features[0],
            slot_features[1],
            both_present[:, None],
            inter_hand_vec,
        ],
        axis=1,
    ).astype(np.float32)

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    if features.shape != (n_frames, FEATURES_PER_FRAME):
        raise ValueError(
            f"Unexpected feature shape {features.shape}, expected ({n_frames}, {FEATURES_PER_FRAME})"
        )
    return features


def preprocess_sequence(
    raw_landmarks,
    target_length=SEQUENCE_LENGTH,
    trim_active=True,
    max_interp_gap=MAX_INTERP_GAP,
):
    """End-to-end 10-class preprocessing shared by training and live inference.

    Returns:
        features: np.ndarray of shape (target_length, 168), float32
        info: dict with diagnostic metadata
    """
    raw_landmarks = np.asarray(raw_landmarks, dtype=np.float32)
    if raw_landmarks.ndim != 4 or raw_landmarks.shape[1:] != (2, 21, 3):
        raise ValueError(f"Expected (T, 2, 21, 3), got {raw_landmarks.shape}")

    raw_frames = len(raw_landmarks)
    if raw_frames == 0:
        raise ValueError("Empty sequence cannot be preprocessed")

    stabilized, swaps_fixed = stabilize_handedness(raw_landmarks)

    if trim_active:
        start, end, seg_meta = find_active_gesture_bounds(stabilized)
        trimmed = stabilized[start : end + 1]
    else:
        start, end = 0, raw_frames - 1
        seg_meta = {"method": "untrimmed", "motion_coverage_pct": 100.0}
        trimmed = stabilized

    interpolated, interp_count = interpolate_short_gaps(trimmed, max_gap=max_interp_gap)

    _, _, det_after = _hand_present_masks(interpolated)
    active_len = len(interpolated)
    active_det_count = int(det_after.sum())
    active_det_rate = (active_det_count / active_len * 100.0) if active_len else 0.0

    resampled = resample_sequence(interpolated, target_length=target_length)
    features = compute_invariant_features(resampled)

    _, _, det_resampled = _hand_present_masks(resampled)
    info = {
        "raw_frames": raw_frames,
        "swaps_fixed": swaps_fixed,
        "active_start": int(start),
        "active_end": int(end),
        "active_len": int(active_len),
        "active_detected_after_interp": active_det_count,
        "active_det_rate_after_interp_pct": round(active_det_rate, 2),
        "interpolated_slots": int(interp_count),
        "resampled_detected_frames": int(det_resampled.sum()),
        "seg_method": seg_meta["method"],
        "motion_coverage_pct": seg_meta["motion_coverage_pct"],
    }
    return features, info
