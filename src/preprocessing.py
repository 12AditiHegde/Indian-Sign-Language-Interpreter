from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent.parent
SEQUENCE_LENGTH = 160
FEATURES_PER_FRAME = 252
PADDING_VALUE = -1.0


def normalize_hand(hand):
    hand = np.asarray(hand, dtype=np.float32)

    if hand.shape != (21, 3):
        raise ValueError(f"Expected hand shape (21, 3), got {hand.shape}")

    if np.all(hand == 0):
        return np.zeros((21, 6), dtype=np.float32)

    wrist = hand[0].copy()
    distances = np.linalg.norm(hand[:, :2] - wrist[:2], axis=1)
    scale = float(np.max(distances))

    if scale < 1e-6:
        return np.zeros((21, 6), dtype=np.float32)

    relative = (hand - wrist) / scale
    wrist_position = np.tile(wrist, (21, 1))

    return np.concatenate(
        [relative, wrist_position],
        axis=1
    ).astype(np.float32)


def normalize_frame(frame):
    frame = np.asarray(frame, dtype=np.float32)

    if frame.shape != (2, 21, 3):
        raise ValueError(f"Expected frame shape (2, 21, 3), got {frame.shape}")

    normalized_hands = [
        normalize_hand(frame[hand_index])
        for hand_index in range(2)
    ]

    return np.concatenate(normalized_hands, axis=0).reshape(
        FEATURES_PER_FRAME
    )


def normalize_video(landmarks):
    landmarks = np.asarray(landmarks, dtype=np.float32)

    if landmarks.ndim != 4 or landmarks.shape[1:] != (2, 21, 3):
        raise ValueError(
            f"Expected landmark shape (frames, 2, 21, 3), got {landmarks.shape}"
        )

    normalized_frames = [
        normalize_frame(frame)
        for frame in landmarks
    ]

    return np.asarray(normalized_frames, dtype=np.float32).reshape(
        len(landmarks),
        2,
        21,
        6
    )


def prepare_sequence(sequence):
    sequence = np.asarray(sequence, dtype=np.float32)

    if sequence.ndim != 2 or sequence.shape[1] != FEATURES_PER_FRAME:
        raise ValueError(
            "Expected sequence shape (frames, 252), "
            f"got {sequence.shape}"
        )

    frame_count = len(sequence)

    if frame_count > SEQUENCE_LENGTH:
        sequence = sequence[-SEQUENCE_LENGTH:]
    elif frame_count < SEQUENCE_LENGTH:
        padding = np.full(
            (SEQUENCE_LENGTH - frame_count, FEATURES_PER_FRAME),
            PADDING_VALUE,
            dtype=np.float32
        )
        sequence = np.concatenate([sequence, padding], axis=0)

    return sequence.reshape(1, SEQUENCE_LENGTH, FEATURES_PER_FRAME)
