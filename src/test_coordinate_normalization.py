from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_FILE = (
    PROJECT_DIR
    / "data"
    / "selected_20_words"
    / "drink"
    / "drink__ISL500__00081__Drink__session106__clip016.npy"
)


def normalize_hand(hand):

    if np.all(hand == 0):
        return np.zeros((21, 6), dtype=np.float32)

    wrist = hand[0].copy()

    distances = np.linalg.norm(
        hand[:, :2] - wrist[:2],
        axis=1
    )

    scale = np.max(distances)

    if scale < 1e-6:
        return np.zeros((21, 6), dtype=np.float32)

    relative = (hand - wrist) / scale

    wrist_position = np.tile(wrist, (21, 1))

    result = np.concatenate(
        [relative, wrist_position],
        axis=1
    )

    return result.astype(np.float32)


def main():

    landmarks = np.load(VIDEO_FILE)

    normalized_frames = []

    for frame in landmarks:

        normalized_hands = []

        for hand in frame:
            normalized_hand = normalize_hand(hand)
            normalized_hands.append(normalized_hand)

        normalized_frames.append(normalized_hands)

    normalized = np.array(
        normalized_frames,
        dtype=np.float32
    )

    detected = 0
    undetected = 0

    for frame in landmarks:
        for hand in frame:
            if np.all(hand == 0):
                undetected += 1
            else:
                detected += 1

    # Exclude wrist landmark (landmark 0)
    wrist_relative = normalized[:, :, 1:, :3]

    missing_hand_mask = np.all(
        landmarks == 0,
        axis=(2, 3)
    )

    print("Original shape:", landmarks.shape)

    print("\n--- NORMALIZATION RESULTS ---")
    print("Normalized shape:", normalized.shape)
    print("Features per frame:", normalized.shape[1] * normalized.shape[2] * normalized.shape[3])
    print("Contains NaN:", np.isnan(normalized).any())
    print("Contains Inf:", np.isinf(normalized).any())

    print("\n--- ADDITIONAL CHECKS ---")
    print("Detected hand slots:", detected)
    print("Undetected hand slots:", undetected)

    print(
        "Maximum relative coordinate (excluding wrist):",
        np.max(np.abs(wrist_relative))
    )

    print(
        "Normalized values finite:",
        np.isfinite(normalized).all()
    )

    print(
        "Undetected slots remain zero:",
        np.all(normalized[missing_hand_mask] == 0)
    )

    print("\nNormalization test completed successfully!")


if __name__ == "__main__":
    main()
