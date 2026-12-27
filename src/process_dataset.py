
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

# ==========================================
# 1. DATASET AND OUTPUT PATHS
# ==========================================

dataset_path = Path("data/raw/isl-isolated-40words")

output_path = Path("outputs/landmarks")
output_path.mkdir(parents=True, exist_ok=True)

mp_hands = mp.solutions.hands

# Process only 3 videos for testing
MAX_VIDEOS = 642


# ==========================================
# 2. PROCESS ONE VIDEO
# ==========================================

def process_video(video_file, hands):

    cap = cv2.VideoCapture(str(video_file))

    if not cap.isOpened():
        print("Could not open:", video_file.name)
        return None

    all_frames = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect hands
        results = hands.process(rgb_frame)

        # Reserve space for two hands
        # Position 0 = Right hand
        # Position 1 = Left hand
        frame_data = np.zeros((2, 21, 3), dtype=np.float32)

        if results.multi_hand_landmarks and results.multi_handedness:

            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):

                label = handedness.classification[0].label

                # Swap MediaPipe labels for unmirrored dataset videos
                if label == "Left":
                    hand_index = 1
                else:
                    hand_index = 0

                for point_index, landmark in enumerate(
                    hand_landmarks.landmark
                ):

                    frame_data[hand_index, point_index] = [
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ]

        all_frames.append(frame_data)

    cap.release()

    if not all_frames:
        return None

    return np.array(all_frames, dtype=np.float32)


# ==========================================
# 3. PROCESSING COUNTERS
# ==========================================

total_videos = 0
successful_videos = 0
failed_videos = 0


# ==========================================
# 4. PROCESS DATASET
# ==========================================

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    # Visit every word folder
    for class_folder in sorted(dataset_path.iterdir()):

        if not class_folder.is_dir() or class_folder.name == ".cache":
            continue

        word = class_folder.name

        # Create output folder for the word
        word_output = output_path / word
        word_output.mkdir(parents=True, exist_ok=True)

        # Find all MP4 videos
        video_files = sorted(class_folder.rglob("*.mp4"))

        print(f"\nProcessing word: {word}")

        for video_file in video_files:

            total_videos += 1

            print(
                f"\nProcessing video {total_videos}: "
                f"{video_file.name}"
            )

            landmarks = process_video(video_file, hands)

            if landmarks is not None:

                save_file = word_output / f"{video_file.stem}.npy"

                np.save(save_file, landmarks)

                successful_videos += 1

                print("Saved:", save_file)

            else:

                failed_videos += 1

                print("Failed:", video_file.name)

            # Stop after test limit
            if total_videos >= MAX_VIDEOS:
                break

        # Stop the outer loop too
        if total_videos >= MAX_VIDEOS:
            break


# ==========================================
# 5. FINAL REPORT
# ==========================================

print("\n========== DATASET PROCESSING REPORT ==========")

print("Total videos:", total_videos)
print("Successful videos:", successful_videos)
print("Failed videos:", failed_videos)

print("Saved location:", output_path)
