import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "data" / "raw" / "isl-isolated-40words"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "landmarks_10class"

# Our 10 selected signs
SELECTED_CLASSES = [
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

# MediaPipe setup
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

def extract_video(video_path, save_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Cannot open: {video_path}")
        return

    frames_data = []
    total_frames = 0
    detected_frames = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        total_frames += 1

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        frame_data = np.zeros((2, 21, 3), dtype=np.float32)

        if results.multi_hand_landmarks and results.multi_handedness:

            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):

                label = handedness.classification[0].label
                hand_index = 1 if label == "Left" else 0

                for i, landmark in enumerate(hand_landmarks.landmark):
                    frame_data[hand_index, i] = [
                        landmark.x,
                        landmark.y,
                        landmark.z,
                    ]

            detected_frames += 1

        frames_data.append(frame_data)

    cap.release()

    if not frames_data:
        print(f"No frames: {video_path.name}")
        return

    frames_array = np.asarray(frames_data, dtype=np.float32)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(save_path, frames_array)

    detection_rate = detected_frames / total_frames * 100

    print(
        f"{video_path.name}: "
        f"{total_frames} frames | "
        f"Detection: {detection_rate:.1f}%"
    )


def main():

    total_videos = 0

    for class_name in SELECTED_CLASSES:

        class_dir = DATASET_DIR / class_name

        if not class_dir.exists():
            print(f"Missing class folder: {class_name}")
            continue

        video_files = sorted(class_dir.glob("*.mp4"))

        output_class_dir = OUTPUT_DIR / class_name
        output_class_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing: {class_name}")

        for video_file in tqdm(video_files):

            save_path = output_class_dir / (
                video_file.stem + ".npy"
            )

            extract_video(video_file, save_path)
            total_videos += 1

    hands.close()

    print("\nExtraction completed!")
    print("Total videos processed:", total_videos)
    print("Saved inside:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
