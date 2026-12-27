import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
import json
# Initialize MediaPipe
mp_hands = mp.solutions.hands

# Configure hand detection
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

print("MediaPipe Hands initialized successfully!")

def extract_hand_landmarks(frame):
    # Convert image from BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hands in the frame
    results = hands.process(rgb_frame)

    # Store landmark coordinates
    landmarks_data = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            hand_points = []

            # Extract all 21 landmarks
            for landmark in hand_landmarks.landmark:
                hand_points.append([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            landmarks_data.append(hand_points)

    return landmarks_data


# Process every frame of one video

video_path = Path("data/raw/isl-isolated-40words/hello")
video_files = list(video_path.glob("*.mp4"))

if not video_files:
    print("No video found!")

else:
    video_file = video_files[0]
    cap = cv2.VideoCapture(str(video_file))

    all_frames = []

    while True:
        success, frame = cap.read()

        if not success:
            break

        landmarks = extract_hand_landmarks(frame)

        # Reserve space for two hands
        frame_data = np.zeros((2, 21, 3), dtype=np.float32)

        # Store detected hand coordinates
        for hand_index, hand_points in enumerate(landmarks[:2]):
            frame_data[hand_index] = np.array(hand_points)

        all_frames.append(frame_data)

    cap.release()

    # Convert all frames into a NumPy array
    all_frames = np.array(all_frames)

    # Create output folder
    output_path = Path("outputs/landmarks")
    output_path.mkdir(parents=True, exist_ok=True)

    # Save extracted coordinates
    save_file = output_path / "hello_sample.npy"
    np.save(save_file, all_frames)

    print("Video:", video_file.name)
    print("Total frames processed:", len(all_frames))
    print("Landmark data shape:", all_frames.shape)
    print("Saved to:", save_file)

hands.close()
