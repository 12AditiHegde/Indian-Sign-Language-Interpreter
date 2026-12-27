
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

# =====================================
# 1. PATHS
# =====================================

DATASET_PATH = Path("data/raw/isl-isolated-40words")
OUTPUT_PATH = Path("outputs/landmarks_pilot")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. SELECT FOUR TEST VIDEOS
# =====================================

VIDEOS = [
    ("friend", "friend__INCLUDE__00561__MVI_5147.mp4"),
    ("water", "water__CISLR__00010__5FSC6Og1RBQ_2.mp4"),
    ("okay", "okay__INCLUDE__00594__MVI_0095.mp4"),
    ("market", "market__INCLUDE__00533__MVI_3408.mp4"),
]


# =====================================
# 3. MEDIAPIPE SETUP
# =====================================

mp_hands = mp.solutions.hands


# =====================================
# 4. LANDMARK EXTRACTION FUNCTION
# =====================================

def extract_landmarks(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Could not open:", video_path.name)
        return None

    all_frames = []

    # Create a fresh tracker for every video
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    ) as hands:

        while True:

            success, frame = cap.read()

            if not success:
                break

            # Keep original video resolution
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb_frame)

            # Two hands, 21 landmarks, three coordinates
            frame_data = np.zeros(
                (2, 21, 3),
                dtype=np.float32
            )

            if results.multi_hand_landmarks and results.multi_handedness:

                for hand_landmarks, handedness in zip(
                    results.multi_hand_landmarks,
                    results.multi_handedness
                ):

                    label = handedness.classification[0].label

                    # Same hand-slot mapping as original pipeline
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

    return np.array(
        all_frames,
        dtype=np.float32
    )


# =====================================
# 5. PROCESS PILOT VIDEOS
# =====================================

print("STARTING CORRECTED PILOT EXTRACTION")
print("-----------------------------------")

successful = 0
failed = 0

for class_name, filename in VIDEOS:

    video_path = DATASET_PATH / class_name / filename

    print("\nProcessing:", filename)

    if not video_path.exists():
        print("Video not found!")
        failed += 1
        continue

    landmarks = extract_landmarks(video_path)

    if landmarks is None:
        print("Extraction failed!")
        failed += 1
        continue

    # Count frames containing at least one detected hand
    detected_frames = np.any(
        landmarks != 0,
        axis=(1, 2, 3)
    ).sum()

    total_frames = len(landmarks)

    detection_rate = (
        detected_frames / total_frames
    ) * 100

    # Save in separate class folders
    class_output = OUTPUT_PATH / class_name

    class_output.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        class_output /
        (Path(filename).stem + ".npy")
    )

    np.save(output_file, landmarks)

    successful += 1

    print("Shape:", landmarks.shape)
    print("Total frames:", total_frames)
    print("Detected frames:", detected_frames)
    print("Missing frames:", total_frames - detected_frames)
    print("Detection rate:", round(detection_rate, 2), "%")
    print("Saved:", output_file)


# =====================================
# 6. FINAL REPORT
# =====================================

print("\n========== PILOT EXTRACTION REPORT ==========")

print("Total videos:", len(VIDEOS))
print("Successfully processed:", successful)
print("Failed videos:", failed)

print("\nOutput folder:", OUTPUT_PATH)
print("\nPILOT EXTRACTION COMPLETED!")
