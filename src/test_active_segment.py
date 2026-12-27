import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LANDMARK_PATH = (
    PROJECT_ROOT
    / "data"
    / "selected_20_words"
    / "market"
    / "market__ISL500__00441__Market__session133__clip002.npy"
)

VIDEO_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "isl-isolated-40words"
    / "market"
    / "market__ISL500__00441__Market__session133__clip002.mp4"
)

START_FRAME = 51
END_FRAME = 60


# --------------------------------------------------
# CHECK FILES
# --------------------------------------------------

if not LANDMARK_PATH.exists():
    print("ERROR: Landmark file not found!")
    print(LANDMARK_PATH)
    raise SystemExit

if not VIDEO_PATH.exists():
    print("ERROR: Video file not found!")
    print(VIDEO_PATH)
    raise SystemExit


# --------------------------------------------------
# LOAD LANDMARK DATA
# --------------------------------------------------

print("\nLoading MARKET landmark data...")

landmarks = np.load(LANDMARK_PATH)

active_segment = landmarks[START_FRAME - 1:END_FRAME]

print("Original shape:", landmarks.shape)
print("Active segment shape:", active_segment.shape)

original_detected = np.any(landmarks != 0, axis=(1, 2, 3))
active_detected = np.any(active_segment != 0, axis=(1, 2, 3))

print("\nLANDMARK COMPARISON")
print("-------------------")
print("Original frames:", len(landmarks))
print("Original detected frames:", np.sum(original_detected))
print("Active segment frames:", len(active_segment))
print("Detected active frames:", np.sum(active_detected))
print("Missing active frames:", len(active_segment) - np.sum(active_detected))


# --------------------------------------------------
# INITIALIZE MEDIAPIPE
# --------------------------------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)


# --------------------------------------------------
# OPEN VIDEO
# --------------------------------------------------

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    print("ERROR: Could not open video!")
    hands.close()
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30.0

print("\nMARKET video opened successfully!")
print("FPS:", fps)
print(f"Playing frames {START_FRAME} to {END_FRAME}")
print("Press Q to close.")


# --------------------------------------------------
# PLAY ACTIVE SEGMENT
# --------------------------------------------------

cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME - 1)

frame_number = START_FRAME

while frame_number <= END_FRAME:

    ret, frame = cap.read()

    if not ret:
        print("Could not read frame:", frame_number)
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    detected_hands = 0

    if results.multi_hand_landmarks:

        detected_hands = len(results.multi_hand_landmarks)

        for hand_landmarks in results.multi_hand_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    timestamp = frame_number / fps

    cv2.putText(
        frame,
        f"MARKET | Frame: {frame_number}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Hands detected: {detected_hands}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Time: {timestamp:.2f}s",
        (10, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("MARKET - Active Segment Review", frame)

    if cv2.waitKey(150) & 0xFF == ord("q"):
        break

    frame_number += 1


# --------------------------------------------------
# CLEANUP
# --------------------------------------------------

cap.release()
hands.close()
cv2.destroyAllWindows()

print("\nMARKET active segment review completed!")
