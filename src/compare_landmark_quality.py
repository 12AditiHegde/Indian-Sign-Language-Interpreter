
import cv2
import mediapipe as mp
from pathlib import Path
import numpy as np

VIDEO_PATH = Path(
    "data/raw/isl-isolated-40words/what/"
    "what__ISL500__00239__What__session133__clip002.mp4"
)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def draw_landmarks(frame, results):
    output = frame.copy()

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                output,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    return output


cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    print("Error: Could not open video.")
    raise SystemExit

hands_A = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

hands_C = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

print("Visual comparison started.")
print("LEFT: Setting A (0.5 / 0.5)")
print("RIGHT: Setting C (0.3 / 0.3)")
print("Press Q to close.")

while True:
    success, frame = cap.read()

    if not success:
        break

    rgb_frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    results_A = hands_A.process(rgb_frame)
    results_C = hands_C.process(rgb_frame)

    output_A = draw_landmarks(frame, results_A)
    output_C = draw_landmarks(frame, results_C)

    cv2.putText(
        output_A,
        "A: Detection 0.5 | Tracking 0.5",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    cv2.putText(
        output_C,
        "C: Detection 0.3 | Tracking 0.3",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    comparison = np.hstack((output_A, output_C))

    cv2.imshow(
        "MediaPipe Landmark Comparison",
        comparison
    )

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cap.release()
hands_A.close()
hands_C.close()
cv2.destroyAllWindows()

print("Comparison completed.")
