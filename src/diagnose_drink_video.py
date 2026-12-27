import cv2
import mediapipe as mp
from pathlib import Path

# Find the DRINK video automatically
DATASET_PATH = Path("data/raw/isl-isolated-40words")

videos = list(DATASET_PATH.rglob(
    "drink__ISL500__00081__Drink__session106__clip016.mp4"
))

if not videos:
    print("ERROR: DRINK video not found!")
    raise SystemExit

VIDEO_PATH = videos[0]

print("Video found:", VIDEO_PATH)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    print("Could not open video!")
    raise SystemExit

total_frames = 0
detected_frames = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    total_frames += 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        detected_frames += 1

        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

        status = "HAND DETECTED"
    else:
        status = "NO HAND DETECTED"

    cv2.putText(
        frame,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if results.multi_hand_landmarks else (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"Frame: {total_frames}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow("DRINK Video Diagnostic", frame)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()

print("\n--- DIAGNOSTIC RESULTS ---")
print("Total frames:", total_frames)
print("Frames with hands:", detected_frames)
print("Frames without hands:", total_frames - detected_frames)

if total_frames > 0:
    print(
        "Detection rate:",
        round(detected_frames / total_frames * 100, 2),
        "%"
    )