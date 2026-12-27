from pathlib import Path
import cv2
import mediapipe as mp

PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "isl-isolated-40words"
    / "please"
    / "please__ISL500__00471__Please__session124__clip001.mp4"
)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    print("ERROR: Could not open video.")
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)

total_frames = 0
detected_frames = 0
detection_timeline = []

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

        total_frames += 1

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        hand_count = 0

        if results.multi_hand_landmarks:

            hand_count = len(results.multi_hand_landmarks)
            detected_frames += 1

            for hand_landmarks in results.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        detection_timeline.append(
            (total_frames, hand_count)
        )

        status = f"Hands detected: {hand_count}"

        cv2.putText(
            frame,
            status,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0) if hand_count else (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Frame: {total_frames}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.imshow("PLEASE Detection Timeline", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

# Find continuous detection intervals
ranges = []
start = None
previous = None

for frame_number, hand_count in detection_timeline:

    if hand_count > 0:

        if start is None:
            start = frame_number

        previous = frame_number

    elif start is not None:

        ranges.append((start, previous))
        start = None

if start is not None:
    ranges.append((start, previous))

print("\n========== DETECTION TIMELINE ==========")

print("Total frames:", total_frames)
print("Detected frames:", detected_frames)
print("Detection percentage:",
      round(detected_frames / total_frames * 100, 2), "%")

print("\nDetected frame intervals:")

for start, end in ranges:

    start_time = (start - 1) / fps
    end_time = (end - 1) / fps

    print(
        f"Frames {start}-{end} | "
        f"{start_time:.2f}s - {end_time:.2f}s"
    )

print("\nTimeline analysis completed!")
