
import cv2
import mediapipe as mp
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VIDEO = (
    ROOT / "data" / "raw" / "isl-isolated-40words"
    / "okay" / "okay__INCLUDE__00594__MVI_0095.mp4"
)

OUTPUT = ROOT / "outputs" / "okay_crop_test"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Frames to compare (1-based numbering)
FRAME_NUMBERS = [20, 40, 45]

mp_hands = mp.solutions.hands

def detect(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.3
    ) as hands:
        result = hands.process(rgb)

    return result.multi_hand_landmarks is not None

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise SystemExit("Could not open video.")

for frame_number in FRAME_NUMBERS:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)
    success, frame = cap.read()

    if not success:
        print("Could not read frame:", frame_number)
        continue

    height, width = frame.shape[:2]

    # Crop the central upper-body region
    x1 = int(width * 0.25)
    x2 = int(width * 0.75)
    y1 = int(height * 0.15)
    y2 = height

    cropped = frame[y1:y2, x1:x2]
    enlarged = cv2.resize(
        cropped, None, fx=2, fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    original_result = detect(frame)
    crop_result = detect(enlarged)

    print(f"\nFRAME {frame_number}")
    print("Original:", "DETECTED" if original_result else "NOT DETECTED")
    print("Cropped 2x:", "DETECTED" if crop_result else "NOT DETECTED")

    cv2.imwrite(
        str(OUTPUT / f"frame_{frame_number}_original.jpg"),
        frame
    )
    cv2.imwrite(
        str(OUTPUT / f"frame_{frame_number}_cropped.jpg"),
        enlarged
    )

cap.release()

print("\nTEST COMPLETED")
print("Results saved in:", OUTPUT)
