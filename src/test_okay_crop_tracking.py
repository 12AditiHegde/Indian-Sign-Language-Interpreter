
import cv2
import mediapipe as mp
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VIDEO = (
    ROOT / "data" / "raw" / "isl-isolated-40words"
    / "okay" / "okay__INCLUDE__00594__MVI_0095.mp4"
)

OUTPUT_DIR = ROOT / "outputs" / "okay_crop_tracking"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

mp_hands = mp.solutions.hands


def detect(image, detector):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = detector.process(rgb)
    return result.multi_hand_landmarks is not None


cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise SystemExit("ERROR: Could not open video.")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

original_count = 0
cropped_count = 0
recovered_count = 0
lost_count = 0

rows = []

# Two independent tracking pipelines:
# one processes original frames, the other cropped frames.
with (
    mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    ) as original_detector,
    mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3
    ) as cropped_detector
):

    frame_number = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame_number += 1
        height, width = frame.shape[:2]

        # Original frame
        original_detected = detect(frame, original_detector)

        # Crop upper-body area
        x1 = int(width * 0.25)
        x2 = int(width * 0.75)
        y1 = int(height * 0.15)
        y2 = height

        cropped = frame[y1:y2, x1:x2]

        enlarged = cv2.resize(
            cropped,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        cropped_detected = detect(enlarged, cropped_detector)

        if original_detected:
            original_count += 1

        if cropped_detected:
            cropped_count += 1

        if not original_detected and cropped_detected:
            recovered_count += 1

        if original_detected and not cropped_detected:
            lost_count += 1

        rows.append([
            frame_number,
            int(original_detected),
            int(cropped_detected)
        ])

        print(
            f"Frame {frame_number}/{total_frames}: "
            f"Original={original_detected}, "
            f"Cropped={cropped_detected}"
        )

cap.release()

processed = len(rows)

csv_path = OUTPUT_DIR / "tracking_comparison.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Frame",
        "Original_Detected",
        "Cropped_Detected"
    ])
    writer.writerows(rows)

print("\n" + "=" * 50)
print("TRACKING MODE CROPPING COMPARISON")
print("=" * 50)

print("Total frames:", processed)

if processed:
    original_rate = original_count / processed * 100
    cropped_rate = cropped_count / processed * 100

    print(
        f"Original detection: {original_count}/{processed} "
        f"({original_rate:.2f}%)"
    )
    print(
        f"Cropped detection: {cropped_count}/{processed} "
        f"({cropped_rate:.2f}%)"
    )

    print("Recovered frames:", recovered_count)
    print("Lost frames:", lost_count)
    print(
        "Net improvement:",
        f"{cropped_rate - original_rate:+.2f} percentage points"
    )

print("\nCSV saved at:", csv_path)
print("TEST COMPLETED")
