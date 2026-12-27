
import cv2
import mediapipe as mp
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "data" / "raw" / "isl-isolated-40words"

OUTPUT = ROOT / "outputs" / "cropping_sign_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

VIDEOS = {
    "PLEASE": (
        DATASET / "please" /
        "please__ISL500__00309__Please__000001.mp4"
    ),
    "HOSPITAL": None
}

# Find one hospital video automatically
hospital_folder = DATASET / "hospital"

if hospital_folder.exists():
    hospital_videos = sorted(hospital_folder.glob("*.mp4"))

    if hospital_videos:
        VIDEOS["HOSPITAL"] = hospital_videos[0]

mp_hands = mp.solutions.hands


def process_video(video_path, sign_name):

    if not video_path or not video_path.exists():
        print(f"{sign_name}: VIDEO NOT FOUND")
        return

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"{sign_name}: COULD NOT OPEN VIDEO")
        return

    original_count = 0
    cropped_count = 0
    recovered = 0
    lost = 0
    rows = []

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

            # Original image detection
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            original_result = original_detector.process(rgb)

            original_detected = (
                original_result.multi_hand_landmarks is not None
            )

            # Crop the upper-body region
            x1 = int(width * 0.25)
            x2 = int(width * 0.75)
            y1 = int(height * 0.15)

            cropped = frame[y1:height, x1:x2]

            enlarged = cv2.resize(
                cropped,
                None,
                fx=2,
                fy=2,
                interpolation=cv2.INTER_CUBIC
            )

            rgb_crop = cv2.cvtColor(
                enlarged, cv2.COLOR_BGR2RGB
            )

            cropped_result = cropped_detector.process(rgb_crop)

            cropped_detected = (
                cropped_result.multi_hand_landmarks is not None
            )

            original_count += int(original_detected)
            cropped_count += int(cropped_detected)

            if not original_detected and cropped_detected:
                recovered += 1

            if original_detected and not cropped_detected:
                lost += 1

            rows.append([
                frame_number,
                int(original_detected),
                int(cropped_detected)
            ])

    cap.release()

    total = len(rows)

    if total == 0:
        print(f"{sign_name}: No frames processed")
        return

    original_rate = original_count / total * 100
    cropped_rate = cropped_count / total * 100

    csv_path = OUTPUT / f"{sign_name.lower()}_comparison.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Frame",
            "Original_Detected",
            "Cropped_Detected"
        ])
        writer.writerows(rows)

    print("\n" + "=" * 45)
    print(sign_name)
    print("Video:", video_path.name)
    print("Total frames:", total)
    print(f"Original: {original_count}/{total} ({original_rate:.2f}%)")
    print(f"Cropped: {cropped_count}/{total} ({cropped_rate:.2f}%)")
    print("Recovered:", recovered)
    print("Lost:", lost)
    print(f"Net improvement: {cropped_rate - original_rate:+.2f} percentage points")
    print("CSV:", csv_path)


for sign, video in VIDEOS.items():
    process_video(video, sign)

print("\nALL COMPARISONS COMPLETED")
