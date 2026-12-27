
import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot access webcam.")
    exit()

print("Webcam connected!")
print("Hand ordering verification started.")
print("Show your left and right hands.")
print("Press Q to close.")

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
) as hands:

    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read camera frame.")
            break

        # Flip webcam frame horizontally
        flipped_frame = cv2.flip(frame, 1)

        # Convert BGR to RGB
        rgb = cv2.cvtColor(
            flipped_frame,
            cv2.COLOR_BGR2RGB
        )

        # Detect hands
        results = hands.process(rgb)

        # Store landmarks
        frame_data = np.zeros(
            (2, 21, 3),
            dtype=np.float32
        )

        if (
            results.multi_hand_landmarks
            and results.multi_handedness
        ):

            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):

                label = handedness.classification[0].label

                # Same slot mapping as dataset extraction
                hand_index = 1 if label == "Left" else 0

                # Extract 21 landmarks
                for point_index, landmark in enumerate(
                    hand_landmarks.landmark
                ):

                    frame_data[hand_index, point_index] = [
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ]

                # Draw landmarks
                mp_draw.draw_landmarks(
                    flipped_frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Display label and slot
                text = f"{label} -> Slot {hand_index}"

                cv2.putText(
                    flipped_frame,
                    text,
                    (10, 40 + hand_index * 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        cv2.imshow(
            "Hand Ordering Verification",
            flipped_frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

camera.release()
cv2.destroyAllWindows()

print("Verification completed.")
print("Expected landmark shape: (2, 21, 3)")
