
import cv2
import mediapipe as mp
import numpy as np

from collections import deque

# Settings
SEQUENCE_LENGTH = 160

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot access webcam.")
    exit()

sequence = deque(maxlen=SEQUENCE_LENGTH)

print("Webcam sequence collection started.")
print("Show your sign to the camera.")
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
            print("Camera frame could not be read.")
            break

        # Do NOT flip: match dataset extraction
        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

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

                # Match dataset extraction
                hand_index = 1 if label == "Left" else 0

                for point_index, landmark in enumerate(
                    hand_landmarks.landmark
                ):
                    frame_data[hand_index, point_index] = [
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ]

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        frame_features = frame_data.reshape(126)

        sequence.append(frame_features)

        cv2.putText(
            frame,
            f"Frames collected: {len(sequence)}/{SEQUENCE_LENGTH}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "ISL Sequence Collection",
            frame
        )

        if len(sequence) == SEQUENCE_LENGTH:

            model_input = np.array(
                sequence,
                dtype=np.float32
            ).reshape(1, SEQUENCE_LENGTH, 126)

            print("\nSEQUENCE READY!")
            print("Model input shape:", model_input.shape)
            print("Data type:", model_input.dtype)
            print("Sequence prepared successfully!")

            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

camera.release()
cv2.destroyAllWindows()

print("Webcam sequence test completed.")
