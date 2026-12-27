from collections import deque

import cv2
import mediapipe as mp

try:
    from .inference import (
        PredictionStabilizer,
        extract_normalized_frame,
        load_inference_assets,
        predict_sequence,
    )
    from .preprocessing import FEATURES_PER_FRAME, SEQUENCE_LENGTH
except ImportError:
    from inference import (
        PredictionStabilizer,
        extract_normalized_frame,
        load_inference_assets,
        predict_sequence,
    )
    from preprocessing import FEATURES_PER_FRAME, SEQUENCE_LENGTH


def main():
    model, class_names = load_inference_assets()
    stabilizer = PredictionStabilizer(class_names)
    sequence = deque(maxlen=SEQUENCE_LENGTH)
    collecting = False

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Cannot access webcam.")

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        ) as hands:
            while True:
                success, frame = camera.read()

                if not success:
                    raise RuntimeError("Could not read webcam frame.")

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_draw.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS
                        )

                if collecting:
                    sequence.append(extract_normalized_frame(results))
                    cv2.putText(
                        frame,
                        f"Recording: {len(sequence)}/{SEQUENCE_LENGTH}",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                    if len(sequence) == SEQUENCE_LENGTH:
                        probabilities = predict_sequence(
                            model,
                            sequence
                        )
                        result = stabilizer.update(probabilities)

                        if result["is_stable"]:
                            cv2.putText(
                                frame,
                                f"{result['word']}: "
                                f"{result['confidence'] * 100:.1f}%",
                                (10, 85),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (0, 255, 0),
                                2
                            )
                        else:
                            cv2.putText(
                                frame,
                                "Prediction not stable yet",
                                (10, 85),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                (0, 165, 255),
                                2
                            )

                        sequence.clear()
                        collecting = False

                else:
                    cv2.putText(
                        frame,
                        "SPACE = Record | Q = Quit",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )

                cv2.imshow("Indian Sign Language Interpreter", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break
                if key == ord(" ") and not collecting:
                    sequence.clear()
                    collecting = True

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
