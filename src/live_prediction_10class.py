"""OpenCV webcam live prediction script for the 10-class ISL model."""

import cv2
import mediapipe as mp

try:
    from .inference_10class import SlidingWindowSignPredictor, load_10class_assets
    from .preprocessing_10class import SEQUENCE_LENGTH
except ImportError:
    from inference_10class import SlidingWindowSignPredictor, load_10class_assets
    from preprocessing_10class import SEQUENCE_LENGTH


def main():
    model, class_names = load_10class_assets()
    predictor = SlidingWindowSignPredictor(
        model,
        class_names,
        async_inference=True,
    )
    mirror = False

    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise RuntimeError(
                "Cannot access webcam. Check Windows camera permissions and "
                "close other apps using the camera."
            )

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)

        mp_hands = mp.solutions.hands
        mp_draw = mp.solutions.drawing_utils
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3,
        ) as hands:
            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Could not read webcam frame.")

                if mirror:
                    frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)
                rgb.flags.writeable = True

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_draw.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                        )

                result = predictor.process_mediapipe_results(results)
                status = result["status"]

                if status == "no_hand":
                    cv2.putText(
                        frame,
                        "No hand detected",
                        (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                elif status == "collecting":
                    cv2.putText(
                        frame,
                        f"Buffering: {result['frame_count']}/{SEQUENCE_LENGTH}",
                        (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 180, 0),
                        2,
                    )
                elif status == "uncertain":
                    cv2.putText(
                        frame,
                        f"Uncertain Gesture ({result['confidence'] * 100:.1f}%)",
                        (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 165, 255),
                        2,
                    )
                elif status == "predicted":
                    cv2.putText(
                        frame,
                        f"{result['word']} ({result['confidence'] * 100:.1f}%)",
                        (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 220, 0),
                        2,
                    )

                for rank, item in enumerate(result.get("top_predictions", []), start=1):
                    cv2.putText(
                        frame,
                        f"{rank}. {item['word']}: {item['confidence'] * 100:.1f}%",
                        (15, 50 + rank * 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )

                cv2.putText(
                    frame,
                    f"M = Mirror ({'ON' if mirror else 'OFF'}) | R = Reset | Q = Quit",
                    (15, frame.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 230, 230),
                    1,
                )

                cv2.imshow("ISL 10-Class Live Recognition", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key == ord("m"):
                    mirror = not mirror
                    predictor.reset()
                if key == ord("r"):
                    predictor.reset()

    finally:
        predictor.stop()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
