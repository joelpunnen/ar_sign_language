"""Quick 10-second webcam + MediaPipe Holistic sanity test for Phase 0."""
import time
import cv2
import mediapipe as mp


def main(duration_sec: float = 10.0) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    mp_holistic = mp.solutions.holistic
    mp_drawing = mp.solutions.drawing_utils

    frames = 0
    pose_hits = 0
    lh_hits = 0
    rh_hits = 0
    start = time.time()

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while time.time() - start < duration_sec:
            ok, frame = cap.read()
            if not ok:
                continue

            # Do NOT mirror before MediaPipe (per SPEC.md); mirror only for display.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)

            frames += 1
            if results.pose_landmarks:
                pose_hits += 1
            if results.left_hand_landmarks:
                lh_hits += 1
            if results.right_hand_landmarks:
                rh_hits += 1

            annotated = frame.copy()
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    annotated, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS
                )
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(
                    annotated, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
                )
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(
                    annotated, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
                )

            display = cv2.flip(annotated, 1)
            remaining = max(0.0, duration_sec - (time.time() - start))
            cv2.putText(
                display,
                f"Phase 0 Holistic Test ({remaining:.1f}s) - press q to quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Phase 0 Webcam Test", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    elapsed = time.time() - start
    cap.release()
    cv2.destroyAllWindows()
    fps = frames / elapsed if elapsed > 0 else 0.0
    print(
        f"Webcam test finished: {frames} frames in {elapsed:.2f}s ({fps:.1f} FPS) | "
        f"pose={pose_hits}, left_hand={lh_hits}, right_hand={rh_hits}"
    )


if __name__ == "__main__":
    main()
